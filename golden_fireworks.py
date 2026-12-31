import math
import os
import random
import time
from functools import lru_cache

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

mp_hands = mp.solutions.hands
FOLDER = os.path.dirname(os.path.abspath(__file__))  # photos are saved here

THEMES = [  # BGR colours
    [(30, 160, 255), (50, 190, 255), (90, 215, 255)],    # gold
    [(200, 60, 255), (255, 60, 220), (170, 100, 255)],   # pink
    [(255, 150, 30), (255, 210, 60), (255, 110, 60)],    # blue
    [(60, 240, 60), (140, 255, 90), (60, 220, 160)],     # green
]

# Settings you can experiment with
WINDOW_WIDTH = 1280  # size of the window on screen
COOLDOWN = 0.9       # seconds between launches
SPARKS = 150         # strands per burst (lower this if it feels slow)
MAX_SPARKS = 2400    # limit, so the program stays smooth
GRAVITY = 0.12       # higher = more drooping
DRAG = 0.965         # lower = smaller burst
TRAIL = 0.90         # higher = longer trails (keep below 1)
SHOW_W, SHOW_H = 1280, 720  # size of the fireworks picture
COUNTDOWN = 10       # seconds before the New Year
SHOW_TIME = 13       # seconds for the 2026 -> 2027 celebration

# Fonts: the first one found is used. To use your own, put it next to this
# file and name it script.ttf (fancy) or number.ttf (numbers).
SCRIPT_FONTS = [os.path.join(FOLDER, "script.ttf"), "segoescb.ttf", "gabriola.ttf",
                "/System/Library/Fonts/Supplemental/SnellRoundhand.ttc",
                "DejaVuSerif-BoldItalic.ttf"]
NUMBER_FONTS = [os.path.join(FOLDER, "number.ttf"), "georgiab.ttf",
                "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
                "DejaVuSerif-Bold.ttf"]

SHOW_WINDOW = "New Year 2027 - press Q to quit, F for full screen"
FADE = np.array([int(i * TRAIL) for i in range(256)], np.uint8)  # fades trails fully to black
rockets = []
sparks = []
theme = 0


# ---------- gestures ----------
def reach(points, tip):
    """Above 1 means the finger points away from the wrist."""
    return math.dist(points[0], points[tip]) / max(math.dist(points[0], points[tip - 2]), 1)


def is_open_palm(points):
    return all(reach(points, t) > 1.15 for t in (8, 12, 16, 20))


def is_peace(points):
    return (reach(points, 8) > 1.15 and reach(points, 12) > 1.15
            and reach(points, 16) < 1.05 and reach(points, 20) < 1.05)


def is_thumbs_up(points):
    folded = all(reach(points, t) < 1.05 for t in (8, 12, 16, 20))
    hand_size = math.dist(points[0], points[9])
    # smaller y means higher on the screen
    thumb_up = (points[4][1] < points[3][1] < points[2][1]
                and points[4][1] < points[5][1] - 0.3 * hand_size)
    return folded and thumb_up


held_since = {}


def held(name, seen, now, seconds=0.25):
    """True only if a gesture stays for a moment, to stop false triggers."""
    if not seen:
        held_since.pop(name, None)
        return False
    return now - held_since.setdefault(name, now) >= seconds


# ---------- beautiful text ----------
def find_font(names, size):
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


@lru_cache(maxsize=64)
def text_sprite(text, size, fancy=False):
    """Gold gradient text with a soft shadow. Made once, then reused."""
    font = find_font(SCRIPT_FONTS if fancy else NUMBER_FONTS, size)
    left, top, right, bottom = font.getbbox(text)
    pad = size // 4
    w, h = right - left + 2 * pad, bottom - top + 2 * pad
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((pad - left, pad - top), text, font=font, fill=255)
    mask = np.array(mask)

    # gold from top to bottom (BGR)
    stops = [0, 0.35, 0.65, 1]
    shades = np.array([(215, 250, 255), (90, 215, 255), (30, 160, 235), (120, 225, 255)])
    y = np.linspace(0, 1, h)
    column = np.stack([np.interp(y, stops, shades[:, i]) for i in range(3)], axis=1)
    gold = np.repeat(column[:, None, :], w, axis=1).astype(np.float32)

    letters = mask.astype(np.float32) / 255
    shadow = cv2.GaussianBlur(letters, (0, 0), max(size / 18, 2))
    shadow = np.clip(shadow * 1.6, 0, 0.75)
    alpha = letters + shadow * (1 - letters)
    colour = gold * (letters / np.maximum(alpha, 0.001))[..., None]
    return colour, alpha


def put_text(image, text, size, cx, cy, opacity=1.0, scale=1.0, fancy=False):
    """Draw text centred at (cx, cy) with fading and zooming."""
    if opacity <= 0.01:
        return
    colour, alpha = text_sprite(text, size, fancy)
    height, width = image.shape[:2]
    scale = min(scale, width * 0.96 / alpha.shape[1])
    if abs(scale - 1) > 0.001:
        colour = cv2.resize(colour, None, fx=scale, fy=scale)
        alpha = cv2.resize(alpha, None, fx=scale, fy=scale)
    h, w = alpha.shape
    x, y = int(cx - w / 2), int(cy - h / 2)
    x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
    if x1 >= x2 or y1 >= y2:
        return
    a = alpha[y1 - y:y2 - y, x1 - x:x2 - x, None] * min(opacity, 1.0)
    c = colour[y1 - y:y2 - y, x1 - x:x2 - x]
    area = image[y1:y2, x1:x2]
    image[y1:y2, x1:x2] = (area * (1 - a) + c * a).astype(np.uint8)


def smooth(t):
    """Turns 0..1 into a gentle start and gentle stop."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def draw_countdown(image, elapsed):
    h, w = image.shape[:2]
    number = COUNTDOWN - int(elapsed)
    part = elapsed % 1  # 0..1 inside the current second
    opacity = smooth(part / 0.15) * (1 - smooth((part - 0.65) / 0.35))
    put_text(image, str(number), int(h * 0.42), w / 2, h / 2,
             opacity, 1.25 - 0.3 * smooth(part))


def draw_celebration(image, t):
    h, w = image.shape[:2]
    change = smooth((t - 1.2) / 3.5)          # 2026 -> 2027
    ending = 1 - smooth((t - SHOW_TIME + 1.5) / 1.5)
    big = int(h * 0.3)
    put_text(image, "2026", big, w / 2, h * 0.55 - change * h * 0.12,
             smooth(t / 0.8) * (1 - smooth(change * 1.6)), 1 - 0.15 * change)
    put_text(image, "2027", big, w / 2, h * 0.55 + (1 - change) * h * 0.08,
             smooth((change - 0.3) / 0.7) * ending, 0.8 + 0.2 * change)
    put_text(image, "Happy New Year", int(h * 0.14), w / 2, h * 0.27,
             smooth((t - 4.5) / 1.5) * ending, fancy=True)


# ---------- fireworks ----------
def launch(x):
    top = random.uniform(0.15, 0.42) * SHOW_H
    speed = math.sqrt(2 * 0.3 * (SHOW_H - top))  # slows down as it reaches the top
    rockets.append({"x": x, "y": float(SHOW_H), "vy": -speed, "top": top})


def explode(x, y):
    willow = theme == 0 and random.random() < 0.7  # long drooping golden shell
    size = random.uniform(9, 15)
    colour = random.choice(THEMES[theme])
    for _ in range(SPARKS):
        angle = random.uniform(0, 2 * math.pi)
        depth = random.uniform(-1, 1)  # makes the burst look like a 3D ball
        speed = size * math.sqrt(1 - depth * depth) * random.uniform(0.85, 1.1)
        life = random.randint(75, 115) if willow else random.randint(45, 70)
        sparks.append({"x": x, "y": y, "vx": speed * math.cos(angle),
                       "vy": speed * math.sin(angle) - 1, "life": life, "max": life,
                       "colour": colour, "weight": 1.25 if willow else 0.8})


def update_fireworks(trails):
    global sparks
    for r in rockets[:]:
        old = (int(r["x"]), int(r["y"]))
        r["y"] += r["vy"]
        r["vy"] += 0.3
        r["x"] += random.uniform(-1.5, 1.5)
        new = (int(r["x"]), int(r["y"]))
        cv2.line(trails, old, new, (170, 220, 255), 3, cv2.LINE_AA)
        cv2.circle(trails, new, 3, (235, 250, 255), -1, cv2.LINE_AA)
        if r["vy"] >= -2 or r["y"] <= r["top"]:
            explode(r["x"], r["y"])
            cv2.circle(trails, new, 28, (140, 200, 255), -1, cv2.LINE_AA)  # flash
            rockets.remove(r)

    for s in sparks:
        old = (int(s["x"]), int(s["y"]))
        s["vx"] *= DRAG
        s["vy"] = s["vy"] * DRAG + GRAVITY * s["weight"]
        s["x"] += s["vx"]
        s["y"] += s["vy"]
        s["life"] -= 1
        age = 1 - s["life"] / s["max"]
        colour = s["colour"]
        if age < 0.12:  # white hot at the start
            colour = (210, 245, 255)
        elif age > 0.75:  # cools down to a red-orange ember
            colour = (colour[0] // 3, colour[1] // 2, colour[2])
        light = (1 - 0.4 * age) * random.uniform(0.7, 1.0)
        new = (int(s["x"]), int(s["y"]))
        cv2.line(trails, old, new, tuple(int(c * light) for c in colour), 2 if age < 0.5 else 1, cv2.LINE_AA)
        if age > 0.55 and random.random() < 0.025:  # crackle
            spot = (new[0] + random.randint(-4, 4), new[1] + random.randint(-4, 4))
            cv2.circle(trails, spot, 1, (230, 250, 255), -1, cv2.LINE_AA)
    sparks = [s for s in sparks if s["life"] > 0][-MAX_SPARKS:]


def night_sky(trails):
    """Black background with a soft glow around every firework."""
    tiny = cv2.resize(trails, (SHOW_W // 4, SHOW_H // 4), interpolation=cv2.INTER_AREA)
    near = cv2.resize(cv2.GaussianBlur(tiny, (0, 0), 2), (SHOW_W, SHOW_H))
    far = cv2.resize(cv2.GaussianBlur(tiny, (0, 0), 12), (SHOW_W, SHOW_H))  # smoke light
    sky = cv2.add(trails, near)
    return cv2.addWeighted(sky, 1.2, far, 0.8, 0)


def add_fireworks(frame, trails):
    """For the photo: lay the fireworks over the normal camera picture."""
    glow = cv2.GaussianBlur(trails, (0, 0), 4)
    layer = cv2.resize(cv2.add(trails, glow), (frame.shape[1], frame.shape[0]))
    b, g, r = cv2.split(layer)
    cover = 255 - cv2.max(cv2.max(b, g), r)
    under = cv2.multiply(frame, cv2.merge([cover, cover, cover]), scale=1 / 255)
    return cv2.add(under, layer)


# ---------- main program ----------
def main():
    global theme
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    trails = np.zeros((SHOW_H, SHOW_W, 3), np.uint8)
    cv2.namedWindow(SHOW_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(SHOW_WINDOW, 960, 540)
    full_screen = False
    last_launch = 0
    countdown_start = 0  # 0 = not running
    show_start = 0       # 0 = not running
    capture_at = 0       # 0 = no photo countdown
    photo_taken = 0
    ready = {"both": True, "peace": True, "thumb": True}

    with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6,
                        min_tracking_confidence=0.6) as hands:
        while camera.isOpened():
            ok, frame = camera.read()
            if not ok:
                print("Could not read from the webcam")
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (WINDOW_WIDTH,
                                       frame.shape[0] * WINDOW_WIDTH // frame.shape[1]))
            height, width = frame.shape[:2]
            # fireworks and hand detection use a smaller copy, so it runs faster
            sw, sh = 640, height * 640 // width
            small = cv2.resize(frame, (sw, sh))
            result = hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            all_hands = [[(lm.x * sw, lm.y * sh) for lm in hand.landmark]
                         for hand in result.multi_hand_landmarks or []]

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                full_screen = not full_screen
                cv2.setWindowProperty(SHOW_WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if full_screen
                                      else cv2.WINDOW_NORMAL)

            now = time.time()
            palms = [p for p in all_hands if is_open_palm(p)]
            both = held("both", len(palms) == 2, now, 0.4)
            one = held("palm", len(palms) > 0, now)
            peace = held("peace", any(is_peace(p) for p in all_hands), now)
            thumb = held("thumb", any(is_thumbs_up(p) for p in all_hands), now, 0.4)

            # a gesture must be released before it can work again
            if len(palms) < 2:
                ready["both"] = True
            if not peace:
                ready["peace"] = True
            if not thumb:
                ready["thumb"] = True

            busy = countdown_start or show_start
            if not busy and not capture_at and ((both and ready["both"]) or key == ord("c")):
                countdown_start = now
                ready["both"] = False
            elif not countdown_start:
                if one and len(palms) == 1 and now - last_launch > COOLDOWN:
                    x = palms[0][9][0] / sw * SHOW_W  # follows your hand
                    launch(x)
                    launch(x + random.choice([-1, 1]) * SHOW_W * 0.25)
                    last_launch = now
                if peace and ready["peace"]:
                    theme = (theme + 1) % len(THEMES)
                    ready["peace"] = False
                wants_photo = (thumb and ready["thumb"]) or key == ord("p")
                if wants_photo and not capture_at and now - photo_taken > 4:
                    capture_at = now + 3
                    ready["thumb"] = False

            if countdown_start and now - countdown_start >= COUNTDOWN:
                countdown_start = 0
                show_start = now
            if show_start:
                if now - show_start >= SHOW_TIME:
                    show_start = 0
                elif now - show_start > 3 and now - last_launch > 0.6:
                    launch(random.uniform(0.1, 0.9) * SHOW_W)
                    launch(random.uniform(0.1, 0.9) * SHOW_W)
                    last_launch = now

            trails = cv2.LUT(trails, FADE)
            update_fireworks(trails)
            output = night_sky(trails)

            # take the photo before drawing any countdown on the screen
            if capture_at and now >= capture_at:
                photo = add_fireworks(frame, cv2.resize(trails, (sw, sh)))
                put_text(photo, "Happy New Year", int(height * 0.13),
                         width / 2, height * 0.76, fancy=True)
                put_text(photo, "2027", int(height * 0.11), width / 2, height * 0.9)
                name = os.path.join(FOLDER, time.strftime("photo_%Y%m%d_%H%M%S.jpg"))
                cv2.imwrite(name, photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
                print("Saved", name)
                capture_at = 0
                photo_taken = now

            if countdown_start:
                draw_countdown(output, now - countdown_start)
            elif show_start:
                draw_celebration(output, now - show_start)

            if capture_at:  # small 3-2-1 at the top
                left = capture_at - now
                centre = (width // 2, 80)
                cv2.circle(output, centre, 48, (30, 30, 30), -1, cv2.LINE_AA)
                cv2.ellipse(output, centre, (48, 48), -90, 0, 360 * (left % 1),
                            (60, 200, 255), 5, cv2.LINE_AA)
                put_text(output, str(math.ceil(left)), 52, *centre)

            since = now - photo_taken
            if since < 3.5:  # flash, then the greeting
                fade = 1 - smooth((since - 2.7) / 0.8)
                if not show_start and not countdown_start:
                    put_text(output, "Happy New Year", int(height * 0.16), width / 2,
                             height * 0.5, smooth(since / 0.6) * fade, fancy=True)
                    put_text(output, "Photo saved", int(height * 0.05), width / 2,
                             height * 0.65, smooth(since / 0.6) * fade)
                if since < 0.4:
                    white = np.full_like(output, 255)
                    strength = 1 - since / 0.4
                    output = cv2.addWeighted(output, 1 - strength, white, strength, 0)

            # your webcam, small, in the bottom-right corner
            for hand in result.multi_hand_landmarks or []:
                mp.solutions.drawing_utils.draw_landmarks(small, hand,
                                                          mp_hands.HAND_CONNECTIONS)
            pw, ph = 320, sh * 320 // sw
            x, y = SHOW_W - pw - 24, SHOW_H - ph - 24
            output[y:y + ph, x:x + pw] = cv2.resize(small, (pw, ph))
            cv2.rectangle(output, (x - 2, y - 2), (x + pw + 1, y + ph + 1),
                          (60, 190, 255), 2, cv2.LINE_AA)

            cv2.imshow(SHOW_WINDOW, output)

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
