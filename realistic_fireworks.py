import math
import random
import time

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
COLOURS = [(40, 180, 255), (255, 60, 220), (255, 220, 80), (80, 255, 120), (60, 60, 255)]  # BGR

# Settings you can experiment with
COOLDOWN = 0.7   # seconds between rockets
SPARKS = 160     # sparks per explosion
GRAVITY = 0.12   # pulls sparks down
DRAG = 0.94      # air resistance: sparks keep 94% of their speed each frame
TRAIL = 0.80     # how long trails stay (0 to 1)

rockets = []
sparks = []
last_launch = 0


def is_open_palm(points):
    wrist = points[0]
    fingers = [(8, 6), (12, 10), (16, 14), (20, 18)]  # (tip, middle joint)
    return all(math.dist(wrist, points[t]) > math.dist(wrist, points[j]) for t, j in fingers)


def explode(x, y, colour):
    """Spread sparks like a sphere seen from the front."""
    for _ in range(SPARKS):
        angle = random.uniform(0, 2 * math.pi)
        depth = random.uniform(-1, 1)
        speed = 12 * math.sqrt(1 - depth * depth) * random.uniform(0.9, 1.05)
        life = random.randint(30, 55)
        sparks.append({"x": x, "y": y,
                       "vx": speed * math.cos(angle), "vy": speed * math.sin(angle),
                       "life": life, "max": life, "colour": colour})


camera = cv2.VideoCapture(0)
trails = None

with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7) as hands:
    while camera.isOpened():
        ok, frame = camera.read()
        if not ok:
            print("Could not read from the webcam")
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        if trails is None:
            trails = np.zeros_like(frame)
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # 1. Launch a rocket from each open palm
        for hand in result.multi_hand_landmarks or []:
            points = [(lm.x * width, lm.y * height) for lm in hand.landmark]
            if is_open_palm(points) and time.time() - last_launch > COOLDOWN:
                x, y = points[9]
                top = random.uniform(0.15, 0.4) * height
                rockets.append({"x": x, "y": y, "top": top, "colour": random.choice(COLOURS)})
                last_launch = time.time()

        # 2. Fade old trails
        trails = (trails * TRAIL).astype(np.uint8)

        # 3. Move rockets upwards, explode at the top
        for r in rockets[:]:
            old = (int(r["x"]), int(r["y"]))
            r["y"] -= 16
            r["x"] += random.uniform(-1.5, 1.5)
            cv2.line(trails, old, (int(r["x"]), int(r["y"])), (150, 220, 255), 3, cv2.LINE_AA)
            if r["y"] <= r["top"]:
                explode(r["x"], r["y"], r["colour"])
                rockets.remove(r)

        # 4. Move sparks
        for s in sparks:
            old = (int(s["x"]), int(s["y"]))
            s["vx"] *= DRAG
            s["vy"] = s["vy"] * DRAG + GRAVITY
            s["x"] += s["vx"]
            s["y"] += s["vy"]
            s["life"] -= 1

            age = s["max"] - s["life"]
            if age < 4:
                colour = (255, 255, 255)  # white-hot at the start
            else:
                brightness = max(0, s["life"] / s["max"])
                colour = tuple(int(c * (0.3 + 0.7 * brightness)) for c in s["colour"])

            twinkle = s["life"] < 15 and random.random() < 0.4
            if not twinkle:
                cv2.line(trails, old, (int(s["x"]), int(s["y"])), colour, 2, cv2.LINE_AA)
        sparks = [s for s in sparks if s["life"] > 0]

        # 5. Darken the video, then add glow and sharp sparks
        night = (frame * 0.4).astype(np.uint8)
        glow = cv2.GaussianBlur(trails, (0, 0), 7)
        output = cv2.add(cv2.add(night, cv2.add(glow, glow)), trails)

        cv2.imshow("New Year Gesture - press Q to quit", output)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
