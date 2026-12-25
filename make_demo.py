"""Draws the made-up demo person used when assets/person.png is missing (nobody real)."""
from pathlib import Path

import cv2
import numpy as np

W, H = 1448, 1086
ASSETS = Path(__file__).resolve().parent / "assets"
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def soft(mask, s=1.2):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), s)


def oval(cx, cy, rx, ry, power=2.0):
    return soft(np.abs((xx - cx) / rx) ** power + np.abs((yy - cy) / ry) ** power < 1)


def paint(img, mask, value, k=1.0):
    img += (value - img) * mask * k


def stroke(points, width, s=1.0):
    m = np.zeros((H, W), np.uint8)
    cv2.polylines(m, [np.int32(points)], False, 255, width, cv2.LINE_AA)
    return soft(m / 255.0, s)


rng = np.random.default_rng(7)
light = 1 - np.clip(np.hypot(xx - 900, yy - 400) / 620, 0, 1)
gray = np.zeros((H, W), np.float32)

# shirt with folds, neck, ears
shirt = oval(950, 1150, 470, 400, 2.6)
paint(gray, shirt, .52 + .30 * light + .10 * np.sin(xx * .035 + yy * .018) * np.sin(yy * .021))
neck = oval(955, 730, 112, 150, 3)
paint(gray, neck, .22 + .12 * light)
paint(gray, stroke([(830, 800), (880, 858), (955, 880), (1030, 858), (1080, 800)], 14), .92)
ears = np.maximum(oval(752, 470, 32, 62), oval(1158, 470, 32, 62))
paint(gray, ears, .34)

# hair behind, face, hair in front
hair = oval(955, 330, 250, 245, 2.4)
strands = .13 + .17 * (.5 + .5 * np.sin(np.arctan2(yy - 130, xx - 900) * 60 + .02 * np.hypot(xx - 900, yy - 130)))
paint(gray, hair, strands)
face = oval(955, 470, 205, 262, 2.3)
paint(gray, face, .26 + .42 * light - .10 * np.clip((xx - 960) / 200, 0, 1))
fringe = hair * soft(yy < 290 + 45 * np.sin((xx - 760) / 75), 2)
paint(gray, fringe, strands)

# features: the camera starts on the eye at (990, 393)
for cx, side in ((870, -1), (1035, 1)):
    paint(gray, oval(cx, 405, 46, 23), .88)
    paint(gray, oval(cx, 404, 21, 22), .16)
    paint(gray, oval(cx, 404, 9, 10), .02)
    paint(gray, oval(cx - 7, 396, 5, 5), 1)
    x = np.linspace(-50, 50, 24)
    paint(gray, stroke(np.c_[cx + x, 402 - 24 * np.cos(x / 34)], 7), .06)
    paint(gray, stroke(np.c_[cx + x * 1.15, 352 - 14 * np.cos(x / 36) + side * x * .06], 15), .08)
paint(gray, stroke([(958, 420), (968, 490), (985, 530), (955, 545), (925, 532)], 8, 3), .24, .8)
paint(gray, oval(950, 505, 10, 44), .85, .5)
x = np.linspace(-68, 68, 30)
paint(gray, oval(955, 618, 66, 20), .30)
paint(gray, stroke(np.c_[955 + x, 614 + 9 * np.cos(x / 44)], 5), .06)

gray = np.clip(gray + rng.normal(0, .012, gray.shape), 0, 1)
alpha = np.max([shirt, neck, ears, hair, face], axis=0)
g8, a8 = (gray * 255).astype(np.uint8), (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
cv2.imwrite(str(ASSETS / "demo_person.png"), cv2.merge([g8, g8, g8, a8]))
cv2.imwrite(str(ASSETS / "demo_face_mask.png"), (np.clip(np.maximum(face, ears) - fringe, 0, 1) * 255).astype(np.uint8))
print("demo person saved")
