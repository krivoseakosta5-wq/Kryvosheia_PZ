"""Generates the synthetic "gear/bolt" object-detection dataset used in this
lesson's fine-tuning half. Two classes not present in COCO's 80 classes
(``gear``, ``bolt``), drawn procedurally with PIL over cluttered backgrounds,
exported in COCO format (images + one ``_annotations.coco.json`` per split).

Run from this lesson's folder:

    python assets/generate_gearbolt_dataset.py

Produces ``gearbolt/{train,valid,test}/`` next to wherever it is run from,
each with its images and a ``_annotations.coco.json``. The dataset is not
committed to the repo — regenerate it locally (seeded, so it is identical
every time) before running the fine-tuning code in "Detailed lesson
material".
"""

import json
import math
import os
import random

from PIL import Image, ImageDraw

random.seed(42)

CLASSES = ["gear", "bolt"]
IMG_SIZE = 320
OUT_DIR = "gearbolt"


def random_bg(draw, w, h):
    base = tuple(random.randint(60, 200) for _ in range(3))
    draw.rectangle([0, 0, w, h], fill=base)
    # clutter: a handful of random low-contrast rectangles
    for _ in range(random.randint(3, 8)):
        x0, y0 = random.randint(0, w), random.randint(0, h)
        x1, y1 = x0 + random.randint(-60, 60), y0 + random.randint(-60, 60)
        shade = tuple(max(0, min(255, c + random.randint(-30, 30))) for c in base)
        draw.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=shade)


def draw_gear(draw, cx, cy, r, color):
    # a ring of trapezoidal teeth plus a filled circle; bbox is the tooth-tip square
    n_teeth = 10
    outer = r
    inner = r * 0.72
    tooth_r = r * 1.22
    for i in range(n_teeth):
        a0 = 2 * math.pi * i / n_teeth
        a1 = a0 + (2 * math.pi / n_teeth) * 0.5
        pts = [
            (cx + inner * math.cos(a0), cy + inner * math.sin(a0)),
            (cx + tooth_r * math.cos(a0), cy + tooth_r * math.sin(a0)),
            (cx + tooth_r * math.cos(a1), cy + tooth_r * math.sin(a1)),
            (cx + inner * math.cos(a1), cy + inner * math.sin(a1)),
        ]
        draw.polygon(pts, fill=color)
    draw.ellipse([cx - outer, cy - outer, cx + outer, cy + outer], fill=color)
    hole = r * 0.28
    draw.ellipse([cx - hole, cy - hole, cx + hole, cy + hole], fill=(30, 30, 30))
    half = tooth_r
    return cx - half, cy - half, cx + half, cy + half


def draw_bolt(draw, cx, cy, r, color):
    # hex head + rectangular shaft below it
    head_pts = []
    for i in range(6):
        a = math.pi / 6 + i * math.pi / 3
        head_pts.append((cx + r * math.cos(a), cy - r * 0.9 + r * math.sin(a)))
    draw.polygon(head_pts, fill=color)
    shaft_w = r * 0.45
    shaft_top = cy - r * 0.9 + r * 0.6
    shaft_bottom = cy + r * 1.6
    draw.rectangle([cx - shaft_w, shaft_top, cx + shaft_w, shaft_bottom], fill=color)
    xs = [p[0] for p in head_pts] + [cx - shaft_w, cx + shaft_w]
    ys = [p[1] for p in head_pts] + [shaft_top, shaft_bottom]
    return min(xs), min(ys), max(xs), max(ys)


def gen_image(n_objects):
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
    draw = ImageDraw.Draw(img)
    random_bg(draw, IMG_SIZE, IMG_SIZE)

    anns = []
    placed = []
    attempts = 0
    while len(anns) < n_objects and attempts < 40:
        attempts += 1
        cls = random.choice(CLASSES)
        r = random.randint(28, 48)
        cx = random.randint(r + 10, IMG_SIZE - r - 10)
        cy = random.randint(r + 30, IMG_SIZE - r - 30)
        box_guess = (cx - r * 1.3, cy - r * 1.6, cx + r * 1.3, cy + r * 1.8)
        overlap = False
        for pb in placed:
            if not (box_guess[2] < pb[0] or box_guess[0] > pb[2] or box_guess[3] < pb[1] or box_guess[1] > pb[3]):
                overlap = True
                break
        if overlap:
            continue
        color = tuple(random.randint(20, 230) for _ in range(3))
        if cls == "gear":
            bbox = draw_gear(draw, cx, cy, r, color)
        else:
            bbox = draw_bolt(draw, cx, cy, r, color)
        placed.append(bbox)
        x0, y0, x1, y1 = bbox
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(IMG_SIZE, x1), min(IMG_SIZE, y1)
        anns.append({"category": cls, "bbox": [x0, y0, x1 - x0, y1 - y0]})
    return img, anns


def build_split(split, n_images):
    split_dir = os.path.join(OUT_DIR, split)
    os.makedirs(split_dir, exist_ok=True)
    images, annotations = [], []
    ann_id = 1
    for i in range(n_images):
        n_obj = random.randint(1, 3)
        img, anns = gen_image(n_obj)
        fname = f"{split}_{i:04d}.jpg"
        img.save(os.path.join(split_dir, fname), quality=90)
        img_id = i + 1
        images.append({"id": img_id, "file_name": fname, "width": IMG_SIZE, "height": IMG_SIZE})
        for a in anns:
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": CLASSES.index(a["category"]) + 1,
                "bbox": a["bbox"],
                "area": a["bbox"][2] * a["bbox"][3],
                "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": c, "supercategory": "none"} for i, c in enumerate(CLASSES)],
    }
    with open(os.path.join(split_dir, "_annotations.coco.json"), "w") as f:
        json.dump(coco, f)
    print(split, "images:", len(images), "annotations:", len(annotations))


if __name__ == "__main__":
    build_split("train", 120)
    build_split("valid", 30)
    build_split("test", 20)
