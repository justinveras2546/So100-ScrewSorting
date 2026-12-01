"""Étiquetage automatique (masques YOLO-seg) par soustraction de fond.

yolo/dataset/view 1/, view 2/ : images de vis + empty.jpg (fond vide).
Sortie : yolo/auto_labels_<date>/ (images, labels, previews), lue par yolo/train.py.
"""
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

ROOT = Path(__file__).parent / "dataset"
OUTPUT = Path(__file__).parent / f"auto_labels_{datetime.now():%Y%m%d_%H%M%S}"

for folder in ["images", "labels", "previews"]:
    (OUTPUT / folder).mkdir(parents=True, exist_ok=True)

THRESHOLD = 30
MIN_AREA = 130


def center_square(image):
    h, w = image.shape[:2]
    size = min(h, w)

    x = (w - size) // 2
    y = (h - size) // 2

    return image[y:y + size, x:x + size].copy()


for view_id, view_name in enumerate(["view 1", "view 2"], start=1):

    folder = ROOT / view_name

    background = cv2.imread(str(folder / "empty.jpg"))

    if background is None:
        raise FileNotFoundError(f"Missing background in {folder}")

    background = center_square(background)

    for image_path in sorted(folder.glob("*.jpg")):

        if image_path.name.lower() == "empty.jpg":
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        # Keep only the center square
        image = center_square(image)

        if image.shape != background.shape:
            print(f"Skipping {image_path.name}: size mismatch")
            continue

        height, width = image.shape[:2]

        # Background subtraction
        difference = cv2.absdiff(image, background)
        gray = cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        _, mask = cv2.threshold(
            gray, THRESHOLD, 255, cv2.THRESH_BINARY
        )

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        labels = []
        valid_contours = []

        for contour in contours:

            if cv2.contourArea(contour) < MIN_AREA:
                continue

            perimeter = cv2.arcLength(contour, True)

            polygon = cv2.approxPolyDP(
                contour, max(1.0, 0.002 * perimeter), True
            ).reshape(-1, 2)

            if len(polygon) < 3:
                continue

            coords = []

            for x, y in polygon:
                coords.extend([
                    f"{x / width:.6f}",
                    f"{y / height:.6f}"
                ])

            labels.append("0 " + " ".join(coords))
            valid_contours.append(contour)

        # Draw detected screw contours
        preview = image.copy()

        cv2.drawContours(
            preview, valid_contours, -1, (0, 255, 0), 2
        )

        name = f"v{view_id}_{image_path.stem}"

        # Save the CROPPED image
        cv2.imwrite(
            str(OUTPUT / "images" / f"{name}.jpg"), image
        )

        # Save YOLO segmentation labels
        (OUTPUT / "labels" / f"{name}.txt").write_text(
            "\n".join(labels), encoding="utf-8"
        )

        # Save preview
        cv2.imwrite(
            str(OUTPUT / "previews" / f"{name}.png"), preview
        )

        print(f"{name}: {len(labels)} objects detected")

print(f"\nDone! Results saved in: {OUTPUT}")