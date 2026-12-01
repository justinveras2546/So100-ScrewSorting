"""Entraînement YOLO-seg sur les images étiquetées par yolo/auto_label.py.

Prend le dernier dossier yolo/auto_labels_*, fait un découpage 80/20, entraîne yolov8n-seg
(GPU requis). Poids : runs/screw_segmentation/weights/best.pt, à copier vers vision.weights
de config.yaml (outputs/YOLO/weights/best.pt).
"""

from pathlib import Path
from datetime import datetime
import random
import shutil

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def prepare_dataset():

    # Find the most recent auto-labeling output
    folders = sorted(
        HERE.glob("auto_labels_*"),
        key=lambda p: p.stat().st_mtime
    )

    if not folders:
        raise FileNotFoundError("No auto_labels folder found!")

    source = folders[-1]
    print(f"Using dataset: {source.name}")

    output = ROOT / f"screws_yolo_{datetime.now():%Y%m%d_%H%M%S}"

    images = sorted((source / "images").glob("*.jpg"))

    # Keep images that have a corresponding label file
    images = [
        p for p in images
        if (source / "labels" / f"{p.stem}.txt").exists()
    ]

    if len(images) < 2:
        raise ValueError("Not enough labeled images!")

    # Reproducible 80/20 split
    random.Random(42).shuffle(images)

    n_val = max(1, round(0.2 * len(images)))

    splits = {
        "train": images[n_val:],
        "val": images[:n_val]
    }

    for split, files in splits.items():

        image_dir = output / "images" / split
        label_dir = output / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for image_path in files:

            label_path = (
                source / "labels" / f"{image_path.stem}.txt"
            )

            shutil.copy2(image_path, image_dir / image_path.name)
            shutil.copy2(label_path, label_dir / label_path.name)

        print(f"{split}: {len(files)} images")

    # Create YOLO dataset configuration
    yaml_path = output / "data.yaml"

    yaml_path.write_text(
        f'path: "{output.as_posix()}"\n'
        'train: images/train\n'
        'val: images/val\n'
        'names:\n'
        '  0: screw\n',
        encoding="utf-8"
    )

    return output, yaml_path


def main():

    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check your PyTorch GPU installation."
        )

    print("GPU:", torch.cuda.get_device_name(0))

    dataset_dir, yaml_path = prepare_dataset()

    # Load pretrained segmentation model
    model = YOLO("yolov8n-seg.pt")

    # Fine-tune on our screws
    model.train(
        data=str(yaml_path),
        epochs=80,
        imgsz=640,
        batch=4,
        device=0,
        patience=20,
        workers=2,
        project=str(ROOT / "runs"),
        name="screw_segmentation"
    )

    # Evaluate the best model on validation images
    best_model = YOLO(
        str(ROOT / "runs" / "screw_segmentation"
            / "weights" / "best.pt")
    )

    best_model.predict(
        source=str(dataset_dir / "images" / "val"),
        imgsz=640,
        conf=0.25,
        device=0,
        save=True
    )


if __name__ == "__main__":
    main()