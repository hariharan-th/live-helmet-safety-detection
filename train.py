"""Train a small YOLO model on a helmet dataset exported in Ultralytics format."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO
import yaml


def prepare_local_data_yaml(source: Path) -> Path:
    """Fix Roboflow's relative split paths for the extracted folder layout."""
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    dataset_root = source.parent.resolve()
    for split in ("train", "val", "test"):
        value = config.get(split)
        if not value:
            continue
        parts = [part for part in str(value).replace("\\", "/").split("/") if part not in ("", ".", "..")]
        local_split = dataset_root.joinpath(*parts)
        if not local_split.exists():
            raise SystemExit(f"Dataset {split} images not found: {local_split}")
        config[split] = "/".join(parts)
    config["path"] = str(dataset_root)
    local_yaml = dataset_root / "data.local.yaml"
    local_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return local_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a YOLO helmet / no-helmet detector")
    parser.add_argument("--data", default="dataset/Hard Hat Workers.v1-version-1.yolov8/data.yaml",
                        help="Dataset YAML exported in Ultralytics YOLO format")
    parser.add_argument("--model", default="yolo26n.pt", help="Starting YOLO model")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (quick CPU default: 3)")
    parser.add_argument("--imgsz", type=int, default=320, help="Training image size (quick CPU default: 320)")
    parser.add_argument("--fraction", type=float, default=0.1,
                        help="Fraction of training images to use (quick CPU default: 0.1)")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        raise SystemExit(
            f"Dataset config not found: {data_path}\n"
            "Export the dataset in Ultralytics YOLO format and place its data.yaml at that path."
        )

    local_data = prepare_local_data_yaml(data_path)
    model = YOLO(args.model)
    model.train(
        data=str(local_data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        fraction=args.fraction,
        device="cpu",
        workers=0,
        project="runs/detect",
        name="helmet_train",
    )
    trained_weights = Path("runs/detect/runs/detect/helmet_train/weights/best.pt")
    if not trained_weights.is_file():
        raise SystemExit(f"Training finished, but weights were not found at {trained_weights}")
    shutil.copy2(trained_weights, "best.pt")
    print("Training finished. Weights copied to best.pt; run main.py to start the webcam detector.")


if __name__ == "__main__":
    main()

