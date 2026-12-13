"""Live safety helmet detection with a custom-trained Ultralytics YOLO model."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


RED = (40, 40, 235)
GREEN = (40, 210, 70)
BLUE = (230, 170, 40)
AMBER = (0, 180, 255)


def normalize_label(label: str) -> str:
    """Normalize class labels so common dataset spellings match."""
    return label.strip().lower().replace("_", "-").replace(" ", "-")


def label_kind(label: str) -> str:
    """Map model class names to the labels used by this demo."""
    name = normalize_label(label)
    if name in {"no-helmet", "nohelmet", "without-helmet", "head-no-helmet", "head"}:
        return "no_helmet"
    if name in {"helmet", "hardhat", "hard-hat", "safety-helmet", "with-helmet"}:
        return "helmet"
    if name in {"cap", "no-hardhat", "no-hard-hat"}:
        return "cap"
    if name in {"person", "worker"}:
        return "person_or_head"
    return "other"


def draw_detections(frame, result, names) -> tuple[bool, bool, bool]:
    """Draw useful classes and return (no_helmet, helmet, person_or_head)."""
    found_no_helmet = False
    found_helmet = False
    found_person_or_head = False

    if result.boxes is None:
        return found_no_helmet, found_helmet, found_person_or_head

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        class_name = names[class_id] if isinstance(names, (list, tuple)) else names.get(class_id, str(class_id))
        kind = label_kind(str(class_name))

        if kind == "other":
            continue
        if kind == "no_helmet":
            label, color = "NO HELMET", RED
            found_no_helmet = True
        elif kind == "helmet":
            label, color = "HELMET", GREEN
            found_helmet = True
        elif kind == "cap":
            label, color = "CAP - NOT A SAFETY HELMET", AMBER
            found_no_helmet = True
        else:
            label, color = str(class_name).upper(), BLUE
            found_person_or_head = True

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {confidence:.0%}"
        text_y = max(24, y1 - 8)
        cv2.putText(frame, text, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2, cv2.LINE_AA)

    return found_no_helmet, found_helmet, found_person_or_head


def main() -> None:
    parser = argparse.ArgumentParser(description="Live webcam helmet / no-helmet detection")
    parser.add_argument("--model", default="best.pt",
                        help="Path to trained YOLO weights (default: training output)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device number (default: 0)")
    parser.add_argument("--conf", type=float, default=0.65,
                        help="Minimum detection confidence from 0 to 1 (default: 0.65)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(
            f"Trained model not found: {model_path}\n"
            "Follow README.md to download the dataset and train the model first."
        )
    if not 0.0 <= args.conf <= 1.0:
        raise SystemExit("--conf must be between 0 and 1")

    model = YOLO(str(model_path))
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit("Couldn't open the webcam. Close other camera apps or try --camera 1.")

    print("Live helmet detection started. Press Q or Esc to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Couldn't read a webcam frame.")
                break
            frame = cv2.flip(frame, 1)
            result = model.predict(frame, conf=args.conf, verbose=False)[0]
            no_helmet, helmet, person_or_head = draw_detections(frame, result, result.names)

            if no_helmet:
                status, status_color = "SAFETY ALERT: NO HELMET", RED
            elif helmet:
                status, status_color = "HELMET DETECTED", GREEN
            elif person_or_head:
                status, status_color = "PERSON/HEAD DETECTED - CHECK PPE", AMBER
            else:
                status, status_color = "NO PERSON/HEAD DETECTED", BLUE

            cv2.rectangle(frame, (8, 8), (frame.shape[1] - 8, 48), (25, 25, 25), -1)
            cv2.putText(frame, status, (18, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, status_color, 2, cv2.LINE_AA)
            cv2.putText(frame, "Q / Esc: quit", (18, frame.shape[0] - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Live Helmet Safety Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

