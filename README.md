# Live Helmet Safety Detection

A computer-vision learning project that checks a live webcam feed for safety helmets. A trained YOLO model draws a box and label around detections, including **HELMET** and **NO HELMET**, and displays a clear status banner.

> **Important:** This is a learning prototype, not a certified safety system. Do not use it as the only way to decide whether a worksite is safe.

## What it does

- Reads live video from a webcam with OpenCV.
- Runs a custom-trained Ultralytics YOLO object detector on each frame.
- Highlights helmet detections in green and no-helmet detections in red.
- Shows an amber warning if a head/person is seen but the PPE result is uncertain.
- Lets you choose a webcam and confidence threshold from the command line.

## What you need

- Python 3.10 or newer
- A webcam
- A computer that can run Ultralytics YOLO. The default settings are a quick CPU demo; training on a GPU or using more data/epochs improves the result.
- A YOLO-format hard-hat dataset. The downloaded v1 Hard Hat Workers dataset has `head`, `helmet`, and `person` classes. In this version, a detected `head` is shown as **NO HELMET**; a detected `helmet` is shown as **HELMET**.

The public [Hard Hat Workers dataset](https://universe.roboflow.com/nayak-iovk0/hard-hat-workers-vdmw0) is one possible starting point. Check the dataset page and its license/terms before using or redistributing any exported files.

## 1. Install dependencies

Open this folder in VS Code. In **Terminal → New Terminal**, run each command separately. These commands use the virtual environment directly, so PowerShell script activation is not needed:

```powershell
python -m venv .venv
```

```powershell
 .\.venv\Scripts\python.exe -m pip install --upgrade pip
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Prepare the dataset

1. Open the Hard Hat Workers dataset linked above and sign in to Roboflow if it asks.
2. Fork/download a dataset version and export it in **Ultralytics YOLO** format.
3. Extract the download into this project as `dataset/`. The project expects the dataset config at `dataset/data.yaml` by default.
4. The included training script reads the exported class names and fixes the relative image paths for this folder layout. The live app supports explicit no-helmet class spellings too; for this dataset version it maps `head` detections to **NO HELMET**.

Do not upload the full dataset or trained weights to GitHub by default; they can be large and may have separate dataset terms. They are excluded by `.gitignore`.

## 3. Train the detector

```powershell
.\.venv\Scripts\python.exe train.py
```

This starts from the small `yolo26n.pt` model and trains for 3 epochs using 10% of the training images at 320-pixel size on CPU. This is a quick prototype configuration and may not be accurate enough for real use. The first run may download the starting model. After training, the script copies the best weights to `best.pt` in the project folder so the webcam app can use them. Original training outputs are kept under `runs/`.

After the quick run works, train with more data and epochs for a better model (this can take much longer on CPU):

```powershell
.\.venv\Scripts\python.exe train.py --epochs 40 --imgsz 640 --fraction 1.0
```

Ultralytics' [training guide](https://docs.ultralytics.com/modes/train) and [YOLO detection dataset format](https://docs.ultralytics.com/datasets/detect) explain these settings and the required annotations.

## 4. Run live webcam detection

After training:

```powershell
 .\.venv\Scripts\python.exe main.py
```

Choose another webcam if needed:

```powershell
 .\.venv\Scripts\python.exe main.py --camera 1
```

Change the confidence threshold (higher values show fewer, more confident detections):

```powershell
.\.venv\Scripts\python.exe main.py --conf 0.75
```

Press **Q** or **Esc** to quit.

## How the status is decided

- A detected `head` or `No-helmet` object produces a red **NO HELMET** box and a red safety alert.
- A detected `helmet` object produces a green **HELMET** box.
- If only a head/person is detected, the app says to check PPE. It does not assume that a person is compliant just because the model failed to detect a helmet.
- If no person/head is detected, the banner says so; it does not call the scene safe.

## Project files

- `main.py` — webcam inference and on-screen annotations.
- `train.py` — training entry point for an exported YOLO dataset.
- `requirements.txt` — Python package dependencies.

## Limitations

Detection quality depends on the dataset, camera angle, lighting, distance, and whether the head is visible. The model may miss or mislabel helmets. Test it on new images/video and review false positives and false negatives before presenting results. Real safety monitoring requires controlled validation and a responsible human review process.

This dataset version has no separate cap class. A black cap may be mistaken for a helmet or a bare head. Add and label cap examples as `head` if you want the model to learn that specific case.

The included starter weights were trained with the quick CPU settings above and produced a false helmet detection on a bare head during a live demo. They are excluded from GitHub. Retrain and validate the model before using or presenting it as accurate.

