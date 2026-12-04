# Facial Recognition Model Fine-Tuning (Low-Resolution / Surveillance)

Fine-tuning **InsightFace `buffalo_s`** (`w600k_mbf.onnx`) and **`buffalo_l`** (`w600k_r50.onnx`) for low-resolution and surveillance face recognition.

## Motivation

Pretrained InsightFace models underperform on low-resolution surveillance footage. To improve recognition accuracy on degraded, low-resolution faces, the models are fine-tuned using ArcFace on low-resolution face images from the **[QMUL-SurvFace](https://qmul-survface.github.io/)** dataset (and optionally face crops gathered from NVR RTSP streams).

## Project Structure

```text
facial_recognition_model_finetuning/
├── .env                          # NVR camera credentials (IP, port, user, password)
├── .gitignore
├── requirements.txt
├── README.md
├── configs/
│   ├── config_small.yaml         # Training & NVR capture config for buffalo_s
│   ├── config_large.yaml         # Training & NVR capture config for buffalo_l
│   ├── paths.yaml                # Local paths (employees_dir, default test videos)
│   └── paths.yaml.example        # Commit-safe template for paths.yaml
├── buffalo_s/
│   ├── src/
│   │   ├── train_face_model.py   # Fine-tunes buffalo_s (w600k_mbf.onnx) with ArcFace
│   │   ├── gather_faces.py       # Optional: gather 112x112 face crops from NVR RTSP
│   │   └── gather_faces_ds.py    # Optional: DeepStream NVR face gathering
│   ├── scripts/
│   │   ├── export_model.py       # Export best_backbone.pt -> .onnx & TensorRT .engine
│   │   └── build_finetuned_faiss.py  # Build FAISS index + SQLite DB (all per-photo embeddings)
│   ├── finetuned_model/          # Saved checkpoints & w600k_mbf_finetuned.onnx
│   ├── face_embeddings/          # finetuned_faiss.index & finetuned_mapping.db
│   └── logs/                     # train_face_model.log & gather_faces_ds*.log
├── buffalo_l/
│   ├── src/
│   │   ├── train_face_model.py   # 2-stage fine-tuning for buffalo_l (w600k_r50.onnx)
│   │   ├── gather_faces.py       # Optional: gather 112x112 face crops from NVR RTSP
│   │   └── gather_faces_ds.py    # Optional: DeepStream NVR face gathering
│   ├── scripts/
│   │   ├── export_model.py       # Export best_backbone.pt -> .onnx & TensorRT .engine
│   │   └── build_finetuned_faiss.py  # Build FAISS index + SQLite DB (all per-photo embeddings)
│   ├── finetuned_model/          # Saved checkpoints & w600k_r50_finetuned.onnx
│   ├── face_embeddings/          # finetuned_faiss.index & finetuned_mapping.db
│   └── logs/                     # train_face_model.log
├── scripts/                      # Shared general-purpose scripts (buffalo_s & buffalo_l)
│   ├── extract_best_faces.py     # Extract top-K sharpest 112x112 face crops from video
│   ├── test_face_recognition.py  # Image evaluation against FAISS (Top-M score average)
│   └── test_video_recognition.py # Video evaluation against FAISS (Top-M score average)
├── training_set/                 # 112x112 aligned training crops (<person_id>/*.jpg)
├── test/                         # Test images and test/video/
└── best_faces/                   # Output from extract_best_faces.py
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Copy `paths.yaml.example` to `paths.yaml` (in `configs/` or project root as configured) and set your local paths.

## Usage

### 1. Prepare Dataset

Place `112x112` aligned face crops (e.g., from [QMUL-SurvFace](https://qmul-survface.github.io/)) under `training_set/<person_id>/*.jpg`.

### 2. Fine-Tune (`buffalo_s` or `buffalo_l`)

Adjust training parameters in `configs/config.yaml` (`training` section) for the model you are training:

**For `buffalo_s`:**
```yaml
training:
  onnx_model_path: "~/.insightface/models/buffalo_s/w600k_mbf.onnx"
  output_dir: "buffalo_s/finetuned_model"
  output_onnx_path: "buffalo_s/finetuned_model/w600k_mbf_finetuned.onnx"
```

**For `buffalo_l`:**
```yaml
training:
  onnx_model_path: "~/.insightface/models/buffalo_l/w600k_r50.onnx"
  output_dir: "buffalo_l/finetuned_model"
  output_onnx_path: "buffalo_l/finetuned_model/w600k_r50_finetuned.onnx"
```

Then run:

```bash
# For buffalo_s
python3 buffalo_s/src/train_face_model.py

# For buffalo_l
python3 buffalo_l/src/train_face_model.py
```

The fine-tuned ONNX model is saved to `buffalo_s/finetuned_model/w600k_mbf_finetuned.onnx` or `buffalo_l/finetuned_model/w600k_r50_finetuned.onnx`.

To re-export `best_backbone.pt` to ONNX and TensorRT `.engine`:

```bash
python3 buffalo_s/scripts/export_model.py
# or
python3 buffalo_l/scripts/export_model.py
```

### 3. Build FAISS Index

Populate `employees/<person_folder>/` with `employee.yml` and face images, then build the index for the chosen model:

```bash
python3 buffalo_s/scripts/build_finetuned_faiss.py
# or
python3 buffalo_l/scripts/build_finetuned_faiss.py
```

### 4. Test & Evaluate

See the [General-Purpose Scripts (`scripts/`)](#general-purpose-scripts-scripts) section below for running `test_face_recognition.py`, `test_video_recognition.py`, and `extract_best_faces.py` with either model.

## General-Purpose Scripts (`scripts/`)

The scripts in `scripts/` are model-agnostic.

### `extract_best_faces.py`

Extracts the top-K sharpest, largest, highest-confidence `112x112` aligned face crops from a video for enrollment or testing. By default it uses `buffalo_s` for face detection; pass `--det-model buffalo_l` to use `buffalo_l` instead:

```bash
python3 scripts/extract_best_faces.py --video path/to/video.mp4 --output-dir best_faces/person_name --top-k 5 --det-model buffalo_l
```

### Switching Between `buffalo_s` and `buffalo_l` (`test_face_recognition.py` & `test_video_recognition.py`)

Pass `--model`, `--faiss`, and `--db` matching the model you want to evaluate.

> **Note:** If your `test/` images are already-aligned `112x112` face crops (for example, output from `extract_best_faces.py`), add `--no-detect` to `test_face_recognition.py` so it skips re-running face detection on the tight crop.

**Run with `buffalo_s` (small):**

```bash
python3 scripts/test_face_recognition.py \
  --model buffalo_s/finetuned_model/w600k_mbf_finetuned.onnx \
  --faiss buffalo_s/face_embeddings/finetuned_faiss.index \
  --db buffalo_s/face_embeddings/finetuned_mapping.db

python3 scripts/test_video_recognition.py \
  --video path/to/video.mp4 \
  --model buffalo_s/finetuned_model/w600k_mbf_finetuned.onnx \
  --faiss buffalo_s/face_embeddings/finetuned_faiss.index \
  --db buffalo_s/face_embeddings/finetuned_mapping.db
```

**Run with `buffalo_l` (large):**

```bash
python3 scripts/test_face_recognition.py \
  --model buffalo_l/finetuned_model/w600k_r50_finetuned.onnx \
  --faiss buffalo_l/face_embeddings/finetuned_faiss.index \
  --db buffalo_l/face_embeddings/finetuned_mapping.db

python3 scripts/test_video_recognition.py \
  --video path/to/video.mp4 \
  --model buffalo_l/finetuned_model/w600k_r50_finetuned.onnx \
  --faiss buffalo_l/face_embeddings/finetuned_faiss.index \
  --db buffalo_l/face_embeddings/finetuned_mapping.db
```

## Optional: Gather Faces from NVR Cameras

If you have NVR cameras, you can pull RTSP streams and extract aligned `112x112` face crops directly:

- `buffalo_s/src/gather_faces.py` / `buffalo_s/src/gather_faces_ds.py` (for `buffalo_s`)
- `buffalo_l/src/gather_faces.py` / `buffalo_l/src/gather_faces_ds.py` (for `buffalo_l`)
- Put your NVR connection values (IP, port, username, password, etc.) in `.env` and configure `shops` and `capture` in `configs/config.yaml`.
- **Note:** `gather_faces_ds.py` requires running inside an NVIDIA DeepStream container.

```bash
python3 buffalo_s/src/gather_faces.py
# or
python3 buffalo_l/src/gather_faces.py
```

## Dataset Reference

- **QMUL-SurvFace**: [https://qmul-survface.github.io/](https://qmul-survface.github.io/)
