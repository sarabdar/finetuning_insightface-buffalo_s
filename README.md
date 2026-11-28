# Facial Recognition Model Fine-Tuning (Low-Resolution / Surveillance)

Fine-tuning **InsightFace `buffalo_s`** (`w600k_mbf.onnx`) for low-resolution and surveillance face recognition.

## Motivation

The pretrained InsightFace `buffalo_s` (`w600k_mbf.onnx`) model underperforms on low-resolution surveillance footage. To improve recognition accuracy on degraded, low-resolution faces, the model is fine-tuned using ArcFace on low-resolution face images from the **[QMUL-SurvFace](https://qmul-survface.github.io/)** dataset (and optionally face crops gathered from NVR RTSP streams).

## Project Structure

- `config.yaml` — Configuration for NVR stream capture, dataset paths, and ArcFace fine-tuning hyperparameters.
- `train_face_model.py` — Fine-tunes `w600k_mbf.onnx` with ArcFace on `112x112` aligned face crops in `training_set/` and exports the fine-tuned model to `finetuned_model/`.
- `export_model.py` — Converts `finetuned_model/best_backbone.pt` to `finetuned_model/w600k_mbf_finetuned.onnx` and TensorRT `finetuned_model/w600k_mbf_finetuned.engine`.
- `build_finetuned_faiss.py` — Builds a FAISS cosine-similarity index (`face_embeddings/finetuned_faiss.index`) and SQLite metadata DB (`face_embeddings/finetuned_mapping.db`) from `employees/`.
- `extract_best_faces.py` — Extracts the top-K sharpest, largest, highest-confidence `112x112` aligned face crops from a video.
- `test_face_recognition.py` — Evaluates the fine-tuned (or baseline) ONNX model against the FAISS index on test images.
- `test_video_recognition.py` — Runs frame-sampled face recognition on a video file using the fine-tuned ONNX model and FAISS index.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Prepare Dataset

Place `112x112` aligned face crops (e.g., from [QMUL-SurvFace](https://qmul-survface.github.io/)) under `training_set/<person_id>/*.jpg`.

### 2. Fine-Tune `buffalo_s` (`w600k_mbf.onnx`)

Adjust training parameters in `config.yaml` (`training` section) if needed, then run:

```bash
python3 train_face_model.py
```

The fine-tuned ONNX model is saved to `finetuned_model/w600k_mbf_finetuned.onnx`.

To re-export `finetuned_model/best_backbone.pt` to ONNX and TensorRT `.engine`:

```bash
python3 export_model.py
```

### 3. Build FAISS Index

Populate `employees/<person_folder>/` with `employee.yml` and face images, then build the index:

```bash
python3 build_finetuned_faiss.py
```

### 4. Test & Evaluate

**Image evaluation (fine-tuned model):**

```bash
python3 test_face_recognition.py
```

**Compare against baseline `buffalo_s`:**

```bash
python3 test_face_recognition.py \
  --model ~/.insightface/models/buffalo_s/w600k_mbf.onnx \
  --faiss face_embeddings/faiss.index \
  --db face_embeddings/surveillance.db
```

**Video evaluation:**

```bash
python3 test_video_recognition.py --video path/to/video.mp4
```

## Optional: Gather Faces directly from NVR Cameras

If you have NVR cameras, you can pull RTSP streams and extract aligned `112x112` face crops directly:

- `gather_faces.py` / `gather_faces_ds.py` — Optional scripts to gather aligned `112x112` face crops from NVR RTSP streams.
- Put your NVR connection values (IP, port, username, password, etc.) in `.env` and configure `shops` and `capture` in `config.yaml`.
- **Note:** `gather_faces_ds.py` (and `run_gather_ds.sh`) requires running inside an NVIDIA DeepStream container.

```bash
python3 gather_faces.py
```

## Dataset Reference

- **QMUL-SurvFace**: [https://qmul-survface.github.io/](https://qmul-survface.github.io/)
