#!/usr/bin/env python3
"""
Build a FAISS index + SQLite mapping DB from the employees/ directory,
using the fine-tuned w600k_mbf_finetuned.onnx model.

Each employee folder contains:
  - employee.yml  (name, phone_number, etc.)
  - *.jpeg / *.jpg / *.png  (face photos)

Output (saved to face_embeddings/):
  - finetuned_faiss.index   — FAISS flat inner-product index (L2-normalised → cosine similarity)
  - finetuned_mapping.db    — SQLite: faiss_id → employee_name, phone_number, person_type
"""

import sqlite3
from pathlib import Path

import cv2
import faiss
import numpy as np
import onnxruntime as ort
import yaml
from insightface.app import FaceAnalysis
from insightface.utils import face_align


BASE_DIR = Path(__file__).resolve().parents[2]
with open(BASE_DIR / "configs/paths.yaml", "r") as f:
    _paths = yaml.safe_load(f) or {}

EMPLOYEES_DIR = Path(_paths["employees_dir"]).expanduser()
FINETUNED_ONNX = BASE_DIR / "buffalo_s/finetuned_model" / "w600k_mbf_finetuned.onnx"
OUT_DIR = BASE_DIR / "buffalo_s/face_embeddings"
INDEX_PATH = OUT_DIR / "finetuned_faiss.index"
DB_PATH = OUT_DIR / "finetuned_mapping.db"
EMBEDDING_DIM = 512


def get_embedding(sess: ort.InferenceSession, img_bgr: np.ndarray) -> np.ndarray | None:
    """Return L2-normalised 512-d embedding, or None if the image is bad."""
    if img_bgr is None:
        return None
    img = img_bgr
    if img.shape[:2] != (112, 112):
        img = cv2.resize(img, (112, 112))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img_norm = (img_rgb - 127.5) / 127.5
    blob = np.transpose(img_norm, (2, 0, 1))[np.newaxis, ...]  # (1,3,112,112)
    input_name = sess.get_inputs()[0].name
    emb = sess.run(None, {input_name: blob})[0][0]
    n = np.linalg.norm(emb)
    return (emb / n).astype(np.float32) if n > 0 else None


def setup_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS faiss_mapping (
            faiss_id     INTEGER PRIMARY KEY,
            name         TEXT NOT NULL,
            phone_number TEXT,
            person_type  TEXT DEFAULT 'employee'
        )
    """)
    conn.commit()
    return conn


def main():
    if not FINETUNED_ONNX.exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found: {FINETUNED_ONNX}\n"
            "Run export_model.py first."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading fine-tuned ONNX model...")
    sess = ort.InferenceSession(
        str(FINETUNED_ONNX),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    available = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]

    print(f"  ONNX providers: {sess.get_providers()}")

    # InsightFace face detector — use full path to avoid resolving to project's buffalo_s/ directory
    print("Loading InsightFace face detector (buffalo_s)...")
    det_app = FaceAnalysis(
        name=str(Path("~/.insightface/models/buffalo_s").expanduser()),
        allowed_modules=["detection"],
        providers=providers,
    )
    det_app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.4)

    index = faiss.IndexFlatIP(EMBEDDING_DIM)   # inner product on L2-normalised = cosine
    conn = setup_db(DB_PATH)
    conn.execute("DELETE FROM faiss_mapping")  # clear old data
    conn.commit()

    employee_dirs = sorted(d for d in EMPLOYEES_DIR.iterdir() if d.is_dir())
    total_faces = 0
    total_embs = 0

    for emp_dir in employee_dirs:
        yml_path = emp_dir / "employee.yml"
        if not yml_path.exists():
            continue

        with open(yml_path, "r") as f:
            info = yaml.safe_load(f)

        name = info.get("name", emp_dir.name)
        phone = info.get("phone_number", "")
        ptype = info.get("person_type", "employee")

        img_files = sorted(
            p for p in emp_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )

        emp_embeddings = []
        for img_path in img_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            total_faces += 1

            faces = det_app.get(img)
            if not faces:
                # No face detected — try using the full image resized to 112×112
                emb = get_embedding(sess, img)
            else:
                # Pick the largest detected face
                face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                aligned = face_align.norm_crop(img, landmark=face.kps, image_size=112)
                emb = get_embedding(sess, aligned)

            if emb is not None:
                emp_embeddings.append(emb)

        if not emp_embeddings:
            print(f"  [SKIP] {name} — no embeddings extracted from {len(img_files)} image(s)")
            continue

        # Store every photo's embedding separately, all mapped to the same employee
        for emb in emp_embeddings:
            faiss_id = index.ntotal
            index.add(emb[np.newaxis, :])
            total_embs += 1
            conn.execute(
                "INSERT INTO faiss_mapping (faiss_id, name, phone_number, person_type) VALUES (?,?,?,?)",
                (faiss_id, name, phone, ptype),
            )
        conn.commit()
        print(f"  {name:<30} | {len(emp_embeddings)} photo(s) → {len(emp_embeddings)} embedding(s)")

    faiss.write_index(index, str(INDEX_PATH))
    conn.close()

    print(f"\nDone. {total_embs} employees enrolled ({total_faces} photos processed).")
    print(f"  FAISS index: {INDEX_PATH}  ({index.ntotal} vectors)")
    print(f"  Mapping DB : {DB_PATH}")
    print(
        f"\nTo test with the fine-tuned model run:\n"
        f"  python3 test_face_recognition.py \\\n"
        f"    --model {FINETUNED_ONNX} \\\n"
        f"    --faiss {INDEX_PATH} \\\n"
        f"    --db {DB_PATH}"
    )


if __name__ == "__main__":
    main()

