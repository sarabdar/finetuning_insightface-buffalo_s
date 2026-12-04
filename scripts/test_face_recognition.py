#!/usr/bin/env python3
"""
Test a face recognition ONNX model against a FAISS index + mapping DB,
printing Top-K matching employees and confidence scores for every image in test_image/.

Default paths (fine-tuned):
  --model   finetuned_model/w600k_mbf_finetuned.onnx
  --faiss   face_embeddings/finetuned_faiss.index
  --db      face_embeddings/finetuned_mapping.db

Compare against baseline (original buffalo_s):
  python3 test_face_recognition.py \
    --model ~/.insightface/models/buffalo_s/w600k_mbf.onnx \
    --faiss face_embeddings/faiss.index \
    --db    face_embeddings/surveillance.db
"""

import argparse
import json
import sqlite3
from pathlib import Path

import cv2
import faiss
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.utils import face_align


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_mapping(db_path: Path) -> dict[int, tuple[str, str]]:
    """Return {faiss_id: (name, person_type)} supporting both DB schemas."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = {r[0] for r in cur.fetchall()}

    id_map: dict[int, tuple[str, str]] = {}

    if "faiss_mapping" in tables:
        # Simple schema written by build_finetuned_faiss.py
        cur.execute("SELECT faiss_id, name, person_type FROM faiss_mapping")
        for faiss_id, name, ptype in cur.fetchall():
            id_map[int(faiss_id)] = (name, ptype or "employee")

    elif "faiss_person_mapping" in tables:
        # Original surveillance.db schema
        cur.execute("SELECT id, name FROM employee")
        emp_names = {r[0]: r[1] for r in cur.fetchall()}
        cur.execute("SELECT person_id, person_type, faiss_ids FROM faiss_person_mapping")
        for person_id, ptype, raw in cur.fetchall():
            name = emp_names.get(person_id, f"Unknown ({person_id})")
            try:
                ids = json.loads(raw)
            except Exception:
                ids = [int(x.strip()) for x in str(raw).strip("[]").split(",") if x.strip()]
            for fid in ids:
                id_map[int(fid)] = (name, ptype or "employee")

    conn.close()
    return id_map


def get_embedding(
    sess: ort.InferenceSession,
    img_bgr: np.ndarray,
) -> np.ndarray | None:
    """Return L2-normalised 512-d embedding from a BGR image array."""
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    base_dir = Path(__file__).resolve().parents[1]
    default_model = base_dir / "buffalo_s/finetuned_model" / "w600k_mbf_finetuned.onnx"
    default_faiss = base_dir / "buffalo_s/face_embeddings" / "finetuned_faiss.index"
    default_db    = base_dir / "buffalo_s/face_embeddings" / "finetuned_mapping.db"

    parser = argparse.ArgumentParser(description="Test face recognition confidence against FAISS DB.")
    parser.add_argument("--model", type=Path, default=default_model, help="ONNX backbone model path")
    parser.add_argument("--faiss", type=Path, default=default_faiss, help="FAISS index path")
    parser.add_argument("--db",    type=Path, default=default_db,    help="SQLite mapping DB path")
    parser.add_argument("--top-k", type=int,  default=5,             help="Number of top results")
    parser.add_argument("--top-m", type=int,  default=3,             help="Top M embeddings per employee to average (default: 3)")
    parser.add_argument(
        "--no-detect", action="store_true",
        help="Skip InsightFace detection; treat each image as an already-aligned 112x112 crop"
    )
    args = parser.parse_args()

    # -- Load FAISS index & DB mapping
    if not args.faiss.exists():
        raise FileNotFoundError(f"FAISS index not found: {args.faiss}\nRun build_finetuned_faiss.py first.")
    if not args.db.exists():
        raise FileNotFoundError(f"Mapping DB not found: {args.db}\nRun build_finetuned_faiss.py first.")

    index  = faiss.read_index(str(args.faiss))
    id_map = load_mapping(args.db)

    # -- Load ONNX backbone
    model_path = args.model.expanduser()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    sess = ort.InferenceSession(
        str(model_path),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    print(f"Model : {model_path}")
    print(f"FAISS : {args.faiss.name}  ({index.ntotal} vectors)")
    print(f"DB    : {args.db.name}  ({len(id_map)} entries)")
    print(f"Providers: {sess.get_providers()}")

    # -- Load InsightFace detector (optional)
    det_app = None
    if not args.no_detect:
        print("Loading InsightFace face detector...")
        det_app = FaceAnalysis(
            name=str(Path("~/.insightface/models/buffalo_s").expanduser()),
            allowed_modules=["detection"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        det_app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.4)

    # -- Process test images
    test_dir = base_dir / "test"
    images = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not images:
        print(f"\nNo images found in {test_dir}")
        return

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Could not read: {img_path.name}")
            continue

        # Detect & align face, or use full image
        if det_app is not None:
            faces = det_app.get(img)
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                crop = face_align.norm_crop(img, landmark=face.kps, image_size=112)
            else:
                print(f"\n=== {img_path.name} ===")
                print(f"  [ERROR] No face detected in {img_path.name}; skipping comparison.")
                continue
        else:
            crop = img

        emb = get_embedding(sess, crop)
        if emb is None:
            print(f"  [WARN] Empty embedding for {img_path.name}")
            continue

        search_k = min(index.ntotal, 100)
        scores, faiss_ids = index.search(emb[np.newaxis, :], search_k)

        # Group scores by person and average their top-M scores
        scores_per_emp: dict[str, tuple[list[float], str, int]] = {}
        for score, fid in zip(scores[0], faiss_ids[0]):
            if fid < 0:
                continue
            name, ptype = id_map.get(int(fid), (f"FAISS_ID_{fid}", "unknown"))
            if name not in scores_per_emp:
                scores_per_emp[name] = ([], ptype, int(fid))
            scores_per_emp[name][0].append(float(score))

        best_per_emp: dict[str, tuple[float, str, int]] = {}
        for name, (emp_scores, ptype, fid) in scores_per_emp.items():
            top_m_scores = sorted(emp_scores, reverse=True)[: args.top_m]
            avg_score = sum(top_m_scores) / len(top_m_scores)
            best_per_emp[name] = (avg_score, ptype, fid)

        top = sorted(best_per_emp.items(), key=lambda x: x[1][0], reverse=True)[: args.top_k]

        print(f"\n=== {img_path.name} ===")
        for rank, (name, (score, ptype, fid)) in enumerate(top, 1):
            bar = "█" * int(score * 40)
            pct = score * 100
            print(f"  {rank}. {name:<28} {pct:5.1f}%  {bar:<20}  [{ptype}]  faiss_id={fid}")


if __name__ == "__main__":
    main()
