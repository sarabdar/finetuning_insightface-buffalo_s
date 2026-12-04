#!/usr/bin/env python3
"""
Test face recognition on a video file using the fine-tuned ONNX model + FAISS DB.

Processes every (skip_frames + 1)-th frame (default: skip 5 frames, test on 6th).
Tracks matches per employee and declares an employee DETECTED once they are
matched at least `min_matches` times (default: 3), printing the confidence of
each detection.

Usage:
  python3 test_video_recognition.py --video path/to/video.mp4
  python3 test_video_recognition.py --video path/to/video.mp4 --skip-frames 5 --min-matches 3
"""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import faiss
import numpy as np
import onnxruntime as ort
import yaml
from insightface.app import FaceAnalysis
from insightface.utils import face_align

from test_face_recognition import get_embedding, load_mapping


def main():
    base_dir = Path(__file__).resolve().parents[1]
    with open(base_dir / "configs/paths.yaml", "r") as f:
        _paths = yaml.safe_load(f) or {}
    default_model = base_dir / "finetuned_model" / "w600k_mbf_finetuned.onnx"
    default_faiss = base_dir / "face_embeddings" / "finetuned_faiss.index"
    default_db    = base_dir / "face_embeddings" / "finetuned_mapping.db"
    default_video = _paths.get("test_default_video")

    parser = argparse.ArgumentParser(description="Run face recognition on a video.")
    parser.add_argument("--video",       type=Path, default=default_video, help="Path to input video file")
    parser.add_argument("--model",       type=Path, default=default_model, help="ONNX backbone model path")
    parser.add_argument("--faiss",       type=Path, default=default_faiss, help="FAISS index path")
    parser.add_argument("--db",          type=Path, default=default_db,    help="SQLite mapping DB path")
    parser.add_argument("--skip-frames", type=int,  default=5,     help="Frames to skip between tests (default: 5 -> test every 6th)")
    parser.add_argument("--min-matches", type=int,  default=3,     help="Matches required to confirm employee (default: 3)")
    parser.add_argument("--threshold",   type=float, default=0.40, help="Minimum cosine similarity to count a match (default: 0.40)")
    parser.add_argument("--top-m",       type=int,  default=3,     help="Top M embeddings per employee to average (default: 3)")
    args = parser.parse_args()

    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")
    if not args.faiss.exists():
        raise FileNotFoundError(f"FAISS index not found: {args.faiss}\nRun build_finetuned_faiss.py first.")
    if not args.db.exists():
        raise FileNotFoundError(f"Mapping DB not found: {args.db}\nRun build_finetuned_faiss.py first.")

    index  = faiss.read_index(str(args.faiss))
    id_map = load_mapping(args.db)

    model_path = args.model.expanduser()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    sess = ort.InferenceSession(
        str(model_path),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    print(f"Video : {args.video}")
    print(f"Model : {model_path.name}")
    print(f"FAISS : {args.faiss.name} ({index.ntotal} vectors)")
    print(f"Stride: test every {args.skip_frames + 1} frame(s) | Confirm after {args.min_matches} matches")

    det_app = FaceAnalysis(
        name=str(Path("~/.insightface/models/buffalo_s").expanduser()),
        allowed_modules=["detection"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    det_app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.4)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = args.skip_frames + 1

    # employee_name -> list of (frame_idx, confidence)
    match_history: dict[str, list[tuple[int, float]]] = defaultdict(list)
    confirmed: set[str] = set()

    frame_idx = 0
    tested_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            tested_frames += 1
            faces = det_app.get(frame)
            if not faces:
                print(f"[Frame {frame_idx:5d}] No face detected")
                frame_idx += 1
                continue

            for face_i, face in enumerate(faces):
                crop = face_align.norm_crop(frame, landmark=face.kps, image_size=112)
                emb = get_embedding(sess, crop)
                if emb is None:
                    continue

                search_k = min(index.ntotal, 50)
                scores, faiss_ids = index.search(emb[np.newaxis, :], search_k)
                scores_per_emp: dict[str, list[float]] = defaultdict(list)
                for s, fid in zip(scores[0], faiss_ids[0]):
                    if int(fid) < 0:
                        continue
                    emp_name, _ = id_map.get(int(fid), (f"FAISS_ID_{fid}", "unknown"))
                    scores_per_emp[emp_name].append(float(s))

                if not scores_per_emp:
                    continue
                name, emp_scores = max(
                    scores_per_emp.items(),
                    key=lambda kv: sum(sorted(kv[1], reverse=True)[: args.top_m]) / min(len(kv[1]), args.top_m),
                )
                top_m_scores = sorted(emp_scores, reverse=True)[: args.top_m]
                score = sum(top_m_scores) / len(top_m_scores)
                if score < args.threshold:
                    continue

                match_history[name].append((frame_idx, score))
                print(f"[Frame {frame_idx:5d}] Face #{face_i + 1}: {name:<25} | confidence: {score * 100:.2f}%")

                if name not in confirmed and len(match_history[name]) >= args.min_matches:
                    confirmed.add(name)
                    confs = ", ".join(
                        f"frame {f}: {s * 100:.2f}%" for f, s in match_history[name]
                    )
                    print(f"\n>>> EMPLOYEE DETECTED: {name} ({len(match_history[name])} matches: {confs})\n")

            frame_idx += 1
    finally:
        cap.release()

    print("\n" + "=" * 60)
    print(f"Summary: {frame_idx} total frames, {tested_frames} tested (every {stride}th)")
    if not confirmed:
        print(f"No employee reached {args.min_matches} matches.")
    else:
        print(f"Confirmed employees (>= {args.min_matches} matches):")
        for name in sorted(confirmed):
            confs = ", ".join(f"frame {f}: {s * 100:.2f}%" for f, s in match_history[name])
            print(f"  - {name}: {confs}")


if __name__ == "__main__":
    main()

