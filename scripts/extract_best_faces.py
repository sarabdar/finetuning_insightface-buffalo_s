#!/usr/bin/env python3
"""
Extract the 5 best (sharpest, largest, most frontal, highest-confidence) faces
from a video and save them as 112x112 aligned crops for enrollment or comparison.

Usage:
  python3 extract_best_faces.py --video path/to/video.mp4
  python3 extract_best_faces.py --video path/to/video.mp4 --output-dir best_faces/selena --top-k 5
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from insightface.app import FaceAnalysis
from insightface.utils import face_align


def score_face(crop_112: np.ndarray, face) -> tuple[float, float, float, float]:
    """
    Compute a quality score for a detected face.
    Returns (total_score, det_score, sharpness, area).
    """
    det_score = float(face.det_score)
    x1, y1, x2, y2 = face.bbox
    area = float(max(1.0, (x2 - x1) * (y2 - y1)))

    gray = cv2.cvtColor(crop_112, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Frontalness from 5-point landmarks: left_eye, right_eye, nose, left_mouth, right_mouth
    frontal_score = 1.0
    if face.kps is not None and len(face.kps) >= 3:
        le, re, nose = face.kps[0], face.kps[1], face.kps[2]
        eye_dist = max(1.0, float(np.linalg.norm(re - le)))
        d_left = float(np.linalg.norm(nose - le))
        d_right = float(np.linalg.norm(nose - re))
        asymmetry = abs(d_left - d_right) / eye_dist
        frontal_score = max(0.1, 1.0 - asymmetry)

    # Combined score: reward high det_score, sharpness, face area, and frontalness
    total_score = (
        det_score
        * frontal_score
        * np.log1p(sharpness)
        * np.log1p(area)
    )
    return float(total_score), det_score, sharpness, area

def main():
    base_dir = Path(__file__).resolve().parents[1]
    with open(base_dir / "configs/paths.yaml", "r") as f:
        _paths = yaml.safe_load(f) or {}
    default_video = _paths.get("extract_default_video")
    parser = argparse.ArgumentParser(description="Extract the best faces from a video for embeddings.")
    parser.add_argument("--video",       type=Path, default=default_video, help="Path to input video file")
    parser.add_argument("--output-dir",  type=Path, default=None,  help="Directory to save face crops (default: best_faces/<video_name>)")
    parser.add_argument("--top-k",       type=int,  default=10,    help="Number of best faces to save (default: 10)")
    parser.add_argument("--skip-frames", type=int,  default=2,     help="Frames to skip between checks (default: 2)")
    parser.add_argument("--min-gap",     type=int,  default=10,    help="Minimum frame gap between selected faces (default: 10)")
    parser.add_argument("--det-model",   type=str,  default="buffalo_s", help="InsightFace detection model pack (default: buffalo_s)")
    args = parser.parse_args()

    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")

    out_dir = args.output_dir or (base_dir / "best_faces" / args.video.stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    det_model_path = str(Path(f"~/.insightface/models/{args.det_model}").expanduser())
    det_app = FaceAnalysis(
        name=det_model_path,
        allowed_modules=["detection"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    det_app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.5)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    stride = args.skip_frames + 1
    candidates = []  # (total_score, frame_idx, det_score, sharpness, area, crop_112)
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            faces = det_app.get(frame)
            for face in faces:
                crop = face_align.norm_crop(frame, landmark=face.kps, image_size=112)
                total, det_s, sharp, area = score_face(crop, face)
                candidates.append((total, frame_idx, det_s, sharp, area, crop))

            frame_idx += 1
    finally:
        cap.release()

    if not candidates:
        print("No faces detected in the video.")
        return

    # Sort best-first and pick top-k with minimum frame spacing
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = []
    for cand in candidates:
        f_idx = cand[1]
        if all(abs(f_idx - s[1]) >= args.min_gap for s in selected):
            selected.append(cand)
            if len(selected) >= args.top_k:
                break

    # If min_gap was too strict to get top_k, fill remaining from top candidates
    if len(selected) < args.top_k:
        used_frames = {id(s) for s in selected}
        for cand in candidates:
            if id(cand) not in used_frames:
                selected.append(cand)
                if len(selected) >= args.top_k:
                    break

    print(f"Processed {frame_idx} frames ({len(candidates)} face detections).")
    print(f"Saving top {len(selected)} faces to: {out_dir}\n")

    for rank, (total, f_idx, det_s, sharp, area, crop) in enumerate(selected, 1):
        out_path = out_dir / f"face_{rank}_frame{f_idx}.jpg"
        cv2.imwrite(str(out_path), crop)
        print(
            f"  {rank}. {out_path.name:<24} | frame={f_idx:<5} | "
            f"det={det_s:.3f} | sharpness={sharp:6.1f} | area={area:7.0f} | score={total:.2f}"
        )


if __name__ == "__main__":
    main()

