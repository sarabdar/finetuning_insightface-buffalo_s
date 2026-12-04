#!/usr/bin/env python3
"""
Automated GPU-accelerated face data gatherer.
Pulls RTSP streams from NVR(s) defined in .env + config.yaml, detects & aligns faces
using InsightFace (buffalo_l) on GPU, and clusters faces per (shop, camera) into
UUID directories using cosine similarity.
"""

import os
import math
import time
import uuid
import threading
from pathlib import Path
from urllib.parse import quote

import cv2
import yaml
import numpy as np
from dotenv import load_dotenv
from insightface.app import FaceAnalysis
from insightface.utils import face_align

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"


class RTSPCameraWorker:
    """Background thread that keeps the latest frame from an RTSP stream."""

    def __init__(self, shop: str, channel: str, url: str):
        self.shop = shop
        self.channel = channel
        self.url = url
        self.latest_frame = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)

    def get_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def _run(self):
        while self.running:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                print(f"[{self.shop} Cam_{self.channel}] Failed to open stream, retrying in 5s...")
                time.sleep(5)
                continue

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            print(f"[{self.shop} Cam_{self.channel}] Stream connected.")

            while self.running:
                ret, frame = cap.read()
                if not ret:
                    print(f"[{self.shop} Cam_{self.channel}] Frame read failed, reconnecting...")
                    break
                with self.lock:
                    self.latest_frame = frame

            cap.release()
            if self.running:
                time.sleep(2)


class CameraFaceClusterer:
    """Clusters face embeddings into UUID folders scoped to a single (shop, camera)."""

    def __init__(self, base_dir: Path, shop: str, camera: str, threshold: float, max_images: int):
        self.cam_dir = base_dir / shop / f"Cam_{camera}"
        self.cam_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.max_images = max_images
        self.clusters = {}  # uuid_str -> {"centroid": np.ndarray, "count": int}

    def assign_and_save(self, aligned_face: np.ndarray, embedding: np.ndarray) -> str:
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return ""
        emb = embedding / norm

        best_uid = None
        best_sim = -1.0

        for uid, info in self.clusters.items():
            sim = float(np.dot(emb, info["centroid"]))
            if sim > best_sim:
                best_sim = sim
                best_uid = uid

        if best_uid is not None and best_sim >= self.threshold:
            info = self.clusters[best_uid]
            if info["count"] >= self.max_images:
                return best_uid
            # Update running centroid
            n = info["count"]
            new_centroid = (info["centroid"] * n + emb) / (n + 1)
            info["centroid"] = new_centroid / np.linalg.norm(new_centroid)
            info["count"] += 1
            uid = best_uid
        else:
            uid = str(uuid.uuid4())
            self.clusters[uid] = {"centroid": emb, "count": 1}

        uid_dir = self.cam_dir / uid
        uid_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{int(time.time() * 1000)}_{self.clusters[uid]['count']:04d}.jpg"
        cv2.imwrite(str(uid_dir / filename), aligned_face)
        return uid


def is_frontal_face(face, bbox_w: int) -> bool:
    """Reject extreme side profiles using the 5 InsightFace landmarks (kps)."""
    kps = getattr(face, "kps", None)
    if kps is None or len(kps) < 3:
        return False
    left_eye_x, right_eye_x, nose_x = kps[0][0], kps[1][0], kps[2][0]
    eye_dist = right_eye_x - left_eye_x
    if eye_dist <= 0 or eye_dist < 0.12 * bbox_w:
        return False
    margin = 0.35 * eye_dist
    return (left_eye_x - margin) <= nose_x <= (right_eye_x + margin)


def build_rtsp_url(prefix: str, channel: str) -> str | None:
    ip = os.getenv(f"{prefix}_NVR_IP")
    user = os.getenv(f"{prefix}_NVR_USERNAME")
    pwd = os.getenv(f"{prefix}_NVR_PASSWORD")
    port = os.getenv(f"{prefix}_NVR_PORT", "554")
    if not all([ip, user, pwd]):
        return None
    return f"rtsp://{quote(user, safe='')}:{quote(pwd, safe='')}@{ip}:{port}/Streaming/Channels/{channel}"


def main():
    base_dir = Path(__file__).resolve().parents[2]
    load_dotenv(base_dir / ".env")

    with open(base_dir / "configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cap_cfg = cfg["capture"]
    dataset_dir = base_dir / cap_cfg["dataset_dir"]
    fps_limit = float(cap_cfg.get("fps_limit", 1.0))
    det_thresh = float(cap_cfg.get("det_thresh", 0.65))
    min_face_size = int(cap_cfg.get("min_face_size", 48))
    match_threshold = float(cap_cfg.get("match_threshold", 0.40))
    max_images = int(cap_cfg.get("max_images_per_id", 200))

    print("Initializing InsightFace (buffalo_l) on GPU...")
    app = FaceAnalysis(
        name=str(Path("~/.insightface/models/buffalo_l").expanduser()),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=det_thresh)

    workers = []
    clusterers = {}

    for shop_name, shop_cfg in cfg["shops"].items():
        prefix = shop_cfg["env_prefix"]
        for ch in shop_cfg.get("channels", []):
            url = build_rtsp_url(prefix, str(ch))
            if not url:
                print(f"[WARN] Missing .env credentials for {shop_name} (prefix={prefix}), skipping.")
                continue
            worker = RTSPCameraWorker(shop_name, str(ch), url)
            worker.start()
            workers.append(worker)
            clusterers[(shop_name, str(ch))] = CameraFaceClusterer(
                dataset_dir, shop_name, str(ch), match_threshold, max_images
            )

    if not workers:
        print("No camera streams configured or valid in .env. Exiting.")
        return

    print(f"Started {len(workers)} camera stream(s). Press 'q' or ESC in the window (or Ctrl+C) to stop.")
    interval = 1.0 / max(fps_limit, 0.1)

    n_cams = len(workers)
    cols = math.ceil(math.sqrt(n_cams))
    rows = math.ceil(n_cams / cols)
    tile_w, tile_h = 480, 360
    window_name = "Face Gatherer - All Cameras"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            loop_start = time.time()
            tiles = []

            for w in workers:
                frame = w.get_frame()
                if frame is None:
                    blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
                    cv2.putText(blank, f"{w.shop} Cam_{w.channel} (Connecting...)", (15, tile_h // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                    tiles.append(blank)
                    continue

                faces = app.get(frame)
                clusterer = clusterers[(w.shop, w.channel)]
                vis = frame.copy()

                for face in faces:
                    if face.det_score < det_thresh:
                        continue
                    x1, y1, x2, y2 = face.bbox.astype(int)
                    bbox_w, bbox_h = (x2 - x1), (y2 - y1)
                    if bbox_w < min_face_size or bbox_h < min_face_size:
                        continue

                    aligned = face_align.norm_crop(frame, landmark=face.kps, image_size=112)
                    uid = clusterer.assign_and_save(aligned, face.embedding)
                    if uid:
                        count = clusterer.clusters[uid]["count"]
                        print(f"[{w.shop} Cam_{w.channel}] Saved face -> {uid[:8]}... (total: {count})")
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(vis, f"{uid[:8]} ({face.det_score:.2f})", (x1, max(20, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                tile = cv2.resize(vis, (tile_w, tile_h))
                cv2.putText(tile, f"{w.shop} | Cam_{w.channel}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                tiles.append(tile)

            # Pad grid with black tiles if needed
            while len(tiles) < rows * cols:
                tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

            grid_rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]
            grid = np.vstack(grid_rows)
            cv2.imshow(window_name, grid)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            elapsed = time.time() - loop_start
            if elapsed < interval:
                time.sleep(interval - elapsed)

    except KeyboardInterrupt:
        print("\nStopping camera workers...")
    finally:
        for w in workers:
            w.stop()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()

