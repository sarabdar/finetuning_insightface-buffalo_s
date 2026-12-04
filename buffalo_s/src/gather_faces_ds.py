#!/usr/bin/env python3
"""
Independent DeepStream-accelerated Face Data Gatherer.
Uses NVDEC + nvstreammux + nvmultistreamtiler + nveglglessink for hardware-accelerated
multi-camera RTSP decoding and live grid display, and InsightFace (buffalo_s) on GPU
(TensorRT / CUDA) for face detection, 112x112 alignment, and per-(shop, camera) UUID clustering.
"""

import os
import sys
import math
import time
import uuid
import logging
from pathlib import Path
from urllib.parse import quote

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib
import pyds

import cv2
import yaml
import numpy as np
from dotenv import load_dotenv
from insightface.app import FaceAnalysis
from insightface.utils import face_align


def setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "gather_faces_ds.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("gather_faces_ds")


class CameraFaceClusterer:
    """Clusters face embeddings into UUID folders scoped to a single (shop, camera)."""

    def __init__(self, base_dir: Path, shop: str, camera: str, threshold: float, max_images: int):
        self.cam_dir = base_dir / shop / f"Cam_{camera}"
        self.cam_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.max_images = max_images
        self.clusters = {}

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


def cb_newpad(decodebin, decoder_src_pad, data):
    caps = decoder_src_pad.get_current_caps()
    if not caps:
        caps = decoder_src_pad.query_caps()
    gststruct = caps.get_structure(0)
    gstname = gststruct.get_name()
    if gstname.find("video") != -1:
        features = caps.get_features(0)
        if features.contains("memory:NVMM"):
            bin_ghost_pad = data.get_static_pad("src")
            if not bin_ghost_pad.set_target(decoder_src_pad):
                sys.stderr.write("Failed to link decoder src pad to source bin ghost pad\n")


def decodebin_child_added(child_proxy, obj, name, user_data):
    if name.find("decodebin") != -1:
        obj.connect("child-added", decodebin_child_added, user_data)
    if name.find("rtspsrc") != -1:
        obj.set_property("protocols", 4)  # TCP
        obj.set_property("latency", 200)


def create_source_bin(index: int, uri: str):
    bin_name = f"source-bin-{index:02d}"
    nbin = Gst.Bin.new(bin_name)
    uri_decode_bin = Gst.ElementFactory.make("uridecodebin", f"uri-decode-bin-{index}")
    uri_decode_bin.set_property("uri", uri)
    uri_decode_bin.connect("pad-added", cb_newpad, nbin)
    uri_decode_bin.connect("child-added", decodebin_child_added, nbin)
    Gst.Bin.add(nbin, uri_decode_bin)
    nbin.add_pad(Gst.GhostPad.new_no_target("src", Gst.PadDirection.SRC))
    return nbin


def main():
    base_dir = Path(__file__).resolve().parents[2]
    logger = setup_logging(base_dir / "logs")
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

    sources = []
    clusterers = {}
    for shop_name, shop_cfg in cfg["shops"].items():
        prefix = shop_cfg["env_prefix"]
        for ch in shop_cfg.get("channels", []):
            url = build_rtsp_url(prefix, str(ch))
            if not url:
                logger.warning(f"Missing .env credentials for {shop_name} (prefix={prefix}), skipping.")
                continue
            sid = len(sources)
            sources.append((sid, shop_name, str(ch), url))
            clusterers[sid] = CameraFaceClusterer(
                dataset_dir, shop_name, str(ch), match_threshold, max_images
            )

    if not sources:
        logger.error("No valid camera streams configured. Exiting.")
        return

    logger.info("Initializing InsightFace (buffalo_l) with CUDA...")
    app = FaceAnalysis(
        name=str(Path("~/.insightface/models/buffalo_l").expanduser()),
        # NOTE: TensorrtExecutionProvider must NOT be used here — it conflicts with
        # DeepStream's own TRT context running in the same process (segfault).
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=det_thresh)

    Gst.init(None)
    pipeline = Gst.Pipeline()
    streammux = Gst.ElementFactory.make("nvstreammux", "stream-muxer")
    streammux.set_property("width", 1280)
    streammux.set_property("height", 720)
    streammux.set_property("batch-size", len(sources))
    streammux.set_property("batched-push-timeout", 40000)
    streammux.set_property("live-source", 1)
    if streammux.find_property("enable-padding") is not None:
        streammux.set_property("enable-padding", 1)
    pipeline.add(streammux)

    for sid, shop_name, ch, url in sources:
        src_bin = create_source_bin(sid, url)
        pipeline.add(src_bin)
        sinkpad = streammux.request_pad_simple(f"sink_{sid}")
        srcpad = src_bin.get_static_pad("src")
        srcpad.link(sinkpad)
        logger.info(f"Added source {sid}: {shop_name} Cam_{ch}")

    n_cams = len(sources)
    cols = math.ceil(math.sqrt(n_cams))
    rows = math.ceil(n_cams / cols)

    tiler = Gst.ElementFactory.make("nvmultistreamtiler", "nvtiler")
    tiler.set_property("rows", rows)
    tiler.set_property("columns", cols)
    tiler_w, tiler_h = 1920, 1080
    tiler.set_property("width", tiler_w)
    tiler.set_property("height", tiler_h)

    # nvvideoconvert after tiler: converts tiled NV12 → RGBA for the probe and display
    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "convertor")
    nvvidconv.set_property("nvbuf-memory-type", 3)  # NVBUF_MEM_CUDA_UNIFIED for pyds CPU/numpy access
    caps_rgba = Gst.ElementFactory.make("capsfilter", "capsfilter-rgba")
    caps_rgba.set_property(
        "caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA")
    )
    # NOTE: nvosd is intentionally omitted — it segfaults without nvinfer batch meta.
    # Use fakesink to isolate display issues; swap to nveglglessink once confirmed working.
    USE_DISPLAY = True  # Set False if you get segfault — narrows down EGL vs pipeline issue
    if USE_DISPLAY:
        sink = Gst.ElementFactory.make("nveglglessink", "nvvideo-renderer")
        sink.set_property("sync", 0)
    else:
        sink = Gst.ElementFactory.make("fakesink", "fakesink")

    for elem in (tiler, nvvidconv, caps_rgba, sink):
        pipeline.add(elem)

    streammux.link(tiler)
    tiler.link(nvvidconv)
    nvvidconv.link(caps_rgba)
    caps_rgba.link(sink)

    last_sample_time = {}
    min_interval = 1.0 / max(fps_limit, 0.1)

    # Tile geometry — used to map face coords back to source camera
    tile_w = tiler_w // cols
    tile_h = tiler_h // rows

    def source_id_from_tile(cx: float, cy: float) -> int:
        """Map face centre (in tiled frame) to a source index."""
        col_idx = min(int(cx // tile_w), cols - 1)
        row_idx = min(int(cy // tile_h), rows - 1)
        return row_idx * cols + col_idx

    def tiler_src_pad_probe(pad, info, u_data):
        gst_buffer = info.get_buffer()
        if not gst_buffer:
            return Gst.PadProbeReturn.OK

        now = time.time()
        # After tiling there is exactly 1 frame in the batch (the merged tile frame).
        # We get_nvds_buf_surface on batch_id=0 — format is RGBA after nvvidconv+capsfilter.
        # Rate-limit using a single global key.
        if now - last_sample_time.get(-1, 0.0) < min_interval:
            return Gst.PadProbeReturn.OK
        last_sample_time[-1] = now

        try:
            n_frame = pyds.get_nvds_buf_surface(hash(gst_buffer), 0)
            frame_rgba = np.array(n_frame, copy=True, order="C")
        except Exception as e:
            logger.warning(f"Frame read error: {e}")
            return Gst.PadProbeReturn.OK

        frame_bgr = cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)
        faces = app.get(frame_bgr)

        for face in faces:
            if face.det_score < det_thresh:
                continue
            x1, y1, x2, y2 = face.bbox.astype(int)
            bbox_w, bbox_h = (x2 - x1), (y2 - y1)
            if bbox_w < min_face_size or bbox_h < min_face_size:
                continue

            # Map face centre to source camera index
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            sid = source_id_from_tile(cx, cy)
            if sid >= len(sources):
                continue

            # Translate bbox into the tile's local coordinates for norm_crop
            tile_col = sid % cols
            tile_row = sid // cols
            ox, oy = tile_col * tile_w, tile_row * tile_h
            tile_frame = frame_bgr[oy:oy + tile_h, ox:ox + tile_w]
            local_kps = face.kps.copy()
            local_kps[:, 0] -= ox
            local_kps[:, 1] -= oy
            face.kps = local_kps

            aligned = face_align.norm_crop(tile_frame, landmark=face.kps, image_size=112)
            clusterer = clusterers[sid]
            _, shop_name, ch, _ = sources[sid]
            uid = clusterer.assign_and_save(aligned, face.embedding)
            if uid:
                count = clusterer.clusters[uid]["count"]
                logger.info(f"[{shop_name} Cam_{ch}] Saved face -> {uid[:8]}... (total: {count})")

        return Gst.PadProbeReturn.OK

    # Probe on caps_rgba src pad — buffer is RGBA here (after tiler + nvvidconv + capsfilter)
    probe_pad = caps_rgba.get_static_pad("src")
    probe_pad.add_probe(Gst.PadProbeType.BUFFER, tiler_src_pad_probe, 0)

    loop = GLib.MainLoop()

    # -- GStreamer bus: catch errors/warnings before segfault swallows them --------
    bus = pipeline.get_bus()
    bus.add_signal_watch()

    def on_bus_message(bus, message, loop):
        t = message.type
        if t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            src_name = message.src.get_name() if message.src else "unknown"
            logger.error(f"GST ERROR from {src_name}: {err.message}")
            logger.error(f"  debug: {debug}")
            # Only quit if the error is from core pipeline elements, not a single camera source
            if "source-bin" not in (debug or "") and "udpsrc" not in src_name and "rtspsrc" not in src_name:
                loop.quit()
        elif t == Gst.MessageType.WARNING:
            warn, debug = message.parse_warning()
            logger.warning(f"GST WARNING from {message.src.get_name()}: {warn.message}")
        elif t == Gst.MessageType.EOS:
            logger.info("GST End-of-stream")
            loop.quit()

    bus.connect("message", on_bus_message, loop)
    # -----------------------------------------------------------------------------

    # State change to READY first to catch link/caps errors before PLAYING
    ret = pipeline.set_state(Gst.State.READY)
    if ret == Gst.StateChangeReturn.FAILURE:
        logger.error("Pipeline failed to reach READY state — check element linking above.")
        return

    ret = pipeline.set_state(Gst.State.PLAYING)
    if ret == Gst.StateChangeReturn.FAILURE:
        logger.error("Pipeline failed to reach PLAYING state.")
        return

    logger.info(f"DeepStream Face Gatherer running with {n_cams} camera(s). Press Ctrl+C to stop.")

    try:
        loop.run()
    except KeyboardInterrupt:
        logger.info("Stopping DeepStream Face Gatherer...")
    finally:
        pipeline.set_state(Gst.State.NULL)
        logger.info("Stopped cleanly.")


if __name__ == "__main__":
    main()

