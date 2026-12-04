#!/usr/bin/env python3
"""
Convert finetuned_model/best_backbone.pt -> w600k_mbf_finetuned.onnx and w600k_mbf_finetuned.engine.
"""

import shutil
import subprocess
from pathlib import Path

import onnx
import torch
from onnx2torch import convert


def main():
    base_dir = Path(__file__).resolve().parents[2]
    base_onnx = Path("~/.insightface/models/buffalo_s/w600k_mbf.onnx").expanduser()
    ckpt_path = base_dir / "buffalo_s/finetuned_model" / "best_backbone.pt"
    onnx_out = base_dir / "buffalo_s/finetuned_model" / "w600k_mbf_finetuned.onnx"
    engine_out = base_dir / "buffalo_s/finetuned_model" / "w600k_mbf_finetuned.engine"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading base architecture from {base_onnx}...")
    backbone = convert(str(base_onnx)).to(device)
    backbone.load_state_dict(torch.load(ckpt_path, map_location=device))
    backbone.eval()

    # Export to a temp path first (may produce .onnx + .onnx.data)
    tmp_onnx = onnx_out.with_name("_tmp_export.onnx")
    dummy_input = torch.randn(1, 3, 112, 112, device=device)
    print(f"Exporting ONNX to {onnx_out}...")
    torch.onnx.export(
        backbone,
        dummy_input,
        str(tmp_onnx),
        input_names=["input.1"],
        output_names=["683"],
        dynamic_axes={"input.1": {0: "batch"}, "683": {0: "batch"}},
        opset_version=17,
    )

    # Reload and merge external weights into a single self-contained .onnx file
    model_proto = onnx.load(str(tmp_onnx))
    onnx.save(model_proto, str(onnx_out), save_as_external_data=False)
    # Clean up temp files
    tmp_onnx.unlink(missing_ok=True)
    tmp_data = tmp_onnx.with_suffix(".onnx.data")
    tmp_data.unlink(missing_ok=True)

    onnx.checker.check_model(str(onnx_out))
    print(f"ONNX verified (single file): {onnx_out}")

    trtexec = shutil.which("trtexec")
    if trtexec:
        cmd = [
            trtexec,
            f"--onnx={onnx_out}",
            f"--saveEngine={engine_out}",
            "--fp16",
            "--minShapes=input.1:1x3x112x112",
            "--optShapes=input.1:8x3x112x112",
            "--maxShapes=input.1:32x3x112x112",
        ]
        print("Building TensorRT .engine with trtexec...")
        subprocess.run(cmd, check=True)
        print(f"TensorRT engine saved: {engine_out}")
    else:
        print("\ntrtExec not found on host PATH. Build the .engine inside the DeepStream container with:")
        print(
            f"docker run --rm --gpus all -v {base_dir}:/workspace daytime_pipeline:latest "
            f"trtexec --onnx=/workspace/buffalo_s/finetuned_model/w600k_mbf_finetuned.onnx "
            f"--saveEngine=/workspace/buffalo_s/finetuned_model/w600k_mbf_finetuned.engine "
            f"--fp16 --minShapes=input.1:1x3x112x112 --optShapes=input.1:8x3x112x112 --maxShapes=input.1:32x3x112x112"
        )


if __name__ == "__main__":
    main()

