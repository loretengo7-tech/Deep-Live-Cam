"""Download the ONNX models the iOS app bundles and extract inswapper's emap.

Usage: python fetch_models.py <dest_dir>

Writes det_10g.onnx, w600k_r50.onnx, inswapper_128.onnx and emap.bin
(512x512 float32, little endian, row-major) into dest_dir.
"""
import os
import sys
import urllib.request

import numpy as np
import onnx
from onnx import numpy_helper

BASE = "https://huggingface.co/hacksider/deep-live-cam/resolve/main/"
MODELS = {
    "det_10g.onnx": ("buffalo_l/buffalo_l/det_10g.onnx", 16923827),
    "w600k_r50.onnx": ("buffalo_l/buffalo_l/w600k_r50.onnx", 174383860),
    "inswapper_128.onnx": ("inswapper_128.onnx", 554253681),
}


def download(url: str, dest: str, size: int) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        print(f"ok   {os.path.basename(dest)}")
        return
    print(f"get  {url}")
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    got = os.path.getsize(tmp)
    if got != size:
        os.remove(tmp)
        raise SystemExit(f"{dest}: expected {size} bytes, got {got}")
    os.replace(tmp, dest)


def extract_emap(model_path: str, dest: str) -> None:
    # insightface's INSwapper reads the emap as the graph's last initializer.
    model = onnx.load(model_path)
    emap = numpy_helper.to_array(model.graph.initializer[-1]).astype("<f4")
    if emap.shape != (512, 512):
        raise SystemExit(f"unexpected emap shape {emap.shape}")
    emap.tofile(dest)
    print(f"emap {emap.shape} -> {dest}")


def main() -> None:
    dest_dir = sys.argv[1] if len(sys.argv) > 1 else "Models"
    os.makedirs(dest_dir, exist_ok=True)
    for name, (remote, size) in MODELS.items():
        download(BASE + remote, os.path.join(dest_dir, name), size)
    extract_emap(os.path.join(dest_dir, "inswapper_128.onnx"), os.path.join(dest_dir, "emap.bin"))


if __name__ == "__main__":
    main()
