"""Download the ONNX models the iOS app bundles and prepare them for Core ML.

Usage: python fetch_models.py <dest_dir>

Downloads into <dest_dir>_raw, then writes into <dest_dir>:
  det_10g.onnx        SCRFD detector, input fixed at 1x3x320x320
  w600k_r50.onnx      ArcFace recogniser, input fixed at 1x3x112x112
  inswapper_128.onnx  face swapper
  GPEN-BFR-256.onnx   face enhancer, input fixed at 1x3x256x256
  emap.bin            inswapper's 512x512 float32 emap (little endian)

Every model goes through the desktop app's modules/onnx_optimize.py passes
(Shape/Gather folding, reflect-Pad and Split decomposition, scalar Gather
widening) so ORT's Core ML provider can run the whole graph on the Neural
Engine/GPU instead of bouncing between partitions and the CPU.
"""
import importlib.util
import os
import shutil
import sys
import urllib.request

import numpy as np
import onnx
from onnx import numpy_helper

BASE = "https://huggingface.co/hacksider/deep-live-cam/resolve/main/"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# name: (remote path, size in bytes, fixed input shape or None)
MODELS = {
    "det_10g.onnx": ("buffalo_l/buffalo_l/det_10g.onnx", 16923827, (1, 3, 320, 320)),
    "w600k_r50.onnx": ("buffalo_l/buffalo_l/w600k_r50.onnx", 174383860, (1, 3, 112, 112)),
    "inswapper_128.onnx": ("inswapper_128.onnx", 554253681, None),
    "GPEN-BFR-256.onnx": ("GPEN-BFR-256.onnx", 75715262, (1, 3, 256, 256)),
}


def load_optimizer():
    path = os.path.join(REPO_ROOT, "modules", "onnx_optimize.py")
    spec = importlib.util.spec_from_file_location("onnx_optimize", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.IS_APPLE_SILICON = True  # the passes target Core ML, not the host machine
    return mod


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


def fix_input_shape(path: str, shape) -> None:
    model = onnx.load(path)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    for d, v in zip(dims, shape):
        d.ClearField("dim_param")
        d.dim_value = v
    onnx.save(model, path)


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
    raw_dir = os.path.abspath(dest_dir).rstrip("/") + "_raw"
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(dest_dir, exist_ok=True)
    opt = load_optimizer()

    for name, (remote, size, shape) in MODELS.items():
        raw = os.path.join(raw_dir, name)
        download(BASE + remote, raw, size)
        work = os.path.join(raw_dir, "work_" + name)
        shutil.copyfile(raw, work)
        if shape is not None:
            fix_input_shape(work, shape)
        optimized = opt.optimize_for_coreml(work, input_shape=shape)
        shutil.move(optimized, os.path.join(dest_dir, name))
        if optimized != work:
            os.remove(work)
        print(f"opt  {name} ({'changed' if optimized != work else 'unchanged'})")

    extract_emap(os.path.join(raw_dir, "inswapper_128.onnx"), os.path.join(dest_dir, "emap.bin"))
    # Raw downloads stay out of the app bundle.
    for f in os.listdir(raw_dir):
        if f.startswith("work_"):
            os.remove(os.path.join(raw_dir, f))


if __name__ == "__main__":
    main()
