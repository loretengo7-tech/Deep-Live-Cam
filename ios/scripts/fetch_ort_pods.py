"""Vendor the onnxruntime-c / onnxruntime-objc pods with local sources.

The trunk podspecs download from download.onnxruntime.ai, which can fail
(e.g. a TLS certificate that does not match the host). This fetches each
podspec from the CocoaPods CDN, downloads its archive from the first mirror
that works, and writes a local podspec whose source points at the file.

Usage: python fetch_ort_pods.py <version> <dest_dir>
"""
import hashlib
import json
import os
import subprocess
import sys

MIRRORS = [
    "https://download.onnxruntime.ai/",
    "https://onnxruntimepackages.z14.web.core.windows.net/",
]


def curl(url: str, dest: str) -> bool:
    return subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", dest, url]).returncode == 0


def spec_url(name: str, version: str) -> str:
    h = hashlib.md5(name.encode()).hexdigest()
    return f"https://cdn.cocoapods.org/Specs/{h[0]}/{h[1]}/{h[2]}/{name}/{version}/{name}.podspec.json"


def vendor(name: str, version: str, dest: str) -> None:
    spec_path = os.path.join(dest, f"{name}.podspec.json")
    if not curl(spec_url(name, version), spec_path):
        raise SystemExit(f"could not fetch podspec for {name} {version}")
    with open(spec_path) as f:
        spec = json.load(f)
    url = spec["source"]["http"]
    archive = os.path.join(dest, os.path.basename(url))
    file_name = os.path.basename(url)
    candidates = [url] + [m + file_name for m in MIRRORS if m + file_name != url]
    for c in candidates:
        print(f"try {c}")
        if curl(c, archive):
            break
    else:
        raise SystemExit(f"could not download {file_name} from any mirror")
    spec["source"] = {"http": "file://" + os.path.abspath(archive)}
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=2)
    print(f"ok  {name} -> {spec_path}")


def main() -> None:
    version, dest = sys.argv[1], sys.argv[2]
    os.makedirs(dest, exist_ok=True)
    for name in ("onnxruntime-c", "onnxruntime-objc"):
        vendor(name, version, dest)


if __name__ == "__main__":
    main()
