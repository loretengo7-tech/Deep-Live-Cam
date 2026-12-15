# Upstream audit notes

Audited the current fork's `main` revision without changing it.

## Desktop coupling identified
- `modules/ui.py`: PySide6 window, Qt image widgets, dialogs and desktop event loop. This is not reusable on iOS.
- `modules/face_analyser.py`: InsightFace-based analysis, detector initialization and face selection.
- `modules/processors/frame/face_swapper.py`: ONNX/InsightFace swapper, face alignment and image compositing. It imports OpenCV, NumPy and desktop-side utilities.
- `modules/globals.py`: mutable global application state, paths, UI settings and live-mode configuration.
- `requirements.txt`: Python, PySide6, OpenCV, InsightFace and ONNX Runtime dependencies; these do not form an iOS app runtime.

## Native equivalents to validate
| Existing responsibility | iOS direction |
| --- | --- |
| Qt camera/UI loop | SwiftUI + AVFoundation |
| InsightFace detection/landmarks | Vision/Core ML candidate; compare detection quality against upstream |
| ONNX swapper | Convert to Core ML only after operator and numerical-parity checks |
| OpenCV alignment/compositing | Accelerate/vImage/Core Image or Metal kernels, validated against reference frames |
| Python global state | Explicit Swift pipeline/config objects |

## Quality/performance constraints
- Keep the 128px swapper input semantics and affine alignment consistent initially; changing crop geometry can reduce identity fidelity.
- Run face detection at a controlled cadence and track between detections, with confidence-based re-detection.
- Keep inference off the camera delegate queue and use a one-frame latest-value buffer to prevent latency accumulation.
- Preserve the full-resolution camera frame for final compositing; only the aligned face crop should be resized to model input.
- Do not enable FP16/quantization or a face enhancer by default until side-by-side quality tests show no unacceptable loss.
- Track temporal stability (jitter/flicker), not just single-frame similarity.

## Important limitation
The upstream repository's macOS CoreML provider support is not evidence that its ONNX graph converts cleanly or runs efficiently on iOS/A14. A physical-device benchmark is a release gate.
