# iOS port — engineering plan

This directory is the native iOS implementation track. The upstream desktop application remains intact.

## Target
- iPhone 12 (A14 Bionic), rear/front camera capture through AVFoundation.
- Native SwiftUI interface; Core ML first for supported models, with Vision for face detection/landmarks where suitable.
- Live face replacement driven by the user's selected source image or a user-provided character image.
- Preserve detail and identity consistency; performance optimizations must be measured against image quality, not traded away blindly.

## Porting rules
1. Keep upstream desktop Python/PySide6 code and history unchanged.
2. Do not bundle model weights until their individual licenses and redistribution rights are verified. The app must support user-authorized model acquisition and checksum validation.
3. Do not assume the desktop ONNX models can be dropped into Core ML. Validate conversion, operator coverage, numerical parity, and device performance first.
4. Use a staged pipeline: capture -> face detection/landmarks -> tracking -> aligned crop -> swap inference -> mask/blend -> preview/record.
5. Reuse pixel buffers and preallocated tensors; avoid per-frame allocations and CPU/GPU copies.
6. Detect less often and track between detections, but force re-detection after tracking confidence falls.
7. Profile on physical A14 hardware. Measure end-to-end latency, sustained FPS, memory, thermal state, and quality (landmark alignment, identity similarity, temporal flicker).
8. Keep quality-preserving defaults. Adaptive resolution/FPS may be offered as explicit performance modes; do not silently degrade output quality.

## Initial feasibility gates
- [ ] Confirm source repository revision and audit its complete live processing path.
- [ ] Inventory detector, landmark, swapper, enhancer models and their licenses.
- [ ] Export/convert each candidate model and compare outputs against the original ONNX pipeline.
- [ ] Build a camera-only iOS shell and verify orientation, mirroring, frame pacing and thermal behavior on iPhone 12.
- [ ] Integrate face detection and tracking before the swapper.
- [ ] Integrate one legally usable swap model; benchmark quality and latency on-device.
- [ ] Add recording/export only after the live preview is stable.

## Current findings
The upstream README describes a Python/PySide6 desktop application and an ONNX Runtime pipeline. It documents CoreML as an execution provider on Apple Silicon macOS, which is not proof of iOS compatibility or A14 performance. The iOS app therefore needs a native capture/UI layer and a validated on-device inference path.

## Responsible use
Use source images and likenesses only with permission. Clearly disclose synthetic face replacement when sharing recordings. Model licenses are separate from the AGPL-3.0 code license; check each model's terms before distribution or commercial use.
