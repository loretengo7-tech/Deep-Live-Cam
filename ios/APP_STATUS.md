# iOS port status

## Implemented in this branch
- Native AVFoundation camera capture service.
- 1080p source capture in bi-planar YUV with late-frame dropping.
- Bounded latest-frame worker to prevent inference queue buildup.
- Vision face rectangle/landmark detection with a configurable cadence.
- SwiftUI camera screen and face-detection status overlay.
- Generic Core ML model loader for an externally supplied compiled model.
- Camera/photo-library/microphone usage-description plist.

## Not implemented / not yet validated
- Deep-Live-Cam ONNX face-swap model converted to Core ML.
- Exact InsightFace face alignment, normalization, 128px tensor construction and output decoding in Swift.
- Inverse affine warp, mask generation, temporal stabilization and final blending.
- Character/model manager and import UX.
- Video recording/export.
- A complete Xcode application project, signed IPA, and physical iPhone 12 benchmark.

## Release gate
Do not call this an operational face-swap app until a legally usable model has been converted, numerical parity has been measured against upstream fixtures, and sustained live processing has been tested on the target device.
