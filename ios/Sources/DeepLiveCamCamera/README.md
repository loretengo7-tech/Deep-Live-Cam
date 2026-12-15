# DeepLiveCamCamera

A small Swift Package providing the iOS camera capture foundation. Add this package to an iOS app target in Xcode.

- iOS 16+ deployment target (iPhone 12 compatible).
- AVFoundation capture on a dedicated session queue.
- 1080p capture source with bi-planar YUV pixel buffers to avoid BGRA conversion.
- Late frames are discarded rather than building latency under load.
- The frame callback is intended to feed a bounded inference pipeline; do not perform model inference on the capture callback queue.

This is only the capture layer. Face detection, tracking, model conversion, blending, UI and recording are separate milestones and are not represented as complete.
