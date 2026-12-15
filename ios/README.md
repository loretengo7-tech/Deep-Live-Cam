# Deep-Live-Cam — iOS port

The native iOS app project is generated from the repository-root project.yml with XcodeGen. Its Swift package is in this directory.

## Build locally on macOS
1. Install Xcode and XcodeGen.
2. From the repository root run: xcodegen generate --spec project.yml
3. Open DeepLiveCam.xcodeproj in Xcode and select DeepLiveCamApp, or build with xcodebuild for a generic iOS device.
4. The GitHub Actions workflow attempts to produce an unsigned IPA artifact for sideload signing.

## Current capability
The app shell includes a native camera preview, bounded camera-frame scheduling, Vision face detection/landmarks, and a generic Core ML model loader. It is a camera/face-analysis prototype, not yet a functioning live face-swapper.

## Remaining critical work
The original ONNX swapper needs a verified iOS model conversion, exact face crop/affine alignment and normalization, output decoding, inverse warp, mask and color blending, then temporal-quality and sustained-performance tests on an actual iPhone 12. Model weights have separate licensing terms; they are not bundled here.

Performance policy: keep source frames at camera resolution for final compositing, resize only model crops, reuse buffers, avoid inference backlogs, and do not enable lossy quantization or lower-quality enhancement defaults without side-by-side validation.
