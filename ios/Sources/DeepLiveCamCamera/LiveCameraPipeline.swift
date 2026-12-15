import CoreMedia
import CoreVideo
import Foundation
import ImageIO

/// Connects camera capture to a bounded face-analysis worker.
/// Face callbacks are delivered on the worker queue; dispatch to main for UI updates.
public final class LiveCameraPipeline {
    public let camera = CameraCaptureService()
    private let analyzer: FaceAnalysisService
    private var scheduler: LatestFrameScheduler!
    public var onFaces: ((Result<[DetectedFace], Error>, CMTime) -> Void)?

    public init(detectionInterval: CFTimeInterval = 0.12) {
        analyzer = FaceAnalysisService(detectionInterval: detectionInterval)
        scheduler = LatestFrameScheduler { [weak self] pixelBuffer, timestamp in
            guard let self else { return }
            let result = self.analyzer.detect(in: pixelBuffer)
            self.onFaces?(result, timestamp)
        }
        camera.onFrame = { [weak self] pixelBuffer, timestamp in
            self?.scheduler.submit(pixelBuffer, timestamp: timestamp)
        }
    }

    public func requestPermissionAndPrepare(completion: @escaping (Result<Void, Error>) -> Void) {
        camera.requestAccessAndConfigure(completion: completion)
    }

    public func start() {
        camera.startRunning()
    }

    public func stop() {
        camera.stopRunning()
        analyzer.clearCache()
    }
}
