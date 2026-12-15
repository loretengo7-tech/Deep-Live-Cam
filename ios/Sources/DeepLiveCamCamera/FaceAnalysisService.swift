import CoreVideo
import Foundation
import Vision
import ImageIO

public struct DetectedFace: Sendable {
    public let boundingBox: CGRect
    public let confidence: Float
    public let landmarks: [String: [CGPoint]]
}

/// Vision-based face detection and landmark extraction.
/// Call from a worker queue, never from the camera capture delegate or UI thread.
public final class FaceAnalysisService {
    private var lastDetectionTime = CFAbsoluteTimeGetCurrent()
    private var cachedFaces: [DetectedFace] = []
    private let minimumDetectionInterval: CFTimeInterval

    public init(detectionInterval: CFTimeInterval = 0.12) {
        self.minimumDetectionInterval = max(0.04, detectionInterval)
    }

    public func detect(in pixelBuffer: CVPixelBuffer,
                       orientation: CGImagePropertyOrientation = .leftMirrored,
                       force: Bool = false) -> Result<[DetectedFace], Error> {
        let now = CFAbsoluteTimeGetCurrent()
        guard force || now - lastDetectionTime >= minimumDetectionInterval else {
            return .success(cachedFaces)
        }
        lastDetectionTime = now

        let request = VNDetectFaceLandmarksRequest()
        request.revision = VNDetectFaceLandmarksRequestRevision3
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer,
                                            orientation: orientation,
                                            options: [:])
        do {
            try handler.perform([request])
            let faces = (request.results ?? []).map { observation -> DetectedFace in
                var points: [String: [CGPoint]] = [:]
                if let landmarks = observation.landmarks {
                    points["leftEye"] = landmarks.leftEye?.normalizedPoints
                    points["rightEye"] = landmarks.rightEye?.normalizedPoints
                    points["nose"] = landmarks.nose?.normalizedPoints
                    points["outerLips"] = landmarks.outerLips?.normalizedPoints
                    points["innerLips"] = landmarks.innerLips?.normalizedPoints
                    points["faceContour"] = landmarks.faceContour?.normalizedPoints
                }
                return DetectedFace(boundingBox: observation.boundingBox,
                                    confidence: observation.confidence,
                                    landmarks: points)
            }
            cachedFaces = faces
            return .success(faces)
        } catch {
            return .failure(error)
        }
    }

    public func clearCache() {
        cachedFaces = []
        lastDetectionTime = 0
    }
}
