import CoreVideo
import Foundation
import Vision
import ImageIO

public struct DetectedFace: Sendable {
    public let boundingBox: CGRect
    public let confidence: Float
    public let landmarks: [String: [CGPoint]]

    public init(boundingBox: CGRect, confidence: Float, landmarks: [String: [CGPoint]]) {
        self.boundingBox = boundingBox
        self.confidence = confidence
        self.landmarks = landmarks
    }
}

/// Vision-based face detection and landmark extraction.
/// Coordinates use Vision's normalized, lower-left-origin coordinate space.
public final class FaceAnalysisService {
    private let queue = DispatchQueue(label: "deep-live-cam.vision", qos: .userInitiated)
    private var lastDetectionTime = CFAbsoluteTimeGetCurrent()
    private var cachedFaces: [DetectedFace] = []
    private let minimumDetectionInterval: CFTimeInterval

    public init(detectionInterval: CFTimeInterval = 0.12) {
        self.minimumDetectionInterval = max(0.04, detectionInterval)
    }

    public func detect(in pixelBuffer: CVPixelBuffer,
                       orientation: CGImagePropertyOrientation = .leftMirrored,
                       force: Bool = false,
                       completion: @escaping (Result<[DetectedFace], Error>) -> Void) {
        queue.async {
            let now = CFAbsoluteTimeGetCurrent()
            guard force || now - self.lastDetectionTime >= self.minimumDetectionInterval else {
                completion(.success(self.cachedFaces))
                return
            }
            self.lastDetectionTime = now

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
                self.cachedFaces = faces
                completion(.success(faces))
            } catch {
                completion(.failure(error))
            }
        }
    }

    public func clearCache() {
        queue.async { self.cachedFaces = [] }
    }
}
