import AVFoundation
import CoreVideo
import Foundation

/// Camera capture foundation for the native iOS port.
/// Delivers native bi-planar YUV buffers to avoid an unnecessary BGRA conversion.
public final class CameraCaptureService: NSObject {
    public let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "deep-live-cam.camera.session")
    private let outputQueue = DispatchQueue(label: "deep-live-cam.camera.frames")
    private let output = AVCaptureVideoDataOutput()
    private var configured = false

    public var onFrame: ((CVPixelBuffer, CMTime) -> Void)?

    public override init() {
        super.init()
    }

    public func requestAccessAndConfigure(position: AVCaptureDevice.Position = .front,
                                          completion: @escaping (Result<Void, Error>) -> Void) {
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self else { return }
            guard granted else {
                completion(.failure(CameraCaptureError.permissionDenied))
                return
            }
            self.sessionQueue.async {
                do {
                    try self.configure(position: position)
                    DispatchQueue.main.async { completion(.success(())) }
                } catch {
                    DispatchQueue.main.async { completion(.failure(error)) }
                }
            }
        }
    }

    public func startRunning() {
        sessionQueue.async { [weak self] in
            guard let self, self.configured, !self.session.isRunning else { return }
            self.session.startRunning()
        }
    }

    public func stopRunning() {
        sessionQueue.async { [weak self] in
            guard let self, self.session.isRunning else { return }
            self.session.stopRunning()
        }
    }

    private func configure(position: AVCaptureDevice.Position) throws {
        guard !configured else { return }
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        // Preserve useful source detail on A14; inference can crop the face region later.
        session.sessionPreset = .hd1920x1080

        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position) else {
            throw CameraCaptureError.cameraUnavailable
        }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw CameraCaptureError.cannotAddInput }
        session.addInput(input)

        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        output.setSampleBufferDelegate(self, queue: outputQueue)
        guard session.canAddOutput(output) else { throw CameraCaptureError.cannotAddOutput }
        session.addOutput(output)

        if let connection = output.connection(with: .video), connection.isVideoMirroringSupported {
            connection.isVideoMirrored = position == .front
        }
        configured = true
    }
}

extension CameraCaptureService: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(_ output: AVCaptureOutput,
                              didOutput sampleBuffer: CMSampleBuffer,
                              from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        onFrame?(pixelBuffer, CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
    }
}

public enum CameraCaptureError: Error {
    case permissionDenied
    case cameraUnavailable
    case cannotAddInput
    case cannotAddOutput
}
