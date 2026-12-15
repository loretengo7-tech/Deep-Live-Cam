import AVFoundation
import SwiftUI
import UIKit

/// Owns the engine, the camera and all UI state. Every engine call runs on
/// `work`, a serial queue that is also the camera's sample-buffer queue.
final class AppModel: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    @Published var status = "Cargando modelos…"
    @Published var ready = false
    @Published var sourceImage: UIImage?
    @Published var liveFrame: UIImage?
    @Published var fps: Double = 0
    @Published var timings = ""
    @Published var manyFaces = false {
        didSet { let v = manyFaces; work.async { self.manyFacesSnapshot = v } }
    }
    @Published var enhance = false {
        didSet { let v = enhance; work.async { self.enhanceSnapshot = v } }
    }
    @Published var hasEnhancer = false
    @Published var useFrontCamera = true
    @Published var photoResult: UIImage?
    @Published var busy = false

    private var engine: FaceSwapEngine?
    private let work = DispatchQueue(label: "dlc.work", qos: .userInitiated)
    private let session = AVCaptureSession()
    private var lastFrameTime = CACurrentMediaTime()
    private var manyFacesSnapshot = false
    private var enhanceSnapshot = false

    func load() {
        work.async {
            do {
                let e = try FaceSwapEngine()
                self.engine = e
                let canEnhance = e.hasEnhancer
                DispatchQueue.main.async {
                    self.hasEnhancer = canEnhance
                    self.ready = true
                    self.status = "Elegí una cara de origen"
                }
            } catch {
                DispatchQueue.main.async { self.status = "Error: \(error.localizedDescription)" }
            }
        }
    }

    func setSource(_ image: UIImage) {
        busy = true
        work.async {
            defer { DispatchQueue.main.async { self.busy = false } }
            guard let engine = self.engine, let img = BGRAImage(uiImage: image) else { return }
            do {
                try engine.setSource(img)
                DispatchQueue.main.async {
                    self.sourceImage = image
                    self.status = "Listo"
                }
            } catch {
                DispatchQueue.main.async { self.status = error.localizedDescription }
            }
        }
    }

    func swapPhoto(_ image: UIImage) {
        busy = true
        let many = manyFaces, enh = enhance
        work.async {
            defer { DispatchQueue.main.async { self.busy = false } }
            guard let engine = self.engine, var img = BGRAImage(uiImage: image, maxSide: 2048) else { return }
            do {
                let n = try engine.process(&img, manyFaces: many, enhance: enh)
                let out = img.uiImage()
                DispatchQueue.main.async {
                    self.photoResult = out
                    self.status = n == 0 ? "No se detectaron caras en la foto" : "Caras cambiadas: \(n)"
                }
            } catch {
                DispatchQueue.main.async { self.status = error.localizedDescription }
            }
        }
    }

    // MARK: Camera

    func startCamera() {
        let front = useFrontCamera
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else {
                DispatchQueue.main.async { self.status = "Sin permiso de cámara" }
                return
            }
            self.work.async { self.configure(front: front) }
        }
    }

    func stopCamera() {
        work.async { if self.session.isRunning { self.session.stopRunning() } }
    }

    func flipCamera() {
        useFrontCamera.toggle()
        let front = useFrontCamera
        work.async { self.configure(front: front) }
    }

    private func configure(front: Bool) {
        session.beginConfiguration()
        session.inputs.forEach { session.removeInput($0) }
        session.outputs.forEach { session.removeOutput($0) }
        session.sessionPreset = .vga640x480
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: front ? .front : .back),
              let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
            session.commitConfiguration()
            DispatchQueue.main.async { self.status = "No se pudo abrir la cámara" }
            return
        }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: work)
        if session.canAddOutput(output) { session.addOutput(output) }
        if let conn = output.connection(with: .video) {
            if conn.isVideoRotationAngleSupported(90) { conn.videoRotationAngle = 90 }
            if front, conn.isVideoMirroringSupported { conn.isVideoMirrored = true }
        }
        session.commitConfiguration()
        if !session.isRunning { session.startRunning() }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        var frame = BGRAImage(pixelBuffer: pb)
        var stages = ""
        if let engine = engine {
            _ = try? engine.process(&frame, manyFaces: manyFacesSnapshot, enhance: enhanceSnapshot)
            stages = engine.lastTimings
        }
        let image = frame.uiImage()
        let now = CACurrentMediaTime()
        let instant = 1 / max(now - lastFrameTime, 1e-3)
        lastFrameTime = now
        DispatchQueue.main.async {
            self.liveFrame = image
            self.timings = stages
            self.fps = self.fps * 0.9 + instant * 0.1
        }
    }
}
