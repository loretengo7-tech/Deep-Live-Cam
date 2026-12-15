import SwiftUI
import AVFoundation
import UIKit
import Combine

@MainActor
final class LiveCameraViewModel: ObservableObject {
    @Published var status = "Camera not started"
    @Published var faceCount = 0
    @Published var errorMessage: String?

    let pipeline = LiveCameraPipeline()

    init() {
        pipeline.onFaces = { [weak self] result, _ in
            DispatchQueue.main.async {
                switch result {
                case .success(let faces):
                    self?.faceCount = faces.count
                    self?.status = faces.isEmpty ? "Looking for a face…" : "Tracking \(faces.count) face(s)"
                case .failure(let error):
                    self?.errorMessage = error.localizedDescription
                    self?.status = "Face analysis error"
                }
            }
        }
    }

    func start() {
        status = "Requesting camera permission…"
        pipeline.requestPermissionAndPrepare { [weak self] result in
            switch result {
            case .success:
                self?.pipeline.start()
                self?.status = "Camera running — face analysis ready"
            case .failure(let error):
                self?.errorMessage = error.localizedDescription
                self?.status = "Camera unavailable"
            }
        }
    }

    func stop() {
        pipeline.stop()
        status = "Camera stopped"
        faceCount = 0
    }
}

/// Starter camera/face-analysis screen. Face replacement UI is intentionally not
/// shown until a compatible swap model and its preprocessing are validated.
public struct LiveCameraScreen: View {
    @StateObject private var model = LiveCameraViewModel()

    public init() {}

    public var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            CameraPreviewView(session: model.pipeline.camera.session)
                .ignoresSafeArea()

            VStack {
                HStack {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("DEEP LIVE CAM")
                            .font(.headline.weight(.bold))
                        Text(model.status)
                            .font(.caption)
                            .foregroundStyle(.white.opacity(0.8))
                    }
                    Spacer()
                    Text("\(model.faceCount) FACE")
                        .font(.caption.weight(.bold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(.ultraThinMaterial, in: Capsule())
                }
                .padding()
                Spacer()
                if let error = model.errorMessage {
                    Text(error)
                        .font(.caption)
                        .padding(10)
                        .background(.red.opacity(0.8), in: RoundedRectangle(cornerRadius: 10))
                        .padding(.horizontal)
                }
                Button {
                    model.start()
                } label: {
                    Label("Start camera", systemImage: "camera.fill")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .padding()
                        .background(.white, in: Capsule())
                        .foregroundStyle(.black)
                }
                .padding()
            }
            .foregroundStyle(.white)
        }
        .onDisappear { model.stop() }
    }
}

private struct CameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {
        if uiView.previewLayer.session !== session {
            uiView.previewLayer.session = session
        }
    }
}

private final class PreviewUIView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}
