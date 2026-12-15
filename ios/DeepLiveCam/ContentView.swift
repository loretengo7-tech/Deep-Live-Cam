import PhotosUI
import SwiftUI

@main
struct DeepLiveCamApp: App {
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
                .onAppear { model.load() }
        }
    }
}

struct ContentView: View {
    @EnvironmentObject var model: AppModel
    @AppStorage("acceptedTerms") private var acceptedTerms = false
    @State private var mode = 0
    @State private var sourceItem: PhotosPickerItem?
    @State private var targetItem: PhotosPickerItem?

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                header
                Picker("Modo", selection: $mode) {
                    Text("Cámara").tag(0)
                    Text("Foto").tag(1)
                }
                .pickerStyle(.segmented)
                .onChange(of: mode) { _, m in m == 0 ? model.startCamera() : model.stopCamera() }

                Group {
                    if mode == 0 { liveView } else { photoView }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                Toggle("Cambiar todas las caras", isOn: $model.manyFaces)
                if model.hasEnhancer {
                    Toggle("Mejorar cara (GPEN, más lento)", isOn: $model.enhance)
                }
                Text(model.status).font(.footnote).foregroundStyle(.secondary)
            }
            .padding()
            .navigationTitle("Deep Live Cam")
            .navigationBarTitleDisplayMode(.inline)
        }
        .onChange(of: sourceItem) { _, item in load(item) { model.setSource($0) } }
        .onChange(of: targetItem) { _, item in load(item) { model.swapPhoto($0) } }
        .onChange(of: model.ready) { _, r in if r && mode == 0 && acceptedTerms { model.startCamera() } }
        .alert("Uso responsable", isPresented: .constant(!acceptedTerms)) {
            Button("Acepto") {
                acceptedTerms = true
                if model.ready && mode == 0 { model.startCamera() }
            }
        } message: {
            Text("Usá solo caras de personas que te dieron su consentimiento. No uses esta app para engañar, acosar, suplantar identidades ni crear contenido sexual de nadie. Si mostrás el resultado, aclará que es un deepfake.")
        }
    }

    private var header: some View {
        HStack(spacing: 12) {
            Group {
                if let img = model.sourceImage {
                    Image(uiImage: img).resizable().scaledToFill()
                } else {
                    Image(systemName: "person.crop.square").resizable().scaledToFit().foregroundStyle(.secondary).padding(10)
                }
            }
            .frame(width: 64, height: 64)
            .clipShape(RoundedRectangle(cornerRadius: 10))

            PhotosPicker(selection: $sourceItem, matching: .images) {
                Label("Cara de origen", systemImage: "face.smiling")
            }
            .buttonStyle(.borderedProminent)
            .disabled(!model.ready || model.busy)

            Spacer()
            if model.busy { ProgressView() }
        }
    }

    private var liveView: some View {
        ZStack(alignment: .topTrailing) {
            Color.black
            if let frame = model.liveFrame {
                Image(uiImage: frame).resizable().scaledToFit()
            }
            VStack(alignment: .trailing, spacing: 8) {
                Text(String(format: "%.1f fps", model.fps) + (model.timings.isEmpty ? "" : "  " + model.timings))
                    .font(.caption.monospacedDigit()).padding(6)
                    .background(.black.opacity(0.5)).foregroundStyle(.white).clipShape(Capsule())
                Button { model.flipCamera() } label: {
                    Image(systemName: "arrow.triangle.2.circlepath.camera").padding(8)
                }
                .background(.black.opacity(0.5)).foregroundStyle(.white).clipShape(Circle())
            }
            .padding(8)
        }
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var photoView: some View {
        VStack(spacing: 12) {
            ZStack {
                RoundedRectangle(cornerRadius: 12).fill(Color.secondary.opacity(0.15))
                if let img = model.photoResult {
                    Image(uiImage: img).resizable().scaledToFit()
                } else {
                    Text("Elegí una foto destino").foregroundStyle(.secondary)
                }
            }
            HStack {
                PhotosPicker(selection: $targetItem, matching: .images) {
                    Label("Foto destino", systemImage: "photo")
                }
                .buttonStyle(.bordered)
                .disabled(model.sourceImage == nil || model.busy)
                if let img = model.photoResult {
                    Button {
                        UIImageWriteToSavedPhotosAlbum(img, nil, nil, nil)
                        model.status = "Guardada en Fotos"
                    } label: { Label("Guardar", systemImage: "square.and.arrow.down") }
                    .buttonStyle(.bordered)
                    ShareLink(item: Image(uiImage: img), preview: SharePreview("Resultado", image: Image(uiImage: img)))
                }
            }
        }
    }

    private func load(_ item: PhotosPickerItem?, then: @escaping (UIImage) -> Void) {
        guard let item else { return }
        Task {
            if let data = try? await item.loadTransferable(type: Data.self), let img = UIImage(data: data) {
                await MainActor.run { then(img) }
            }
        }
    }
}
