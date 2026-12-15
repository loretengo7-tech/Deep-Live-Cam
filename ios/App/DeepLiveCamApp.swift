import SwiftUI
import DeepLiveCamCamera

@main
struct DeepLiveCamApp: App {
    var body: some Scene {
        WindowGroup {
            LiveCameraScreen()
                .preferredColorScheme(.dark)
        }
    }
}
