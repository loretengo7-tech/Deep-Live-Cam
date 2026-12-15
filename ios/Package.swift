// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "DeepLiveCamIOS",
    platforms: [.iOS(.v16)],
    products: [
        .library(name: "DeepLiveCamCamera", targets: ["DeepLiveCamCamera"])
    ],
    targets: [
        .target(name: "DeepLiveCamCamera", path: "Sources/DeepLiveCamCamera")
    ]
)
