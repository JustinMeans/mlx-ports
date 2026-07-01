// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MLXPortsValidation",
    platforms: [.macOS(.v14)],
    targets: [
        .target(
            name: "MLXPortsValidation",
            path: "Sources/MLXPortsValidation"
        ),
        .testTarget(
            name: "MLXPortsValidationTests",
            dependencies: ["MLXPortsValidation"],
            path: "Tests/MLXPortsValidationTests"
        ),
    ]
)
