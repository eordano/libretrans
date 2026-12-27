// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "LibreTrans",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "LibreTrans",
            targets: ["LibreTrans"]
        ),
    ],
    targets: [
        .systemLibrary(
            name: "CLibreTrans",
            path: "CLibreTrans"
        ),
        .target(
            name: "LibreTrans",
            dependencies: ["CLibreTrans"],
            path: "LibreTrans",
            exclude: [
                "Info.plist",
                "Assets.xcassets",
                "UI/LibreTransApp.swift",
            ],
            linkerSettings: [
                .unsafeFlags([
                    "-L../target/release",
                    "-L../target/debug",
                    "-llibretrans_ios_ffi",
                ]),
            ]
        ),
        .testTarget(
            name: "LibreTransTests",
            dependencies: ["LibreTrans"],
            path: "LibreTransTests"
        ),
    ]
)
