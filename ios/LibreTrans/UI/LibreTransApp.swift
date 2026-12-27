import SwiftUI
#if os(iOS)
import UIKit
#endif

@main
struct LibreTransApp: App {
    @StateObject private var coordinator: InterpreterCoordinator
    @Environment(\.scenePhase) private var scenePhase

    init() {
        let store = SettingsStore()
        let args = ProcessInfo.processInfo.arguments
        if args.contains("--uitest-reset-setup") {
            var fresh = InterpreterSettings()
            fresh.hasCompletedSetup = false
            store.save(fresh)
        } else if args.contains("--uitest-skip-setup") {
            var ready = store.load()
            ready.hasCompletedSetup = true
            store.save(ready)
        }
        _coordinator = StateObject(wrappedValue: InterpreterCoordinator(settingsStore: store))
    }

    var body: some Scene {
        WindowGroup {
            Group {
                if coordinator.settings.hasCompletedSetup {
                    LiveInterpreterView(coordinator: coordinator)
                } else {
                    SettingsView(coordinator: coordinator, isInitialSetup: true)
                }
            }
            .onChange(of: scenePhase) { _, newPhase in
                coordinator.handleScenePhase(isForeground: newPhase == .active)
            }
            #if os(iOS)
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
                coordinator.handleMemoryWarning()
            }
            #endif
        }
    }
}
