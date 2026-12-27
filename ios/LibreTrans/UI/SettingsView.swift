import SwiftUI

public struct SettingsView: View {
    @ObservedObject public var coordinator: InterpreterCoordinator
    public let isInitialSetup: Bool

    @Environment(\.dismiss) private var dismiss

    public init(coordinator: InterpreterCoordinator, isInitialSetup: Bool = false) {
        self.coordinator = coordinator
        self.isInitialSetup = isInitialSetup
    }

    public var body: some View {
        NavigationStack {
            Form {
                if isInitialSetup {
                    Section {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Simultaneous Spatial Interpreter")
                                .font(.headline)
                            Text("Choose the language you read and the languages spoken around you. Default target is German → English on localhost:8000.")
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 4)
                    }
                }

                Section("Languages") {
                    Picker("I speak / read", selection: Binding(
                        get: { coordinator.settings.targetLang },
                        set: { code in coordinator.updateSettings { $0.targetLang = code } }
                    )) {
                        ForEach(LanguageOption.supported) { lang in
                            Text("\(lang.displayName) (\(lang.nativeName))").tag(lang.code)
                        }
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        Text("People around me speak")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)

                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 84), spacing: 8)], spacing: 8) {
                            ForEach(LanguageOption.supported) { lang in
                                let selected = coordinator.settings.heardLanguages.contains(lang.code)
                                Button {
                                    toggleHeardLanguage(lang.code)
                                } label: {
                                    Text(lang.shortCode)
                                        .font(.system(size: 13, weight: .semibold))
                                        .frame(maxWidth: .infinity)
                                        .padding(.vertical, 7)
                                        .background(selected ? Color.accentColor : Color.secondary.opacity(0.16))
                                        .foregroundStyle(selected ? Color.white : Color.primary)
                                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }
                    .padding(.vertical, 4)
                }

                Section("Engine & Server") {
                    Picker("Mode", selection: Binding(
                        get: { coordinator.settings.runtimeMode },
                        set: { mode in coordinator.updateSettings { $0.runtimeMode = mode } }
                    )) {
                        ForEach(RuntimeMode.allCases) { mode in
                            Text(mode.shortLabel).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)

                    if coordinator.settings.runtimeMode == .onlineSpeaches {
                        TextField("Server URL", text: Binding(
                            get: { coordinator.settings.serverUrl },
                            set: { val in coordinator.updateSettings { $0.serverUrl = val } }
                        ))
                        #if os(iOS)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        #endif
                        .autocorrectionDisabled()

                        SecureField("API Key (optional)", text: Binding(
                            get: { coordinator.settings.apiKey },
                            set: { val in coordinator.updateSettings { $0.apiKey = val } }
                        ))

                        HStack {
                            Button {
                                Task { await coordinator.testServerConnection() }
                            } label: {
                                if coordinator.connectionHealth.checking {
                                    ProgressView()
                                } else {
                                    Text("Test Connection")
                                }
                            }
                            Spacer()
                            if let reachable = coordinator.connectionHealth.reachable {
                                if reachable {
                                    Text("OK · \(coordinator.connectionHealth.rttMs ?? 0) ms · \(coordinator.connectionHealth.models.count) models")
                                        .font(.caption)
                                        .foregroundStyle(.green)
                                } else {
                                    Text(coordinator.connectionHealth.error ?? "Unreachable")
                                        .font(.caption)
                                        .foregroundStyle(.red)
                                        .lineLimit(1)
                                }
                            }
                        }
                    }

                    Toggle("Auto Offline Fallback", isOn: Binding(
                        get: { coordinator.settings.autoOfflineFallback },
                        set: { val in coordinator.updateSettings { $0.autoOfflineFallback = val } }
                    ))
                }

                Section("Speed & Quality") {
                    Picker("Preset", selection: Binding(
                        get: { coordinator.settings.preset },
                        set: { preset in coordinator.updateSettings { $0 = $0.withPreset(preset) } }
                    )) {
                        ForEach(SpeedQualityPreset.allCases) { preset in
                            Text("\(preset.label) (\(preset.targetTtfaLabel))").tag(preset)
                        }
                    }
                    Text(coordinator.settings.preset.summary)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Section("Spatial Audio & Voices") {
                    Toggle("Voice Cloning", isOn: Binding(
                        get: { coordinator.settings.voiceCloningEnabled },
                        set: { val in coordinator.updateSettings { $0.voiceCloningEnabled = val } }
                    ))

                    Toggle("3D Spatial Audio", isOn: Binding(
                        get: { coordinator.settings.spatialAudioEnabled },
                        set: { val in coordinator.updateSettings { $0.spatialAudioEnabled = val } }
                    ))

                    Picker("Overlap Mixing", selection: Binding(
                        get: { coordinator.settings.spatialMixPolicy },
                        set: { val in coordinator.updateSettings { $0.spatialMixPolicy = val } }
                    )) {
                        ForEach(SpatialMixPolicy.allCases) { policy in
                            Text(policy.label).tag(policy)
                        }
                    }

                    Toggle("Overlap Speech Separation", isOn: Binding(
                        get: { coordinator.settings.overlapSeparationEnabled },
                        set: { val in coordinator.updateSettings { $0.overlapSeparationEnabled = val } }
                    ))

                    Toggle("AirPods / Device Head Tracking", isOn: Binding(
                        get: { coordinator.settings.motionTrackingEnabled },
                        set: { val in coordinator.updateSettings { $0.motionTrackingEnabled = val } }
                    ))

                    Toggle("Read Translations Aloud", isOn: Binding(
                        get: { coordinator.settings.readAloud },
                        set: { val in coordinator.updateSettings { $0.readAloud = val } }
                    ))
                }

                Section("Display & Appearance") {
                    Toggle("Show Original Words", isOn: Binding(
                        get: { coordinator.settings.showOriginalWords },
                        set: { val in coordinator.updateSettings { $0.showOriginalWords = val } }
                    ))

                    Toggle("Audio-Locked Word Highlight", isOn: Binding(
                        get: { coordinator.settings.audioLockedWordHighlight },
                        set: { val in coordinator.updateSettings { $0.audioLockedWordHighlight = val } }
                    ))

                    Toggle("Large Text", isOn: Binding(
                        get: { coordinator.settings.largeText },
                        set: { val in coordinator.updateSettings { $0.largeText = val } }
                    ))

                    Picker("Theme", selection: Binding(
                        get: { coordinator.settings.themePreference },
                        set: { val in coordinator.updateSettings { $0.themePreference = val } }
                    )) {
                        ForEach(ThemePreference.allCases) { theme in
                            Text(theme.label).tag(theme)
                        }
                    }
                }

                if !isInitialSetup {
                    Section("Session") {
                        Button("Reset Speakers & Directions", role: .destructive) {
                            coordinator.resetSpeakers()
                        }
                    }
                }
            }
            .navigationTitle(isInitialSetup ? "Welcome to LibreTrans" : "Settings")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                if !isInitialSetup {
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Done") { dismiss() }
                    }
                }
            }
            .safeAreaInset(edge: .bottom) {
                if isInitialSetup {
                    Button {
                        coordinator.completeInitialSetup()
                    } label: {
                        Text("Start Interpreting")
                            .font(.headline)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 14)
                    }
                    .buttonStyle(.borderedProminent)
                    .padding(.horizontal, 20)
                    .padding(.vertical, 12)
                    .background(.ultraThinMaterial)
                    .accessibilityIdentifier("complete_setup_button")
                }
            }
        }
        .preferredColorScheme(coordinator.settings.themePreference.preferredColorScheme)
    }

    private func toggleHeardLanguage(_ code: String) {
        coordinator.updateSettings { settings in
            if let idx = settings.heardLanguages.firstIndex(of: code) {
                if settings.heardLanguages.count > 1 {
                    settings.heardLanguages.remove(at: idx)
                }
            } else {
                settings.heardLanguages.append(code)
            }
        }
    }
}
