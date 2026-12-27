import SwiftUI

public struct LiveInterpreterView: View {
    @ObservedObject public var coordinator: InterpreterCoordinator
    @Environment(\.colorScheme) private var colorScheme

    @State private var showSettingsSheet: Bool = false
    @State private var showReplySheet: Bool = false
    @State private var replyDraft: String = ""
    @State private var renamingSpeakerId: Int? = nil
    @State private var renameDraft: String = ""

    public init(coordinator: InterpreterCoordinator) {
        self.coordinator = coordinator
    }

    private var palette: AcousticPalette {
        AcousticPalette.resolve(preference: coordinator.settings.themePreference, colorScheme: colorScheme)
    }

    private var spotlightTurn: ConversationTurn? {
        coordinator.turns.last(where: { !$0.translatedText.isEmpty && $0.stage == .playing })
            ?? coordinator.turns.last(where: { !$0.translatedText.isEmpty })
    }

    public var body: some View {
        VStack(spacing: 0) {
            headerBar
            liveStatusBar
            Divider().overlay(palette.hairline)

            if coordinator.routeStatus.scoDowngradeDetected {
                scoWarningBanner
            }

            if let msg = coordinator.statusBannerMessage, !msg.isEmpty {
                inlineNoticeBanner(msg)
            }

            if let firstPrompt = coordinator.mergePrompts.first {
                mergePromptCard(firstPrompt)
                    .padding(.horizontal, 16)
                    .padding(.top, 8)
            }

            transcriptStream
                .frame(maxWidth: .infinity, maxHeight: .infinity)

            BigClockRadarView(
                speakers: coordinator.speakers,
                spotlightTurn: spotlightTurn,
                headingDeg: coordinator.headingDeg,
                isListening: coordinator.isListening,
                acousticState: coordinator.acousticState,
                rmsLevel: coordinator.rmsLevel,
                largeText: coordinator.settings.largeText,
                highlightEnabled: coordinator.settings.audioLockedWordHighlight,
                focusedSpeakerId: coordinator.focusedSpeakerId,
                palette: palette,
                onTapSpeaker: { id in
                    renamingSpeakerId = id
                    renameDraft = coordinator.speakers[id]?.customName ?? ""
                },
                onLongPressSpeaker: { id in
                    coordinator.toggleFocusSpeaker(id)
                },
                onSetTwelveOClock: {
                    coordinator.recenterTwelveOClock()
                }
            )
            .padding(.horizontal, 14)
            .padding(.top, 6)

            bottomActionBar
        }
        .background(palette.background.ignoresSafeArea())
        .preferredColorScheme(coordinator.settings.themePreference.preferredColorScheme)
        .sheet(isPresented: $showSettingsSheet) {
            SettingsView(coordinator: coordinator, isInitialSetup: false)
        }
        .sheet(isPresented: $showReplySheet) {
            replyAloudSheet
        }
        .sheet(isPresented: Binding(
            get: { renamingSpeakerId != nil },
            set: { if !$0 { renamingSpeakerId = nil } }
        )) {
            if let spkId = renamingSpeakerId {
                speakerEditSheet(speakerId: spkId)
            }
        }
    }

    private var headerBar: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 8) {
                    Circle()
                        .fill(palette.color(for: coordinator.acousticState))
                        .frame(width: 9, height: 9)
                    Text("LibreTrans")
                        .font(.system(size: 19, weight: .bold))
                        .foregroundStyle(palette.primaryInk)
                }
                Text(languagePairSummary)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(palette.dimInk)
            }

            Spacer()

            Button {
                coordinator.recenterTwelveOClock()
            } label: {
                Image(systemName: "location.north.circle")
                    .font(.system(size: 19))
                    .foregroundStyle(palette.dimInk)
                    .frame(width: 38, height: 38)
                    .background(palette.raisedControl)
                    .clipShape(Circle())
            }
            .accessibilityLabel("Set 12 o'clock")

            Button {
                showSettingsSheet = true
            } label: {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(palette.primaryInk)
                    .frame(width: 38, height: 38)
                    .background(palette.raisedControl)
                    .clipShape(Circle())
            }
            .accessibilityLabel("Open Settings")
            .accessibilityIdentifier("open_settings_button")
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
    }

    private var languagePairSummary: String {
        let heard = coordinator.settings.heardLanguages
            .map { LanguageOption.byCode($0).shortCode }
            .joined(separator: "·")
        let target = LanguageOption.byCode(coordinator.settings.targetLang).shortCode
        return "\(heard.isEmpty ? "AUTO" : heard) → \(target)"
    }

    private var liveStatusBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                statusPill(
                    icon: coordinator.settings.runtimeMode == .onlineSpeaches ? "bolt.horizontal.fill" : "cpu",
                    text: coordinator.settings.runtimeMode.shortLabel,
                    accent: palette.color(for: coordinator.acousticState)
                )

                statusPill(
                    icon: coordinator.routeStatus.scoDowngradeDetected ? "exclamationmark.triangle.fill" : "headphones",
                    text: coordinator.routeStatus.connectedDeviceName ?? coordinator.routeStatus.badgeLabel,
                    accent: coordinator.routeStatus.scoDowngradeDetected ? palette.warningInk : palette.dimInk
                )

                if coordinator.telemetry.ttfaMs > 0 {
                    statusPill(
                        icon: "gauge.with.needle",
                        text: "\(coordinator.telemetry.ttfaMs) ms",
                        accent: palette.speaking
                    )
                }

                if let focusId = coordinator.focusedSpeakerId, let spk = coordinator.speakers[focusId] {
                    Button {
                        coordinator.toggleFocusSpeaker(focusId)
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "scope")
                            Text("Focus: \(spk.displayName())")
                            Image(systemName: "xmark.circle.fill")
                        }
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(palette.color(forSpeaker: focusId))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(palette.color(forSpeaker: focusId).opacity(0.16))
                        .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 16)
            .padding(.bottom, 10)
        }
        .accessibilityIdentifier("live_status_bar")
    }

    private func statusPill(icon: String, text: String, accent: Color) -> some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.system(size: 11, weight: .semibold))
            Text(text)
                .font(.system(size: 12, weight: .medium))
                .lineLimit(1)
        }
        .foregroundStyle(accent)
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(palette.raisedControl)
        .clipShape(Capsule())
    }

    private var scoWarningBanner: some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(palette.warningInk)
            Text("Bluetooth HFP/SCO active — audio quality reduced. Switch route to iPhone mic for 48 kHz spatial audio.")
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(palette.warningInk)
            Spacer()
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(palette.warningBg)
    }

    private func inlineNoticeBanner(_ message: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "info.circle")
                .foregroundStyle(palette.translating)
            Text(message)
                .font(.system(size: 12))
                .foregroundStyle(palette.primaryInk)
                .lineLimit(2)
            Spacer()
            Button {
                coordinator.statusBannerMessage = nil
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(palette.dimInk)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(palette.raisedControl)
    }

    private func mergePromptCard(_ prompt: SpeakerMergePrompt) -> some View {
        let candidateName = coordinator.speakers[prompt.candidateSpeakerId]?.displayName()
            ?? "Speaker \(prompt.candidateSpeakerId + 1)"
        let existingName = coordinator.speakers[prompt.existingSpeakerId]?.displayName()
            ?? "Speaker \(prompt.existingSpeakerId + 1)"
        let pct = Int((prompt.similarity * 100).rounded())

        return VStack(alignment: .leading, spacing: 8) {
            Text("Is \(candidateName) the same person as \(existingName)? (\(pct)% voice match)")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(palette.primaryInk)

            HStack(spacing: 8) {
                Button("Same person") {
                    _ = coordinator.mergeSpeakers(from: prompt.candidateSpeakerId, into: prompt.existingSpeakerId)
                }
                .font(.system(size: 12, weight: .semibold))
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(palette.speaking.opacity(0.22))
                .foregroundStyle(palette.speaking)
                .clipShape(Capsule())

                Button("Different / Unclear") {
                    coordinator.dismissMergePrompt(candidateId: prompt.candidateSpeakerId, existingId: prompt.existingSpeakerId)
                }
                .font(.system(size: 12, weight: .medium))
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(palette.raisedControl)
                .foregroundStyle(palette.primaryInk)
                .clipShape(Capsule())

                Spacer()

                if coordinator.mergePrompts.count > 1 {
                    Button("Clear all") {
                        coordinator.clearAllMergePrompts()
                    }
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(palette.dimInk)
                }
            }
        }
        .padding(12)
        .background(palette.surface)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(palette.ringLine, lineWidth: 1)
        )
        .accessibilityIdentifier("merge_prompt_card")
    }

    private var transcriptStream: some View {
        ScrollViewReader { proxy in
            ScrollView {
                if coordinator.turns.isEmpty && coordinator.liveUnstableAsr.isEmpty {
                    VStack(spacing: 8) {
                        Spacer(minLength: 44)
                        Text(coordinator.isListening
                             ? "Listening live — speak naturally around the phone."
                             : "Tap Play when you’re ready. Voices will appear around the clock.")
                            .font(.system(size: coordinator.settings.largeText ? 17 : 15))
                            .foregroundStyle(palette.dimInk)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 28)
                    }
                    .frame(maxWidth: .infinity)
                } else {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        ForEach(coordinator.turns) { turn in
                            turnRow(turn)
                                .id(turn.id)
                        }
                        if !coordinator.liveUnstableAsr.isEmpty {
                            Text(coordinator.liveUnstableAsr)
                                .font(.system(size: 14))
                                .italic()
                                .foregroundStyle(palette.dimInk)
                                .padding(.horizontal, 16)
                                .id("unstable_asr_tail")
                        }
                    }
                    .padding(.vertical, 12)
                }
            }
            .onChange(of: coordinator.turns.count) { _, _ in
                if let lastId = coordinator.turns.last?.id {
                    withAnimation(.easeOut(duration: 0.2)) {
                        proxy.scrollTo(lastId, anchor: .bottom)
                    }
                }
            }
        }
        .accessibilityIdentifier("live_transcript_stream")
    }

    private func turnRow(_ turn: ConversationTurn) -> some View {
        let spkColor = turn.isReplyAloud ? palette.replyAloud : palette.color(forSpeaker: turn.speakerId)
        let spkName = turn.isReplyAloud
            ? "You (Reply Aloud)"
            : (coordinator.speakers[turn.speakerId]?.displayName() ?? (turn.speakerLabel.isEmpty ? "Speaker \(turn.speakerId + 1)" : turn.speakerLabel))
        let clockStr = turn.hasDirection
            ? ClockDirection.formatClockHours(azimuthDeg: turn.azimuthDeg, altAzimuthDeg: turn.altAzimuthDeg, headingDeg: coordinator.headingDeg)
            : ""

        return VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Circle()
                    .fill(spkColor)
                    .frame(width: 8, height: 8)
                Text(spkName)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(spkColor)
                if !clockStr.isEmpty {
                    Text("· \(clockStr)")
                        .font(.system(size: 12))
                        .foregroundStyle(palette.dimInk)
                }
                if turn.isVoiceCloned {
                    Image(systemName: "waveform.badge.mic")
                        .font(.system(size: 11))
                        .foregroundStyle(palette.speaking)
                }
                Spacer()
                if !turn.stage.label.isEmpty {
                    Text(turn.stage.label)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(palette.dimInk)
                }
            }

            if !turn.translatedText.isEmpty {
                WordHighlightText(
                    translatedText: turn.translatedText,
                    wordSpans: turn.wordSpans,
                    activeWordIndex: turn.activeWordIndex,
                    spokenWordCount: turn.spokenWordCount,
                    highlightEnabled: coordinator.settings.audioLockedWordHighlight,
                    speakerColor: spkColor,
                    palette: palette,
                    isPlayingOrWaiting: turn.stage == .playing || turn.stage == .waitingTurn,
                    fontSize: coordinator.settings.largeText ? 22 : 18
                )
            } else {
                Text("Translating…")
                    .font(.system(size: 16, design: .serif))
                    .italic()
                    .foregroundStyle(palette.dimInk)
            }

            if coordinator.settings.showOriginalWords && !turn.sourceCommitted.isEmpty {
                Text(turn.sourceCommitted)
                    .font(.system(size: coordinator.settings.largeText ? 15 : 13))
                    .foregroundStyle(palette.dimInk)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(palette.surface)
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .padding(.horizontal, 14)
    }

    private var bottomActionBar: some View {
        HStack(spacing: 12) {
            Button {
                showReplySheet = true
            } label: {
                Label("Reply Aloud", systemImage: "bubble.left.and.text.bubble.right.fill")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(palette.primaryInk)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 13)
                    .background(palette.raisedControl)
                    .clipShape(Capsule())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("reply_aloud_button")

            Spacer()

            Button {
                coordinator.toggleListening()
            } label: {
                Label(
                    coordinator.isListening ? "Pause" : "Play",
                    systemImage: coordinator.isListening ? "pause.fill" : "play.fill"
                )
                .font(.system(size: 16, weight: .bold))
                .foregroundStyle(palette.background)
                .padding(.horizontal, 26)
                .padding(.vertical, 13)
                .background(coordinator.isListening ? palette.bargeIn : palette.listening)
                .clipShape(Capsule())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(coordinator.isListening ? "Pause listening" : "Start listening")
            .accessibilityIdentifier("toggle_listening_button")
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    private var replyAloudSheet: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 14) {
                Text("Type what you want to say in \(LanguageOption.byCode(coordinator.settings.targetLang).displayName). LibreTrans will translate and speak it aloud.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)

                TextField("Type your reply…", text: $replyDraft, axis: .vertical)
                    .textFieldStyle(.roundedBorder)
                    .lineLimit(3...6)

                Button {
                    let msg = replyDraft
                    replyDraft = ""
                    showReplySheet = false
                    coordinator.submitReplyAloud(text: msg)
                } label: {
                    Label("Speak Translation Aloud", systemImage: "speaker.wave.2.fill")
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                }
                .buttonStyle(.borderedProminent)
                .disabled(replyDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                Spacer()
            }
            .padding()
            .navigationTitle("Reply Aloud")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { showReplySheet = false }
                }
            }
        }
        .presentationDetents([.medium])
    }

    private func speakerEditSheet(speakerId: Int) -> some View {
        NavigationStack {
            Form {
                Section("Speaker Name") {
                    TextField("Speaker \(speakerId + 1)", text: $renameDraft)
                }
                Section("Actions") {
                    Button(coordinator.focusedSpeakerId == speakerId ? "Clear Focus" : "Focus This Speaker") {
                        coordinator.toggleFocusSpeaker(speakerId)
                        renamingSpeakerId = nil
                    }
                    Button("Forget Speaker", role: .destructive) {
                        _ = coordinator.forgetSpeaker(speakerId)
                        renamingSpeakerId = nil
                    }
                }
            }
            .navigationTitle("Speaker \(speakerId + 1)")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { renamingSpeakerId = nil }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        coordinator.renameSpeaker(speakerId, to: renameDraft)
                        renamingSpeakerId = nil
                    }
                }
            }
        }
        .presentationDetents([.medium])
    }
}
