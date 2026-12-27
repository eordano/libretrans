import Foundation
import Combine

@MainActor
public final class InterpreterCoordinator: ObservableObject {
    public static let maxStoredTurns = 80
    public static let maxVoiceRefSamples = 16_000 * 6
    public static let maxCachedVoiceRefs = 16

    @Published public var settings: InterpreterSettings
    @Published public var acousticState: AcousticState = .idle
    @Published public var isListening: Bool = false
    @Published public var hasMicPermission: Bool = false
    @Published public var turns: [ConversationTurn] = []
    @Published public var speakers: [Int: SpeakerProfile] = [:]
    @Published public var mergePrompts: [SpeakerMergePrompt] = []
    @Published public var focusedSpeakerId: Int? = nil
    @Published public var headingDeg: Float = 0
    @Published public var rmsLevel: Float = 0
    @Published public var liveUnstableAsr: String = ""
    @Published public var routeStatus: BluetoothRouteStatus = BluetoothRouteStatus()
    @Published public var telemetry: PipelineTelemetry = PipelineTelemetry()
    @Published public var connectionHealth: ConnectionHealth = ConnectionHealth()
    @Published public var statusBannerMessage: String? = nil

    public let nativeBridge: NativeSessionBridge
    public let onlineClient: OnlineSpeachesClient
    public let offlineEngine: OfflineEngineRunning
    private let audioEngine: AudioEngineControlling
    private let headTracker: HeadTrackingControlling
    private let settingsStore: SettingsStore

    private var isForeground: Bool = true
    private var globalEpoch: UInt64 = 1
    private var trackEpochs: [Int: UInt64] = [:]
    private let epochMirrorLock = NSLock()
    private var epochMirror: [Int: UInt64] = [:]
    private var activeTrackTasks: [Int: Task<Void, Never>] = [:]
    private var activePipelinesCount: Int = 0
    private var activePlaybackTrackIds: Set<Int> = []
    private var activeTurnIdByTrack: [Int: String] = [:]
    private var speakerVoiceRefs: [Int: [Float]] = [:]
    private var speakerVoiceRefOrder: [Int] = []
    private var enrolledVoiceNames: [Int: String] = [:]
    private var enrollingSpeakerIds: Set<Int> = []

    public init(
        nativeBridge: NativeSessionBridge = NativeSessionBridge(),
        onlineClient: OnlineSpeachesClient = OnlineSpeachesClient(),
        offlineEngine: OfflineEngineRunning = OfflineAppleEngine(),
        audioEngine: AudioEngineControlling? = nil,
        headTracker: HeadTrackingControlling? = nil,
        settingsStore: SettingsStore = SettingsStore()
    ) {
        self.nativeBridge = nativeBridge
        self.onlineClient = onlineClient
        self.offlineEngine = offlineEngine
        self.audioEngine = audioEngine ?? AudioEngineManager(nativeBridge: nativeBridge)
        self.headTracker = headTracker ?? HeadTrackingManager()
        self.settingsStore = settingsStore
        let loaded = settingsStore.load()
        self.settings = loaded
        self.hasMicPermission = self.audioEngine.hasMicPermission()

        applyNativeSettings(loaded)
        wireAudioCallbacks()
        wireHeadTrackingCallbacks()
    }

    private func applyNativeSettings(_ s: InterpreterSettings) {
        nativeBridge.setSpatialConfig(policy: s.spatialMixPolicy, spatialBypass: !s.spatialAudioEnabled)
        nativeBridge.configureChunker(minWords: s.clauseMinWords, sentenceOnly: s.sentenceOnlyClauseFlush)
        audioEngine.configure(settings: s)
    }

    private func wireAudioCallbacks() {
        audioEngine.onRmsLevel = { [weak self] rms in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.rmsLevel = rms
            }
        }
        audioEngine.onSpeechStarted = { [weak self] in
            Task { @MainActor [weak self] in
                self?.handleSpeechStartedBargeIn()
            }
        }
        audioEngine.onUtteranceCaptured = { [weak self] frame in
            Task { @MainActor [weak self] in
                self?.handleCapturedUtterance(frame)
            }
        }
        audioEngine.onPlaybackSnapshots = { [weak self] snapshots, hasActive in
            Task { @MainActor [weak self] in
                self?.applyPlaybackSnapshots(snapshots, hasActive: hasActive)
            }
        }
        audioEngine.onRouteStatusChanged = { [weak self] route in
            Task { @MainActor [weak self] in
                self?.routeStatus = route
            }
        }
        audioEngine.onInterruptionChanged = { [weak self] interrupted in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if interrupted {
                    self.activePlaybackTrackIds.removeAll()
                    self.recomputeAcousticState()
                }
            }
        }
    }

    private func wireHeadTrackingCallbacks() {
        headTracker.onHeadingChanged = { [weak self] deg in
            Task { @MainActor [weak self] in
                self?.headingDeg = deg
            }
        }
    }

    public func updateSettings(_ mutate: (inout InterpreterSettings) -> Void) {
        var next = settings
        mutate(&next)
        if next.heardLanguages.isEmpty {
            next.heardLanguages = [next.sourceLang]
        }
        if next.heardLanguages.count == 1, let single = next.heardLanguages.first {
            next.sourceLang = single
        } else if next.heardLanguages.count > 1 {
            next.sourceLang = "auto"
        }
        settings = next
        settingsStore.save(next)
        applyNativeSettings(next)
        updateHeadTrackingGate()
    }

    public func completeInitialSetup() {
        updateSettings { $0.hasCompletedSetup = true }
    }

    public func requestPermissionsAndStart() async {
        let granted = await audioEngine.requestMicPermission()
        hasMicPermission = granted
        if granted && !isListening {
            toggleListening()
        }
    }

    public func toggleListening() {
        if isListening {
            stopListening()
        } else {
            startListening()
        }
    }

    public func startListening() {
        guard !isListening else { return }
        if !audioEngine.hasMicPermission() {
            Task { await requestPermissionsAndStart() }
            return
        }
        hasMicPermission = true
        do {
            try audioEngine.startListening()
            isListening = true
            statusBannerMessage = nil
            recomputeAcousticState()
            updateHeadTrackingGate()
            if settings.runtimeMode == .onlineSpeaches {
                let url = settings.serverUrl
                let key = settings.apiKey
                Task.detached(priority: .utility) { [onlineClient] in
                    await onlineClient.warmUp(serverUrl: url, apiKey: key)
                }
            }
        } catch {
            isListening = false
            statusBannerMessage = "Microphone could not start: \(error.localizedDescription)"
            recomputeAcousticState()
        }
    }

    public func stopListening() {
        isListening = false
        audioEngine.stopListening()
        headTracker.stop()
        cancelAllActivePipelines()
        _ = nativeBridge.bargeIn(trackId: nil)
        activePlaybackTrackIds.removeAll()
        liveUnstableAsr = ""
        rmsLevel = 0
        recomputeAcousticState()
    }

    public func handleScenePhase(isForeground foreground: Bool) {
        isForeground = foreground
        updateHeadTrackingGate()
    }

    public func handleMemoryWarning() {
        if turns.count > 20 {
            turns = Array(turns.suffix(20))
        }
        speakerVoiceRefs.removeAll()
        speakerVoiceRefOrder.removeAll()
        enrollingSpeakerIds.removeAll()
    }

    public func recenterTwelveOClock() {
        headTracker.recenterTwelveOClock()
    }

    public func testServerConnection() async {
        connectionHealth = ConnectionHealth(checking: true)
        let result = await onlineClient.probeHealth(serverUrl: settings.serverUrl, apiKey: settings.apiKey)
        connectionHealth = result
    }

    public func toggleFocusSpeaker(_ speakerId: Int) {
        if focusedSpeakerId == speakerId {
            focusedSpeakerId = nil
            nativeBridge.setFocusTrack(nil)
            return
        }
        guard speakers[speakerId] != nil else {
            focusedSpeakerId = nil
            nativeBridge.setFocusTrack(nil)
            return
        }
        if nativeBridge.setFocusTrack(speakerId) {
            focusedSpeakerId = speakerId
        }
    }

    public func renameSpeaker(_ speakerId: Int, to rawName: String) {
        guard var spk = speakers[speakerId] else { return }
        let trimmed = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
        spk.customName = trimmed.isEmpty ? nil : trimmed
        speakers[speakerId] = spk
        let newLabel = spk.displayName()
        for i in turns.indices where turns[i].speakerId == speakerId {
            turns[i].speakerLabel = newLabel
        }
    }

    @discardableResult
    public func mergeSpeakers(from fromId: Int, into intoId: Int) -> Bool {
        guard fromId != intoId else { return false }
        guard nativeBridge.mergeSpeakers(from: fromId, into: intoId) else { return false }

        cancelTrackPipeline(fromId)
        speakers.removeValue(forKey: fromId)
        speakerVoiceRefs.removeValue(forKey: fromId)
        speakerVoiceRefOrder.removeAll { $0 == fromId }
        enrolledVoiceNames.removeValue(forKey: fromId)
        activePlaybackTrackIds.remove(fromId)
        activeTurnIdByTrack.removeValue(forKey: fromId)

        if focusedSpeakerId == fromId {
            if speakers[intoId] != nil {
                focusedSpeakerId = intoId
                nativeBridge.setFocusTrack(intoId)
            } else {
                focusedSpeakerId = nil
                nativeBridge.setFocusTrack(nil)
            }
        }

        let targetLabel = speakers[intoId]?.displayName() ?? "Speaker \(intoId + 1)"
        for i in turns.indices where turns[i].speakerId == fromId {
            turns[i].speakerId = intoId
            turns[i].speakerLabel = targetLabel
        }
        mergePrompts.removeAll { $0.candidateSpeakerId == fromId || $0.existingSpeakerId == fromId }
        recomputeAcousticState()
        return true
    }

    @discardableResult
    public func forgetSpeaker(_ speakerId: Int) -> Bool {
        guard nativeBridge.forgetSpeaker(speakerId) else { return false }
        cancelTrackPipeline(speakerId)
        speakers.removeValue(forKey: speakerId)
        speakerVoiceRefs.removeValue(forKey: speakerId)
        speakerVoiceRefOrder.removeAll { $0 == speakerId }
        enrolledVoiceNames.removeValue(forKey: speakerId)
        activePlaybackTrackIds.remove(speakerId)
        activeTurnIdByTrack.removeValue(forKey: speakerId)
        if focusedSpeakerId == speakerId {
            focusedSpeakerId = nil
            nativeBridge.setFocusTrack(nil)
        }
        mergePrompts.removeAll { $0.candidateSpeakerId == speakerId || $0.existingSpeakerId == speakerId }
        recomputeAcousticState()
        return true
    }

    public func resetSpeakers() {
        cancelAllActivePipelines()
        nativeBridge.resetSpeakers()
        speakers.removeAll()
        mergePrompts.removeAll()
        focusedSpeakerId = nil
        speakerVoiceRefs.removeAll()
        speakerVoiceRefOrder.removeAll()
        enrolledVoiceNames.removeAll()
        enrollingSpeakerIds.removeAll()
        activePlaybackTrackIds.removeAll()
        activeTurnIdByTrack.removeAll()
        recomputeAcousticState()
    }

    public func dismissMergePrompt(candidateId: Int, existingId: Int) {
        mergePrompts.removeAll { $0.candidateSpeakerId == candidateId && $0.existingSpeakerId == existingId }
    }

    public func clearAllMergePrompts() {
        mergePrompts.removeAll()
    }

    public func triggerGlobalBargeIn() -> UInt64 {
        cancelAllActivePipelines()
        let newEp = nativeBridge.bargeIn(trackId: nil)
        globalEpoch = max(globalEpoch + 1, newEp)
        for key in trackEpochs.keys {
            trackEpochs[key] = globalEpoch
        }
        syncEpochMirror()
        activePlaybackTrackIds.removeAll()
        audioEngine.pausePlaybackImmediate()
        recomputeAcousticState()
        return globalEpoch
    }

    public func submitReplyAloud(text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        let replySrc = settings.targetLang
        let replyTgt = settings.heardLanguages.first ?? (settings.sourceLang == "auto" ? "de" : settings.sourceLang)
        let turnId = UUID().uuidString
        let turn = ConversationTurn(
            id: turnId,
            sourceLang: replySrc,
            targetLang: replyTgt,
            sourceCommitted: trimmed,
            translatedText: "",
            isReplyAloud: true,
            engineMode: settings.runtimeMode,
            speakerId: -1,
            speakerLabel: "You",
            hasDirection: false,
            stage: .translating
        )
        appendBoundedTurn(turn)
        acousticState = .replyAloud
        activePipelinesCount += 1

        let currentSettings = settings
        let trackId = 15
        let ep = nextEpoch(for: trackId)

        let task = Task { [weak self] in
            guard let self else { return }
            defer {
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.activePipelinesCount = max(0, self.activePipelinesCount - 1)
                    self.recomputeAcousticState()
                }
            }

            if currentSettings.runtimeMode == .onlineSpeaches,
               let res = await self.onlineClient.synthesizeReplyAloud(
                   text: trimmed,
                   srcLang: replySrc,
                   tgtLang: replyTgt,
                   settings: currentSettings,
                   trackId: trackId
               )
            {
                await MainActor.run {
                    self.updateTurn(id: turnId) { t in
                        t.translatedText = res.translated
                        t.stage = res.pcm24k.isEmpty ? .done : .playing
                    }
                    if !res.pcm24k.isEmpty {
                        self.activeTurnIdByTrack[trackId] = turnId
                        _ = self.nativeBridge.pushTrackPcm24k(
                            trackId: trackId,
                            epoch: ep,
                            pcm24k: res.pcm24k,
                            azimuthDeg: 0,
                            uncertaintyDeg: 18
                        )
                        self.audioEngine.wakePlaybackIfNeeded()
                    }
                }
            } else {
                let pcm = await self.offlineEngine.synthesizeSpeech24k(
                    text: trimmed,
                    langCode: replyTgt,
                    speechRate: currentSettings.speechRate
                )
                await MainActor.run {
                    self.updateTurn(id: turnId) { t in
                        t.translatedText = trimmed
                        t.stage = pcm.isEmpty ? .done : .playing
                    }
                    if !pcm.isEmpty {
                        self.activeTurnIdByTrack[trackId] = turnId
                        _ = self.nativeBridge.pushTrackPcm24k(
                            trackId: trackId,
                            epoch: ep,
                            pcm24k: pcm,
                            azimuthDeg: 0,
                            uncertaintyDeg: 18
                        )
                        self.audioEngine.wakePlaybackIfNeeded()
                    }
                }
            }
        }
        activeTrackTasks[trackId]?.cancel()
        activeTrackTasks[trackId] = task
    }

    public func injectSyntheticUtteranceForTest(_ pcm16k: [Float], embedding: [Float]? = nil) {
        let clamped = pcm16k.count > AudioEngineManager.maxUtteranceSamples
            ? Array(pcm16k.prefix(AudioEngineManager.maxUtteranceSamples))
            : pcm16k
        let emb = embedding ?? WavCodec.extractSimpleSpectralEmbedding(clamped)
        let assign = nativeBridge.assignSpeaker(embedding: emb, pcm16k: clamped)
        upsertSpeakerProfile(from: assign)
        cacheVoiceRefBounded(speakerId: assign.speakerId, pcm16k: clamped)
        let turn = ConversationTurn(
            sourceLang: settings.sourceLang,
            targetLang: settings.targetLang,
            sourceCommitted: "Synthetic turn",
            translatedText: "Synthetic translation",
            speakerId: assign.speakerId,
            speakerLabel: speakers[assign.speakerId]?.displayName() ?? "Speaker \(assign.speakerId + 1)",
            seatLabel: assign.seatLabel,
            azimuthDeg: assign.azimuthDeg,
            hasDirection: assign.hasDirection,
            uncertaintyDeg: assign.uncertaintyDeg,
            altAzimuthDeg: assign.altAzimuthDeg,
            stage: .done
        )
        appendBoundedTurn(turn)
        recomputeAcousticState()
    }

    private func handleSpeechStartedBargeIn() {
        guard isListening else { return }
        guard settings.bargeInSensitivity != .off else { return }
        if !activePlaybackTrackIds.isEmpty {
            acousticState = .bargeIn
            let newEp = nativeBridge.bargeIn(trackId: nil)
            globalEpoch = max(globalEpoch + 1, newEp)
            for key in trackEpochs.keys {
                trackEpochs[key] = globalEpoch
            }
            syncEpochMirror()
            onlineClient.cancelAllCalls()
            activePlaybackTrackIds.removeAll()
            audioEngine.pausePlaybackImmediate()
            for idx in turns.indices where turns[idx].stage == .playing || turns[idx].stage == .waitingTurn {
                turns[idx].stage = .done
            }
        }
        recomputeAcousticState()
    }

    private func handleCapturedUtterance(_ frame: AudioUtteranceFrame) {
        guard isListening else { return }
        let boundedPcm = frame.pcm16k.count > AudioEngineManager.maxUtteranceSamples
            ? Array(frame.pcm16k.prefix(AudioEngineManager.maxUtteranceSamples))
            : frame.pcm16k
        let agcPcm = nativeBridge.applyAgc(pcm16k: boundedPcm, speechActive: true)

        let shouldTrySeparation = settings.overlapSeparationEnabled
            && settings.runtimeMode == .onlineSpeaches
            && frame.durationMs >= 1_200
            && speakers.count >= 2

        if shouldTrySeparation {
            let currentSettings = settings
            activePipelinesCount += 1
            recomputeAcousticState()
            Task { [weak self] in
                guard let self else { return }
                let sep = await self.onlineClient.separateOverlappingSpeech(
                    mixture16k: agcPcm,
                    settings: currentSettings
                )
                await MainActor.run {
                    self.activePipelinesCount = max(0, self.activePipelinesCount - 1)
                    if let sep, sep.stems16k.count >= 2 {
                        for stem in sep.stems16k.prefix(3) {
                            self.dispatchSingleStem(pcm16k: stem, durationMs: frame.durationMs)
                        }
                    } else {
                        self.dispatchSingleStem(pcm16k: agcPcm, durationMs: frame.durationMs)
                    }
                    self.recomputeAcousticState()
                }
            }
        } else {
            dispatchSingleStem(pcm16k: agcPcm, durationMs: frame.durationMs)
        }
    }

    private func dispatchSingleStem(pcm16k: [Float], durationMs: Int64) {
        let embedding = WavCodec.extractSimpleSpectralEmbedding(pcm16k)
        let assign = nativeBridge.assignSpeaker(embedding: embedding, pcm16k: pcm16k)
        upsertSpeakerProfile(from: assign)
        cacheVoiceRefBounded(speakerId: assign.speakerId, pcm16k: pcm16k)
        maybeEnrollVoiceProfile(speakerId: assign.speakerId)

        let trackId = assign.speakerId
        let epoch = nextEpoch(for: trackId)
        let turnId = UUID().uuidString
        let speakerName = speakers[trackId]?.displayName() ?? "Speaker \(trackId + 1)"

        let placeholder = ConversationTurn(
            id: turnId,
            sourceLang: settings.sourceLang,
            targetLang: settings.targetLang,
            sourceCommitted: "",
            translatedText: "",
            engineMode: settings.runtimeMode,
            speakerId: trackId,
            speakerLabel: speakerName,
            seatLabel: assign.seatLabel,
            azimuthDeg: assign.azimuthDeg,
            hasDirection: assign.hasDirection,
            uncertaintyDeg: assign.uncertaintyDeg,
            altAzimuthDeg: assign.altAzimuthDeg,
            capturedHeadingDeg: headingDeg,
            isVoiceCloned: enrolledVoiceNames[trackId] != nil,
            stage: .translating
        )
        appendBoundedTurn(placeholder)
        activeTurnIdByTrack[trackId] = turnId

        let currentSettings = settings
        let voiceOverride = currentSettings.voiceCloningEnabled ? enrolledVoiceNames[trackId] : nil
        let azimuth = assign.azimuthDeg
        let uncertainty = assign.uncertaintyDeg

        cancelTrackPipeline(trackId)
        activePipelinesCount += 1
        recomputeAcousticState()

        let task = Task { [weak self] in
            guard let self else { return }
            defer {
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.activePipelinesCount = max(0, self.activePipelinesCount - 1)
                    self.recomputeAcousticState()
                }
            }

            let isCancelledCheck: @Sendable () -> Bool = { [weak self] in
                guard let self else { return true }
                return Task.isCancelled || self.isEpochStaleNonisolated(trackId: trackId, epoch: epoch)
            }

            let result: EngineTurnResult
            if currentSettings.runtimeMode == .onlineSpeaches {
                let callbacks = OnlineTurnCallbacks(
                    onTranscriptReady: { [weak self] text, _ in
                        Task { @MainActor [weak self] in
                            guard let self, self.trackEpochs[trackId] == epoch else { return }
                            self.updateTurn(id: turnId) { t in
                                t.sourceCommitted = text
                            }
                        }
                    },
                    onTranslationDelta: { [weak self] partial in
                        Task { @MainActor [weak self] in
                            guard let self, self.trackEpochs[trackId] == epoch else { return }
                            self.updateTurn(id: turnId) { t in
                                t.translatedText = partial
                            }
                        }
                    },
                    onPcm24kChunk: { [weak self] pcm16Bytes, _ in
                        guard let self else { return }
                        let floats = WavCodec.pcm16LeBytesToFloat(pcm16Bytes)
                        guard !floats.isEmpty else { return }
                        if self.nativeBridge.pushTrackPcm24k(
                            trackId: trackId,
                            epoch: epoch,
                            pcm24k: floats,
                            azimuthDeg: azimuth,
                            uncertaintyDeg: uncertainty
                        ) {
                            self.audioEngine.wakePlaybackIfNeeded()
                        }
                    },
                    onWordSpansUpdated: { [weak self] spans in
                        Task { @MainActor [weak self] in
                            guard let self, self.trackEpochs[trackId] == epoch else { return }
                            self.updateTurn(id: turnId) { t in
                                t.wordSpans = spans
                            }
                        }
                    },
                    isEpochCancelled: isCancelledCheck
                )
                let onlineRes = await self.onlineClient.translateTurnStreaming(
                    pcm16kSpeech: pcm16k,
                    srcLang: currentSettings.sourceLang,
                    tgtLang: currentSettings.targetLang,
                    settings: currentSettings,
                    nativeBridge: self.nativeBridge,
                    vadMs: 18,
                    thermal: self.currentThermalLevel(),
                    epoch: epoch,
                    callbacks: callbacks,
                    trackId: trackId,
                    voiceOverride: voiceOverride,
                    activeSpeechMs: durationMs
                )
                if !onlineRes.ok && currentSettings.autoOfflineFallback && !Task.isCancelled {
                    result = await self.offlineEngine.translateTurnOffline(
                        pcm16kSpeech: pcm16k,
                        srcLang: currentSettings.sourceLang,
                        tgtLang: currentSettings.targetLang,
                        settings: currentSettings,
                        nativeBridge: self.nativeBridge,
                        epoch: epoch,
                        onTranscriptReady: { [weak self] text in
                            Task { @MainActor [weak self] in
                                self?.updateTurn(id: turnId) { $0.sourceCommitted = text }
                            }
                        },
                        onPcm24kReady: { [weak self] floats in
                            guard let self else { return }
                            if self.nativeBridge.pushTrackPcm24k(
                                trackId: trackId,
                                epoch: epoch,
                                pcm24k: floats,
                                azimuthDeg: azimuth,
                                uncertaintyDeg: uncertainty
                            ) {
                                self.audioEngine.wakePlaybackIfNeeded()
                            }
                        }
                    )
                } else {
                    result = onlineRes
                }
            } else {
                result = await self.offlineEngine.translateTurnOffline(
                    pcm16kSpeech: pcm16k,
                    srcLang: currentSettings.sourceLang,
                    tgtLang: currentSettings.targetLang,
                    settings: currentSettings,
                    nativeBridge: self.nativeBridge,
                    epoch: epoch,
                    onTranscriptReady: { [weak self] text in
                        Task { @MainActor [weak self] in
                            self?.updateTurn(id: turnId) { $0.sourceCommitted = text }
                        }
                    },
                    onPcm24kReady: { [weak self] floats in
                        guard let self else { return }
                        if self.nativeBridge.pushTrackPcm24k(
                            trackId: trackId,
                            epoch: epoch,
                            pcm24k: floats,
                            azimuthDeg: azimuth,
                            uncertaintyDeg: uncertainty
                        ) {
                            self.audioEngine.wakePlaybackIfNeeded()
                        }
                    }
                )
            }

            await MainActor.run {
                guard self.trackEpochs[trackId] == epoch else { return }
                self.telemetry = result.telemetry
                if result.bailedBackchannel || (!result.ok && result.sourceTranscript.isEmpty) {
                    self.turns.removeAll { $0.id == turnId }
                    if let err = result.error {
                        self.statusBannerMessage = err
                    }
                } else {
                    self.statusBannerMessage = result.error
                    self.updateTurn(id: turnId) { t in
                        t.sourceCommitted = result.sourceTranscript
                        t.translatedText = result.translatedText
                        t.wordSpans = result.wordSpans
                        t.ttfaMs = result.telemetry.ttfaMs
                        t.engineMode = result.telemetry.modeUsed
                        t.stage = self.activePlaybackTrackIds.contains(trackId) ? .playing : .done
                    }
                }
            }
        }
        activeTrackTasks[trackId] = task
    }

    private func upsertSpeakerProfile(from assign: SpeakerAssignmentResult) {
        let nowMs = Int64(Date().timeIntervalSince1970 * 1000)
        var profile = speakers[assign.speakerId] ?? SpeakerProfile(id: assign.speakerId)
        profile.azimuthDeg = assign.hasDirection ? assign.azimuthDeg : nil
        profile.uncertaintyDeg = assign.uncertaintyDeg
        profile.altAzimuthDeg = assign.altAzimuthDeg
        profile.seatLabel = assign.seatLabel
        profile.lastHeardMs = nowMs
        profile.isTalking = true
        profile.isVoiceCloned = enrolledVoiceNames[assign.speakerId] != nil
        speakers[assign.speakerId] = profile

        if assign.isNew, assign.possibleMatchSpeakerId >= 0, speakers[assign.possibleMatchSpeakerId] != nil {
            let prompt = SpeakerMergePrompt(
                candidateSpeakerId: assign.speakerId,
                existingSpeakerId: assign.possibleMatchSpeakerId,
                similarity: assign.possibleMatchSimilarity,
                createdAtMs: nowMs
            )
            if !mergePrompts.contains(where: { $0.id == prompt.id }) {
                mergePrompts.append(prompt)
            }
        }
    }

    private func cacheVoiceRefBounded(speakerId: Int, pcm16k: [Float]) {
        var existing = speakerVoiceRefs[speakerId] ?? []
        existing.append(contentsOf: pcm16k)
        if existing.count > Self.maxVoiceRefSamples {
            existing = Array(existing.suffix(Self.maxVoiceRefSamples))
        }
        speakerVoiceRefs[speakerId] = existing
        speakerVoiceRefOrder.removeAll { $0 == speakerId }
        speakerVoiceRefOrder.append(speakerId)
        while speakerVoiceRefOrder.count > Self.maxCachedVoiceRefs {
            let evicted = speakerVoiceRefOrder.removeFirst()
            speakerVoiceRefs.removeValue(forKey: evicted)
        }
    }

    private func maybeEnrollVoiceProfile(speakerId: Int) {
        guard settings.runtimeMode == .onlineSpeaches,
              settings.voiceCloningEnabled,
              enrolledVoiceNames[speakerId] == nil,
              !enrollingSpeakerIds.contains(speakerId),
              let clip = speakerVoiceRefs[speakerId],
              clip.count >= 16_000 * 3
        else { return }

        enrollingSpeakerIds.insert(speakerId)
        let profileName = "lt_ios_spk_\(speakerId)"
        let url = settings.serverUrl
        let key = settings.apiKey
        Task { [weak self] in
            guard let self else { return }
            let ok = await self.onlineClient.enrollVoiceProfile(
                serverUrl: url,
                apiKey: key,
                profileName: profileName,
                pcm16kSpeech: clip
            )
            await MainActor.run {
                self.enrollingSpeakerIds.remove(speakerId)
                if ok {
                    self.enrolledVoiceNames[speakerId] = profileName
                    if var spk = self.speakers[speakerId] {
                        spk.isVoiceCloned = true
                        self.speakers[speakerId] = spk
                    }
                }
            }
        }
    }

    private func applyPlaybackSnapshots(_ snapshots: [TrackPlaybackSnapshot], hasActive: Bool) {
        var playingIds = Set<Int>()
        for snap in snapshots {
            if snap.active {
                playingIds.insert(snap.trackId)
            }
            if var spk = speakers[snap.trackId] {
                spk.isVoicePlaying = snap.active && !snap.waitingForTurn
                spk.isTalking = false
                speakers[snap.trackId] = spk
            }
            if let turnId = activeTurnIdByTrack[snap.trackId] {
                updateTurn(id: turnId) { turn in
                    if snap.waitingForTurn {
                        turn.stage = .waitingTurn
                    } else if snap.active {
                        turn.stage = .playing
                        if !turn.wordSpans.isEmpty {
                            let idx = turn.wordSpans.lastIndex { $0.startMs <= snap.playedMs } ?? -1
                            turn.activeWordIndex = idx
                            turn.spokenWordCount = max(turn.spokenWordCount, idx + 1)
                        }
                    } else if turn.stage == .playing || turn.stage == .waitingTurn {
                        turn.stage = .done
                        turn.activeWordIndex = -1
                        turn.spokenWordCount = turn.wordSpans.count
                    }
                }
            }
        }

        if !hasActive {
            for key in speakers.keys {
                speakers[key]?.isVoicePlaying = false
                speakers[key]?.isTalking = false
            }
            for idx in turns.indices where turns[idx].stage == .playing || turns[idx].stage == .waitingTurn {
                turns[idx].stage = .done
                turns[idx].activeWordIndex = -1
                turns[idx].spokenWordCount = turns[idx].wordSpans.count
            }
        }
        activePlaybackTrackIds = hasActive ? playingIds : []
        recomputeAcousticState()
    }

    private func appendBoundedTurn(_ turn: ConversationTurn) {
        turns.append(turn)
        if turns.count > Self.maxStoredTurns {
            turns.removeFirst(turns.count - Self.maxStoredTurns)
        }
    }

    private func updateTurn(id: String, mutate: (inout ConversationTurn) -> Void) {
        guard let idx = turns.lastIndex(where: { $0.id == id }) else { return }
        mutate(&turns[idx])
    }

    private func nextEpoch(for trackId: Int) -> UInt64 {
        globalEpoch += 1
        trackEpochs[trackId] = globalEpoch
        syncEpochMirror()
        return globalEpoch
    }

    private func syncEpochMirror() {
        let snapshot = trackEpochs
        epochMirrorLock.lock()
        epochMirror = snapshot
        epochMirrorLock.unlock()
    }

    nonisolated private func isEpochStaleNonisolated(trackId: Int, epoch: UInt64) -> Bool {
        epochMirrorLock.lock()
        let current = epochMirror[trackId] ?? 0
        epochMirrorLock.unlock()
        return epoch < current
    }

    private func cancelTrackPipeline(_ trackId: Int) {
        activeTrackTasks.removeValue(forKey: trackId)?.cancel()
        onlineClient.cancelTrackCalls(trackId: trackId)
    }

    private func cancelAllActivePipelines() {
        for task in activeTrackTasks.values {
            task.cancel()
        }
        activeTrackTasks.removeAll()
        onlineClient.cancelAllCalls()
        activePipelinesCount = 0
    }

    private func updateHeadTrackingGate() {
        headTracker.updateActiveState(
            foreground: isForeground,
            listening: isListening,
            enabled: settings.motionTrackingEnabled
        )
    }

    public func recomputeAcousticState() {
        if !activePlaybackTrackIds.isEmpty {
            acousticState = .speaking
        } else if activePipelinesCount > 0 {
            acousticState = .translating
        } else if isListening {
            acousticState = .listening
        } else {
            acousticState = .idle
        }
    }

    private func currentThermalLevel() -> ThermalLevel {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return .nominal
        case .fair: return .fair
        case .serious: return .serious
        case .critical: return .critical
        @unknown default: return .nominal
        }
    }
}
