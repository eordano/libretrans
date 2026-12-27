import Foundation

public struct AudioUtteranceFrame: Sendable {
    public let pcm16k: [Float]
    public let durationMs: Int64
    public let peakRms: Float

    public init(pcm16k: [Float], durationMs: Int64, peakRms: Float) {
        self.pcm16k = pcm16k
        self.durationMs = durationMs
        self.peakRms = peakRms
    }
}

public final class AudioRingBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Float]
    private var readIndex: Int = 0
    private var writeIndex: Int = 0
    private var count: Int = 0
    public let capacity: Int

    public init(capacity: Int = 48_000) {
        let cap = max(1024, capacity)
        self.capacity = cap
        self.storage = [Float](repeating: 0, count: cap)
    }

    public func write(_ samples: [Float]) {
        guard !samples.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }
        for s in samples {
            let clean = s.isFinite ? s : 0
            storage[writeIndex] = clean
            writeIndex = (writeIndex + 1) % capacity
            if count == capacity {
                readIndex = (readIndex + 1) % capacity
            } else {
                count += 1
            }
        }
    }

    public func drain(maxSamples: Int = Int.max) -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        let toRead = min(count, max(0, maxSamples))
        guard toRead > 0 else { return [] }
        var out = [Float](repeating: 0, count: toRead)
        for i in 0..<toRead {
            out[i] = storage[readIndex]
            readIndex = (readIndex + 1) % capacity
        }
        count -= toRead
        return out
    }

    public func clear() {
        lock.lock()
        defer { lock.unlock() }
        readIndex = 0
        writeIndex = 0
        count = 0
    }

    public var availableSamples: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }
}

public protocol AudioEngineControlling: AnyObject {
    var onRmsLevel: ((Float) -> Void)? { get set }
    var onSpeechStarted: (() -> Void)? { get set }
    var onUtteranceCaptured: ((AudioUtteranceFrame) -> Void)? { get set }
    var onPlaybackSnapshots: (([TrackPlaybackSnapshot], Bool) -> Void)? { get set }
    var onRouteStatusChanged: ((BluetoothRouteStatus) -> Void)? { get set }
    var onInterruptionChanged: ((Bool) -> Void)? { get set }

    func configure(settings: InterpreterSettings)
    func startListening() throws
    func stopListening()
    func wakePlaybackIfNeeded()
    func pausePlaybackImmediate()
    func requestMicPermission() async -> Bool
    func hasMicPermission() -> Bool
}

#if os(iOS)
import AVFoundation

public final class AudioEngineManager: AudioEngineControlling, @unchecked Sendable {
    public var onRmsLevel: ((Float) -> Void)?
    public var onSpeechStarted: (() -> Void)?
    public var onUtteranceCaptured: ((AudioUtteranceFrame) -> Void)?
    public var onPlaybackSnapshots: (([TrackPlaybackSnapshot], Bool) -> Void)?
    public var onRouteStatusChanged: ((BluetoothRouteStatus) -> Void)?
    public var onInterruptionChanged: ((Bool) -> Void)?

    public static let captureSampleRate: Double = 16_000
    public static let playbackSampleRate: Double = 48_000
    public static let maxUtteranceSamples: Int = 16_000 * 12
    private static let preRollCapacity: Int = 2_400
    private static let speechOnsetRms: Float = 0.012
    private static let speechHoldRms: Float = 0.0065
    private static let silentBlocksBeforeSleep: Int = 20

    private let nativeBridge: NativeSessionBridge
    private let controlQueue = DispatchQueue(label: "com.libretrans.ios.audio.control", qos: .userInteractive)
    private let captureRing = AudioRingBuffer(capacity: 64_000)

    private var captureEngine: AVAudioEngine?
    private var playbackEngine: AVAudioEngine?
    private var sourceNode: AVAudioSourceNode?
    private var inputConverter: AVAudioConverter?

    private let stateLock = NSLock()
    private var isListeningActive: Bool = false
    private var isPlaybackRunning: Bool = false
    private var consecutiveSilentBlocks: Int = 0
    private var lastSnapshotEmitUptime: TimeInterval = 0
    private var currentSettings: InterpreterSettings = InterpreterSettings()

    private var inSpeech: Bool = false
    private var silenceSamples: Int = 0
    private var peakUtteranceRms: Float = 0
    private var utteranceBuffer: [Float] = []
    private var preRollBuffer: [Float] = []
    private var renderBuffer: [Float] = [Float](repeating: 0, count: 1920)

    private var observers: [NSObjectProtocol] = []

    public init(nativeBridge: NativeSessionBridge) {
        self.nativeBridge = nativeBridge
        utteranceBuffer.reserveCapacity(16_000 * 4)
        preRollBuffer.reserveCapacity(Self.preRollCapacity)
        registerSessionObservers()
    }

    deinit {
        for token in observers {
            NotificationCenter.default.removeObserver(token)
        }
        observers.removeAll()
        stopListening()
    }

    public func hasMicPermission() -> Bool {
        AVAudioApplication.shared.recordPermission == .granted
    }

    public func requestMicPermission() async -> Bool {
        if hasMicPermission() { return true }
        return await withCheckedContinuation { cont in
            AVAudioApplication.requestRecordPermission { granted in
                cont.resume(returning: granted)
            }
        }
    }

    public func configure(settings: InterpreterSettings) {
        stateLock.lock()
        currentSettings = settings
        stateLock.unlock()

        controlQueue.async { [weak self] in
            self?.configureAudioSession(settings: settings)
        }
    }

    public func startListening() throws {
        stateLock.lock()
        let settings = currentSettings
        isListeningActive = true
        inSpeech = false
        silenceSamples = 0
        peakUtteranceRms = 0
        utteranceBuffer.removeAll(keepingCapacity: true)
        preRollBuffer.removeAll(keepingCapacity: true)
        stateLock.unlock()
        captureRing.clear()

        try configureAudioSessionSync(settings: settings)
        try startCaptureEngine()
        ensurePlaybackEngineBuilt()
    }

    public func stopListening() {
        stateLock.lock()
        isListeningActive = false
        inSpeech = false
        silenceSamples = 0
        utteranceBuffer.removeAll(keepingCapacity: false)
        preRollBuffer.removeAll(keepingCapacity: false)
        stateLock.unlock()
        captureRing.clear()

        controlQueue.async { [weak self] in
            guard let self else { return }
            self.teardownCaptureEngine()
            self.pausePlaybackEngineLocked()
            self.onRmsLevel?(0)
        }
    }

    public func wakePlaybackIfNeeded() {
        controlQueue.async { [weak self] in
            guard let self else { return }
            self.stateLock.lock()
            self.consecutiveSilentBlocks = 0
            let running = self.isPlaybackRunning
            self.stateLock.unlock()
            if running { return }
            self.ensurePlaybackEngineBuilt()
            if let engine = self.playbackEngine, !engine.isRunning {
                do {
                    try engine.start()
                    self.stateLock.lock()
                    self.isPlaybackRunning = true
                    self.stateLock.unlock()
                } catch {
                    self.stateLock.lock()
                    self.isPlaybackRunning = false
                    self.stateLock.unlock()
                }
            }
        }
    }

    public func pausePlaybackImmediate() {
        controlQueue.async { [weak self] in
            self?.pausePlaybackEngineLocked()
        }
    }

    private func configureAudioSession(settings: InterpreterSettings) {
        try? configureAudioSessionSync(settings: settings)
    }

    private func configureAudioSessionSync(settings: InterpreterSettings) throws {
        let session = AVAudioSession.sharedInstance()
        var options: AVAudioSession.CategoryOptions = [
            .allowBluetoothA2DP,
            .allowBluetooth,
            .defaultToSpeaker,
        ]
        if settings.bluetoothPolicy == .speakerphone {
            options = [.defaultToSpeaker, .allowBluetoothA2DP]
        }

        let mode: AVAudioSession.Mode = (settings.bluetoothPolicy == .speakerphone && settings.hardwareAecEnabled)
            ? .voiceChat
            : .default

        try session.setCategory(.playAndRecord, mode: mode, options: options)
        try? session.setPreferredSampleRate(Self.playbackSampleRate)
        try? session.setPreferredIOBufferDuration(0.02)

        let outputs = session.currentRoute.outputs
        let hasA2dpOrLeOut = outputs.contains {
            $0.portType == .bluetoothA2DP || $0.portType == .bluetoothLE || $0.portType == .headphones
        }
        if hasA2dpOrLeOut && !settings.allowLegacyScoFallback {
            if let builtInMic = session.availableInputs?.first(where: { $0.portType == .builtInMic }) {
                try? session.setPreferredInput(builtInMic)
            }
        }

        try session.setActive(true, options: .notifyOthersOnDeactivation)
        emitCurrentRouteStatus(session: session, settings: settings)
    }

    private func emitCurrentRouteStatus(session: AVAudioSession, settings: InterpreterSettings) {
        let route = session.currentRoute
        let outPort = route.outputs.first
        let inPort = route.inputs.first
        let outType = outPort?.portType

        let isSco = outType == .bluetoothHFP
        let isLeAudio = outType == .bluetoothLE
        let isA2dp = outType == .bluetoothA2DP
        let isWired = outType == .headphones || outType == .usbAudio

        let neg = nativeBridge.negotiateBluetooth(
            preferredPolicy: settings.bluetoothPolicy,
            allowScoFallback: settings.allowLegacyScoFallback,
            peerLeAudio: isLeAudio,
            hasNearbyPeer: false
        )

        let badge: String
        if isSco {
            badge = "HFP SCO"
        } else if isLeAudio {
            badge = "LE Audio"
        } else if isA2dp {
            badge = "A2DP Asym"
        } else if isWired {
            badge = "Wired Stereo"
        } else {
            badge = "Speaker"
        }

        let status = BluetoothRouteStatus(
            profileCode: neg.profile,
            badgeLabel: badge,
            inputLabel: inPort?.portName ?? "iPhone Mic",
            outputLabel: outPort?.portName ?? "iPhone Speaker",
            preservesWideband: !isSco && neg.wideband,
            scoDowngradeDetected: isSco,
            leAudioAvailable: isLeAudio,
            connectedDeviceName: (isA2dp || isLeAudio || isSco || isWired) ? outPort?.portName : nil
        )
        onRouteStatusChanged?(status)
    }

    private func startCaptureEngine() throws {
        teardownCaptureEngine()
        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else { return }

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Self.captureSampleRate,
            channels: 1,
            interleaved: false
        ) else { return }

        let converter = AVAudioConverter(from: hwFormat, to: targetFormat)
        self.inputConverter = converter

        let tapBufferSize = AVAudioFrameCount(max(512, Int(hwFormat.sampleRate * 0.02)))
        inputNode.installTap(onBus: 0, bufferSize: tapBufferSize, format: hwFormat) { [weak self] buffer, _ in
            self?.handleCaptureBuffer(buffer, targetFormat: targetFormat)
        }

        engine.prepare()
        try engine.start()
        self.captureEngine = engine
    }

    private func teardownCaptureEngine() {
        if let engine = captureEngine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        captureEngine = nil
        inputConverter = nil
    }

    private func handleCaptureBuffer(_ buffer: AVAudioPCMBuffer, targetFormat: AVAudioFormat) {
        guard let converter = inputConverter else { return }
        let ratio = Self.captureSampleRate / max(1.0, buffer.format.sampleRate)
        let outFrames = max(64, Int(Double(buffer.frameLength) * ratio) + 16)
        guard let converted = AVAudioPCMBuffer(
            pcmFormat: targetFormat,
            frameCapacity: AVAudioFrameCount(outFrames)
        ) else { return }

        var consumed = false
        var err: NSError?
        converter.convert(to: converted, error: &err) { _, outStatus in
            if consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return buffer
        }
        if err != nil { return }

        let n = Int(converted.frameLength)
        guard n > 0, let channelPtr = converted.floatChannelData?[0] else { return }
        let samples = Array(UnsafeBufferPointer(start: channelPtr, count: n))
        captureRing.write(samples)
        processCapturedFrames()
    }

    private func processCapturedFrames() {
        let drained = captureRing.drain()
        guard !drained.isEmpty else { return }

        let rms = WavCodec.rmsEnergy(drained)
        onRmsLevel?(rms)

        stateLock.lock()
        guard isListeningActive else {
            stateLock.unlock()
            return
        }
        let settings = currentSettings
        let silenceLimitSamples = max(4_800, (settings.silenceTimeoutMs * 16))
        let onsetThreshold = max(Self.speechOnsetRms, Self.speechOnsetRms * (0.65 + settings.bargeInSensitivity.vadThreshold * 0.5))

        var triggeredSpeechStart = false
        var finishedFrame: AudioUtteranceFrame?

        if !inSpeech {
            preRollBuffer.append(contentsOf: drained)
            if preRollBuffer.count > Self.preRollCapacity {
                preRollBuffer.removeFirst(preRollBuffer.count - Self.preRollCapacity)
            }
            if rms >= onsetThreshold {
                inSpeech = true
                silenceSamples = 0
                peakUtteranceRms = rms
                utteranceBuffer.removeAll(keepingCapacity: true)
                utteranceBuffer.append(contentsOf: preRollBuffer)
                preRollBuffer.removeAll(keepingCapacity: true)
                triggeredSpeechStart = true
            }
        } else {
            if utteranceBuffer.count + drained.count <= Self.maxUtteranceSamples {
                utteranceBuffer.append(contentsOf: drained)
            } else {
                let remaining = max(0, Self.maxUtteranceSamples - utteranceBuffer.count)
                if remaining > 0 {
                    utteranceBuffer.append(contentsOf: drained.prefix(remaining))
                }
            }
            if rms > peakUtteranceRms {
                peakUtteranceRms = rms
            }
            if rms >= Self.speechHoldRms {
                silenceSamples = 0
            } else {
                silenceSamples += drained.count
            }

            let reachedSilence = silenceSamples >= silenceLimitSamples
            let reachedHardCap = utteranceBuffer.count >= Self.maxUtteranceSamples
            if reachedSilence || reachedHardCap {
                let captured = utteranceBuffer
                let peak = peakUtteranceRms
                utteranceBuffer.removeAll(keepingCapacity: true)
                inSpeech = false
                silenceSamples = 0
                peakUtteranceRms = 0

                if captured.count >= 3_200 {
                    let durationMs = Int64((captured.count * 1000) / 16_000)
                    finishedFrame = AudioUtteranceFrame(
                        pcm16k: captured,
                        durationMs: durationMs,
                        peakRms: peak
                    )
                }
            }
        }
        stateLock.unlock()

        if triggeredSpeechStart {
            onSpeechStarted?()
        }
        if let frame = finishedFrame {
            onUtteranceCaptured?(frame)
        }
    }

    private func ensurePlaybackEngineBuilt() {
        if playbackEngine != nil { return }
        let engine = AVAudioEngine()
        guard let stereoFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Self.playbackSampleRate,
            channels: 2,
            interleaved: false
        ) else { return }

        let node = AVAudioSourceNode(format: stereoFormat) { [weak self] _, _, frameCount, audioBufferList -> OSStatus in
            guard let self else { return noErr }
            let frames = Int(frameCount)
            let needed = frames * 2
            let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)

            if self.renderBuffer.count != needed {
                self.renderBuffer = [Float](repeating: 0, count: needed)
            }
            let result = self.nativeBridge.renderSpatialBlock48k(into: &self.renderBuffer)

            if abl.count >= 2,
               let leftPtr = abl[0].mData?.assumingMemoryBound(to: Float.self),
               let rightPtr = abl[1].mData?.assumingMemoryBound(to: Float.self)
            {
                for f in 0..<frames {
                    leftPtr[f] = self.renderBuffer[f * 2]
                    rightPtr[f] = self.renderBuffer[f * 2 + 1]
                }
            } else if abl.count == 1,
                      let monoPtr = abl[0].mData?.assumingMemoryBound(to: Float.self)
            {
                for f in 0..<frames {
                    monoPtr[f] = 0.5 * (self.renderBuffer[f * 2] + self.renderBuffer[f * 2 + 1])
                }
            }

            var shouldPause = false
            var shouldEmitSnapshot = false
            let now = ProcessInfo.processInfo.systemUptime

            self.stateLock.lock()
            if result.hasActive {
                self.consecutiveSilentBlocks = 0
                if now - self.lastSnapshotEmitUptime >= 0.033 {
                    self.lastSnapshotEmitUptime = now
                    shouldEmitSnapshot = true
                }
            } else {
                self.consecutiveSilentBlocks += 1
                if self.consecutiveSilentBlocks == 1 {
                    shouldEmitSnapshot = true
                }
                if self.consecutiveSilentBlocks >= Self.silentBlocksBeforeSleep {
                    shouldPause = true
                }
            }
            self.stateLock.unlock()

            if shouldEmitSnapshot {
                let snapshots = result.tracks
                let active = result.hasActive
                DispatchQueue.main.async { [weak self] in
                    self?.onPlaybackSnapshots?(snapshots, active)
                }
            }

            if shouldPause {
                self.controlQueue.async { [weak self] in
                    self?.pausePlaybackEngineLocked()
                }
            }

            return noErr
        }

        engine.attach(node)
        engine.connect(node, to: engine.mainMixerNode, format: stereoFormat)
        engine.prepare()
        self.sourceNode = node
        self.playbackEngine = engine
    }

    private func pausePlaybackEngineLocked() {
        if let engine = playbackEngine, engine.isRunning {
            engine.pause()
        }
        stateLock.lock()
        isPlaybackRunning = false
        consecutiveSilentBlocks = 0
        stateLock.unlock()
    }

    private func registerSessionObservers() {
        let nc = NotificationCenter.default
        let intToken = nc.addObserver(
            forName: AVAudioSession.interruptionNotification,
            object: AVAudioSession.sharedInstance(),
            queue: nil
        ) { [weak self] note in
            self?.handleAudioInterruption(note)
        }
        let routeToken = nc.addObserver(
            forName: AVAudioSession.routeChangeNotification,
            object: AVAudioSession.sharedInstance(),
            queue: nil
        ) { [weak self] note in
            self?.handleRouteChange(note)
        }
        observers = [intToken, routeToken]
    }

    private func handleAudioInterruption(_ note: Notification) {
        guard let info = note.userInfo,
              let typeRaw = info[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: typeRaw)
        else { return }

        switch type {
        case .began:
            controlQueue.async { [weak self] in
                self?.teardownCaptureEngine()
                self?.pausePlaybackEngineLocked()
            }
            onInterruptionChanged?(true)
        case .ended:
            let optsRaw = (info[AVAudioSessionInterruptionOptionKey] as? UInt) ?? 0
            let opts = AVAudioSession.InterruptionOptions(rawValue: optsRaw)
            stateLock.lock()
            let shouldResume = isListeningActive && opts.contains(.shouldResume)
            let settings = currentSettings
            stateLock.unlock()
            if shouldResume {
                controlQueue.async { [weak self] in
                    guard let self else { return }
                    try? self.configureAudioSessionSync(settings: settings)
                    try? self.startCaptureEngine()
                }
            }
            onInterruptionChanged?(false)
        @unknown default:
            break
        }
    }

    private func handleRouteChange(_ note: Notification) {
        stateLock.lock()
        let settings = currentSettings
        let listening = isListeningActive
        stateLock.unlock()

        controlQueue.async { [weak self] in
            guard let self else { return }
            let session = AVAudioSession.sharedInstance()
            self.emitCurrentRouteStatus(session: session, settings: settings)
            if listening {
                try? self.configureAudioSessionSync(settings: settings)
                if let cap = self.captureEngine, !cap.isRunning {
                    try? self.startCaptureEngine()
                }
            }
        }
    }
}
#else
public final class AudioEngineManager: AudioEngineControlling, @unchecked Sendable {
    public var onRmsLevel: ((Float) -> Void)?
    public var onSpeechStarted: (() -> Void)?
    public var onUtteranceCaptured: ((AudioUtteranceFrame) -> Void)?
    public var onPlaybackSnapshots: (([TrackPlaybackSnapshot], Bool) -> Void)?
    public var onRouteStatusChanged: ((BluetoothRouteStatus) -> Void)?
    public var onInterruptionChanged: ((Bool) -> Void)?

    public init(nativeBridge: NativeSessionBridge) {
        _ = nativeBridge
    }

    public func configure(settings: InterpreterSettings) { _ = settings }
    public func startListening() throws {}
    public func stopListening() {}
    public func wakePlaybackIfNeeded() {}
    public func pausePlaybackImmediate() {}
    public func requestMicPermission() async -> Bool { true }
    public func hasMicPermission() -> Bool { true }
}
#endif
