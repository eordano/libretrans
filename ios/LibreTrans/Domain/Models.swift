import Foundation

public enum RuntimeMode: String, Codable, CaseIterable, Sendable, Identifiable {
    case onlineSpeaches = "online"
    case offlineApple = "offline"

    public var id: String { rawValue }

    public var shortLabel: String {
        switch self {
        case .onlineSpeaches: return "Online · Server"
        case .offlineApple: return "Offline · Apple"
        }
    }

    public var stackName: String {
        switch self {
        case .onlineSpeaches: return "default (localhost:8000)"
        case .offlineApple: return "on-device (Apple Speech + Translation)"
        }
    }
}

public enum SpeedQualityPreset: String, Codable, CaseIterable, Sendable, Identifiable {
    case ultraFast = "ultra_fast"
    case balanced = "balanced"
    case maxAccuracy = "max_accuracy"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .ultraFast: return "Ultra-Fast"
        case .balanced: return "Balanced"
        case .maxAccuracy: return "Max Accuracy"
        }
    }

    public var targetTtfaLabel: String {
        switch self {
        case .ultraFast: return "450–650 ms"
        case .balanced: return "700–950 ms"
        case .maxAccuracy: return "1.2–1.8 s"
        }
    }

    public var summary: String {
        switch self {
        case .ultraFast: return "High EOU · 5-word clause · 1.1× speech"
        case .balanced: return "Gated EOU · 6-word clause · 1.0× speech"
        case .maxAccuracy: return "Patient EOU · Full sentence · 1.0× speech"
        }
    }
}

public enum EouEagerness: String, Codable, CaseIterable, Sendable {
    case low = "low"
    case medium = "medium"
    case high = "high"

    public var label: String {
        switch self {
        case .low: return "Low"
        case .medium: return "Medium"
        case .high: return "High"
        }
    }
}

public enum BargeInSensitivity: String, Codable, CaseIterable, Sendable {
    case off = "off"
    case normal = "normal"
    case instant = "instant"

    public var label: String {
        switch self {
        case .off: return "Off"
        case .normal: return "Normal"
        case .instant: return "Instant"
        }
    }

    public var vadThreshold: Float {
        switch self {
        case .off: return 1.1
        case .normal: return 0.58
        case .instant: return 0.36
        }
    }
}

public enum BluetoothPolicyOption: String, Codable, CaseIterable, Sendable {
    case autoLeAudioOrAsymmetric = "le_audio"
    case forcePhoneMicEarbuds = "asymmetric"
    case speakerphone = "speaker"

    public var label: String {
        switch self {
        case .autoLeAudioOrAsymmetric: return "Auto AirPods / Asymmetric A2DP"
        case .forcePhoneMicEarbuds: return "Phone Mic + Stereo Earbuds"
        case .speakerphone: return "Speakerphone Conversation"
        }
    }
}

public enum SpatialMixPolicy: String, Codable, CaseIterable, Sendable, Identifiable {
    case smartStagger = "smart_stagger"
    case focusDuck = "focus_duck"
    case simultaneous = "simultaneous"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .smartStagger: return "Smart Stagger (Calm)"
        case .focusDuck: return "Focus + Duck (-12 dB)"
        case .simultaneous: return "Simultaneous Overlay"
        }
    }
}

public enum ThemePreference: String, Codable, CaseIterable, Sendable, Identifiable {
    case darkObsidian = "dark"
    case lightSlate = "light"
    case system = "system"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .darkObsidian: return "Obsidian Dark"
        case .lightSlate: return "Daylight Slate"
        case .system: return "Follow System"
        }
    }
}

public enum AcousticState: String, Equatable, Sendable {
    case idle = "Ready"
    case listening = "Listening"
    case translating = "Translating"
    case speaking = "Speaking"
    case bargeIn = "Barge-In"
    case replyAloud = "Reply Aloud"

    public var label: String { rawValue }
}

public enum ThermalLevel: Int, Codable, Equatable, Sendable {
    case nominal = 0
    case fair = 1
    case serious = 2
    case critical = 3

    public var label: String {
        switch self {
        case .nominal: return "Nominal"
        case .fair: return "Warm"
        case .serious: return "Throttled"
        case .critical: return "Critical"
        }
    }
}

public struct LanguageOption: Equatable, Hashable, Codable, Sendable, Identifiable {
    public let code: String
    public let displayName: String
    public let nativeName: String
    public let shortCode: String

    public var id: String { code }

    public init(code: String, displayName: String, nativeName: String, shortCode: String) {
        self.code = code
        self.displayName = displayName
        self.nativeName = nativeName
        self.shortCode = shortCode
    }

    public static let auto = LanguageOption(code: "auto", displayName: "Auto-Detect", nativeName: "Auto", shortCode: "AUTO")

    public static let supported: [LanguageOption] = [
        LanguageOption(code: "fr", displayName: "French", nativeName: "Français", shortCode: "FR"),
        LanguageOption(code: "en", displayName: "English", nativeName: "English", shortCode: "EN"),
        LanguageOption(code: "es", displayName: "Spanish", nativeName: "Español", shortCode: "ES"),
        LanguageOption(code: "de", displayName: "German", nativeName: "Deutsch", shortCode: "DE"),
        LanguageOption(code: "it", displayName: "Italian", nativeName: "Italiano", shortCode: "IT"),
        LanguageOption(code: "pt", displayName: "Portuguese", nativeName: "Português", shortCode: "PT"),
        LanguageOption(code: "ja", displayName: "Japanese", nativeName: "日本語", shortCode: "JA"),
        LanguageOption(code: "zh", displayName: "Chinese", nativeName: "中文", shortCode: "ZH"),
        LanguageOption(code: "ko", displayName: "Korean", nativeName: "한국어", shortCode: "KO"),
        LanguageOption(code: "ar", displayName: "Arabic", nativeName: "العربية", shortCode: "AR"),
        LanguageOption(code: "nl", displayName: "Dutch", nativeName: "Nederlands", shortCode: "NL"),
        LanguageOption(code: "pl", displayName: "Polish", nativeName: "Polski", shortCode: "PL"),
        LanguageOption(code: "vi", displayName: "Vietnamese", nativeName: "Tiếng Việt", shortCode: "VI"),
    ]

    public static func byCode(_ code: String) -> LanguageOption {
        let lower = code.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lower == "auto" {
            return auto
        }
        return supported.first { $0.code == lower } ?? supported[1]
    }
}

public struct BluetoothRouteStatus: Equatable, Sendable {
    public var profileCode: String
    public var badgeLabel: String
    public var inputLabel: String
    public var outputLabel: String
    public var preservesWideband: Bool
    public var scoDowngradeDetected: Bool
    public var leAudioAvailable: Bool
    public var connectedDeviceName: String?

    public init(
        profileCode: String = "asymmetric_phone_mic_a2dp_out",
        badgeLabel: String = "A2DP Asym",
        inputLabel: String = "iPhone Mic",
        outputLabel: String = "Stereo Earbuds (A2DP)",
        preservesWideband: Bool = true,
        scoDowngradeDetected: Bool = false,
        leAudioAvailable: Bool = false,
        connectedDeviceName: String? = nil
    ) {
        self.profileCode = profileCode
        self.badgeLabel = badgeLabel
        self.inputLabel = inputLabel
        self.outputLabel = outputLabel
        self.preservesWideband = preservesWideband
        self.scoDowngradeDetected = scoDowngradeDetected
        self.leAudioAvailable = leAudioAvailable
        self.connectedDeviceName = connectedDeviceName
    }
}

public struct PipelineTelemetry: Equatable, Sendable {
    public var modeUsed: RuntimeMode
    public var ttfaMs: Int64
    public var vadMs: Int64
    public var sttMs: Int64
    public var eouMs: Int64
    public var mtMs: Int64
    public var ttsMs: Int64
    public var totalMs: Int64
    public var eouScore: Float
    public var epoch: UInt64
    public var thermal: ThermalLevel
    public var hostLabel: String
    public var modelLabel: String
    public var fallbackTriggered: Bool

    public init(
        modeUsed: RuntimeMode = .onlineSpeaches,
        ttfaMs: Int64 = 0,
        vadMs: Int64 = 0,
        sttMs: Int64 = 0,
        eouMs: Int64 = 0,
        mtMs: Int64 = 0,
        ttsMs: Int64 = 0,
        totalMs: Int64 = 0,
        eouScore: Float = 0,
        epoch: UInt64 = 0,
        thermal: ThermalLevel = .nominal,
        hostLabel: String = "localhost:8000",
        modelLabel: String = "qwen4-35b-t2",
        fallbackTriggered: Bool = false
    ) {
        self.modeUsed = modeUsed
        self.ttfaMs = ttfaMs
        self.vadMs = vadMs
        self.sttMs = sttMs
        self.eouMs = eouMs
        self.mtMs = mtMs
        self.ttsMs = ttsMs
        self.totalMs = totalMs
        self.eouScore = eouScore
        self.epoch = epoch
        self.thermal = thermal
        self.hostLabel = hostLabel
        self.modelLabel = modelLabel
        self.fallbackTriggered = fallbackTriggered
    }
}

public enum TurnStage: String, Equatable, Sendable {
    case listening = "Still listening"
    case translating = "Translating"
    case waitingTurn = "Waiting for its turn"
    case playing = "Playing now"
    case done = ""

    public var label: String { rawValue }
}

public struct WordAudioSpan: Equatable, Codable, Sendable, Identifiable {
    public let word: String
    public let sentenceIndex: Int
    public let wordIndex: Int
    public let startMs: UInt64
    public let endMs: UInt64
    public let startSample: Int
    public let endSample: Int

    public var id: Int { wordIndex }

    enum CodingKeys: String, CodingKey {
        case word
        case sentenceIndex = "sentence_index"
        case wordIndex = "word_index"
        case startMs = "start_ms"
        case endMs = "end_ms"
        case startSample = "start_sample"
        case endSample = "end_sample"
    }

    public init(
        word: String,
        sentenceIndex: Int = 0,
        wordIndex: Int,
        startMs: UInt64,
        endMs: UInt64,
        startSample: Int = 0,
        endSample: Int = 0
    ) {
        self.word = word
        self.sentenceIndex = sentenceIndex
        self.wordIndex = wordIndex
        self.startMs = startMs
        self.endMs = endMs
        self.startSample = startSample
        self.endSample = endSample
    }
}

public struct SpeakerProfile: Equatable, Identifiable, Sendable {
    public let id: Int
    public var customName: String?
    public var azimuthDeg: Float?
    public var uncertaintyDeg: Float
    public var altAzimuthDeg: Float?
    public var seatLabel: String
    public var lastHeardMs: Int64
    public var isTalking: Bool
    public var isVoicePlaying: Bool
    public var isVoiceCloned: Bool

    public init(
        id: Int,
        customName: String? = nil,
        azimuthDeg: Float? = nil,
        uncertaintyDeg: Float = 24,
        altAzimuthDeg: Float? = nil,
        seatLabel: String = "",
        lastHeardMs: Int64 = 0,
        isTalking: Bool = false,
        isVoicePlaying: Bool = false,
        isVoiceCloned: Bool = false
    ) {
        self.id = id
        self.customName = customName
        self.azimuthDeg = azimuthDeg
        self.uncertaintyDeg = uncertaintyDeg
        self.altAzimuthDeg = altAzimuthDeg
        self.seatLabel = seatLabel
        self.lastHeardMs = lastHeardMs
        self.isTalking = isTalking
        self.isVoicePlaying = isVoicePlaying
        self.isVoiceCloned = isVoiceCloned
    }

    public func displayName() -> String {
        if let name = customName?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty {
            return name
        }
        return "Speaker \(id + 1)"
    }

    public func badgeText() -> String {
        if let name = customName?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty {
            return String(name.prefix(2))
        }
        return "\(id + 1)"
    }
}

public struct SpeakerMergePrompt: Equatable, Identifiable, Sendable {
    public let candidateSpeakerId: Int
    public let existingSpeakerId: Int
    public let similarity: Float
    public let createdAtMs: Int64

    public var id: String { "\(candidateSpeakerId)->\(existingSpeakerId)" }

    public init(
        candidateSpeakerId: Int,
        existingSpeakerId: Int,
        similarity: Float,
        createdAtMs: Int64 = Int64(Date().timeIntervalSince1970 * 1000)
    ) {
        self.candidateSpeakerId = candidateSpeakerId
        self.existingSpeakerId = existingSpeakerId
        self.similarity = similarity
        self.createdAtMs = createdAtMs
    }
}

public enum ClockDirection {
    public static func normalizeAngleDeg(_ angle: Float) -> Float {
        guard angle.isFinite else { return 0 }
        var x = (angle + 180).truncatingRemainder(dividingBy: 360)
        if x < 0 {
            x += 360
        }
        return x - 180
    }

    public static func angleToClockHour(_ angleDeg: Float) -> Int {
        guard angleDeg.isFinite else { return 12 }
        let rounded = Int((angleDeg / 30.0).rounded())
        let h = ((rounded + 12) % 12 + 12) % 12
        return h == 0 ? 12 : h
    }

    public static func formatClockHours(
        azimuthDeg: Float?,
        altAzimuthDeg: Float? = nil,
        headingDeg: Float = 0
    ) -> String {
        guard let az = azimuthDeg else { return "no direction" }
        let primary = angleToClockHour(normalizeAngleDeg(az - headingDeg))
        var hours: [Int] = [primary]
        if let alt = altAzimuthDeg {
            let altHour = angleToClockHour(normalizeAngleDeg(alt - headingDeg))
            if altHour != primary {
                hours.append(altHour)
            }
        }
        hours.sort()
        return hours.map(String.init).joined(separator: " or ") + " o’clock"
    }
}

public struct ConversationTurn: Equatable, Identifiable, Sendable {
    public let id: String
    public var sourceLang: String
    public var targetLang: String
    public var sourceCommitted: String
    public var sourceUnstable: String
    public var translatedText: String
    public var wordSpans: [WordAudioSpan]
    public var activeWordIndex: Int
    public var spokenWordCount: Int
    public var bargeInTruncatedAtMs: UInt64?
    public var isReplyAloud: Bool
    public var engineMode: RuntimeMode
    public var ttfaMs: Int64
    public var timestampMs: Int64
    public var speakerId: Int
    public var speakerLabel: String
    public var seatLabel: String
    public var azimuthDeg: Float
    public var hasDirection: Bool
    public var uncertaintyDeg: Float
    public var altAzimuthDeg: Float?
    public var capturedHeadingDeg: Float
    public var isVoiceCloned: Bool
    public var stage: TurnStage

    public init(
        id: String = UUID().uuidString,
        sourceLang: String,
        targetLang: String,
        sourceCommitted: String,
        sourceUnstable: String = "",
        translatedText: String = "",
        wordSpans: [WordAudioSpan] = [],
        activeWordIndex: Int = -1,
        spokenWordCount: Int = 0,
        bargeInTruncatedAtMs: UInt64? = nil,
        isReplyAloud: Bool = false,
        engineMode: RuntimeMode = .onlineSpeaches,
        ttfaMs: Int64 = 0,
        timestampMs: Int64 = Int64(Date().timeIntervalSince1970 * 1000),
        speakerId: Int = 0,
        speakerLabel: String = "",
        seatLabel: String = "",
        azimuthDeg: Float = 0,
        hasDirection: Bool = true,
        uncertaintyDeg: Float = 24,
        altAzimuthDeg: Float? = nil,
        capturedHeadingDeg: Float = 0,
        isVoiceCloned: Bool = false,
        stage: TurnStage = .done
    ) {
        self.id = id
        self.sourceLang = sourceLang
        self.targetLang = targetLang
        self.sourceCommitted = sourceCommitted
        self.sourceUnstable = sourceUnstable
        self.translatedText = translatedText
        self.wordSpans = wordSpans
        self.activeWordIndex = activeWordIndex
        self.spokenWordCount = spokenWordCount
        self.bargeInTruncatedAtMs = bargeInTruncatedAtMs
        self.isReplyAloud = isReplyAloud
        self.engineMode = engineMode
        self.ttfaMs = ttfaMs
        self.timestampMs = timestampMs
        self.speakerId = speakerId
        self.speakerLabel = speakerLabel
        self.seatLabel = seatLabel
        self.azimuthDeg = azimuthDeg
        self.hasDirection = hasDirection
        self.uncertaintyDeg = uncertaintyDeg
        self.altAzimuthDeg = altAzimuthDeg
        self.capturedHeadingDeg = capturedHeadingDeg
        self.isVoiceCloned = isVoiceCloned
        self.stage = stage
    }
}

public struct ConnectionHealth: Equatable, Sendable {
    public var checking: Bool
    public var reachable: Bool?
    public var rttMs: Int64?
    public var models: [String]
    public var error: String?

    public init(
        checking: Bool = false,
        reachable: Bool? = nil,
        rttMs: Int64? = nil,
        models: [String] = [],
        error: String? = nil
    ) {
        self.checking = checking
        self.reachable = reachable
        self.rttMs = rttMs
        self.models = models
        self.error = error
    }
}

public struct InterpreterSettings: Codable, Equatable, Sendable {
    public var runtimeMode: RuntimeMode
    public var serverUrl: String
    public var apiKey: String
    public var autoOfflineFallback: Bool
    public var preset: SpeedQualityPreset
    public var eouEagerness: EouEagerness
    public var silenceTimeoutMs: Int
    public var hardCapTimeoutMs: Int
    public var clauseMinWords: Int
    public var sentenceOnlyClauseFlush: Bool
    public var speechRate: Float
    public var voiceId: String
    public var audioLockedWordHighlight: Bool
    public var bargeInSensitivity: BargeInSensitivity
    public var hardwareAecEnabled: Bool
    public var bluetoothPolicy: BluetoothPolicyOption
    public var allowLegacyScoFallback: Bool
    public var sourceLang: String
    public var targetLang: String
    public var heardLanguages: [String]
    public var readAloud: Bool
    public var showOriginalWords: Bool
    public var largeText: Bool
    public var hasCompletedSetup: Bool
    public var motionTrackingEnabled: Bool
    public var themePreference: ThemePreference
    public var spatialAudioEnabled: Bool
    public var spatialMixPolicy: SpatialMixPolicy
    public var voiceCloningEnabled: Bool
    public var overlapSeparationEnabled: Bool

    public init(
        runtimeMode: RuntimeMode = .onlineSpeaches,
        serverUrl: String = "http://localhost:8000",
        apiKey: String = "",
        autoOfflineFallback: Bool = true,
        preset: SpeedQualityPreset = .balanced,
        eouEagerness: EouEagerness = .medium,
        silenceTimeoutMs: Int = 650,
        hardCapTimeoutMs: Int = 1500,
        clauseMinWords: Int = 6,
        sentenceOnlyClauseFlush: Bool = false,
        speechRate: Float = 1.0,
        voiceId: String = "alloy",
        audioLockedWordHighlight: Bool = true,
        bargeInSensitivity: BargeInSensitivity = .instant,
        hardwareAecEnabled: Bool = true,
        bluetoothPolicy: BluetoothPolicyOption = .autoLeAudioOrAsymmetric,
        allowLegacyScoFallback: Bool = false,
        sourceLang: String = "de",
        targetLang: String = "en",
        heardLanguages: [String] = ["de"],
        readAloud: Bool = true,
        showOriginalWords: Bool = true,
        largeText: Bool = false,
        hasCompletedSetup: Bool = false,
        motionTrackingEnabled: Bool = true,
        themePreference: ThemePreference = .darkObsidian,
        spatialAudioEnabled: Bool = true,
        spatialMixPolicy: SpatialMixPolicy = .smartStagger,
        voiceCloningEnabled: Bool = true,
        overlapSeparationEnabled: Bool = true
    ) {
        self.runtimeMode = runtimeMode
        self.serverUrl = serverUrl
        self.apiKey = apiKey
        self.autoOfflineFallback = autoOfflineFallback
        self.preset = preset
        self.eouEagerness = eouEagerness
        self.silenceTimeoutMs = silenceTimeoutMs
        self.hardCapTimeoutMs = hardCapTimeoutMs
        self.clauseMinWords = clauseMinWords
        self.sentenceOnlyClauseFlush = sentenceOnlyClauseFlush
        self.speechRate = speechRate
        self.voiceId = voiceId
        self.audioLockedWordHighlight = audioLockedWordHighlight
        self.bargeInSensitivity = bargeInSensitivity
        self.hardwareAecEnabled = hardwareAecEnabled
        self.bluetoothPolicy = bluetoothPolicy
        self.allowLegacyScoFallback = allowLegacyScoFallback
        self.sourceLang = sourceLang
        self.targetLang = targetLang
        self.heardLanguages = heardLanguages
        self.readAloud = readAloud
        self.showOriginalWords = showOriginalWords
        self.largeText = largeText
        self.hasCompletedSetup = hasCompletedSetup
        self.motionTrackingEnabled = motionTrackingEnabled
        self.themePreference = themePreference
        self.spatialAudioEnabled = spatialAudioEnabled
        self.spatialMixPolicy = spatialMixPolicy
        self.voiceCloningEnabled = voiceCloningEnabled
        self.overlapSeparationEnabled = overlapSeparationEnabled
    }

    public func withPreset(_ newPreset: SpeedQualityPreset) -> InterpreterSettings {
        var copy = self
        copy.preset = newPreset
        switch newPreset {
        case .ultraFast:
            copy.eouEagerness = .high
            copy.silenceTimeoutMs = 420
            copy.hardCapTimeoutMs = 1000
            copy.clauseMinWords = 5
            copy.sentenceOnlyClauseFlush = false
            copy.speechRate = 1.10
        case .balanced:
            copy.eouEagerness = .medium
            copy.silenceTimeoutMs = 650
            copy.hardCapTimeoutMs = 1500
            copy.clauseMinWords = 6
            copy.sentenceOnlyClauseFlush = false
            copy.speechRate = 1.00
        case .maxAccuracy:
            copy.eouEagerness = .low
            copy.silenceTimeoutMs = 980
            copy.hardCapTimeoutMs = 2200
            copy.clauseMinWords = 12
            copy.sentenceOnlyClauseFlush = true
            copy.speechRate = 1.00
        }
        return copy
    }

    public func serverHostLabel() -> String {
        var cleaned = serverUrl.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.hasPrefix("https://") {
            cleaned = String(cleaned.dropFirst("https://".count))
        } else if cleaned.hasPrefix("http://") {
            cleaned = String(cleaned.dropFirst("http://".count))
        }
        if let slash = cleaned.firstIndex(of: "/") {
            cleaned = String(cleaned[..<slash])
        }
        if let colon = cleaned.firstIndex(of: ":") {
            cleaned = String(cleaned[..<colon])
        }
        if cleaned.isEmpty {
            return "server"
        }
        if cleaned == "127.0.0.1" || cleaned == "localhost" {
            return "local"
        }
        return cleaned
    }
}

public final class SettingsStore: @unchecked Sendable {
    private let defaults: UserDefaults
    private let storageKey = "com.libretrans.ios.settings.v1"

    public init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    public func load() -> InterpreterSettings {
        guard let data = defaults.data(forKey: storageKey),
              let decoded = try? JSONDecoder().decode(InterpreterSettings.self, from: data)
        else {
            return InterpreterSettings()
        }
        return decoded
    }

    public func save(_ settings: InterpreterSettings) {
        if let encoded = try? JSONEncoder().encode(settings) {
            defaults.set(encoded, forKey: storageKey)
        }
    }
}
