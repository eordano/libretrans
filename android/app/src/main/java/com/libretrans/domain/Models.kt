package com.libretrans.domain

import com.libretrans.nativecore.WordAudioSpan

enum class RuntimeMode(val id: String, val shortLabel: String, val stackName: String) {
    ONLINE_SPEACHES("online", "Online · Server", "default (localhost:8000)"),
    OFFLINE_SME2("offline", "Offline · SME2", "alt-sme2-executorch"),
}

enum class OnlineTransport(val id: String, val label: String) {
    STREAMING_HTTP_CLAUSE("http_clause", "Streaming Clause HTTP + PCM"),
    REALTIME_WEBSOCKET("realtime_ws", "Realtime WebSocket (/v1/realtime)"),
}

enum class SpeedQualityPreset(
    val id: String,
    val label: String,
    val targetTtfaLabel: String,
    val summary: String,
) {
    ULTRA_FAST(
        id = "ultra_fast",
        label = "Ultra-Fast",
        targetTtfaLabel = "450–650 ms",
        summary = "High EOU · Parakeet TDT v3 · Beam 1 · 5-word clause · 1.1×",
    ),
    BALANCED(
        id = "balanced",
        label = "Balanced",
        targetTtfaLabel = "500–800 ms",
        summary = "Gated EOU · Parakeet TDT v3 · Beam 1 · 6-word clause · 1.0×",
    ),
    MAX_ACCURACY(
        id = "max_accuracy",
        label = "Max Accuracy",
        targetTtfaLabel = "1.0–1.5 s",
        summary = "Patient EOU · Cohere 2.0 Nano · Beam 2 · Full sentence · 1.0×",
    ),
}

enum class EouEagerness(val wireValue: String, val label: String) {
    LOW("low", "Low"),
    MEDIUM("medium", "Medium"),
    HIGH("high", "High"),
}

enum class OfflineAsrModel(val id: String, val label: String, val ramMb: Int) {
    PARAKEET_TDT_V3("parakeet_tdt_v3", "Parakeet TDT v3 (Auto-Lang)", 520),
    COHERE_TRANSCRIBE_NANO("cohere_nano", "Cohere Transcribe 2.0 Nano", 560),
    ZIPFORMER_STREAMING("zipformer", "Zipformer Streaming", 220),
}

enum class BargeInSensitivity(val id: String, val label: String, val vadThreshold: Float) {
    OFF("off", "Off", 1.1f),
    NORMAL("normal", "Normal", 0.58f),
    INSTANT("instant", "Instant", 0.36f),
}

enum class BluetoothPolicyOption(val wireValue: String, val label: String) {
    AUTO_LE_AUDIO_OR_ASYM("le_audio", "Auto LE Audio → Asymmetric A2DP"),
    FORCE_PHONE_MIC_EARBUDS("asymmetric", "Force Phone Mic + Stereo Earbuds"),
    SPEAKERPHONE("speaker", "Speakerphone Conversation"),
}

enum class SpatialMixPolicy(val wireValue: String, val label: String) {
    SMART_STAGGER("smart_stagger", "Smart Stagger (Calm)"),
    FOCUS_DUCK("focus_duck", "Focus + Duck (-12 dB)"),
    SIMULTANEOUS("simultaneous", "Simultaneous Overlay"),
}

enum class JabraSpatialMode(val label: String) {
    OFF("Off"),
    SPATIAL("Spatial"),
    HEAD_TRACKING("Head Tracking"),
    UNKNOWN("Unknown"),
}

data class JabraHeadsetStatus(
    val detected: Boolean = false,
    val connected: Boolean = false,
    val deviceName: String? = null,
    val firmware: String? = null,
    val productId: Int? = null,
    val mode: JabraSpatialMode = JabraSpatialMode.UNKNOWN,
    val rawHex: String? = null,
    val busy: Boolean = false,
    val lastError: String? = null,
    val autoPausedForTranslation: Boolean = false,
)

enum class ThemePreference(val id: String, val label: String) {
    DARK_OBSIDIAN("dark", "Obsidian Dark"),
    LIGHT_SLATE("light", "Daylight Slate"),
    SYSTEM("system", "Follow System"),
}

enum class AcousticState(val label: String) {
    IDLE("Ready"),
    LISTENING("Listening"),
    TRANSLATING("Translating"),
    SPEAKING("Speaking"),
    BARGE_IN("Barge-In"),
    REPLY_ALOUD("Reply Aloud"),
}

enum class ThermalLevel(val code: Int, val label: String) {
    NOMINAL(0, "Nominal"),
    FAIR(1, "Warm"),
    SERIOUS(2, "Throttled"),
    CRITICAL(3, "Critical"),
}

data class LanguageOption(
    val code: String,
    val displayName: String,
    val nativeName: String,
    val shortCode: String,
) {
    companion object {
        val AUTO = LanguageOption("auto", "Auto-Detect", "Auto", "AUTO")
        val SUPPORTED = listOf(
            LanguageOption("fr", "French", "Français", "FR"),
            LanguageOption("en", "English", "English", "EN"),
            LanguageOption("es", "Spanish", "Español", "ES"),
            LanguageOption("de", "German", "Deutsch", "DE"),
            LanguageOption("it", "Italian", "Italiano", "IT"),
            LanguageOption("pt", "Portuguese", "Português", "PT"),
            LanguageOption("ja", "Japanese", "日本語", "JA"),
            LanguageOption("zh", "Chinese", "中文", "ZH"),
            LanguageOption("ko", "Korean", "한국어", "KO"),
            LanguageOption("ar", "Arabic", "العربية", "AR"),
            LanguageOption("nl", "Dutch", "Nederlands", "NL"),
            LanguageOption("pl", "Polish", "Polski", "PL"),
            LanguageOption("vi", "Vietnamese", "Tiếng Việt", "VI"),
        )

        fun byCode(code: String): LanguageOption =
            if (code == "auto") AUTO else SUPPORTED.firstOrNull { it.code == code } ?: SUPPORTED[1]
    }
}

data class BluetoothRouteStatus(
    val profileCode: String = "asymmetric_phone_mic_a2dp_out",
    val badgeLabel: String = "A2DP Asym",
    val inputLabel: String = "Phone Beamforming Mic",
    val outputLabel: String = "Stereo Earbuds (A2DP)",
    val preservesWideband: Boolean = true,
    val scoDowngradeDetected: Boolean = false,
    val leAudioAvailable: Boolean = false,
    val connectedDeviceName: String? = null,
)

data class PipelineTelemetry(
    val modeUsed: RuntimeMode = RuntimeMode.ONLINE_SPEACHES,
    val ttfaMs: Long = 0L,
    val vadMs: Long = 0L,
    val sttMs: Long = 0L,
    val eouMs: Long = 0L,
    val mtMs: Long = 0L,
    val ttsMs: Long = 0L,
    val totalMs: Long = 0L,
    val eouScore: Float = 0f,
    val epoch: Long = 0L,
    val ramMb: Int = 0,
    val thermal: ThermalLevel = ThermalLevel.NOMINAL,
    val isaLabel: String = "armv9-sme2",
    val kernelLabel: String = "kleidiai_matmul_qc8w_sme2_mopa",
    val fallbackTriggered: Boolean = false,
)

enum class TurnStage(val label: String) {
    LISTENING("Still listening"),
    TRANSLATING("Translating"),
    WAITING_TURN("Waiting for its turn"),
    PLAYING("Playing now"),
    DONE(""),
}

data class SpeakerProfile(
    val id: Int,
    val customName: String? = null,
    val azimuthDeg: Float? = null,
    val uncertaintyDeg: Float = 24f,
    val altAzimuthDeg: Float? = null,
    val seatLabel: String = "",
    val lastHeardMs: Long = 0L,
    val isTalking: Boolean = false,
    val isVoicePlaying: Boolean = false,
    val isVoiceCloned: Boolean = false,
    val hasVoiceSample: Boolean = false,
    val lastQuote: String = "",
    val sampleWordExcerpt: String = "",
) {
    fun displayName(): String = customName?.takeIf { it.isNotBlank() } ?: "Speaker ${id + 1}"
    fun badgeText(): String = customName?.trim()?.takeIf { it.isNotEmpty() }?.take(2) ?: (id + 1).toString()
}

data class VoiceComparePreviewState(
    val speakerAId: Int,
    val speakerBId: Int,
    val activePhase: Int = 0,
    val wordExcerptA: String = "",
    val wordExcerptB: String = "",
) {
    fun matchesPair(a: Int, b: Int): Boolean =
        (speakerAId == a && speakerBId == b) || (speakerAId == b && speakerBId == a)

    fun activeSpeakerId(): Int? = when (activePhase) {
        0 -> speakerAId
        1 -> speakerBId
        else -> null
    }
}

data class SpeakerMergePrompt(
    val candidateSpeakerId: Int,
    val existingSpeakerId: Int,
    val similarity: Float,
    val confidence: Float = 0f,
    val createdAtMs: Long = System.currentTimeMillis(),
)

data class SnackbarNotice(
    val message: String,
    val actionLabel: String? = null,
    val onAction: (() -> Unit)? = null,
)

object ClockDirection {
    fun normalizeAngleDeg(angle: Float): Float {
        if (!angle.isFinite()) return 0f
        var x = (angle + 180f) % 360f
        if (x < 0f) x += 360f
        return x - 180f
    }

    fun angleToClockHour(angleDeg: Float): Int {
        if (!angleDeg.isFinite()) return 12
        val h = ((kotlin.math.round(angleDeg / 30f).toInt() + 12) % 12 + 12) % 12
        return if (h == 0) 12 else h
    }

    fun formatClockHours(
        azimuthDeg: Float?,
        altAzimuthDeg: Float? = null,
        headingDeg: Float = 0f,
    ): String {
        if (azimuthDeg == null) return "no direction"
        val primary = angleToClockHour(normalizeAngleDeg(azimuthDeg - headingDeg))
        val alt = altAzimuthDeg?.let { angleToClockHour(normalizeAngleDeg(it - headingDeg)) }
        val hours = listOfNotNull(primary, alt).distinct().sorted()
        return hours.joinToString(" or ") + " o’clock"
    }
}

data class ConversationTurn(
    val id: String,
    val sourceLang: String,
    val targetLang: String,
    val sourceCommitted: String,
    val sourceUnstable: String = "",
    val translatedText: String = "",
    val wordSpans: List<WordAudioSpan> = emptyList(),
    val activeWordIndex: Int = -1,
    val spokenWordCount: Int = 0,
    val bargeInTruncatedAtMs: Long? = null,
    val isReplyAloud: Boolean = false,
    val engineMode: RuntimeMode = RuntimeMode.ONLINE_SPEACHES,
    val ttfaMs: Long = 0L,
    val timestampMs: Long = System.currentTimeMillis(),
    val speakerId: Int = 0,
    val speakerLabel: String = "",
    val seatLabel: String = "",
    val azimuthDeg: Float = 0f,
    val hasDirection: Boolean = true,
    val uncertaintyDeg: Float = 24f,
    val altAzimuthDeg: Float? = null,
    val capturedHeadingDeg: Float = 0f,
    val isVoiceCloned: Boolean = false,
    val watermarkId: Int = 0,
    val isPasserBy: Boolean = false,
    val stage: TurnStage = TurnStage.DONE,
)

data class ConnectionHealth(
    val checking: Boolean = false,
    val reachable: Boolean? = null,
    val rttMs: Long? = null,
    val models: List<String> = emptyList(),
    val error: String? = null,
)

enum class ModelPackState {
    NOT_INSTALLED,
    DOWNLOADING,
    VERIFYING,
    INSTALLED,
    CHECKSUM_MISMATCH,
}

data class ModelPackDescriptor(
    val id: String,
    val title: String,
    val subtitle: String,
    val fileName: String,
    val diskMb: Int,
    val ramMb: Int,
    val expectedSha256Prefix: String,
    val downloadRelativePath: String,
    val state: ModelPackState = ModelPackState.NOT_INSTALLED,
    val progress: Float = 0f,
    val localPath: String? = null,
)

data class InterpreterSettings(
    val runtimeMode: RuntimeMode = RuntimeMode.ONLINE_SPEACHES,
    val serverUrl: String = "http://localhost:8000",
    val apiKey: String = "",
    val onlineTransport: OnlineTransport = OnlineTransport.STREAMING_HTTP_CLAUSE,
    val autoOfflineFallback: Boolean = true,
    val fallbackRttThresholdMs: Int = 1800,
    val preset: SpeedQualityPreset = SpeedQualityPreset.BALANCED,
    val eouEagerness: EouEagerness = EouEagerness.MEDIUM,
    val silenceTimeoutMs: Int = 650,
    val hardCapTimeoutMs: Int = 1500,
    val asrChunkWindowMs: Int = 900,
    val offlineAsrModel: OfflineAsrModel = OfflineAsrModel.PARAKEET_TDT_V3,
    val postVadAgcEnabled: Boolean = true,
    val mtBeamWidth: Int = 1,
    val prefixStabilityK: Int = 2,
    val clauseMinWords: Int = 6,
    val sentenceOnlyClauseFlush: Boolean = false,
    val speechRate: Float = 1.0f,
    val voiceId: String = "alloy",
    val audioLockedWordHighlight: Boolean = true,
    val bargeInSensitivity: BargeInSensitivity = BargeInSensitivity.INSTANT,
    val hardwareAecEnabled: Boolean = true,
    val bluetoothPolicy: BluetoothPolicyOption = BluetoothPolicyOption.AUTO_LE_AUDIO_OR_ASYM,
    val allowLegacyScoFallback: Boolean = false,
    val thermalGuardEnabled: Boolean = true,
    val modelPackBaseUrl: String = "http://127.0.0.1:1327/models",
    val sourceLang: String = "auto",
    val targetLang: String = "en",
    val heardLanguages: List<String> = emptyList(),
    val readAloud: Boolean = true,
    val showOriginalWords: Boolean = true,
    val largeText: Boolean = false,
    val hasCompletedSetup: Boolean = true,
    val motionTrackingEnabled: Boolean = true,
    val themePreference: ThemePreference = ThemePreference.DARK_OBSIDIAN,
    val spatialAudioEnabled: Boolean = true,
    val spatialMixPolicy: SpatialMixPolicy = SpatialMixPolicy.SMART_STAGGER,
    val voiceCloningEnabled: Boolean = true,
    val audioWatermarkEnabled: Boolean = false,
    val tableStereoAssistEnabled: Boolean = false,
    val autoManageJabraSpatial: Boolean = true,
    val overlapSeparationEnabled: Boolean = true,
) {
    fun withPreset(newPreset: SpeedQualityPreset): InterpreterSettings = when (newPreset) {
        SpeedQualityPreset.ULTRA_FAST -> copy(
            preset = newPreset,
            eouEagerness = EouEagerness.HIGH,
            silenceTimeoutMs = 420,
            hardCapTimeoutMs = 1000,
            asrChunkWindowMs = 600,
            offlineAsrModel = OfflineAsrModel.PARAKEET_TDT_V3,
            mtBeamWidth = 1,
            prefixStabilityK = 1,
            clauseMinWords = 5,
            sentenceOnlyClauseFlush = false,
            speechRate = 1.10f,
        )

        SpeedQualityPreset.BALANCED -> copy(
            preset = newPreset,
            eouEagerness = EouEagerness.MEDIUM,
            silenceTimeoutMs = 650,
            hardCapTimeoutMs = 1500,
            asrChunkWindowMs = 900,
            offlineAsrModel = OfflineAsrModel.PARAKEET_TDT_V3,
            mtBeamWidth = 1,
            prefixStabilityK = 2,
            clauseMinWords = 6,
            sentenceOnlyClauseFlush = false,
            speechRate = 1.00f,
        )

        SpeedQualityPreset.MAX_ACCURACY -> copy(
            preset = newPreset,
            eouEagerness = EouEagerness.LOW,
            silenceTimeoutMs = 980,
            hardCapTimeoutMs = 2200,
            asrChunkWindowMs = 1400,
            offlineAsrModel = OfflineAsrModel.COHERE_TRANSCRIBE_NANO,
            mtBeamWidth = 2,
            prefixStabilityK = 3,
            clauseMinWords = 12,
            sentenceOnlyClauseFlush = true,
            speechRate = 1.00f,
        )
    }

    fun serverHostLabel(): String {
        val cleaned = serverUrl
            .removePrefix("https://")
            .removePrefix("http://")
            .substringBefore("/")
            .substringBefore(":")
            .ifBlank { "server" }
        return cleaned
    }
}
