package com.libretrans.engine

import android.Manifest
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.pm.PackageManager
import android.util.Log
import androidx.core.content.ContextCompat
import com.libretrans.R
import com.libretrans.audio.AudioRouter
import com.libretrans.audio.HeadingTracker
import com.libretrans.audio.InterpreterForegroundService
import com.libretrans.audio.JabraGnpController
import com.libretrans.audio.VoiceSnippetExtractor
import com.libretrans.audio.VoiceWordSnippet
import com.libretrans.audio.WavCodec
import com.libretrans.data.FeedbackCategory
import com.libretrans.data.FeedbackRepository
import com.libretrans.data.SessionRecorderRepository
import com.libretrans.data.SettingsRepository
import com.libretrans.domain.AcousticState
import com.libretrans.domain.BluetoothPolicyOption
import com.libretrans.domain.BluetoothRouteStatus
import com.libretrans.domain.ConnectionHealth
import com.libretrans.domain.ConversationTurn
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.JabraHeadsetStatus
import com.libretrans.domain.JabraSpatialMode
import com.libretrans.domain.LanguageOption
import com.libretrans.domain.ModelDownloadPlan
import com.libretrans.domain.ModelDownloadQueueState
import com.libretrans.domain.ModelPackDescriptor
import com.libretrans.domain.ModelWarmupStage
import com.libretrans.domain.ModelWarmupStageStatus
import com.libretrans.domain.ModelWarmupState
import com.libretrans.domain.PipelineTelemetry
import com.libretrans.domain.RecordedSessionSummary
import com.libretrans.domain.RuntimeMode
import com.libretrans.domain.SessionReplayProgress
import com.libretrans.domain.SnackbarNotice
import com.libretrans.domain.SpeakerMergePrompt
import com.libretrans.domain.SpeakerProfile
import com.libretrans.domain.SpeedQualityPreset
import com.libretrans.domain.StorageStatus
import com.libretrans.domain.ThermalLevel
import com.libretrans.domain.TurnStage
import com.libretrans.domain.VoiceComparePreviewState
import com.libretrans.nativecore.HostCapabilities
import com.libretrans.nativecore.LibreTransNative
import com.libretrans.nativecore.NativeSessionHandle
import com.libretrans.nativecore.SpeakerAssignmentResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.flow.updateAndGet
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.sqrt

data class LoopbackResult(
    val running: Boolean = false,
    val clipLabel: String = "",
    val modeUsed: RuntimeMode = RuntimeMode.ONLINE_SPEACHES,
    val sourceTranscript: String = "",
    val translatedText: String = "",
    val wordCount: Int = 0,
    val ttfaMs: Long = 0L,
    val totalMs: Long = 0L,
    val error: String? = null,
)

class InterpreterCoordinator(
    private val context: Context,
) : AutoCloseable {
    private class FloatArrayBuilder(initialCapacity: Int = 32_768) {
        private var buf = FloatArray(initialCapacity)
        var size: Int = 0
            private set

        private fun ensureCapacity(minCapacity: Int) {
            if (minCapacity <= buf.size) return
            var newCap = buf.size * 2
            while (newCap < minCapacity) newCap *= 2
            buf = buf.copyOf(newCap)
        }

        fun append(src: FloatArray, offset: Int = 0, length: Int = src.size) {
            if (length <= 0) return
            ensureCapacity(size + length)
            System.arraycopy(src, offset, buf, size, length)
            size += length
        }

        fun toFloatArray(): FloatArray = buf.copyOf(size)

        fun backingArray(): FloatArray = buf

        fun slice(fromIndex: Int, toIndex: Int = size): FloatArray {
            val lo = fromIndex.coerceIn(0, size)
            val hi = toIndex.coerceIn(lo, size)
            return buf.copyOfRange(lo, hi)
        }

        fun keepFrom(fromIndex: Int) {
            val lo = fromIndex.coerceIn(0, size)
            val rem = size - lo
            if (rem > 0 && lo > 0) {
                System.arraycopy(buf, lo, buf, 0, rem)
            }
            size = rem
        }

        fun clear() {
            size = 0
        }
    }

    private val coroutineExceptionHandler = CoroutineExceptionHandler { _, t ->
        Log.e("LibreTrans", "Uncaught coroutine exception", t)
    }
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate + coroutineExceptionHandler)
    private val modelsDir = File(context.filesDir, "models").apply { mkdirs() }

    val nativeSession = NativeSessionHandle(
        enableSme2 = false,
        isaOverride = null,
        pteDir = modelsDir.absolutePath,
    )
    val hostCapabilities: HostCapabilities = nativeSession.detectHostCapabilities()
    val settingsRepo = SettingsRepository(context)
    val feedbackRepo = FeedbackRepository(context)
    val sessionRecorder = SessionRecorderRepository(File(context.filesDir, "recorded_sessions"))
    val audioRouter = AudioRouter(context, nativeSession)
    val headingTracker = HeadingTracker(context)
    val jabraController = JabraGnpController(context)
    val vadAndEou = OnnxVadAndEou(modelsDir, context.applicationContext)
    val speakerEmbedding = SherpaSpeakerEmbedding(modelsDir, context.applicationContext)
    val localDiarizer = SherpaLocalDiarizer(modelsDir)
    val onlineEngine = OnlineSpeachesEngine()
    val speechSeparator = SpeechSeparationEngine(modelsDir, onlineEngine.httpClient)
    val offlineEngine = OfflineSme2Engine(modelsDir, vadAndEou, context.applicationContext)
    val packManager = ModelPackManager(modelsDir, onlineEngine.httpClient, context.applicationContext)

    private val _settings = MutableStateFlow(InterpreterSettings())
    val settings: StateFlow<InterpreterSettings> = _settings.asStateFlow()

    private val _settingsLoaded = MutableStateFlow(false)
    val settingsLoaded: StateFlow<Boolean> = _settingsLoaded.asStateFlow()

    private val _availableOfflinePairs = MutableStateFlow(setOf("de>en", "es>en", "es>de", "fr>en", "en>es"))
    val availableOfflinePairsFlow: StateFlow<Set<String>> = _availableOfflinePairs.asStateFlow()

    private val _acousticState = MutableStateFlow(AcousticState.IDLE)
    val acousticState: StateFlow<AcousticState> = _acousticState.asStateFlow()

    private val _isListening = MutableStateFlow(false)
    val isListening: StateFlow<Boolean> = _isListening.asStateFlow()

    private val _isFaceToFaceSplit = MutableStateFlow(false)
    val isFaceToFaceSplit: StateFlow<Boolean> = _isFaceToFaceSplit.asStateFlow()

    private val _turns = MutableStateFlow<List<ConversationTurn>>(emptyList())
    val turns: StateFlow<List<ConversationTurn>> = _turns.asStateFlow()

    private val _liveUnstableAsr = MutableStateFlow("")
    val liveUnstableAsr: StateFlow<String> = _liveUnstableAsr.asStateFlow()

    private val _telemetry = MutableStateFlow(
        PipelineTelemetry(
            isaLabel = hostCapabilities.isa,
            kernelLabel = hostCapabilities.encoderKernel,
        )
    )
    val telemetry: StateFlow<PipelineTelemetry> = _telemetry.asStateFlow()

    private val _connectionHealth = MutableStateFlow(ConnectionHealth())
    val connectionHealth: StateFlow<ConnectionHealth> = _connectionHealth.asStateFlow()

    private val _loopbackResult = MutableStateFlow(LoopbackResult())
    val loopbackResult: StateFlow<LoopbackResult> = _loopbackResult.asStateFlow()

    private val _snackbarEvents = MutableSharedFlow<SnackbarNotice>(extraBufferCapacity = 8)
    val snackbarEvents: SharedFlow<SnackbarNotice> = _snackbarEvents.asSharedFlow()

    private val _playingPreviewSpeakerId = MutableStateFlow<Int?>(null)
    val playingPreviewSpeakerId: StateFlow<Int?> = _playingPreviewSpeakerId.asStateFlow()

    private val _voiceComparePreview = MutableStateFlow<VoiceComparePreviewState?>(null)
    val voiceComparePreview: StateFlow<VoiceComparePreviewState?> = _voiceComparePreview.asStateFlow()

    private fun emitNotice(message: String, actionLabel: String? = null, onAction: (() -> Unit)? = null) {
        _snackbarEvents.tryEmit(SnackbarNotice(message, actionLabel, onAction))
    }

    private val _focusedSpeakerId = MutableStateFlow<Int?>(null)
    val focusedSpeakerId: StateFlow<Int?> = _focusedSpeakerId.asStateFlow()

    private val _speakers = MutableStateFlow<Map<Int, SpeakerProfile>>(emptyMap())
    val speakers: StateFlow<Map<Int, SpeakerProfile>> = _speakers.asStateFlow()

    private val _mergePrompts = MutableStateFlow<List<SpeakerMergePrompt>>(emptyList())
    val mergePrompts: StateFlow<List<SpeakerMergePrompt>> = _mergePrompts.asStateFlow()

    val headingDeg: StateFlow<Float> = headingTracker.headingDeg
    val hasMotionSensor: Boolean get() = headingTracker.hasSensor
    val jabraStatus: StateFlow<JabraHeadsetStatus> = jabraController.status

    val routeStatus: StateFlow<BluetoothRouteStatus> = audioRouter.routeStatus
    val rmsLevel: StateFlow<Float> = audioRouter.rmsLevel
    val micSilenced: StateFlow<Boolean> = audioRouter.micSilenced
    val feedbackCount: StateFlow<Int> = feedbackRepo.openCount
    val modelPacks: StateFlow<List<ModelPackDescriptor>> = packManager.packs
    val modelDownloadQueue: StateFlow<ModelDownloadQueueState> = packManager.queueState

    private val _modelDownloadPlan = MutableStateFlow(
        ModelRequirementsResolver.resolve(_settings.value, packManager.packs.value)
    )
    val modelDownloadPlan: StateFlow<ModelDownloadPlan> = _modelDownloadPlan.asStateFlow()

    private val _storageStatus = MutableStateFlow(StorageStatus())
    val storageStatus: StateFlow<StorageStatus> = _storageStatus.asStateFlow()

    private val _offlineSwitchPromptPlan = MutableStateFlow<ModelDownloadPlan?>(null)
    val offlineSwitchPromptPlan: StateFlow<ModelDownloadPlan?> = _offlineSwitchPromptPlan.asStateFlow()

    private val _modelWarmupState = MutableStateFlow(ModelWarmupState())
    val modelWarmupState: StateFlow<ModelWarmupState> = _modelWarmupState.asStateFlow()

    private val _recordedSessions = MutableStateFlow<List<RecordedSessionSummary>>(emptyList())
    val recordedSessions: StateFlow<List<RecordedSessionSummary>> = _recordedSessions.asStateFlow()

    private val _sessionReplayProgress = MutableStateFlow(SessionReplayProgress())
    val sessionReplayProgress: StateFlow<SessionReplayProgress> = _sessionReplayProgress.asStateFlow()

    @Volatile
    private var mergePromptsMutedForSession: Boolean = false
    @Volatile
    private var lastPlanTriggerReason: String = ""
    private var batchDownloadJob: Job? = null
    private var warmupJob: Job? = null
    private var sessionReplayJob: Job? = null
    private val warmupGeneration = AtomicLong(0L)

    private val activeEpoch = AtomicLong(0L)
    private val bargeInEpoch = AtomicLong(0L)
    private val inFlightTranslatingCount = AtomicInteger(0)
    private val trackEpochs = ConcurrentHashMap<Int, AtomicLong>()
    private val trackJobs = ConcurrentHashMap<Int, Job>()
    private val inFlightTurnJobs = ConcurrentHashMap<String, Job>()
    private class ScheduledTurnAudio(
        val turnId: String,
        var startMs: Long,
        var endMs: Long,
        val playbackOriginMs: Long = 0L,
    )
    private val trackSegmentLock = Any()
    private val trackTurnSegments = HashMap<Int, ArrayDeque<ScheduledTurnAudio>>()
    private val trackQueuedMsByTrack = HashMap<Int, Long>()
    private val lastPlayedMsByTrack = ConcurrentHashMap<Int, Long>()
    private val turnAudioLock = Any()
    private val turnAudioCache = LinkedHashMap<String, FloatArray>(48, 0.75f, true)
    private val replayTrackEpoch = AtomicLong(0L)
    private val replayJobRef = AtomicReference<Job?>(null)
    private val speakerVoiceProfiles = ConcurrentHashMap<Int, String>()
    private val speakerVoiceQuality = ConcurrentHashMap<Int, Float>()
    private val speakerOfflineVoiceQuality = ConcurrentHashMap<Int, Float>()
    private val enrollingSpeakers = ConcurrentHashMap.newKeySet<Int>()
    private val speakerReferenceClips = ConcurrentHashMap<Int, FloatArray>()
    private val speakerPreviewClips = ConcurrentHashMap<Int, FloatArray>()
    private val speakerNames = ConcurrentHashMap<Int, String>()
    private val mergedSpeakerRedirect = ConcurrentHashMap<Int, Int>()
    private val forgottenSpeakers = ConcurrentHashMap.newKeySet<Int>()
    private val dismissedMergePairs = ConcurrentHashMap.newKeySet<Long>()
    private val turnRawSpeechLock = Any()
    private val turnRawSpeechCache = LinkedHashMap<String, FloatArray>(24, 0.75f, true)
    private data class LastMergeUiSnapshot(
        val candidateId: Int,
        val targetId: Int,
        val candidateProfile: SpeakerProfile?,
        val targetPrevProfile: SpeakerProfile?,
        val movedTurnOriginals: Map<String, ConversationTurn>,
        val focusedSpeakerId: Int?,
        val candidateName: String?,
        val candidateRefClip: FloatArray?,
        val candidatePreviewClip: FloatArray?,
        val candidateVoiceProfile: String?,
    )
    @Volatile
    private var lastMergeSnapshot: LastMergeUiSnapshot? = null
    @Volatile
    private var lastAppliedEmbeddingProfile: String = ""
    @Volatile
    private var lastDetectedForeignLang: String? = null
    private val sessionProfilePrefix = "lt_${UUID.randomUUID().toString().take(6)}"
    private val assignMutex = Mutex()
    private val micBufferLock = Any()
    private val midDiarizeInFlight = AtomicBoolean(false)
    private data class MidDiarizeTask(
        val gen: Long,
        val checkedUpTo: Int,
        val deferred: CompletableDeferred<LocalDiarizationResult?>,
    )
    @Volatile
    private var activeMidDiarizeTask: MidDiarizeTask? = null
    private var idleEvictJob: Job? = null
    private data class PendingCapture(
        val pcm16k: FloatArray,
        val isReply: Boolean,
        val capturedBargeInEpoch: Long,
        val skipRedundantDiarization: Boolean,
        val captureGen: Long = 0L,
        val inflightMidDiarizeTask: MidDiarizeTask? = null,
    )
    private val turnDispatchChannel = Channel<PendingCapture>(Channel.UNLIMITED)

    @Volatile
    private var isForeground: Boolean = true
    private var settingsSaveJob: Job? = null

    private var captureGeneration = 0L
    private val speechBuffer = FloatArrayBuilder(32_768)
    private val preRollRing = FloatArray(PRE_ROLL_MAX_FRAMES * FRAME_SAMPLES)
    private var preRollWriteSlot = 0
    private var preRollCount = 0
    private var ambientFloorRms = 0.008f
    @Volatile
    private var inSpeech = false
    private var silenceFrames = 0
    private var speechFrames = 0
    private var lastChangeCheckSamples = 0
    private var lastSingleSpeakerCheckSamples = -1
    @Volatile
    private var replyAloudMode = false

    companion object {
        private const val PASSER_BY_TRACK_ID = -1
        private const val REPLAY_TRACK_ID = 1024
        private const val MAX_CACHED_AUDIO_TURNS = 40
        private const val FRAME_SAMPLES = 512
        private const val PRE_ROLL_MAX_FRAMES = 10
        private const val MAX_UTTERANCE_FRAMES = 480
        private const val MAX_UTTERANCE_SAMPLES = MAX_UTTERANCE_FRAMES * FRAME_SAMPLES
        private const val SOFT_MONOLOGUE_BREATH_SAMPLES = 64_000
        private const val SOFT_MONOLOGUE_DIP_SAMPLES = 96_000
        private const val SOFT_MONOLOGUE_HARD_SAMPLES = 120_000
        private const val DIARIZE_WINDOW_SAMPLES = 128_000
        private const val MID_DIARIZE_INTERVAL_SAMPLES = 40_000
        private const val MAX_TURNS = 300
        private const val MAX_SPEAKER_REF_CLIPS = 16
        private const val MAX_MERGE_PROMPTS = 5
        private const val SILERO_RMS_PREGATE = 0.00005f
        private const val SETTINGS_SAVE_DEBOUNCE_MS = 250L
    }

    private fun pushPreRollLocked(frame512: FloatArray) {
        val len = frame512.size.coerceAtMost(FRAME_SAMPLES)
        val dstOffset = preRollWriteSlot * FRAME_SAMPLES
        System.arraycopy(frame512, 0, preRollRing, dstOffset, len)
        if (len < FRAME_SAMPLES) {
            preRollRing.fill(0f, dstOffset + len, dstOffset + FRAME_SAMPLES)
        }
        preRollWriteSlot = (preRollWriteSlot + 1) % PRE_ROLL_MAX_FRAMES
        if (preRollCount < PRE_ROLL_MAX_FRAMES) preRollCount++
    }

    private fun flushPreRollIntoSpeechBufferLocked() {
        if (preRollCount == 0) return
        val oldestSlot = if (preRollCount < PRE_ROLL_MAX_FRAMES) 0 else preRollWriteSlot
        for (i in 0 until preRollCount) {
            val slot = (oldestSlot + i) % PRE_ROLL_MAX_FRAMES
            speechBuffer.append(preRollRing, slot * FRAME_SAMPLES, FRAME_SAMPLES)
        }
        preRollWriteSlot = 0
        preRollCount = 0
    }

    private fun clearPreRollLocked() {
        preRollWriteSlot = 0
        preRollCount = 0
    }

    private fun resolveLiveSpeakerId(speakerId: Int): Int? {
        if (speakerId < 0) return null
        var cur = speakerId
        var hops = 0
        while (hops < 16) {
            if (forgottenSpeakers.contains(cur)) return null
            val next = mergedSpeakerRedirect[cur] ?: return cur
            if (next == cur) return cur
            cur = next
            hops++
        }
        return if (forgottenSpeakers.contains(cur)) null else cur
    }

    private fun resolveAutoOtherLang(s: InterpreterSettings): String =
        lastDetectedForeignLang?.takeIf { it != s.targetLang }
            ?: s.heardLanguages.firstOrNull { it != s.targetLang }
            ?: if (s.targetLang == "en") "es" else "en"

    fun submitFeedback(
        category: FeedbackCategory,
        note: String,
        turnId: String? = null,
    ) {
        val turn = turnId?.let { id -> _turns.value.firstOrNull { it.id == id } }
        val settingsSnap = _settings.value
        val telemetrySnap = _telemetry.value
        val routeSnap = routeStatus.value
        val silencedSnap = micSilenced.value
        val speakersSnap = _speakers.value.size
        val turnsSnap = _turns.value.size
        scope.launch(Dispatchers.IO) {
            val res = feedbackRepo.recordFeedbackAsync(
                category = category,
                note = note,
                turn = turn,
                settings = settingsSnap,
                telemetry = telemetrySnap,
                routeStatus = routeSnap,
                micSilenced = silencedSnap,
                speakersCount = speakersSnap,
                turnsCount = turnsSnap,
            )
            res.onSuccess {
                emitNotice("Feedback saved (${category.label}) — queued for auto-improvement")
            }.onFailure { err ->
                emitNotice("Could not save feedback: ${err.message ?: "storage error"}")
            }
        }
    }

    private fun updateHeadingTrackerState() {
        if (isForeground && _isListening.value && _settings.value.motionTrackingEnabled) {
            headingTracker.start()
        } else {
            headingTracker.stop()
        }
    }

    fun onForegroundChanged(isForeground: Boolean) {
        this.isForeground = isForeground
        updateHeadingTrackerState()
    }

    fun onTrimMemory(level: Int) {
        if (_isListening.value && level <= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
            Log.i("LibreTransMem", "onTrimMemory(level=$level) ignored while actively listening")
            return
        }
        Log.i("LibreTransMem", "onTrimMemory(level=$level) — evicting separation sessions and idle offline models")
        synchronized(turnAudioLock) { turnAudioCache.clear() }
        scope.launch(Dispatchers.Default) {
            runCatching { LibreTransNative.evictSeparationSessions(0L) }
            runCatching { localDiarizer.evictNativeSessions(0L) }
            runCatching { offlineEngine.evictIdleModelsSafely() }
            if (!_isListening.value) {
                runCatching { localDiarizer.close() }
            }
        }
    }

    private fun nativeAudioConfigChanged(prev: InterpreterSettings, next: InterpreterSettings): Boolean =
        prev.eouEagerness != next.eouEagerness ||
            prev.silenceTimeoutMs != next.silenceTimeoutMs ||
            prev.hardCapTimeoutMs != next.hardCapTimeoutMs ||
            prev.clauseMinWords != next.clauseMinWords ||
            prev.sentenceOnlyClauseFlush != next.sentenceOnlyClauseFlush ||
            prev.postVadAgcEnabled != next.postVadAgcEnabled ||
            prev.bluetoothPolicy != next.bluetoothPolicy ||
            prev.allowLegacyScoFallback != next.allowLegacyScoFallback ||
            prev.hardwareAecEnabled != next.hardwareAecEnabled ||
            prev.spatialAudioEnabled != next.spatialAudioEnabled ||
            prev.spatialMixPolicy != next.spatialMixPolicy ||
            prev.motionTrackingEnabled != next.motionTrackingEnabled

    private fun evictOldestSpeakerRefIfFull(protectId: Int) {
        if (speakerReferenceClips.size < MAX_SPEAKER_REF_CLIPS) return
        val focused = _focusedSpeakerId.value
        val spkMap = _speakers.value
        val victim = speakerReferenceClips.keys
            .filter { it != protectId && it != focused }
            .minByOrNull { spkMap[it]?.lastHeardMs ?: 0L }
            ?: return
        speakerReferenceClips.remove(victim)
    }

    private fun appendTurnCapped(turn: ConversationTurn) {
        _turns.update { list ->
            val next = list + turn
            if (next.size > MAX_TURNS) next.takeLast(MAX_TURNS) else next
        }
    }

    init {
        audioRouter.startMonitoring()
        scope.launch(Dispatchers.IO) {
            importStagedExternalModels()
            refreshAvailableOfflinePairs()
            packManager.refreshInstalledStates()
            refreshModelPlanAndStorage()
            _recordedSessions.value = sessionRecorder.listSessions()
        }
        scope.launch {
            packManager.packs.collect { currentPacks ->
                val plan = ModelRequirementsResolver.resolve(
                    settings = _settings.value,
                    packs = currentPacks,
                    triggerReason = lastPlanTriggerReason,
                )
                _modelDownloadPlan.value = plan
                val prompt = _offlineSwitchPromptPlan.value
                if (prompt != null) {
                    if (plan.isOfflineReady) {
                        _offlineSwitchPromptPlan.value = null
                        if (_settings.value.runtimeMode == RuntimeMode.OFFLINE_SME2) {
                            val s = _settings.value
                            scope.launch(Dispatchers.Default) {
                                offlineEngine.warmUp(s.sourceLang, s.targetLang, s)
                            }
                        }
                    } else {
                        _offlineSwitchPromptPlan.value = plan
                    }
                }
            }
        }
        scope.launch(Dispatchers.Default) {
            for (pending in turnDispatchChannel) {
                if (!_isListening.value || pending.capturedBargeInEpoch != bargeInEpoch.get()) {
                    continue
                }
                try {
                    dispatchTurnWithOptionalDiarization(
                        captured = pending.pcm16k,
                        isReply = pending.isReply,
                        skipRedundantDiarization = pending.skipRedundantDiarization,
                        captureGen = pending.captureGen,
                        inflightMidDiarizeTask = pending.inflightMidDiarizeTask,
                    )
                } catch (e: CancellationException) {
                    throw e
                } catch (t: Throwable) {
                    Log.e("LibreTrans", "Turn dispatch failed unexpectedly", t)
                }
            }
        }
        scope.launch {
            val loaded = runCatching { settingsRepo.settingsFlow.first() }
                .getOrDefault(InterpreterSettings())
            _settings.value = loaded
            applySettingsToNativeAndAudio(loaded)
            _modelDownloadPlan.value = ModelRequirementsResolver.resolve(loaded, packManager.packs.value)
            _settingsLoaded.value = true
        }
        scope.launch {
            audioRouter.routeStatus.collectLatest { status ->
                val s = _settings.value
                val bypassSpatial = !s.spatialAudioEnabled ||
                    s.bluetoothPolicy == BluetoothPolicyOption.SPEAKERPHONE ||
                    status.scoDowngradeDetected
                nativeSession.setSpatialConfig(
                    policy = s.spatialMixPolicy.wireValue,
                    spatialBypass = bypassSpatial,
                    watermarkEnabled = false,
                )
            }
        }
        scope.launch {
            audioRouter.micSilenced.collectLatest { silenced ->
                if (silenced && _isListening.value) {
                    emitNotice("Microphone muted by another app — bring LibreTrans to foreground")
                }
            }
        }
        scope.launch {
            InterpreterForegroundService.controlEvents.collect { action ->
                when (action) {
                    InterpreterForegroundService.ACTION_TOGGLE_PAUSE -> toggleListening()
                    InterpreterForegroundService.ACTION_REPLY_ALOUD -> triggerReplyAloud()
                }
            }
        }
    }

    private fun applySettingsToNativeAndAudio(s: InterpreterSettings) {
        nativeSession.configure(
            eagerness = s.eouEagerness.wireValue,
            minDelayMs = (s.silenceTimeoutMs * 0.55f).toInt().coerceAtLeast(200),
            maxDelayMs = s.silenceTimeoutMs,
            hardCapMs = s.hardCapTimeoutMs,
            clauseMinWords = s.clauseMinWords,
            sentenceOnly = s.sentenceOnlyClauseFlush,
            enableAgc = s.postVadAgcEnabled,
            btProfile = s.bluetoothPolicy.wireValue,
            allowScoFallback = s.allowLegacyScoFallback,
            enableAec = s.hardwareAecEnabled,
        )
        audioRouter.updatePolicy(
            policy = s.bluetoothPolicy,
            allowScoFallback = s.allowLegacyScoFallback,
            hardwareAec = s.hardwareAecEnabled,
        )
        val bypassSpatial = !s.spatialAudioEnabled ||
            s.bluetoothPolicy == BluetoothPolicyOption.SPEAKERPHONE ||
            routeStatus.value.scoDowngradeDetected
        nativeSession.setSpatialConfig(
            policy = s.spatialMixPolicy.wireValue,
            spatialBypass = bypassSpatial,
            watermarkEnabled = false,
        )
        updateHeadingTrackerState()
    }

    private fun importStagedExternalModels() {
        val stagedDir = runCatching { context.getExternalFilesDir("models") }.getOrNull() ?: return
        if (!stagedDir.isDirectory) return
        val files = stagedDir.walkTopDown().filter { it.isFile && !it.name.endsWith(".pending") }.toList()
        if (files.isEmpty()) return
        var importedFiles = 0
        var importedBytes = 0L
        for (src in files) {
            val rel = runCatching { src.relativeTo(stagedDir).path }.getOrNull() ?: continue
            if (rel.isEmpty() || rel.contains("..")) continue
            val dst = File(modelsDir, rel)
            val srcLen = src.length()
            if (dst.isFile && dst.length() == srcLen) {
                runCatching { src.delete() }
                continue
            }
            dst.parentFile?.mkdirs()
            val tmp = File(dst.parentFile, "${dst.name}.import.tmp")
            val copiedOk = runCatching {
                src.inputStream().use { input ->
                    tmp.outputStream().use { output ->
                        input.copyTo(output, bufferSize = 256 * 1024)
                    }
                }
                if (tmp.length() == srcLen) {
                    if (dst.exists()) dst.delete()
                    tmp.renameTo(dst)
                } else {
                    false
                }
            }.getOrDefault(false)
            if (copiedOk) {
                importedFiles++
                importedBytes += srcLen
                runCatching { src.delete() }
            } else {
                runCatching { tmp.delete() }
                Log.w("LibreTrans", "Failed to import staged model $rel")
            }
        }
        stagedDir.walkBottomUp().forEach { dir ->
            if (dir != stagedDir && dir.isDirectory && dir.listFiles().isNullOrEmpty()) {
                runCatching { dir.delete() }
            }
        }
        if (importedFiles > 0) {
            Log.i(
                "LibreTrans",
                "Imported $importedFiles staged offline model files (${importedBytes / (1024 * 1024)} MB) into ${modelsDir.absolutePath}",
            )
        }
    }

    private fun computeAvailableOfflinePairs(): Set<String> {
        val pairs = linkedSetOf<String>()
        val pteRegex = Regex("^opus_mt_([a-z]{2})_([a-z]{2})_(?:encoder|enc_kv_int8|enc_kv_int4)\\.pte$")
        modelsDir.listFiles()?.forEach { f ->
            val m = pteRegex.matchEntire(f.name) ?: return@forEach
            val src = m.groupValues[1]
            val tgt = m.groupValues[2]
            if (offlineEngine.hasRealModelsForPair(src, tgt)) {
                pairs.add("$src>$tgt")
            }
        }
        if (pairs.isEmpty()) {
            pairs.addAll(listOf("de>en", "es>en", "es>de", "fr>en", "en>es"))
        }
        return pairs
    }

    private fun refreshAvailableOfflinePairs() {
        _availableOfflinePairs.value = computeAvailableOfflinePairs()
    }

    fun availableOfflinePairs(): Set<String> = _availableOfflinePairs.value

    fun completeSetup() {
        updateSettings { it.copy(hasCompletedSetup = true) }
    }

    fun setTwelveOClock() {
        headingTracker.setTwelveOClock()
    }

    fun refreshJabraStatus() {
        scope.launch {
            jabraController.refreshStatus()
        }
    }

    fun setJabraSpatialMode(mode: JabraSpatialMode) {
        scope.launch {
            val res = jabraController.setSpatialMode(mode)
            if (res.lastError != null) {
                emitNotice("Jabra: ${res.lastError}")
            } else if (res.connected) {
                emitNotice("${res.deviceName ?: "Jabra"}: ${res.mode.label}")
            }
        }
    }

    fun renameSpeaker(speakerId: Int, rawName: String) {
        val liveId = resolveLiveSpeakerId(speakerId) ?: return
        val trimmed = rawName.trim().take(14)
        if (trimmed.isEmpty()) {
            speakerNames.remove(liveId)
        } else {
            speakerNames[liveId] = trimmed
        }
        val display = speakerNames[liveId] ?: "Speaker ${liveId + 1}"
        _speakers.update { map ->
            val existing = map[liveId] ?: return@update map
            map + (liveId to existing.copy(customName = trimmed.ifEmpty { null }))
        }
        _turns.update { list ->
            list.map { turn ->
                if (!turn.isPasserBy && turn.speakerId == liveId) {
                    turn.copy(speakerLabel = display)
                } else {
                    turn
                }
            }
        }
    }

    fun forgetSpeaker(speakerId: Int) {
        forgottenSpeakers.add(speakerId)
        trackEpochs[speakerId]?.incrementAndGet()
        onlineEngine.cancelTrackCalls(speakerId)
        if (_playingPreviewSpeakerId.value == speakerId ||
            _voiceComparePreview.value?.let { it.speakerAId == speakerId || it.speakerBId == speakerId } == true
        ) {
            stopReplayPreview()
        }
        scope.launch {
            assignMutex.withLock {
                val label = speakerNames[speakerId] ?: _speakers.value[speakerId]?.displayName() ?: "Speaker ${speakerId + 1}"
                mergedSpeakerRedirect.remove(speakerId)
                nativeSession.forgetSpeaker(speakerId)
                offlineEngine.forgetOfflineSpeakerVoice(speakerId)
                trackJobs.remove(speakerId)?.cancel()
                clearTrackSegments(speakerId)
                lastPlayedMsByTrack.remove(speakerId)
                speakerVoiceProfiles.remove(speakerId)
                speakerVoiceQuality.remove(speakerId)
                speakerOfflineVoiceQuality.remove(speakerId)
                enrollingSpeakers.remove(speakerId)
                speakerReferenceClips.remove(speakerId)
                speakerPreviewClips.remove(speakerId)
                speakerNames.remove(speakerId)
                if (lastMergeSnapshot?.candidateId == speakerId || lastMergeSnapshot?.targetId == speakerId) {
                    lastMergeSnapshot = null
                }
                _speakers.update { it - speakerId }
                _mergePrompts.update { list ->
                    list.filterNot { it.candidateSpeakerId == speakerId || it.existingSpeakerId == speakerId }
                }
                if (_focusedSpeakerId.value == speakerId) {
                    _focusedSpeakerId.value = null
                    nativeSession.setFocusTrack(null)
                }
                emitNotice("Forgot $label")
            }
        }
    }

    fun stopReplayPreview() {
        replayJobRef.getAndSet(null)?.cancel()
        replayTrackEpoch.incrementAndGet()
        nativeSession.bargeInTrack(REPLAY_TRACK_ID)
        clearTrackSegments(REPLAY_TRACK_ID)
        lastPlayedMsByTrack.remove(REPLAY_TRACK_ID)
        _playingPreviewSpeakerId.value = null
        _voiceComparePreview.value = null
    }

    fun playSpeakerVoiceSample(speakerId: Int) {
        val liveId = resolveLiveSpeakerId(speakerId) ?: return
        if (_playingPreviewSpeakerId.value == liveId && _voiceComparePreview.value == null) {
            stopReplayPreview()
            return
        }
        val clip16k = speakerPreviewClips[liveId] ?: speakerReferenceClips[liveId]
        if (clip16k == null || clip16k.size < 3200) {
            emitNotice("No voice sample recorded yet")
            return
        }
        replayJobRef.getAndSet(null)?.cancel()
        val myReplayEpoch = replayTrackEpoch.incrementAndGet()
        nativeSession.bargeInTrack(REPLAY_TRACK_ID)
        clearTrackSegments(REPLAY_TRACK_ID)
        lastPlayedMsByTrack.remove(REPLAY_TRACK_ID)
        _voiceComparePreview.value = null
        _playingPreviewSpeakerId.value = liveId

        val job = scope.launch(Dispatchers.Default) {
            try {
                val trimmed = if (clip16k.size > 48_000) clip16k.copyOfRange(0, 48_000) else clip16k
                val (rms, _) = estimateRmsAndPeak(trimmed)
                val boosted = if (rms > 1e-4f) {
                    val gain = (0.12f / rms).coerceIn(0.4f, 6.0f)
                    FloatArray(trimmed.size) { (trimmed[it] * gain).coerceIn(-0.95f, 0.95f) }
                } else {
                    trimmed
                }
                val pcm24k = WavCodec.resampleLinear(boosted, 16_000, 24_000)
                if (replayTrackEpoch.get() != myReplayEpoch || pcm24k.isEmpty()) return@launch
                val az = _speakers.value[liveId]?.azimuthDeg ?: 0f
                nativeSession.pushTrackPcm24k(
                    trackId = REPLAY_TRACK_ID,
                    epoch = myReplayEpoch,
                    pcm24k = pcm24k,
                    azimuthDeg = az,
                    cloned = false,
                    offline = true,
                    speakerId = liveId.coerceAtLeast(0),
                )
                ensureSpatialOutputRunning(isReplyAloud = false)
                val durMs = ((pcm24k.size * 1000L) / 24_000L).coerceIn(400L, 4000L)
                delay(durMs + 120L)
            } finally {
                if (replayTrackEpoch.get() == myReplayEpoch) {
                    _playingPreviewSpeakerId.value = null
                }
            }
        }
        replayJobRef.set(job)
    }

    private fun extractSpeakerWordSnippet(speakerId: Int): VoiceWordSnippet? {
        val liveId = resolveLiveSpeakerId(speakerId) ?: return null
        val turnsSnapshot = _turns.value
        val candidateTurns = turnsSnapshot
            .asReversed()
            .filter { !it.isPasserBy && (resolveLiveSpeakerId(it.speakerId) ?: it.speakerId) == liveId }
        var bestAudio: FloatArray? = null
        var bestText = ""
        synchronized(turnRawSpeechLock) {
            for (t in candidateTurns) {
                val raw = turnRawSpeechCache[t.id] ?: continue
                if (raw.size < 3_200) continue
                val spoken = t.sourceCommitted.ifBlank { t.translatedText }.trim()
                if (bestAudio == null || (raw.size >= 16_000 && spoken.isNotBlank())) {
                    bestAudio = raw.copyOf()
                    bestText = spoken
                    if (raw.size >= 16_000 && spoken.isNotBlank()) break
                }
            }
        }
        val audio = bestAudio ?: (speakerPreviewClips[liveId] ?: speakerReferenceClips[liveId])?.copyOf()
        if (audio == null || audio.size < 3_200) return null
        val text = bestText.ifBlank {
            candidateTurns.firstOrNull { it.sourceCommitted.isNotBlank() }?.sourceCommitted
                ?: _speakers.value[liveId]?.lastQuote.orEmpty()
        }
        return VoiceSnippetExtractor.extractOneSecondWordSnippet(audio, text)
    }

    fun playMergeVoiceComparison(speakerAId: Int, speakerBId: Int) {
        val liveA = resolveLiveSpeakerId(speakerAId) ?: return
        val liveB = resolveLiveSpeakerId(speakerBId) ?: return
        if (liveA == liveB) return
        val current = _voiceComparePreview.value
        if (current != null && current.matchesPair(liveA, liveB)) {
            stopReplayPreview()
            return
        }
        replayJobRef.getAndSet(null)?.cancel()
        val myReplayEpoch = replayTrackEpoch.incrementAndGet()
        nativeSession.bargeInTrack(REPLAY_TRACK_ID)
        clearTrackSegments(REPLAY_TRACK_ID)
        lastPlayedMsByTrack.remove(REPLAY_TRACK_ID)

        val initialState = VoiceComparePreviewState(
            speakerAId = liveA,
            speakerBId = liveB,
            activePhase = 0,
            wordExcerptA = _speakers.value[liveA]?.sampleWordExcerpt.orEmpty(),
            wordExcerptB = _speakers.value[liveB]?.sampleWordExcerpt.orEmpty(),
        )
        _voiceComparePreview.value = initialState
        _playingPreviewSpeakerId.value = liveA

        val job = scope.launch(Dispatchers.Default) {
            try {
                val snippetA = extractSpeakerWordSnippet(liveA)
                val snippetB = extractSpeakerWordSnippet(liveB)
                if (replayTrackEpoch.get() != myReplayEpoch) return@launch
                if (snippetA == null && snippetB == null) {
                    emitNotice("No voice samples recorded yet")
                    return@launch
                }
                if (snippetA == null || snippetB == null) {
                    val onlyId = if (snippetA != null) liveA else liveB
                    val onlySnip = snippetA ?: snippetB ?: return@launch
                    _voiceComparePreview.value = null
                    _playingPreviewSpeakerId.value = onlyId
                    val pcm24 = WavCodec.resampleLinear(onlySnip.pcm16k, 16_000, 24_000)
                    if (replayTrackEpoch.get() != myReplayEpoch || pcm24.isEmpty()) return@launch
                    val az = _speakers.value[onlyId]?.azimuthDeg ?: 0f
                    nativeSession.pushTrackPcm24k(
                        trackId = REPLAY_TRACK_ID,
                        epoch = myReplayEpoch,
                        pcm24k = pcm24,
                        azimuthDeg = az,
                        cloned = false,
                        offline = true,
                        speakerId = onlyId.coerceAtLeast(0),
                    )
                    ensureSpatialOutputRunning(isReplyAloud = false)
                    val durMs = ((pcm24.size * 1000L) / 24_000L).coerceIn(300L, 1200L)
                    delay(durMs + 140L)
                    return@launch
                }

                if (snippetA.wordExcerpt.isNotBlank() || snippetB.wordExcerpt.isNotBlank()) {
                    _speakers.update { map ->
                        var next = map
                        if (snippetA.wordExcerpt.isNotBlank()) {
                            next[liveA]?.let { next = next + (liveA to it.copy(sampleWordExcerpt = snippetA.wordExcerpt)) }
                        }
                        if (snippetB.wordExcerpt.isNotBlank()) {
                            next[liveB]?.let { next = next + (liveB to it.copy(sampleWordExcerpt = snippetB.wordExcerpt)) }
                        }
                        next
                    }
                }

                val compareState = VoiceComparePreviewState(
                    speakerAId = liveA,
                    speakerBId = liveB,
                    activePhase = 0,
                    wordExcerptA = snippetA.wordExcerpt,
                    wordExcerptB = snippetB.wordExcerpt,
                )
                _voiceComparePreview.value = compareState
                _playingPreviewSpeakerId.value = liveA

                val pcm24A = WavCodec.resampleLinear(snippetA.pcm16k, 16_000, 24_000)
                val pcm24B = WavCodec.resampleLinear(snippetB.pcm16k, 16_000, 24_000)
                if (replayTrackEpoch.get() != myReplayEpoch) return@launch

                val azA = _speakers.value[liveA]?.azimuthDeg ?: -25f
                val azB = _speakers.value[liveB]?.azimuthDeg ?: 25f
                Log.i(
                    "LibreTransAudio",
                    "Merge 1s+1s compare: spkA=$liveA (${snippetA.durationMs}ms '${snippetA.wordExcerpt}') -> spkB=$liveB (${snippetB.durationMs}ms '${snippetB.wordExcerpt}')",
                )

                nativeSession.pushTrackPcm24k(
                    trackId = REPLAY_TRACK_ID,
                    epoch = myReplayEpoch,
                    pcm24k = pcm24A,
                    azimuthDeg = azA,
                    cloned = false,
                    offline = true,
                    speakerId = liveA.coerceAtLeast(0),
                )
                ensureSpatialOutputRunning(isReplyAloud = false)
                val durAMs = ((pcm24A.size * 1000L) / 24_000L).coerceIn(300L, 1200L)
                delay(durAMs)
                if (replayTrackEpoch.get() != myReplayEpoch) return@launch

                _voiceComparePreview.value = compareState.copy(activePhase = -1)
                _playingPreviewSpeakerId.value = null
                delay(220L)
                if (replayTrackEpoch.get() != myReplayEpoch) return@launch

                _voiceComparePreview.value = compareState.copy(activePhase = 1)
                _playingPreviewSpeakerId.value = liveB
                nativeSession.pushTrackPcm24k(
                    trackId = REPLAY_TRACK_ID,
                    epoch = myReplayEpoch,
                    pcm24k = pcm24B,
                    azimuthDeg = azB,
                    cloned = false,
                    offline = true,
                    speakerId = liveB.coerceAtLeast(0),
                )
                ensureSpatialOutputRunning(isReplyAloud = false)
                val durBMs = ((pcm24B.size * 1000L) / 24_000L).coerceIn(300L, 1200L)
                delay(durBMs + 140L)
            } finally {
                if (replayTrackEpoch.get() == myReplayEpoch) {
                    _voiceComparePreview.value = null
                    _playingPreviewSpeakerId.value = null
                }
            }
        }
        replayJobRef.set(job)
    }

    fun skipMergePrompt(candidateId: Int, existingId: Int) {
        _mergePrompts.update { list ->
            list.filterNot { it.candidateSpeakerId == candidateId && it.existingSpeakerId == existingId }
        }
    }

    fun clearAllMergePrompts() {
        _mergePrompts.value.forEach { p ->
            val pairKey = (p.candidateSpeakerId.toLong() shl 32) or (p.existingSpeakerId.toLong() and 0xFFFF_FFFFL)
            dismissedMergePairs.add(pairKey)
        }
        _mergePrompts.value = emptyList()
    }

    fun dismissMergePromptsForSession() {
        mergePromptsMutedForSession = true
        clearAllMergePrompts()
        emitNotice("Voice merge prompts hidden for this session")
    }

    fun mergeSpeakersManual(fromSpeakerId: Int, intoSpeakerId: Int) {
        resolveMergePrompt(candidateId = fromSpeakerId, existingId = intoSpeakerId, samePerson = true)
    }

    fun undoLastSpeakerMerge() {
        scope.launch {
            assignMutex.withLock {
                val snap = lastMergeSnapshot ?: return@withLock
                val nativeRes = nativeSession.undoLastSpeakerMerge()
                if (!nativeRes.ok) {
                    lastMergeSnapshot = null
                    return@withLock
                }
                lastMergeSnapshot = null
                mergedSpeakerRedirect.remove(snap.candidateId)
                if (snap.candidateName != null) {
                    speakerNames[snap.candidateId] = snap.candidateName
                }
                if (snap.candidateRefClip != null) {
                    speakerReferenceClips[snap.candidateId] = snap.candidateRefClip
                }
                if (snap.candidatePreviewClip != null) {
                    speakerPreviewClips[snap.candidateId] = snap.candidatePreviewClip
                }
                if (snap.candidateVoiceProfile != null) {
                    speakerVoiceProfiles[snap.candidateId] = snap.candidateVoiceProfile
                }
                _speakers.update { current ->
                    var next = current
                    snap.candidateProfile?.let { next = next + (snap.candidateId to it) }
                    if (snap.targetPrevProfile != null && next.containsKey(snap.targetId)) {
                        next = next + (snap.targetId to snap.targetPrevProfile)
                    }
                    next
                }
                _turns.update { current ->
                    current.map { t ->
                        val orig = snap.movedTurnOriginals[t.id]
                        if (orig != null) {
                            t.copy(
                                speakerId = orig.speakerId,
                                speakerLabel = orig.speakerLabel,
                                azimuthDeg = orig.azimuthDeg,
                                hasDirection = orig.hasDirection,
                                seatLabel = orig.seatLabel,
                                uncertaintyDeg = orig.uncertaintyDeg,
                                altAzimuthDeg = orig.altAzimuthDeg,
                            )
                        } else {
                            t
                        }
                    }
                }
                val restoredFocus = snap.focusedSpeakerId?.takeIf { _speakers.value.containsKey(it) }
                _focusedSpeakerId.value = restoredFocus
                nativeSession.setFocusTrack(restoredFocus)
                emitNotice("Undid merge")
            }
        }
    }

    fun reassignTurnToSpeaker(turnId: String, targetSpeakerId: Int) {
        scope.launch {
            assignMutex.withLock {
                val liveTarget = resolveLiveSpeakerId(targetSpeakerId) ?: return@withLock
                val targetSpk = _speakers.value[liveTarget] ?: return@withLock
                val targetLabel = speakerNames[liveTarget] ?: targetSpk.displayName()
                var movedQuote = ""
                _turns.update { list ->
                    list.map { turn ->
                        if (turn.id == turnId && !turn.isPasserBy) {
                            movedQuote = turn.translatedText.ifBlank { turn.sourceCommitted }
                            turn.copy(
                                speakerId = liveTarget,
                                speakerLabel = targetLabel,
                                azimuthDeg = targetSpk.azimuthDeg ?: 0f,
                                hasDirection = targetSpk.azimuthDeg != null,
                                seatLabel = targetSpk.seatLabel,
                                uncertaintyDeg = targetSpk.uncertaintyDeg,
                                altAzimuthDeg = targetSpk.altAzimuthDeg,
                            )
                        } else {
                            turn
                        }
                    }
                }
                if (movedQuote.isNotBlank()) {
                    _speakers.update { map ->
                        val prev = map[liveTarget] ?: return@update map
                        map + (liveTarget to prev.copy(lastQuote = movedQuote))
                    }
                }
                emitNotice("Moved line to $targetLabel")
            }
        }
    }

    fun splitTurnToNewSpeaker(turnId: String) {
        scope.launch(Dispatchers.Default) {
            val rawSpeech = synchronized(turnRawSpeechLock) { turnRawSpeechCache[turnId] }
            val emb = if (rawSpeech != null && rawSpeech.size >= 3200) {
                speakerEmbedding.extractEmbedding16k(rawSpeech)
            } else {
                FloatArray(0)
            }
            assignMutex.withLock {
                val turn = _turns.value.firstOrNull { it.id == turnId && !it.isPasserBy } ?: return@withLock
                lastMergeSnapshot = null
                val assigned = nativeSession.createExplicitSpeaker(emb, rawSpeech ?: FloatArray(0), 0f, 0f)
                val newId = assigned.speakerId
                val newLabel = "Speaker ${newId + 1}"
                val nowMs = System.currentTimeMillis()
                if (rawSpeech != null && rawSpeech.size >= 3200) {
                    speakerPreviewClips[newId] = rawSpeech.copyOfRange(0, minOf(rawSpeech.size, 48_000))
                    if (rawSpeech.size >= 16_000) {
                        evictOldestSpeakerRefIfFull(protectId = newId)
                        speakerReferenceClips[newId] = rawSpeech.copyOfRange(0, minOf(rawSpeech.size, 64_000))
                    }
                }
                val quote = turn.translatedText.ifBlank { turn.sourceCommitted }
                val splitExcerpt = if (rawSpeech != null && rawSpeech.size >= 3200) {
                    VoiceSnippetExtractor.extractOneSecondWordSnippet(
                        rawSpeech,
                        turn.sourceCommitted.ifBlank { quote },
                    ).wordExcerpt
                } else {
                    ""
                }
                _speakers.update { map ->
                    map + (
                        newId to SpeakerProfile(
                            id = newId,
                            azimuthDeg = assigned.azimuthDeg,
                            uncertaintyDeg = assigned.uncertaintyDeg,
                            altAzimuthDeg = assigned.altAzimuthDeg,
                            seatLabel = assigned.seatLabel,
                            lastHeardMs = nowMs,
                            hasVoiceSample = rawSpeech != null && rawSpeech.size >= 3200,
                            lastQuote = quote,
                            sampleWordExcerpt = splitExcerpt,
                        )
                    )
                }
                _turns.update { list ->
                    list.map {
                        if (it.id == turnId) {
                            it.copy(
                                speakerId = newId,
                                speakerLabel = newLabel,
                                azimuthDeg = assigned.azimuthDeg,
                                hasDirection = assigned.hasDirection,
                                seatLabel = assigned.seatLabel,
                                uncertaintyDeg = assigned.uncertaintyDeg,
                                altAzimuthDeg = assigned.altAzimuthDeg,
                            )
                        } else {
                            it
                        }
                    }
                }
                emitNotice("Split line to $newLabel")
            }
        }
    }

    fun resolveMergePrompt(candidateId: Int, existingId: Int, samePerson: Boolean) {
        val pairKey = (candidateId.toLong() shl 32) or (existingId.toLong() and 0xFFFF_FFFFL)
        dismissedMergePairs.add(pairKey)
        if (!samePerson) {
            nativeSession.markSpeakersDifferent(candidateId, existingId)
            _mergePrompts.update { list ->
                list.filterNot { it.candidateSpeakerId == candidateId && it.existingSpeakerId == existingId }
            }
            return
        }

        scope.launch {
            assignMutex.withLock {
                val resolvedCandidate = resolveLiveSpeakerId(candidateId)
                val resolvedTarget = resolveLiveSpeakerId(existingId)
                if (resolvedCandidate != candidateId || resolvedTarget == null || resolvedTarget == candidateId) {
                    _mergePrompts.update { list ->
                        list.filterNot { it.candidateSpeakerId == candidateId && it.existingSpeakerId == existingId }
                    }
                    return@withLock
                }
                stopReplayPreview()

                val candLabel = speakerNames[candidateId] ?: _speakers.value[candidateId]?.displayName() ?: "Speaker ${candidateId + 1}"
                val speakersBefore = _speakers.value
                val movedTurnsBefore = _turns.value
                    .filter { !it.isPasserBy && it.speakerId == candidateId }
                    .associateBy { it.id }
                val snapshotBefore = LastMergeUiSnapshot(
                    candidateId = candidateId,
                    targetId = resolvedTarget,
                    candidateProfile = speakersBefore[candidateId],
                    targetPrevProfile = speakersBefore[resolvedTarget],
                    movedTurnOriginals = movedTurnsBefore,
                    focusedSpeakerId = _focusedSpeakerId.value,
                    candidateName = speakerNames[candidateId],
                    candidateRefClip = speakerReferenceClips[candidateId],
                    candidatePreviewClip = speakerPreviewClips[candidateId],
                    candidateVoiceProfile = speakerVoiceProfiles[candidateId],
                )

                val mergedNative = nativeSession.mergeSpeakers(candidateId, resolvedTarget)
                if (!mergedNative) {
                    _mergePrompts.update { list ->
                        list.filterNot { it.candidateSpeakerId == candidateId && it.existingSpeakerId == existingId }
                    }
                    return@withLock
                }
                lastMergeSnapshot = snapshotBefore

                mergedSpeakerRedirect[candidateId] = resolvedTarget
                trackEpochs[candidateId]?.incrementAndGet()
                onlineEngine.cancelTrackCalls(candidateId)
                trackJobs.remove(candidateId)?.cancel()
                clearTrackSegments(candidateId)
                lastPlayedMsByTrack.remove(candidateId)
                _mergePrompts.update { list ->
                    list.filterNot { it.candidateSpeakerId == candidateId || it.existingSpeakerId == candidateId }
                }
                if (!speakerVoiceProfiles.containsKey(resolvedTarget)) {
                    speakerVoiceProfiles.remove(candidateId)?.let { speakerVoiceProfiles[resolvedTarget] = it }
                } else {
                    speakerVoiceProfiles.remove(candidateId)
                }
                if (!speakerReferenceClips.containsKey(resolvedTarget)) {
                    speakerReferenceClips.remove(candidateId)?.let { speakerReferenceClips[resolvedTarget] = it }
                } else {
                    speakerReferenceClips.remove(candidateId)
                }
                if (!speakerPreviewClips.containsKey(resolvedTarget)) {
                    speakerPreviewClips.remove(candidateId)?.let { speakerPreviewClips[resolvedTarget] = it }
                } else {
                    speakerPreviewClips.remove(candidateId)
                }
                val targetDisplay = speakerNames[resolvedTarget] ?: "Speaker ${resolvedTarget + 1}"
                var targetAz = 0f
                var targetHasDir = true
                var targetSeat = ""
                var targetAlive = false
                _speakers.update { map ->
                    val cand = map[candidateId]
                    val dest = map[resolvedTarget]
                    if (dest != null) {
                        targetAlive = true
                        targetAz = dest.azimuthDeg ?: 0f
                        targetHasDir = dest.azimuthDeg != null
                        targetSeat = dest.seatLabel
                        val merged = dest.copy(
                            lastHeardMs = maxOf(dest.lastHeardMs, cand?.lastHeardMs ?: 0L),
                            isVoiceCloned = dest.isVoiceCloned || (cand?.isVoiceCloned == true),
                            hasVoiceSample = dest.hasVoiceSample || (cand?.hasVoiceSample == true),
                            lastQuote = dest.lastQuote.ifBlank { cand?.lastQuote.orEmpty() },
                            uncertaintyDeg = (dest.uncertaintyDeg - 4f).coerceAtLeast(14f),
                        )
                        (map - candidateId) + (resolvedTarget to merged)
                    } else {
                        map - candidateId
                    }
                }
                if (_focusedSpeakerId.value == candidateId) {
                    val nextFocus = if (targetAlive) resolvedTarget else null
                    _focusedSpeakerId.value = nextFocus
                    nativeSession.setFocusTrack(nextFocus)
                }
                _turns.update { list ->
                    list.map { turn ->
                        if (!turn.isPasserBy && turn.speakerId == candidateId) {
                            turn.copy(
                                speakerId = resolvedTarget,
                                speakerLabel = targetDisplay,
                                azimuthDeg = targetAz,
                                hasDirection = targetHasDir,
                                seatLabel = targetSeat,
                            )
                        } else {
                            turn
                        }
                    }
                }
                emitNotice(
                    message = "Merged $candLabel into $targetDisplay",
                    actionLabel = "Undo",
                    onAction = { undoLastSpeakerMerge() },
                )
            }
        }
    }

    fun updateSettings(transform: (InterpreterSettings) -> InterpreterSettings) {
        var prev: InterpreterSettings? = null
        val next = _settings.updateAndGet { cur ->
            prev = cur
            transform(cur)
        }
        val old = prev
        if (old == null || nativeAudioConfigChanged(old, next)) {
            applySettingsToNativeAndAudio(next)
        }
        if (old != null && (old.sourceLang != next.sourceLang || old.targetLang != next.targetLang)) {
            lastDetectedForeignLang = null
            offlineEngine.resetLanguageMemory()
        }
        if (old != null && old.speakerMergePromptsEnabled && !next.speakerMergePromptsEnabled) {
            _mergePrompts.value = emptyList()
        }
        if (old != null && old.recordSessionsForReplay && !next.recordSessionsForReplay) {
            sessionRecorder.startNewSession()
        }
        if (old != null && old.offlineAsrModel != next.offlineAsrModel) {
            scope.launch(Dispatchers.Default) {
                offlineEngine.evictIdleModelsSafely(activeAsr = next.offlineAsrModel)
            }
        }
        if (old != null && old.offlineTranslationMode != next.offlineTranslationMode) {
            scope.launch(Dispatchers.Default) {
                offlineEngine.evictUnusedMtSafely(next.offlineTranslationMode)
            }
        }
        val triggerReason = ModelRequirementsResolver.describeTriggerReason(old, next)
        if (triggerReason.isNotBlank()) {
            lastPlanTriggerReason = triggerReason
        }
        val updatedPlan = ModelRequirementsResolver.resolve(
            settings = next,
            packs = packManager.packs.value,
            triggerReason = lastPlanTriggerReason,
        )
        _modelDownloadPlan.value = updatedPlan
        if (next.runtimeMode == RuntimeMode.OFFLINE_SME2 && !updatedPlan.isOfflineReady) {
            _offlineSwitchPromptPlan.value = updatedPlan
        } else if (next.runtimeMode == RuntimeMode.ONLINE_SPEACHES || updatedPlan.isOfflineReady) {
            _offlineSwitchPromptPlan.value = null
        }
        if (old != null && triggerReason.isNotBlank()) {
            val checkOffline = next.runtimeMode == RuntimeMode.OFFLINE_SME2 || next.autoOfflineFallback
            if (checkOffline) {
                when {
                    updatedPlan.requiredMissing.isNotEmpty() -> {
                        val n = updatedPlan.requiredMissing.size
                        val mb = updatedPlan.totalRequiredMb
                        val scopeLabel = if (next.runtimeMode == RuntimeMode.OFFLINE_SME2) "On-Device" else "Offline fallback"
                        emitNotice(
                            message = "$scopeLabel health check: $n ${if (n == 1) "pack" else "packs"} ($mb MB) needed",
                            actionLabel = "Download",
                            onAction = { downloadMissingModels(includeRecommended = false) },
                        )
                    }
                    updatedPlan.unsupportedPairs.isNotEmpty() && next.runtimeMode == RuntimeMode.OFFLINE_SME2 -> {
                        val pairs = updatedPlan.unsupportedPairs.joinToString(", ") {
                            ModelRequirementsResolver.formatPairLabel(it)
                        }
                        emitNotice("Health check: $pairs requires Server mode (no offline pack)")
                    }
                    updatedPlan.isOfflineReady && next.runtimeMode == RuntimeMode.OFFLINE_SME2 -> {
                        emitNotice("Health check OK · all offline models ready")
                    }
                }
            }
        }
        settingsSaveJob?.cancel()
        settingsSaveJob = scope.launch(Dispatchers.IO) {
            delay(SETTINGS_SAVE_DEBOUNCE_MS)
            settingsRepo.save(_settings.value)
        }
    }

    fun switchModeInstant(mode: RuntimeMode) {
        if (_settings.value.runtimeMode == mode) return
        updateSettings { it.copy(runtimeMode = mode) }
        _telemetry.update { it.copy(modeUsed = mode, fallbackTriggered = false) }
        val s = _settings.value
        if (mode == RuntimeMode.OFFLINE_SME2) {
            val plan = ModelRequirementsResolver.resolve(
                settings = s,
                packs = packManager.packs.value,
                triggerReason = "Switched to On-Device mode",
            )
            lastPlanTriggerReason = plan.triggerReason
            _modelDownloadPlan.value = plan
            if (!plan.isOfflineReady) {
                _offlineSwitchPromptPlan.value = plan
            } else {
                _offlineSwitchPromptPlan.value = null
                launchWarmUpWithProgress(s, resetVadStream = false)
            }
        } else {
            _offlineSwitchPromptPlan.value = null
            scope.launch(Dispatchers.Default) {
                if (!s.autoOfflineFallback) {
                    offlineEngine.evictIdleModels()
                }
            }
            launchWarmUpWithProgress(s, resetVadStream = false)
        }
    }

    fun applyPreset(preset: SpeedQualityPreset) {
        val prevAsr = _settings.value.offlineAsrModel
        updateSettings { it.withPreset(preset) }
        val next = _settings.value
        if (next.runtimeMode == RuntimeMode.OFFLINE_SME2 &&
            (prevAsr != next.offlineAsrModel || _isListening.value) &&
            _modelDownloadPlan.value.isOfflineReady
        ) {
            launchWarmUpWithProgress(next, resetVadStream = false)
        }
    }

    fun swapLanguages() {
        updateSettings { cur ->
            if (cur.sourceLang == "auto") {
                cur.copy(sourceLang = cur.targetLang, targetLang = resolveAutoOtherLang(cur))
            } else {
                cur.copy(sourceLang = cur.targetLang, targetLang = cur.sourceLang)
            }
        }
    }

    fun toggleFaceToFaceSplit() {
        _isFaceToFaceSplit.update { !it }
    }

    fun clearConversation() {
        cancelSessionReplay()
        triggerBargeIn("clear")
        mergePromptsMutedForSession = false
        sessionRecorder.startNewSession()
        lastDetectedForeignLang = null
        offlineEngine.resetLanguageMemory()
        _playingPreviewSpeakerId.value = null
        _voiceComparePreview.value = null
        synchronized(turnRawSpeechLock) { turnRawSpeechCache.clear() }
        synchronized(turnAudioLock) { turnAudioCache.clear() }
        clearAllTrackSegments()
        lastPlayedMsByTrack.clear()
        _focusedSpeakerId.value = null
        _speakers.value = emptyMap()
        _mergePrompts.value = emptyList()
        _turns.value = emptyList()
        _liveUnstableAsr.value = ""
        scope.launch {
            assignMutex.withLock {
                nativeSession.resetSpeakers()
                offlineEngine.clearClonedOfflineVoices()
                speakerVoiceProfiles.clear()
                speakerVoiceQuality.clear()
                speakerOfflineVoiceQuality.clear()
                enrollingSpeakers.clear()
                speakerReferenceClips.clear()
                speakerPreviewClips.clear()
                speakerNames.clear()
                mergedSpeakerRedirect.clear()
                forgottenSpeakers.clear()
                dismissedMergePairs.clear()
                lastMergeSnapshot = null
            }
        }
    }

    fun toggleFocusSpeaker(speakerId: Int) {
        val liveId = resolveLiveSpeakerId(speakerId)
        if (liveId == null || !_speakers.value.containsKey(liveId)) {
            if (_focusedSpeakerId.value == speakerId) {
                _focusedSpeakerId.value = null
                nativeSession.setFocusTrack(null)
            }
            return
        }
        val next = if (_focusedSpeakerId.value == liveId) null else liveId
        _focusedSpeakerId.value = next
        nativeSession.setFocusTrack(next)
        val msg = if (next == null) {
            "Balanced spatial mix"
        } else {
            val label = speakerNames[next] ?: _speakers.value[next]?.displayName() ?: "Speaker ${next + 1}"
            "Focused $label (others ducked -12 dB)"
        }
        emitNotice(msg)
    }

    fun toggleListening() {
        if (_isListening.value) {
            stopListening()
        } else {
            startListening(isReplyAloud = false)
        }
    }

    fun triggerReplyAloud() {
        if (_acousticState.value == AcousticState.REPLY_ALOUD) {
            replyAloudMode = false
            _acousticState.value = if (_isListening.value) AcousticState.LISTENING else AcousticState.IDLE
            return
        }
        triggerBargeIn("reply_aloud")
        replyAloudMode = true
        startListening(isReplyAloud = true)
    }

    fun startListening(isReplyAloud: Boolean = false) {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            replyAloudMode = false
            _isListening.value = false
            _acousticState.value = AcousticState.IDLE
            emitNotice("Microphone permission required")
            return
        }
        audioRouter.stopCapture()
        stopReplayPreview()
        idleEvictJob?.cancel()
        idleEvictJob = null
        replyAloudMode = isReplyAloud
        _isListening.value = true
        _acousticState.value = if (isReplyAloud) AcousticState.REPLY_ALOUD else AcousticState.LISTENING
        updateHeadingTrackerState()
        synchronized(micBufferLock) {
            captureGeneration++
            activeMidDiarizeTask = null
            speechBuffer.clear()
            clearPreRollLocked()
            inSpeech = false
            silenceFrames = 0
            speechFrames = 0
            lastChangeCheckSamples = 0
            lastSingleSpeakerCheckSamples = -1
        }

        val captureStarted = audioRouter.startCapture(scope) { frame512, rms ->
            handleMicFrame(frame512, rms)
        }
        if (!captureStarted) {
            replyAloudMode = false
            _isListening.value = false
            _acousticState.value = AcousticState.IDLE
            updateHeadingTrackerState()
            emitNotice("Microphone unavailable — check audio hardware or another app")
            return
        }

        val s = _settings.value
        val pairLabel = "${LanguageOption.byCode(s.sourceLang).shortCode} ⇄ ${LanguageOption.byCode(s.targetLang).shortCode}"
        val statusLabel = if (isReplyAloud) "Reply Aloud · Speaker" else "${s.runtimeMode.shortLabel} · ${routeStatus.value.badgeLabel}"
        runCatching { InterpreterForegroundService.start(context, statusLabel, pairLabel) }
        if (s.spatialAudioEnabled && s.autoManageJabraSpatial) {
            scope.launch { jabraController.pauseOnBudSpatialForTranslation() }
        }
        launchWarmUpWithProgress(s, resetVadStream = true)
    }

    fun warmUpModels() {
        launchWarmUpWithProgress(_settings.value, resetVadStream = false, showEvenIfWarm = true)
    }

    private fun updateWarmupStage(
        gen: Long,
        stageId: String,
        label: String,
        modelDetail: String,
        status: ModelWarmupStageStatus,
        elapsedMs: Long,
    ) {
        if (warmupGeneration.get() != gen) return
        _modelWarmupState.update { cur ->
            val exists = cur.stages.any { it.id == stageId }
            val nextStages = if (exists) {
                cur.stages.map { st ->
                    if (st.id == stageId) {
                        st.copy(
                            label = label,
                            modelDetail = modelDetail.ifBlank { st.modelDetail },
                            status = status,
                            elapsedMs = elapsedMs,
                        )
                    } else {
                        st
                    }
                }
            } else {
                cur.stages + ModelWarmupStage(
                    id = stageId,
                    label = label,
                    status = status,
                    elapsedMs = elapsedMs,
                    modelDetail = modelDetail,
                )
            }
            cur.copy(stages = nextStages)
        }
    }

    private fun launchWarmUpWithProgress(
        s: InterpreterSettings,
        resetVadStream: Boolean,
        showEvenIfWarm: Boolean = false,
    ) {
        val gen = warmupGeneration.incrementAndGet()
        warmupJob?.cancel()
        warmupJob = scope.launch(Dispatchers.Default) {
            val isOffline = s.runtimeMode == RuntimeMode.OFFLINE_SME2
            val initialStages = mutableListOf<ModelWarmupStage>()
            val vadWarm = vadAndEou.isSileroLoaded()
            initialStages.add(
                ModelWarmupStage(
                    id = "vad",
                    label = "Voice Activity Detection",
                    modelDetail = "Silero VAD v6",
                    status = if (vadWarm) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.PENDING,
                ),
            )
            val spkDetail = if (speakerEmbedding.activeProfileName() == "redimnet2") "ReDimNet2-B3" else "CAM++"
            val spkWarm = speakerEmbedding.isLoaded()
            initialStages.add(
                ModelWarmupStage(
                    id = "speaker_id",
                    label = "Voice Signature Detection",
                    modelDetail = spkDetail,
                    status = if (spkWarm) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.PENDING,
                ),
            )

            var hasLocalDiar = false
            val diarDetail = if (localDiarizer.isSortformerAvailable()) "Sortformer v2.1" else "Local Diarizer"
            if (isOffline) {
                if (localDiarizer.isAvailable()) {
                    hasLocalDiar = true
                    initialStages.add(
                        ModelWarmupStage(
                            id = "diar",
                            label = "Speaker Separation",
                            modelDetail = diarDetail,
                            status = if (localDiarizer.isLoaded()) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.PENDING,
                        ),
                    )
                }
                for (st in offlineEngine.describeWarmupStages(s.sourceLang, s.targetLang, s)) {
                    initialStages.add(
                        ModelWarmupStage(
                            id = st.id,
                            label = st.label,
                            modelDetail = st.modelDetail,
                            status = if (st.alreadyLoaded) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.PENDING,
                        ),
                    )
                }
            } else {
                val serverWarm = onlineEngine.isWarmedUp(s.serverUrl)
                initialStages.add(
                    ModelWarmupStage(
                        id = "server",
                        label = "Server Connection",
                        modelDetail = s.serverHostLabel(),
                        status = if (serverWarm) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.PENDING,
                    ),
                )
            }

            val allAlreadyWarm = initialStages.all { it.status == ModelWarmupStageStatus.READY }
            if (allAlreadyWarm) {
                if (resetVadStream) {
                    runCatching { vadAndEou.resetStreamingState() }
                }
                if (showEvenIfWarm) {
                    _modelWarmupState.value = ModelWarmupState(
                        active = false,
                        finishedRecently = true,
                        mode = s.runtimeMode,
                        stages = initialStages,
                        totalElapsedMs = 0L,
                    )
                    delay(1_800L)
                    if (warmupGeneration.get() == gen) {
                        _modelWarmupState.update { cur ->
                            if (!cur.active) cur.copy(finishedRecently = false) else cur
                        }
                    }
                }
                return@launch
            }

            val tAllStart = System.nanoTime()
            _modelWarmupState.value = ModelWarmupState(
                active = true,
                finishedRecently = false,
                mode = s.runtimeMode,
                stages = initialStages,
                totalElapsedMs = 0L,
            )

            if (!vadWarm) {
                val t0 = System.nanoTime()
                updateWarmupStage(gen, "vad", "Voice Activity Detection", "Silero VAD v6", ModelWarmupStageStatus.LOADING, 0L)
                runCatching {
                    vadAndEou.ensureLoaded()
                    if (resetVadStream) vadAndEou.resetStreamingState()
                }
                val ms = (System.nanoTime() - t0) / 1_000_000L
                updateWarmupStage(
                    gen,
                    "vad",
                    "Voice Activity Detection",
                    "Silero VAD v6",
                    if (vadAndEou.isSileroLoaded()) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                    ms,
                )
            } else if (resetVadStream) {
                runCatching { vadAndEou.resetStreamingState() }
            }

            coroutineScope {
                if (!spkWarm) {
                    launch {
                        val t0 = System.nanoTime()
                        updateWarmupStage(gen, "speaker_id", "Voice Signature Detection", spkDetail, ModelWarmupStageStatus.LOADING, 0L)
                        runCatching {
                            speakerEmbedding.warmUp()
                            assignMutex.withLock {
                                syncEmbeddingProfileLocked()
                            }
                        }
                        val ms = (System.nanoTime() - t0) / 1_000_000L
                        updateWarmupStage(
                            gen,
                            "speaker_id",
                            "Voice Signature Detection",
                            spkDetail,
                            if (speakerEmbedding.isLoaded()) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                            ms,
                        )
                    }
                }
                if (isOffline) {
                    if (hasLocalDiar && !localDiarizer.isLoaded()) {
                        launch {
                            val t0 = System.nanoTime()
                            updateWarmupStage(gen, "diar", "Speaker Separation", diarDetail, ModelWarmupStageStatus.LOADING, 0L)
                            runCatching { localDiarizer.warmUp() }
                            val ms = (System.nanoTime() - t0) / 1_000_000L
                            updateWarmupStage(
                                gen,
                                "diar",
                                "Speaker Separation",
                                diarDetail,
                                if (localDiarizer.isLoaded()) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                                ms,
                            )
                        }
                    }
                    launch {
                        runCatching {
                            offlineEngine.warmUp(s.sourceLang, s.targetLang, s) { id, label, detail, status, elapsedMs ->
                                updateWarmupStage(gen, id, label, detail, status, elapsedMs)
                            }
                        }
                    }
                } else if (!onlineEngine.isWarmedUp(s.serverUrl)) {
                    val hostLabel = s.serverHostLabel()
                    launch {
                        val t0 = System.nanoTime()
                        updateWarmupStage(gen, "server", "Server Connection", hostLabel, ModelWarmupStageStatus.LOADING, 0L)
                        runCatching { onlineEngine.warmUp(s.serverUrl, s.apiKey) }
                        val ms = (System.nanoTime() - t0) / 1_000_000L
                        updateWarmupStage(
                            gen,
                            "server",
                            "Server Connection",
                            hostLabel,
                            if (onlineEngine.isWarmedUp(s.serverUrl)) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                            ms,
                        )
                    }
                }
            }

            if (warmupGeneration.get() != gen) return@launch
            val totalMs = ((System.nanoTime() - tAllStart) / 1_000_000L).coerceAtLeast(1L)
            _modelWarmupState.update { cur ->
                cur.copy(
                    active = false,
                    finishedRecently = true,
                    totalElapsedMs = totalMs,
                )
            }
            delay(1_800L)
            if (warmupGeneration.get() == gen) {
                _modelWarmupState.update { cur ->
                    if (!cur.active) cur.copy(finishedRecently = false) else cur
                }
            }
        }
    }

    fun stopListening() {
        _isListening.value = false
        replyAloudMode = false
        synchronized(micBufferLock) {
            captureGeneration++
            activeMidDiarizeTask = null
            speechBuffer.clear()
            clearPreRollLocked()
            inSpeech = false
            silenceFrames = 0
            speechFrames = 0
            lastChangeCheckSamples = 0
            lastSingleSpeakerCheckSamples = -1
        }
        audioRouter.stopCapture()
        updateHeadingTrackerState()
        triggerBargeIn("pause")
        _acousticState.value = AcousticState.IDLE
        _liveUnstableAsr.value = ""
        runCatching { InterpreterForegroundService.stop(context) }
        if (_settings.value.autoManageJabraSpatial) {
            scope.launch { jabraController.restoreOnBudSpatialAfterTranslation() }
        }
        idleEvictJob?.cancel()
        idleEvictJob = scope.launch(Dispatchers.Default) {
            delay(45_000L)
            if (!_isListening.value && !isForeground) {
                runCatching { localDiarizer.evictNativeSessions(30_000L) }
                runCatching { LibreTransNative.evictSeparationSessions(30_000L) }
            }
        }
    }

    private suspend fun handleMicFrame(frame512: FloatArray, rms: Float) {
        val s = _settings.value
        val vadProb = if (!inSpeech && rms < SILERO_RMS_PREGATE) {
            0.02f
        } else {
            vadAndEou.scoreFrame512(frame512)
        }
        val isSpeakingFrame = vadProb >= 0.42f
        val isStrictHalfDuplex = s.bluetoothPolicy == BluetoothPolicyOption.SPEAKERPHONE

        if (isStrictHalfDuplex &&
            (_acousticState.value == AcousticState.TRANSLATING || _acousticState.value == AcousticState.SPEAKING)
        ) {
            if (_acousticState.value == AcousticState.SPEAKING &&
                vadProb >= s.bargeInSensitivity.vadThreshold
            ) {
                triggerBargeIn("vad_speech")
            }
            return
        }

        if (isSpeakingFrame) {
            var startedOnset = false
            var onsetPreRollSize = 0
            var emitUnstableMsg = false
            var forcedFlushCaptured: FloatArray? = null
            var forcedFlushReply = false
            var forcedFlushReason = "Hard max-utterance boundary"
            var forcedFlushSkipDiar = false
            var forcedFlushGen = 0L
            var forcedFlushMidTask: MidDiarizeTask? = null
            var diarizeSnapshot: FloatArray? = null
            var diarizeWindowOffset = 0
            var diarizeGen = 0L

            val thermal = audioRouter.currentThermalLevel()
            val allowMidDiarize = thermal != ThermalLevel.SERIOUS && thermal != ThermalLevel.CRITICAL
            val effectiveMidInterval = if (thermal == ThermalLevel.FAIR) 56_000 else MID_DIARIZE_INTERVAL_SAMPLES

            synchronized(micBufferLock) {
                if (!inSpeech) {
                    inSpeech = true
                    speechBuffer.clear()
                    flushPreRollIntoSpeechBufferLocked()
                    speechFrames = 0
                    silenceFrames = 0
                    lastChangeCheckSamples = 0
                    lastSingleSpeakerCheckSamples = -1
                    startedOnset = true
                    onsetPreRollSize = speechBuffer.size
                }
                speechBuffer.append(frame512, 0, frame512.size)
                speechFrames++
                silenceFrames = 0

                val chunkFrames = (s.asrChunkWindowMs / 32).coerceAtLeast(15)
                if (speechFrames % chunkFrames == 0) {
                    emitUnstableMsg = true
                }

                val isHardCap = speechFrames >= MAX_UTTERANCE_FRAMES || speechBuffer.size >= MAX_UTTERANCE_SAMPLES
                val isMonologueSoftFlush = !replyAloudMode && (
                    speechBuffer.size >= SOFT_MONOLOGUE_HARD_SAMPLES ||
                        (speechBuffer.size >= SOFT_MONOLOGUE_DIP_SAMPLES && rms < (ambientFloorRms * 2.5f).coerceAtLeast(0.015f))
                )
                if (isHardCap || isMonologueSoftFlush) {
                    val bufSize = speechBuffer.size
                    forcedFlushSkipDiar = lastSingleSpeakerCheckSamples >= 0 &&
                        (bufSize - lastSingleSpeakerCheckSamples) <= 32_000
                    forcedFlushGen = captureGeneration
                    captureGeneration++
                    forcedFlushMidTask = activeMidDiarizeTask
                    activeMidDiarizeTask = null
                    forcedFlushReason = if (isHardCap) "Hard max-utterance boundary" else "Monologue streaming boundary"
                    forcedFlushCaptured = speechBuffer.toFloatArray()
                    speechBuffer.clear()
                    clearPreRollLocked()
                    inSpeech = false
                    silenceFrames = 0
                    speechFrames = 0
                    lastChangeCheckSamples = 0
                    lastSingleSpeakerCheckSamples = -1
                    forcedFlushReply = replyAloudMode
                    replyAloudMode = false
                } else if (!replyAloudMode &&
                    allowMidDiarize &&
                    speechBuffer.size >= 36_000 &&
                    speechBuffer.size - lastChangeCheckSamples >= effectiveMidInterval &&
                    localDiarizer.isAvailable() &&
                    midDiarizeInFlight.compareAndSet(false, true)
                ) {
                    lastChangeCheckSamples = speechBuffer.size
                    val total = speechBuffer.size
                    val winStart = (total - DIARIZE_WINDOW_SAMPLES).coerceAtLeast(0)
                    diarizeWindowOffset = winStart
                    diarizeSnapshot = speechBuffer.slice(winStart, total)
                    diarizeGen = captureGeneration
                }
            }

            if (startedOnset) {
                Log.i("LibreTransAudio", "VAD speech onset (prob=$vadProb, preRollSamples=$onsetPreRollSize)")
                nativeSession.onVadSpeechStarted("item_${System.currentTimeMillis()}", 0L, 0L)
            }
            if (emitUnstableMsg) {
                _liveUnstableAsr.value = if (replyAloudMode) "Capturing your reply…" else "Listening to speech…"
            }

            forcedFlushCaptured?.let { captured ->
                Log.i("LibreTransAudio", "$forcedFlushReason: ${captured.size} samples (${captured.size / 16} ms)")
                turnDispatchChannel.trySend(
                    PendingCapture(
                        pcm16k = captured,
                        isReply = forcedFlushReply,
                        capturedBargeInEpoch = bargeInEpoch.get(),
                        skipRedundantDiarization = forcedFlushSkipDiar,
                        captureGen = forcedFlushGen,
                        inflightMidDiarizeTask = forcedFlushMidTask,
                    ),
                )
                return
            }

            val snapshot = diarizeSnapshot
            if (snapshot != null) {
                val windowOffset = diarizeWindowOffset
                val gen = diarizeGen
                val checkedUpTo = windowOffset + snapshot.size
                val midDeferred = CompletableDeferred<LocalDiarizationResult?>()
                val midTask = MidDiarizeTask(gen = gen, checkedUpTo = checkedUpTo, deferred = midDeferred)
                activeMidDiarizeTask = midTask
                scope.launch(Dispatchers.Default) {
                    var completedResult: LocalDiarizationResult? = null
                    try {
                        val diarRes = localDiarizer.diarize16kDetailed(snapshot, thermalThreadCount(_settings.value))
                        completedResult = diarRes
                        val slices = diarRes.slices
                        val distinctSpks = slices.map { it.localSpeaker }.distinct().size
                        if (distinctSpks <= 1 && !diarRes.hasOverlap) {
                            synchronized(micBufferLock) {
                                if (captureGeneration == gen && inSpeech) {
                                    lastSingleSpeakerCheckSamples = maxOf(lastSingleSpeakerCheckSamples, checkedUpTo)
                                }
                            }
                        } else if (slices.size >= 2 && distinctSpks >= 2) {
                            val activeTail = slices.last()
                            val finished = slices.dropLast(1)
                            val finishedClean = !diarRes.hasOverlap || finished.all { it.overlapRatio <= 0.15f }
                            if (finishedClean) {
                            val finishedMaxEnd = finished.maxOf { it.endSample }
                            val localKeepFrom = maxOf(activeTail.startSample, finishedMaxEnd).coerceIn(0, snapshot.size)
                            val globalKeepFrom = windowOffset + localKeepFrom
                            var didSplit = false
                            var remMs = 0
                            var prefixPcm: FloatArray? = null
                            synchronized(micBufferLock) {
                                if (captureGeneration == gen && inSpeech && globalKeepFrom <= speechBuffer.size) {
                                    if (windowOffset > 0 && windowOffset <= speechBuffer.size) {
                                        prefixPcm = speechBuffer.slice(0, windowOffset)
                                    }
                                    speechBuffer.keepFrom(globalKeepFrom)
                                    captureGeneration++
                                    activeMidDiarizeTask = null
                                    speechFrames = (speechBuffer.size / FRAME_SAMPLES).coerceAtLeast(1)
                                    silenceFrames = 0
                                    lastChangeCheckSamples = speechBuffer.size
                                    lastSingleSpeakerCheckSamples = -1
                                    didSplit = true
                                    remMs = speechBuffer.size / 16
                                }
                            }
                            if (didSplit && _isListening.value) {
                                Log.i(
                                    "LibreTransDiarize",
                                    "Sliding-window neural diarization split ${finished.size} finished turn(s) with zero VAD gap; " +
                                        "kept ${remMs}ms for next speaker (prefix=${prefixPcm?.size ?: 0})",
                                )
                                finished.forEachIndexed { idx, seg ->
                                    val p = prefixPcm
                                    val segPcm = if (idx == 0 && p != null && p.isNotEmpty()) {
                                        FloatArray(p.size + seg.pcm16k.size).also { dst ->
                                            System.arraycopy(p, 0, dst, 0, p.size)
                                            System.arraycopy(seg.pcm16k, 0, dst, p.size, seg.pcm16k.size)
                                        }
                                    } else {
                                        seg.pcm16k
                                    }
                                    processSpeechTurn(
                                        pcm16k = segPcm,
                                        isReplyAloud = false,
                                        transcriptHint = null,
                                        embeddingPcm16k = seg.corePcm16k,
                                        overlapRatio = seg.overlapRatio,
                                    )
                                }
                            }
                            }
                        }
                    } finally {
                        midDeferred.complete(completedResult)
                        midDiarizeInFlight.set(false)
                    }
                }
            }
        } else {
            var smartTurnComplete = false
            var smartTurnScore = 0f
            var shouldCheckFlush = false
            var immediateMaxFlush: FloatArray? = null
            var immediateMaxReply = false
            var immediateSkipDiar = false
            var immediateFlushGen = 0L
            var immediateFlushMidTask: MidDiarizeTask? = null
            var immediateReason = "Hard max-utterance boundary (silence branch)"
            val baseSilenceLimit = (s.silenceTimeoutMs / 32).coerceAtLeast(12)

            synchronized(micBufferLock) {
                if (inSpeech) {
                    speechBuffer.append(frame512, 0, frame512.size)
                    silenceFrames++
                    val isHardCap = speechBuffer.size >= MAX_UTTERANCE_SAMPLES || speechFrames >= MAX_UTTERANCE_FRAMES
                    val isBreathFlush = !replyAloudMode &&
                        speechBuffer.size >= SOFT_MONOLOGUE_BREATH_SAMPLES &&
                        silenceFrames >= 2
                    if (isHardCap || isBreathFlush) {
                        val bufSize = speechBuffer.size
                        immediateSkipDiar = lastSingleSpeakerCheckSamples >= 0 &&
                            (bufSize - lastSingleSpeakerCheckSamples) <= 32_000
                        immediateFlushGen = captureGeneration
                        captureGeneration++
                        immediateFlushMidTask = activeMidDiarizeTask
                        activeMidDiarizeTask = null
                        immediateReason = if (isHardCap) {
                            "Hard max-utterance boundary (silence branch)"
                        } else {
                            "Monologue breath-pause flush (64ms pause after ${bufSize / 16}ms)"
                        }
                        immediateMaxFlush = speechBuffer.toFloatArray()
                        speechBuffer.clear()
                        clearPreRollLocked()
                        inSpeech = false
                        silenceFrames = 0
                        speechFrames = 0
                        lastChangeCheckSamples = 0
                        lastSingleSpeakerCheckSamples = -1
                        immediateMaxReply = replyAloudMode
                        replyAloudMode = false
                    } else {
                        val smartTurnFrame = s.eouEagerness.smartTurnCheckFrame
                        val smartTurnThreshold = s.eouEagerness.smartTurnThreshold
                        if (silenceFrames == smartTurnFrame && speechFrames >= 20) {
                            smartTurnScore = vadAndEou.scoreSmartTurnAudioEou(speechBuffer.backingArray(), speechBuffer.size)
                            if (smartTurnScore >= smartTurnThreshold) {
                                smartTurnComplete = true
                            }
                        }
                        shouldCheckFlush = true
                    }
                } else {
                    ambientFloorRms = ambientFloorRms * 0.92f + rms * 0.08f
                    pushPreRollLocked(frame512)
                }
            }

            immediateMaxFlush?.let { pcm ->
                Log.i("LibreTransAudio", "$immediateReason: ${pcm.size} samples (${pcm.size / 16} ms)")
                turnDispatchChannel.trySend(
                    PendingCapture(
                        pcm16k = pcm,
                        isReply = immediateMaxReply,
                        capturedBargeInEpoch = bargeInEpoch.get(),
                        skipRedundantDiarization = immediateSkipDiar,
                        captureGen = immediateFlushGen,
                        inflightMidDiarizeTask = immediateFlushMidTask,
                    ),
                )
                return
            }

            if (shouldCheckFlush) {
                if (smartTurnComplete) {
                    val pauseMs = s.eouEagerness.smartTurnCheckFrame * 32
                    Log.i("LibreTransAudio", "SmartTurn v3 neural EOU flush at ${pauseMs}ms pause (p=${"%.2f".format(smartTurnScore)})")
                }
                var captured: FloatArray? = null
                var isReply = false
                var skipDiar = false
                var turnGen = 0L
                var turnMidTask: MidDiarizeTask? = null
                synchronized(micBufferLock) {
                    if (inSpeech &&
                        (smartTurnComplete ||
                            silenceFrames >= baseSilenceLimit ||
                            speechFrames >= MAX_UTTERANCE_FRAMES ||
                            speechBuffer.size >= MAX_UTTERANCE_SAMPLES)
                    ) {
                        val bufSize = speechBuffer.size
                        skipDiar = lastSingleSpeakerCheckSamples >= 0 &&
                            (bufSize - lastSingleSpeakerCheckSamples) <= 32_000
                        turnGen = captureGeneration
                        captureGeneration++
                        turnMidTask = activeMidDiarizeTask
                        activeMidDiarizeTask = null
                        captured = speechBuffer.toFloatArray()
                        speechBuffer.clear()
                        clearPreRollLocked()
                        inSpeech = false
                        silenceFrames = 0
                        speechFrames = 0
                        lastChangeCheckSamples = 0
                        lastSingleSpeakerCheckSamples = -1
                        isReply = replyAloudMode
                        replyAloudMode = false
                    }
                }
                captured?.let { pcm ->
                    Log.i("LibreTransAudio", "Turn boundary: ${pcm.size} samples (${pcm.size / 16} ms)")
                    turnDispatchChannel.trySend(
                        PendingCapture(
                            pcm16k = pcm,
                            isReply = isReply,
                            capturedBargeInEpoch = bargeInEpoch.get(),
                            skipRedundantDiarization = skipDiar,
                            captureGen = turnGen,
                            inflightMidDiarizeTask = turnMidTask,
                        ),
                    )
                }
            }
        }
    }

    private fun buildOrderedSpeakerReferences(): LinkedHashMap<Int, FloatArray> {
        val ordered = LinkedHashMap<Int, FloatArray>()
        val focused = _focusedSpeakerId.value
        if (focused != null) {
            speakerReferenceClips[focused]?.let { ordered[focused] = it }
        }
        val spkMap = _speakers.value
        val remaining = speakerReferenceClips.entries
            .filter { it.key != focused && resolveLiveSpeakerId(it.key) == it.key }
            .sortedByDescending { spkMap[it.key]?.lastHeardMs ?: 0L }
        for (entry in remaining) {
            ordered[entry.key] = entry.value
        }
        return ordered
    }

    private fun thermalThreadCount(s: InterpreterSettings): Int {
        val thermal = if (s.thermalGuardEnabled) audioRouter.currentThermalLevel() else ThermalLevel.NOMINAL
        return when (thermal) {
            ThermalLevel.NOMINAL -> 4
            ThermalLevel.FAIR -> 3
            ThermalLevel.SERIOUS -> 2
            ThermalLevel.CRITICAL -> 1
        }
    }

    private fun syncEmbeddingProfileLocked() {
        val profile = speakerEmbedding.activeProfileName()
        if (profile != lastAppliedEmbeddingProfile) {
            nativeSession.setSpeakerEmbeddingProfile(profile)
            lastAppliedEmbeddingProfile = profile
            Log.i("LibreTransSpeaker", "Configured SpeakerRegistry v2 profile='$profile'")
        }
    }

    private fun estimateSnrDb(pcm16k: FloatArray): Float {
        if (pcm16k.size < 1600) return 14f
        val win = 320
        val count = pcm16k.size / win
        if (count < 5) return 14f
        val energies = FloatArray(count)
        for (i in 0 until count) {
            var acc = 0.0
            val base = i * win
            for (k in 0 until win) {
                val v = pcm16k[base + k]
                acc += (v * v).toDouble()
            }
            energies[i] = (acc / win).toFloat()
        }
        energies.sort()
        val noiseE = energies[(count * 15) / 100] + 1e-9f
        val sigE = energies[((count * 85) / 100).coerceAtMost(count - 1)] + 1e-9f
        val snr = (10.0 * kotlin.math.log10((sigE / noiseE).toDouble())).toFloat()
        return if (snr.isFinite()) snr.coerceIn(-2f, 38f) else 14f
    }

    private suspend fun dispatchTurnWithOptionalDiarization(
        captured: FloatArray,
        isReply: Boolean,
        skipRedundantDiarization: Boolean = false,
        captureGen: Long = 0L,
        inflightMidDiarizeTask: MidDiarizeTask? = null,
        isSessionReplay: Boolean = false,
    ) {
        val s = _settings.value
        val canDiarizeOnline = s.runtimeMode == RuntimeMode.ONLINE_SPEACHES &&
            onlineEngine.isServerDiarizationEnabled(s.serverUrl)
        val canDiarizeLocal = localDiarizer.isAvailable()
        var effectiveSkipDiar = skipRedundantDiarization
        var reusedLocalResult: LocalDiarizationResult? = null
        if (!isReply && !effectiveSkipDiar && !canDiarizeOnline && canDiarizeLocal && captureGen != 0L) {
            val inflight = inflightMidDiarizeTask ?: activeMidDiarizeTask
            if (inflight != null &&
                inflight.gen == captureGen &&
                (captured.size - inflight.checkedUpTo) <= 24_000
            ) {
                val midRes = runCatching { inflight.deferred.await() }.getOrNull()
                if (midRes != null) {
                    val midDistinct = midRes.slices.map { it.localSpeaker }.distinct().size
                    if (midDistinct <= 1 && !midRes.hasOverlap) {
                        effectiveSkipDiar = true
                        Log.i(
                            "LibreTransDiarize",
                            "Reused in-flight Sortformer single-speaker result (covered ${inflight.checkedUpTo / 16}ms/${captured.size / 16}ms; saved duplicate pass)",
                        )
                    } else if (midRes.hasOverlap && (captured.size - inflight.checkedUpTo) <= 12_000) {
                        reusedLocalResult = midRes
                    }
                }
            }
        }
        if (!isReply && !effectiveSkipDiar && captured.size >= 25_600 && (canDiarizeOnline || canDiarizeLocal)) {
            var localOverlapFlag = false
            var usedLocalDetailed = false
            var knownSpeakerIds: List<Int?> = emptyList()
            val slices = if (canDiarizeOnline) {
                val onlineDetailed = onlineEngine.diarizeOnlineDetailed(captured, s, buildOrderedSpeakerReferences())
                if (onlineDetailed != null) {
                    knownSpeakerIds = onlineDetailed.knownSpeakerIds
                    onlineDetailed.slices
                } else if (canDiarizeLocal) {
                    val res = reusedLocalResult ?: withContext(Dispatchers.Default) {
                        localDiarizer.diarize16kDetailed(captured, thermalThreadCount(s))
                    }
                    localOverlapFlag = res.hasOverlap
                    usedLocalDetailed = true
                    res.slices
                } else {
                    emptyList()
                }
            } else {
                val res = reusedLocalResult ?: withContext(Dispatchers.Default) {
                    localDiarizer.diarize16kDetailed(captured, thermalThreadCount(s))
                }
                localOverlapFlag = res.hasOverlap
                usedLocalDetailed = true
                res.slices
            }
            val distinctSpeakers = slices.map { it.localSpeaker }.distinct().size
            val overlapDetected = if (usedLocalDetailed) {
                localOverlapFlag
            } else {
                SherpaLocalDiarizer.hasOverlap(slices)
            }
            if (overlapDetected && s.overlapSeparationEnabled) {
                val orderedRefs = buildOrderedSpeakerReferences()
                val cleanSoloIndices = slices.indices.filter { idx ->
                    val seg = slices[idx]
                    seg.overlapRatio <= 0.10f && seg.corePcm16k.size >= 8_000
                }
                val overlappingSpans = computeMergedOverlapSpans(slices, captured.size)
                val useHybridWindowSep = slices.size >= 2 &&
                    cleanSoloIndices.isNotEmpty() &&
                    overlappingSpans.isNotEmpty() &&
                    (distinctSpeakers >= 3 || captured.size > 96_000)

                if (useHybridWindowSep) {
                    val dispatchedOverlap = HashSet<Int>()
                    for (idx in slices.indices) {
                        val seg = slices[idx]
                        if (seg.overlapRatio <= 0.10f && seg.corePcm16k.size >= 8_000) {
                            processSpeechTurn(
                                pcm16k = seg.pcm16k,
                                isReplyAloud = false,
                                transcriptHint = null,
                                embeddingPcm16k = seg.corePcm16k,
                                speakerIdHint = knownSpeakerIds.getOrNull(idx),
                                overlapRatio = seg.overlapRatio,
                            )
                        } else {
                            val ovIdx = overlappingSpans.indexOfFirst { (ovS, ovE) ->
                                minOf(seg.endSample, ovE) > maxOf(seg.startSample, ovS)
                            }
                            if (ovIdx >= 0 && dispatchedOverlap.add(ovIdx)) {
                                val (ovS, ovE) = overlappingSpans[ovIdx]
                                val winStart = (ovS - 4_000).coerceAtLeast(0)
                                val winEnd = (ovE + 4_000).coerceAtMost(captured.size)
                                if (winEnd - winStart >= 8_000) {
                                    val ovChunk = captured.copyOfRange(winStart, winEnd)
                                    val separated = speechSeparator.separateOverlappingSpeech(
                                        mixture16k = ovChunk,
                                        settings = s,
                                        overlappingSpeakerCount = 2,
                                        speakerReferences = orderedRefs,
                                        focusedSpeakerId = _focusedSpeakerId.value,
                                        numThreads = thermalThreadCount(s),
                                    )
                                    if (separated != null && separated.stems16k.isNotEmpty()) {
                                        Log.i(
                                            "LibreTransSep",
                                            "Hybrid overlap window [${winStart / 16}..${winEnd / 16}ms] separated via ${separated.engineName} into ${separated.stems16k.size} stems in ${separated.elapsedMs}ms",
                                        )
                                        separated.stems16k.forEachIndexed { sIdx, stem ->
                                            processSpeechTurn(
                                                pcm16k = stem,
                                                isReplyAloud = false,
                                                transcriptHint = null,
                                                speakerIdHint = separated.speakerHintIds.getOrNull(sIdx),
                                                overlapRatio = 0.25f,
                                                isSeparatedStem = true,
                                                isSessionReplay = isSessionReplay,
                                            )
                                        }
                                    } else {
                                        processSpeechTurn(
                                            pcm16k = seg.pcm16k,
                                            isReplyAloud = false,
                                            transcriptHint = null,
                                            embeddingPcm16k = seg.corePcm16k.takeIf { it.size >= 3_200 },
                                            speakerIdHint = knownSpeakerIds.getOrNull(idx),
                                            overlapRatio = seg.overlapRatio,
                                            isSessionReplay = isSessionReplay,
                                        )
                                    }
                                }
                            } else if (ovIdx < 0) {
                                processSpeechTurn(
                                    pcm16k = seg.pcm16k,
                                    isReplyAloud = false,
                                    transcriptHint = null,
                                    embeddingPcm16k = seg.corePcm16k.takeIf { it.size >= 3_200 },
                                    speakerIdHint = knownSpeakerIds.getOrNull(idx),
                                    overlapRatio = seg.overlapRatio,
                                    isSessionReplay = isSessionReplay,
                                )
                            }
                        }
                    }
                    return
                }

                val separated = speechSeparator.separateOverlappingSpeech(
                    mixture16k = captured,
                    settings = s,
                    overlappingSpeakerCount = maxOf(distinctSpeakers, 2),
                    speakerReferences = orderedRefs,
                    focusedSpeakerId = _focusedSpeakerId.value,
                    numThreads = thermalThreadCount(s),
                )
                if (separated != null && separated.stems16k.isNotEmpty()) {
                    Log.i(
                        "LibreTransSep",
                        "Simultaneous overlap separated via ${separated.engineName} into ${separated.stems16k.size} clean stems in ${separated.elapsedMs}ms",
                    )
                    separated.stems16k.forEachIndexed { idx, stem ->
                        val hintId = separated.speakerHintIds.getOrNull(idx)
                        processSpeechTurn(
                            pcm16k = stem,
                            isReplyAloud = false,
                            transcriptHint = null,
                            speakerIdHint = hintId,
                            overlapRatio = 0.25f,
                            isSeparatedStem = true,
                            isSessionReplay = isSessionReplay,
                        )
                    }
                    return
                }
            }
            if (slices.size >= 2 && distinctSpeakers >= 2) {
                Log.i("LibreTransDiarize", "Neural diarization split post-VAD turn into ${slices.size} speaker segments")
                slices.forEachIndexed { idx, seg ->
                    processSpeechTurn(
                        pcm16k = seg.pcm16k,
                        isReplyAloud = false,
                        transcriptHint = null,
                        embeddingPcm16k = seg.corePcm16k.takeIf { it.size >= 3_200 },
                        speakerIdHint = knownSpeakerIds.getOrNull(idx),
                        overlapRatio = seg.overlapRatio,
                        isSessionReplay = isSessionReplay,
                    )
                }
                return
            }
            if (slices.size == 1) {
                val only = slices[0]
                processSpeechTurn(
                    pcm16k = captured,
                    isReplyAloud = isReply,
                    transcriptHint = null,
                    embeddingPcm16k = only.corePcm16k.takeIf { it.size >= 3_200 },
                    speakerIdHint = knownSpeakerIds.getOrNull(0),
                    overlapRatio = only.overlapRatio,
                    isSessionReplay = isSessionReplay,
                )
                return
            }
        }
        processSpeechTurn(captured, isReplyAloud = isReply, transcriptHint = null, isSessionReplay = isSessionReplay)
    }

    private fun computeMergedOverlapSpans(
        slices: List<DiarizedTurnSlice>,
        maxSamples: Int,
        minOverlapSamples: Int = 3_200,
    ): List<Pair<Int, Int>> {
        if (slices.size < 2) return emptyList()
        val raw = ArrayList<Pair<Int, Int>>()
        for (i in slices.indices) {
            val a = slices[i]
            for (j in i + 1 until slices.size) {
                val b = slices[j]
                if (a.localSpeaker == b.localSpeaker) continue
                val ovS = maxOf(a.startSample, b.startSample).coerceIn(0, maxSamples)
                val ovE = minOf(a.endSample, b.endSample).coerceIn(ovS, maxSamples)
                if (ovE - ovS >= minOverlapSamples) {
                    raw.add(ovS to ovE)
                }
            }
        }
        if (raw.isEmpty()) return emptyList()
        raw.sortBy { it.first }
        val merged = ArrayList<Pair<Int, Int>>(raw.size)
        for ((s, e) in raw) {
            val last = merged.lastOrNull()
            if (last != null && s <= last.second + 8_000) {
                merged[merged.lastIndex] = last.first to maxOf(last.second, e)
            } else {
                merged.add(s to e)
            }
        }
        return merged
    }

    fun triggerBargeIn(reason: String = "manual") {
        bargeInEpoch.incrementAndGet()
        replayTrackEpoch.incrementAndGet()
        trackEpochs.values.forEach { it.incrementAndGet() }

        val activeTrackPlayedMs = lastPlayedMsByTrack.values.maxOrNull() ?: 0L
        val legacyPlayedMs = audioRouter.stopPlaybackImmediate()
        val playedMs = if (activeTrackPlayedMs > 0L) activeTrackPlayedMs else legacyPlayedMs
        lastPlayedMsByTrack.clear()
        audioRouter.stopSpatialMixerLoop()
        onlineEngine.cancelAllCalls()
        inFlightTurnJobs.values.forEach { it.cancel() }
        inFlightTurnJobs.clear()
        trackJobs.values.forEach { it.cancel() }
        trackJobs.clear()
        replayJobRef.getAndSet(null)?.cancel()
        _playingPreviewSpeakerId.value = null
        _voiceComparePreview.value = null
        nativeSession.bargeInTrack(REPLAY_TRACK_ID)
        clearAllTrackSegments()
        val res = nativeSession.onVadSpeechStarted(
            itemId = "item_barge_${System.currentTimeMillis()}",
            audioStartMs = 0L,
            currentPlayedMs = playedMs,
        )
        val nextEpoch = activeEpoch.updateAndGet { maxOf(it + 1L, res.epoch) }
        _speakers.update { map ->
            map.mapValues { (_, spk) -> spk.copy(isVoicePlaying = false, isTalking = false) }
        }
        if (reason != "vad_speech") {
            _turns.update { list ->
                list.map { turn ->
                    if (turn.stage != TurnStage.DONE || turn.activeWordIndex != -1) {
                        turn.copy(
                            activeWordIndex = -1,
                            spokenWordCount = turn.wordSpans.size,
                            stage = TurnStage.DONE,
                        )
                    } else {
                        turn
                    }
                }
            }
            if (_acousticState.value == AcousticState.TRANSLATING || _acousticState.value == AcousticState.SPEAKING) {
                _acousticState.value = if (_isListening.value) AcousticState.LISTENING else AcousticState.IDLE
            }
        }
        if ((res.bargeIn || playedMs > 0L) && reason == "vad_speech" && playedMs > 0L) {
            val truncatedSpans = nativeSession.truncateActiveSpans(playedMs)
            _turns.update { list ->
                if (list.isEmpty()) list else {
                    val last = list.last()
                    list.dropLast(1) + last.copy(
                        wordSpans = if (truncatedSpans.isNotEmpty()) truncatedSpans else last.wordSpans,
                        bargeInTruncatedAtMs = playedMs,
                        activeWordIndex = -1,
                    )
                }
            }
            _telemetry.update { it.copy(epoch = nextEpoch) }
            _acousticState.value = AcousticState.BARGE_IN
            scope.launch {
                delay(240L)
                if (_isListening.value && _acousticState.value == AcousticState.BARGE_IN) {
                    _acousticState.value = AcousticState.LISTENING
                }
            }
        } else {
            _telemetry.update { it.copy(epoch = nextEpoch) }
        }
    }

    private fun estimateRmsAndPeak(pcm: FloatArray): Pair<Float, Float> {
        if (pcm.isEmpty()) return 0f to 0f
        var sumSq = 0.0
        var peak = 0f
        for (v in pcm) {
            val a = abs(v)
            if (a > peak) peak = a
            sumSq += (v * v).toDouble()
        }
        return sqrt(sumSq / pcm.size).toFloat() to peak
    }

    private fun clearTrackSegments(trackId: Int) {
        synchronized(trackSegmentLock) {
            trackTurnSegments.remove(trackId)
            trackQueuedMsByTrack.remove(trackId)
        }
    }

    private fun clearAllTrackSegments() {
        synchronized(trackSegmentLock) {
            trackTurnSegments.clear()
            trackQueuedMsByTrack.clear()
        }
    }

    private fun cacheTurnAudio(turnId: String, pcm24k: FloatArray) {
        if (pcm24k.isEmpty()) return
        synchronized(turnAudioLock) {
            turnAudioCache[turnId] = pcm24k
            while (turnAudioCache.size > MAX_CACHED_AUDIO_TURNS) {
                val eldest = turnAudioCache.entries.firstOrNull()?.key ?: break
                turnAudioCache.remove(eldest)
            }
        }
    }

    private fun recordTrackTurnPcm(
        trackId: Int,
        turnId: String,
        pcm24kSamples: Int,
        playbackOriginMs: Long = 0L,
    ) {
        if (trackId < 0 || pcm24kSamples <= 0) return
        val durMs = (pcm24kSamples * 1000L) / 24_000L
        synchronized(trackSegmentLock) {
            val q = trackTurnSegments.getOrPut(trackId) { ArrayDeque() }
            val existing = q.lastOrNull()?.takeIf { it.turnId == turnId && it.playbackOriginMs == playbackOriginMs }
            if (existing != null) {
                existing.endMs += durMs
                trackQueuedMsByTrack[trackId] = maxOf(trackQueuedMsByTrack[trackId] ?: 0L, existing.endMs)
            } else {
                val baseMs = maxOf(
                    lastPlayedMsByTrack[trackId] ?: 0L,
                    trackQueuedMsByTrack[trackId] ?: 0L,
                )
                val endMs = baseMs + durMs
                q.addLast(
                    ScheduledTurnAudio(
                        turnId = turnId,
                        startMs = baseMs,
                        endMs = endMs,
                        playbackOriginMs = playbackOriginMs,
                    )
                )
                trackQueuedMsByTrack[trackId] = endMs
            }
        }
    }

    fun replayTurnFromWord(turnId: String, wordIndex: Int) {
        val turn = _turns.value.firstOrNull { it.id == turnId } ?: return
        if (turn.translatedText.isBlank()) return
        stopReplayPreview()
        val myReplayEpoch = replayTrackEpoch.incrementAndGet()

        val job = scope.launch(Dispatchers.Default) {
            val s = _settings.value
            val cached = synchronized(turnAudioLock) { turnAudioCache[turnId] }
            val (pcmSlice, originMs) = if (cached != null && cached.isNotEmpty()) {
                val totalMs = (cached.size * 1000L) / 24_000L
                val startMs = when {
                    wordIndex <= 0 -> 0L
                    wordIndex < turn.wordSpans.size -> turn.wordSpans[wordIndex].startMs.coerceIn(0L, totalMs)
                    else -> {
                        val words = turn.translatedText.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
                        val frac = (wordIndex.toFloat() / words.size.coerceAtLeast(1)).coerceIn(0f, 0.95f)
                        (totalMs * frac).toLong()
                    }
                }
                val startSample = ((startMs * 24_000L) / 1000L).toInt().coerceIn(0, (cached.size - 1).coerceAtLeast(0))
                cached.copyOfRange(startSample, cached.size) to startMs
            } else {
                val words = if (turn.wordSpans.isNotEmpty()) {
                    turn.wordSpans.map { it.word }
                } else {
                    turn.translatedText.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
                }
                val safeIdx = wordIndex.coerceIn(0, (words.size - 1).coerceAtLeast(0))
                val sliceText = words.drop(safeIdx).joinToString(" ").ifBlank { turn.translatedText }
                val synth = offlineEngine.synthesizeText24k(
                    text = sliceText,
                    lang = turn.targetLang,
                    speed = s.speechRate,
                    voiceSlot = turn.speakerId.coerceAtLeast(0) % 2,
                    speakerId = turn.speakerId.takeIf { it >= 0 },
                ) ?: return@launch
                val synthMs = (synth.size * 1000L) / 24_000L
                val spanStartMs = turn.wordSpans.getOrNull(safeIdx)?.startMs
                if (spanStartMs != null) {
                    synth to spanStartMs
                } else {
                    if (safeIdx == 0) {
                        cacheTurnAudio(turnId, synth)
                        val aligned = nativeSession.alignWordSpans(turn.translatedText, synthMs, 24_000)
                        if (aligned.isNotEmpty()) {
                            _turns.update { list ->
                                list.map { if (it.id == turnId && it.wordSpans.isEmpty()) it.copy(wordSpans = aligned) else it }
                            }
                        }
                    }
                    synth to 0L
                }
            }
            if (replayTrackEpoch.get() != myReplayEpoch || pcmSlice.isEmpty()) return@launch

            val az = if (turn.hasDirection && !turn.isPasserBy) turn.azimuthDeg else 0f
            recordTrackTurnPcm(REPLAY_TRACK_ID, turnId, pcmSlice.size, playbackOriginMs = originMs)
            nativeSession.pushTrackPcm24k(
                trackId = REPLAY_TRACK_ID,
                epoch = myReplayEpoch,
                pcm24k = pcmSlice,
                azimuthDeg = az,
                cloned = turn.isVoiceCloned,
                offline = turn.engineMode == RuntimeMode.OFFLINE_SME2,
                speakerId = turn.speakerId.coerceAtLeast(0),
            )
            ensureSpatialOutputRunning(isReplyAloud = turn.isReplyAloud)
        }
        replayJobRef.set(job)
    }

    private fun ensureSpatialOutputRunning(isReplyAloud: Boolean) {
        audioRouter.ensureSpatialMixerLoop(
            scope = scope,
            forceSpeaker = isReplyAloud,
        ) { block ->
            val playingTrackIds = HashSet<Int>()
            val completedTurnIds = ArrayList<String>()
            val waitingTurnIds = ArrayList<String>()
            val activeHighlights = ArrayList<Pair<String, Long>>()

            for (track in block.tracks) {
                val prevPlayed = lastPlayedMsByTrack[track.trackId] ?: 0L
                if (track.active || track.playedMs > 0L) {
                    lastPlayedMsByTrack[track.trackId] = track.playedMs
                }
                synchronized(trackSegmentLock) {
                    val q = trackTurnSegments[track.trackId]
                    if (q != null && q.isNotEmpty()) {
                        if (track.active && track.playedMs + 200L < prevPlayed) {
                            val shift = q.first().startMs
                            for (seg in q) {
                                seg.startMs = (seg.startMs - shift).coerceAtLeast(0L)
                                seg.endMs = (seg.endMs - shift).coerceAtLeast(0L)
                            }
                            trackQueuedMsByTrack[track.trackId] = q.last().endMs
                        }
                        if (!track.active) {
                            if (track.playedMs > 0L) {
                                while (q.isNotEmpty()) {
                                    completedTurnIds.add(q.removeFirst().turnId)
                                }
                            }
                        } else {
                            while (q.size > 1 && track.playedMs >= q.first().endMs) {
                                completedTurnIds.add(q.removeFirst().turnId)
                            }
                            val head = q.firstOrNull()
                            if (head != null) {
                                if (track.waitingForTurn) {
                                    waitingTurnIds.add(head.turnId)
                                } else {
                                    playingTrackIds.add(track.trackId)
                                    val localMs = (head.playbackOriginMs + (track.playedMs - head.startMs)).coerceAtLeast(0L)
                                    activeHighlights.add(head.turnId to localMs)
                                }
                                for (i in 1 until q.size) {
                                    waitingTurnIds.add(q[i].turnId)
                                }
                            }
                        }
                    }
                }
            }

            if (completedTurnIds.isNotEmpty() || waitingTurnIds.isNotEmpty()) {
                val doneSet = completedTurnIds.toHashSet()
                val waitSet = waitingTurnIds.toHashSet()
                _turns.update { list ->
                    var changed = false
                    val next = list.map { turn ->
                        when {
                            doneSet.contains(turn.id) && (turn.activeWordIndex != -1 || turn.stage != TurnStage.DONE) -> {
                                changed = true
                                turn.copy(
                                    activeWordIndex = -1,
                                    spokenWordCount = turn.wordSpans.size,
                                    stage = TurnStage.DONE,
                                )
                            }
                            waitSet.contains(turn.id) && turn.stage != TurnStage.WAITING_TURN && turn.stage != TurnStage.DONE -> {
                                changed = true
                                turn.copy(stage = TurnStage.WAITING_TURN)
                            }
                            else -> turn
                        }
                    }
                    if (changed) next else list
                }
            }
            for ((tid, localMs) in activeHighlights) {
                updateActiveWordHighlight(tid, localMs)
            }
            _speakers.update { map ->
                var changed = false
                val next = map.mapValues { (id, spk) ->
                    val playing = playingTrackIds.contains(id)
                    if (spk.isVoicePlaying != playing) {
                        changed = true
                        spk.copy(isVoicePlaying = playing)
                    } else {
                        spk
                    }
                }
                if (changed) next else map
            }
            if (!block.hasActive && _acousticState.value == AcousticState.SPEAKING) {
                nativeSession.retireResponse()
                _acousticState.value = if (_isListening.value) AcousticState.LISTENING else AcousticState.IDLE
            }
        }
    }

    fun processSpeechTurn(
        pcm16k: FloatArray,
        isReplyAloud: Boolean = false,
        transcriptHint: String? = null,
        embeddingPcm16k: FloatArray? = null,
        speakerIdHint: Int? = null,
        overlapRatio: Float = 0f,
        isSeparatedStem: Boolean = false,
        isSessionReplay: Boolean = false,
    ) {
        val s = _settings.value
        val src = if (isReplyAloud) s.targetLang else s.sourceLang
        val tgt = if (isReplyAloud) {
            if (s.sourceLang == "auto") resolveAutoOtherLang(s) else s.sourceLang
        } else {
            s.targetLang
        }

        val turnId = "turn_${UUID.randomUUID().toString().take(8)}"
        val myEpoch = activeEpoch.incrementAndGet()
        val turnBargeInEpoch = bargeInEpoch.get()
        val thermal = audioRouter.currentThermalLevel()
        nativeSession.onVadSpeechStopped("item_$turnId", (pcm16k.size * 1000L) / 16_000L)

        val capturedHeading = headingTracker.headingDeg.value
        val placeholder = ConversationTurn(
            id = turnId,
            sourceLang = src,
            targetLang = tgt,
            sourceCommitted = "",
            sourceUnstable = "",
            isReplyAloud = isReplyAloud,
            engineMode = s.runtimeMode,
            capturedHeadingDeg = capturedHeading,
            stage = TurnStage.LISTENING,
        )

        lateinit var outerJob: Job
        outerJob = scope.launch(Dispatchers.Default, start = CoroutineStart.LAZY) {
            var assignedTrackId: Int? = null
            var assignedPasserBy = false
            inFlightTranslatingCount.incrementAndGet()
            _acousticState.value = AcousticState.TRANSLATING
            _liveUnstableAsr.value = ""
            appendTurnCapped(placeholder)
            try {
                if ((transcriptHint == null && !_isListening.value) || bargeInEpoch.get() != turnBargeInEpoch) {
                    _turns.update { list -> list.filterNot { it.id == turnId } }
                    return@launch
                }

                // Single batch Silero VAD pass reused across embedding, voice cloning, online STT, and offline ASR.
                val vadTrim = vadAndEou.detectSpeech(pcm16k, threshold = 0.35f)
                if (!vadTrim.speechDetected || vadTrim.speechSamples.size < 1600) {
                    _turns.update { list -> list.filterNot { it.id == turnId } }
                    return@launch
                }
                val cleanSpeech = vadTrim.speechSamples
                val (speechRms, _) = estimateRmsAndPeak(cleanSpeech)
                val speechDurMs = vadTrim.activeSpeechMs.coerceAtLeast((cleanSpeech.size * 1000L) / 16_000L)
                val passerByThreshold = maxOf(0.020f, ambientFloorRms * 1.6f)
                val isPasserBy = !isReplyAloud &&
                    speakerIdHint == null &&
                    !isSeparatedStem &&
                    speechDurMs in 320L..900L &&
                    speechRms < passerByThreshold
                assignedPasserBy = isPasserBy

                val embInput = embeddingPcm16k?.takeIf { it.size >= 3200 } ?: cleanSpeech
                val snrDb = estimateSnrDb(embInput)
                val isCleanSoloReference = !isSeparatedStem && overlapRatio <= 0.08f && snrDb >= 6.5f
                val voiceCloneSource = when {
                    !isCleanSoloReference -> null
                    embeddingPcm16k != null && embeddingPcm16k.size >= 40_000 -> embeddingPcm16k
                    overlapRatio <= 0.05f && cleanSpeech.size >= 40_000 -> cleanSpeech
                    else -> null
                }
                if (!isPasserBy && embInput.size >= 3200) {
                    synchronized(turnRawSpeechLock) {
                        turnRawSpeechCache[turnId] = if (embInput.size > 48_000) embInput.copyOfRange(0, 48_000) else embInput.copyOf()
                        while (turnRawSpeechCache.size > 24) {
                            val eldest = turnRawSpeechCache.entries.firstOrNull()?.key ?: break
                            turnRawSpeechCache.remove(eldest)
                        }
                    }
                }
                val preExtractedEmb = if (!isPasserBy && speakerIdHint == null) {
                    speakerEmbedding.extractEmbedding16k(embInput)
                } else {
                    null
                }
                val (assignment, trackId, myTrackEpoch, speakerLabel, hasDir) = assignMutex.withLock {
                    if ((!isSessionReplay && transcriptHint == null && !_isListening.value) || bargeInEpoch.get() != turnBargeInEpoch) {
                        _turns.update { list -> list.filterNot { it.id == turnId } }
                        return@launch
                    }
                    val hintedLiveId = if (!isPasserBy) speakerIdHint?.let { resolveLiveSpeakerId(it) } else null
                    val hintedProfile = hintedLiveId?.let { _speakers.value[it] }

                    val assigned = when {
                        isPasserBy -> SpeakerAssignmentResult(
                            speakerId = PASSER_BY_TRACK_ID,
                            isNew = false,
                            azimuthDeg = 0f,
                            uncertaintyDeg = 45f,
                            hasDirection = false,
                            altAzimuthDeg = null,
                            seatLabel = "",
                            cosineSimilarity = 0f,
                            f0Hz = 0f,
                            voiceSlot = 0,
                        )
                        hintedLiveId != null && hintedProfile != null -> SpeakerAssignmentResult(
                            speakerId = hintedLiveId,
                            isNew = false,
                            azimuthDeg = hintedProfile.azimuthDeg ?: 0f,
                            uncertaintyDeg = hintedProfile.uncertaintyDeg,
                            hasDirection = hintedProfile.azimuthDeg != null,
                            altAzimuthDeg = hintedProfile.altAzimuthDeg,
                            seatLabel = hintedProfile.seatLabel,
                            cosineSimilarity = 1f,
                            f0Hz = 0f,
                            voiceSlot = hintedLiveId % 2,
                        )
                        else -> {
                            val emb = preExtractedEmb ?: speakerEmbedding.extractEmbedding16k(embInput)
                            val recentSpeaker = if (emb.isEmpty()) {
                                _speakers.value.values
                                    .filter { it.id >= 0 }
                                    .maxByOrNull { it.lastHeardMs }
                            } else {
                                null
                            }
                            if (recentSpeaker != null &&
                                (System.currentTimeMillis() - recentSpeaker.lastHeardMs) <= 8_000L
                            ) {
                                SpeakerAssignmentResult(
                                    speakerId = recentSpeaker.id,
                                    isNew = false,
                                    azimuthDeg = recentSpeaker.azimuthDeg ?: 0f,
                                    uncertaintyDeg = recentSpeaker.uncertaintyDeg,
                                    hasDirection = recentSpeaker.azimuthDeg != null,
                                    altAzimuthDeg = recentSpeaker.altAzimuthDeg,
                                    seatLabel = recentSpeaker.seatLabel,
                                    cosineSimilarity = 0.5f,
                                    f0Hz = 0f,
                                    voiceSlot = recentSpeaker.id % 2,
                                )
                            } else {
                                syncEmbeddingProfileLocked()
                                nativeSession.assignSpeakerWithQuality(
                                    embedding = emb,
                                    pcm16kForF0 = embInput,
                                    speechMs = ((embInput.size * 1000L) / 16_000L).toInt().coerceIn(300, 12_000),
                                    snrDb = snrDb,
                                    overlapRatio = overlapRatio,
                                    doaHintDeg = 0f,
                                    doaConf = 0f,
                                )
                            }
                        }
                    }

                    val tid = if (isPasserBy) PASSER_BY_TRACK_ID else assigned.speakerId
                    if (!isPasserBy && resolveLiveSpeakerId(tid) != tid) {
                        _turns.update { list -> list.filterNot { it.id == turnId } }
                        return@launch
                    }
                    assignedTrackId = tid
                    val counter = trackEpochs.computeIfAbsent(tid) { AtomicLong(1L) }
                    val tEpoch = counter.get()
                    val label = if (isPasserBy) {
                        "Passer-by"
                    } else {
                        speakerNames[tid] ?: "Speaker ${tid + 1}"
                    }
                    val nowMs = System.currentTimeMillis()
                    val dir = !isPasserBy && assigned.hasDirection && s.spatialAudioEnabled && !routeStatus.value.scoDowngradeDetected

                    if (!isPasserBy) {
                        if (embInput.size >= 4_800 && !isSeparatedStem) {
                            val prevClip = speakerPreviewClips[tid]
                            if (prevClip == null || (prevClip.size < 36_000 && embInput.size > prevClip.size && overlapRatio < 0.12f)) {
                                speakerPreviewClips[tid] = if (embInput.size > 48_000) embInput.copyOfRange(0, 48_000) else embInput.copyOf()
                            }
                        }
                        if (isCleanSoloReference && embInput.size >= 16_000) {
                            val existingRef = speakerReferenceClips[tid]
                            if (existingRef == null || existingRef.size < 48_000) {
                                if (existingRef == null) evictOldestSpeakerRefIfFull(protectId = tid)
                                val combined = if (existingRef == null) {
                                    embInput
                                } else {
                                    FloatArray(existingRef.size + embInput.size).also { dst ->
                                        System.arraycopy(existingRef, 0, dst, 0, existingRef.size)
                                        System.arraycopy(embInput, 0, dst, existingRef.size, embInput.size)
                                    }
                                }
                                speakerReferenceClips[tid] = if (combined.size > 64_000) {
                                    combined.copyOfRange(0, 64_000)
                                } else {
                                    combined
                                }
                            }
                        }
                        _speakers.update { map ->
                            val prev = map[tid]
                            map + (
                                tid to SpeakerProfile(
                                    id = tid,
                                    customName = speakerNames[tid] ?: prev?.customName,
                                    azimuthDeg = if (dir) assigned.azimuthDeg else null,
                                    uncertaintyDeg = assigned.uncertaintyDeg,
                                    altAzimuthDeg = if (dir) assigned.altAzimuthDeg else null,
                                    seatLabel = assigned.seatLabel,
                                    lastHeardMs = nowMs,
                                    isTalking = true,
                                    isVoicePlaying = prev?.isVoicePlaying ?: false,
                                    isVoiceCloned = speakerVoiceProfiles.containsKey(tid),
                                    hasVoiceSample = speakerPreviewClips.containsKey(tid) || speakerReferenceClips.containsKey(tid),
                                    lastQuote = prev?.lastQuote.orEmpty(),
                                )
                            )
                        }
                        val matchId = assigned.possibleMatchSpeakerId?.let { resolveLiveSpeakerId(it) }
                        val allowMergePrompts = _settings.value.speakerMergePromptsEnabled && !mergePromptsMutedForSession
                        if (allowMergePrompts && assigned.isNew && matchId != null && matchId != tid) {
                            val pairKey = (tid.toLong() shl 32) or (matchId.toLong() and 0xFFFF_FFFFL)
                            if (!dismissedMergePairs.contains(pairKey)) {
                                _mergePrompts.update { list ->
                                    if (list.any { it.candidateSpeakerId == tid && it.existingSpeakerId == matchId }) {
                                        list
                                    } else {
                                        val appended = list + SpeakerMergePrompt(
                                            candidateSpeakerId = tid,
                                            existingSpeakerId = matchId,
                                            similarity = assigned.possibleMatchSimilarity,
                                            confidence = assigned.possibleMatchConfidence,
                                        )
                                        if (appended.size > MAX_MERGE_PROMPTS) {
                                            appended.takeLast(MAX_MERGE_PROMPTS)
                                        } else {
                                            appended
                                        }
                                    }
                                }
                            }
                        }
                    }

                    Tuple5(assigned, tid, tEpoch, label, dir)
                }

                val trackEpochCounter = trackEpochs.computeIfAbsent(trackId) { AtomicLong(myTrackEpoch) }

                Log.i(
                    "LibreTransSpeaker",
                    "Assigned $speakerLabel (passerBy=$isPasserBy, isNew=${assignment.isNew}, cos=${"%.2f".format(assignment.cosineSimilarity)}, seat=${assignment.seatLabel} ${assignment.azimuthDeg}°, f0=${assignment.f0Hz}Hz, voiceSlot=${assignment.voiceSlot})",
                )

                _turns.update { list ->
                    list.map {
                        if (it.id == turnId) {
                            it.copy(
                                speakerId = if (isPasserBy) PASSER_BY_TRACK_ID else trackId,
                                speakerLabel = speakerLabel,
                                seatLabel = assignment.seatLabel,
                                azimuthDeg = assignment.azimuthDeg,
                                hasDirection = hasDir,
                                uncertaintyDeg = assignment.uncertaintyDeg,
                                altAzimuthDeg = if (hasDir) assignment.altAzimuthDeg else null,
                                isPasserBy = isPasserBy,
                                stage = TurnStage.TRANSLATING,
                            )
                        } else {
                            it
                        }
                    }
                }

                var prevTrackJob: Job? = null
                lateinit var turnWorkJob: Job
                turnWorkJob = scope.launch(Dispatchers.Default, start = CoroutineStart.LAZY) {
                    try {
                        prevTrackJob?.join()
                        if (bargeInEpoch.get() != turnBargeInEpoch ||
                            (!isSessionReplay && transcriptHint == null && !_isListening.value) ||
                            (!isPasserBy && trackEpochCounter.get() != myTrackEpoch)
                        ) {
                            return@launch
                        }
                        val res = runTurnWithAutoFallback(
                            pcm16k = cleanSpeech,
                            preTrimmedVad = vadTrim,
                            srcLang = src,
                            tgtLang = tgt,
                            turnId = turnId,
                            epoch = myEpoch,
                            turnBargeInEpoch = turnBargeInEpoch,
                            trackId = trackId,
                            trackEpoch = myTrackEpoch,
                            assignment = assignment,
                            thermal = thermal,
                            isReplyAloud = isReplyAloud,
                            transcriptHint = transcriptHint,
                            suppressPlayback = isPasserBy || !s.readAloud,
                            requireListening = !isSessionReplay,
                            voiceCloneSource = voiceCloneSource,
                            voiceCloneSnrDb = snrDb,
                        )

                        val liveSpeakerId = if (isPasserBy) PASSER_BY_TRACK_ID else resolveLiveSpeakerId(trackId)
                        if (!isPasserBy && liveSpeakerId != null) {
                            _speakers.update { map ->
                                val prev = map[liveSpeakerId] ?: return@update map
                                map + (
                                    liveSpeakerId to prev.copy(
                                        isTalking = false,
                                        lastHeardMs = System.currentTimeMillis(),
                                        isVoiceCloned = speakerVoiceProfiles.containsKey(liveSpeakerId),
                                    )
                                )
                            }
                        }

                        val cancelledByEpoch = bargeInEpoch.get() != turnBargeInEpoch ||
                            (!isSessionReplay && transcriptHint == null && !_isListening.value) ||
                            (!isPasserBy && (trackEpochCounter.get() != myTrackEpoch || liveSpeakerId == null))
                        if (cancelledByEpoch) {
                            _turns.update { list ->
                                list.mapNotNull { t ->
                                    if (t.id != turnId) {
                                        t
                                    } else {
                                        val bestSrc = res.sourceTranscript.ifBlank { t.sourceCommitted }
                                        val bestTr = res.translatedText.ifBlank { t.translatedText }
                                        if (bestSrc.isNotBlank() || bestTr.isNotBlank()) {
                                            t.copy(
                                                sourceCommitted = bestSrc,
                                                sourceUnstable = "",
                                                translatedText = bestTr,
                                                stage = TurnStage.DONE,
                                                activeWordIndex = -1,
                                            )
                                        } else {
                                            null
                                        }
                                    }
                                }
                            }
                            return@launch
                        }

                        val resolvedSrc = res.detectedSourceLang.takeIf { it.isNotBlank() && it != "auto" }
                            ?: src
                        if (!isReplyAloud && resolvedSrc != "auto" && resolvedSrc != tgt) {
                            lastDetectedForeignLang = resolvedSrc
                        }

                        if (!isSessionReplay && _settings.value.recordSessionsForReplay && !res.bailedBackchannel) {
                            val recordAudio = pcm16k.copyOf()
                            val recordSettings = _settings.value
                            val recordSpeakerId = if (isPasserBy) PASSER_BY_TRACK_ID else (resolveLiveSpeakerId(trackId) ?: trackId)
                            val recordSpeakerLabel = speakerNames[recordSpeakerId] ?: speakerLabel
                            scope.launch(Dispatchers.IO) {
                                runCatching {
                                    sessionRecorder.recordTurn(
                                        pcm16k = recordAudio,
                                        turnId = turnId,
                                        speakerId = recordSpeakerId,
                                        speakerLabel = recordSpeakerLabel,
                                        sourceLang = resolvedSrc,
                                        targetLang = tgt,
                                        sourceTranscript = res.sourceTranscript,
                                        translatedText = res.translatedText,
                                        engineMode = res.telemetry.modeUsed.id,
                                        isReplyAloud = isReplyAloud,
                                        settings = recordSettings,
                                    )
                                    _recordedSessions.value = sessionRecorder.listSessions()
                                }
                            }
                        }

                        if (res.bailedBackchannel || !res.ok) {
                            if (!res.ok) {
                                Log.w("LibreTrans", "Turn $turnId failed (${res.telemetry.modeUsed}): ${res.error}")
                            }
                            val hasRecoveredText = res.sourceTranscript.isNotBlank() || res.translatedText.isNotBlank()
                            if (!res.ok && hasRecoveredText) {
                                _turns.update { list ->
                                    list.map { t ->
                                        if (t.id == turnId) {
                                            t.copy(
                                                sourceLang = resolvedSrc,
                                                sourceCommitted = res.sourceTranscript.ifBlank { t.sourceCommitted },
                                                sourceUnstable = "",
                                                translatedText = res.translatedText.ifBlank { t.translatedText },
                                                engineMode = res.telemetry.modeUsed,
                                                stage = TurnStage.DONE,
                                                activeWordIndex = -1,
                                            )
                                        } else {
                                            t
                                        }
                                    }
                                }
                            } else {
                                _turns.update { list ->
                                    list.mapNotNull { t ->
                                        if (t.id != turnId) {
                                            t
                                        } else if (t.sourceCommitted.isNotBlank() || t.translatedText.isNotBlank()) {
                                            t.copy(stage = TurnStage.DONE, activeWordIndex = -1)
                                        } else {
                                            null
                                        }
                                    }
                                }
                            }
                            if (!res.ok && res.error != null) {
                                emitNotice(res.error)
                            }
                            return@launch
                        }

                        val effId = liveSpeakerId ?: PASSER_BY_TRACK_ID
                        val isCloned = !isPasserBy && (
                            (res.telemetry.modeUsed == RuntimeMode.ONLINE_SPEACHES && speakerVoiceProfiles.containsKey(effId)) ||
                                (res.telemetry.modeUsed == RuntimeMode.OFFLINE_SME2 && offlineEngine.hasClonedOfflineVoice(effId))
                            )
                        val offCloneClip = voiceCloneSource
                        val offQuality = if (offCloneClip != null) {
                            (offCloneClip.size.coerceAtMost(96_000) / 16_000f) * snrDb.coerceIn(6f, 30f)
                        } else {
                            0f
                        }
                        val prevOffQuality = speakerOfflineVoiceQuality[effId] ?: 0f
                        val shouldEnrollOffline = offCloneClip != null &&
                            (!offlineEngine.hasClonedOfflineVoice(effId) || (prevOffQuality < 70f && offQuality > prevOffQuality * 1.35f))
                        if (!isPasserBy &&
                            res.telemetry.modeUsed == RuntimeMode.OFFLINE_SME2 &&
                            s.voiceCloningEnabled &&
                            offlineEngine.isOfflineVoiceCloningAvailable() &&
                            shouldEnrollOffline &&
                            res.sourceTranscript.isNotBlank()
                        ) {
                            val cloneClip = offCloneClip.copyOf()
                            val cloneText = res.sourceTranscript
                            val isUpgrade = offlineEngine.hasClonedOfflineVoice(effId)
                            val cloneLang = if (src == "auto") {
                                OfflineSme2Engine.detectSpokenLangFromTranscript(
                                    transcript = cloneText,
                                    candidates = (offlineEngine.availableSourceLanguagesForTarget(tgt) + tgt).distinct(),
                                    tgtLang = tgt,
                                )
                            } else {
                                src
                            }
                            scope.launch(Dispatchers.Default) {
                                if (offlineEngine.enrollOfflineSpeakerVoice(effId, cloneClip, cloneText, cloneLang, forceUpgrade = isUpgrade)) {
                                    speakerOfflineVoiceQuality[effId] = offQuality
                                    val liveNow = resolveLiveSpeakerId(effId)
                                    if (liveNow != null) {
                                        _speakers.update { map ->
                                            val prev = map[liveNow] ?: return@update map
                                            map + (liveNow to prev.copy(isVoiceCloned = true))
                                        }
                                    }
                                }
                            }
                        }
                        val wmPayload = (0xA shl 12) or
                            ((if (isCloned) 1 else 0) shl 11) or
                            ((if (res.telemetry.modeUsed == RuntimeMode.OFFLINE_SME2) 1 else 0) shl 10) or
                            ((effId.coerceAtLeast(0) and 0x0F) shl 6) or
                            0x2A

                        val finalStage = if (isPasserBy || !s.readAloud || res.totalAudioMs <= 0L) {
                            TurnStage.DONE
                        } else {
                            TurnStage.PLAYING
                        }

                        val liveSpk = if (!isPasserBy) _speakers.value[effId] else null
                        val finalLabel = if (isPasserBy) {
                            "Passer-by"
                        } else {
                            speakerNames[effId] ?: liveSpk?.displayName() ?: "Speaker ${effId + 1}"
                        }
                        val speakerQuote = res.translatedText.ifBlank { res.sourceTranscript }.trim()
                        if (!isPasserBy && effId >= 0 && speakerQuote.isNotBlank()) {
                            val rawClip = synchronized(turnRawSpeechLock) { turnRawSpeechCache[turnId]?.copyOf() }
                                ?: speakerPreviewClips[effId]
                            val spokenForExcerpt = res.sourceTranscript.ifBlank { speakerQuote }
                            val wordExcerpt = if (rawClip != null && rawClip.size >= 3_200) {
                                VoiceSnippetExtractor.extractOneSecondWordSnippet(rawClip, spokenForExcerpt).wordExcerpt
                            } else {
                                ""
                            }
                            _speakers.update { map ->
                                val prev = map[effId] ?: return@update map
                                map + (
                                    effId to prev.copy(
                                        lastQuote = speakerQuote,
                                        sampleWordExcerpt = wordExcerpt.ifBlank { prev.sampleWordExcerpt },
                                    )
                                )
                            }
                        }

                        _turns.update { list ->
                            list.map {
                                if (it.id == turnId) {
                                    it.copy(
                                        sourceLang = resolvedSrc,
                                        sourceCommitted = res.sourceTranscript,
                                        sourceUnstable = "",
                                        translatedText = res.translatedText,
                                        wordSpans = res.wordSpans,
                                        engineMode = res.telemetry.modeUsed,
                                        ttfaMs = res.telemetry.ttfaMs,
                                        speakerId = effId,
                                        speakerLabel = finalLabel,
                                        seatLabel = liveSpk?.seatLabel ?: assignment.seatLabel,
                                        azimuthDeg = liveSpk?.azimuthDeg ?: assignment.azimuthDeg,
                                        hasDirection = hasDir,
                                        uncertaintyDeg = liveSpk?.uncertaintyDeg ?: assignment.uncertaintyDeg,
                                        altAzimuthDeg = if (hasDir) (liveSpk?.altAzimuthDeg ?: assignment.altAzimuthDeg) else null,
                                        isVoiceCloned = isCloned,
                                        watermarkId = wmPayload,
                                        isPasserBy = isPasserBy,
                                        stage = if (it.stage == TurnStage.DONE) TurnStage.DONE else finalStage,
                                    )
                                } else {
                                    it
                                }
                            }
                        }
                        _telemetry.value = res.telemetry
                    } finally {
                        if (!isPasserBy) {
                            trackJobs.remove(trackId, turnWorkJob)
                        }
                    }
                }

                val shouldStart = if (isPasserBy) {
                    bargeInEpoch.get() == turnBargeInEpoch
                } else {
                    assignMutex.withLock {
                        if (trackEpochCounter.get() != myTrackEpoch ||
                            bargeInEpoch.get() != turnBargeInEpoch ||
                            resolveLiveSpeakerId(trackId) == null
                        ) {
                            false
                        } else {
                            prevTrackJob = trackJobs.put(trackId, turnWorkJob)
                            true
                        }
                    }
                }
                if (shouldStart) {
                    turnWorkJob.start()
                    try {
                        turnWorkJob.join()
                    } catch (e: CancellationException) {
                        turnWorkJob.cancel()
                        throw e
                    }
                } else {
                    turnWorkJob.cancel()
                }
            } finally {
                inFlightTurnJobs.remove(turnId, outerJob)
                _turns.update { list ->
                    list.mapNotNull { t ->
                        if (t.id != turnId) {
                            t
                        } else if (t.stage == TurnStage.LISTENING || t.stage == TurnStage.TRANSLATING) {
                            if (t.sourceCommitted.isNotBlank() || t.translatedText.isNotBlank()) {
                                t.copy(stage = TurnStage.DONE, activeWordIndex = -1)
                            } else {
                                null
                            }
                        } else {
                            t
                        }
                    }
                }
                val tid = assignedTrackId
                if (!assignedPasserBy && tid != null) {
                    val liveId = resolveLiveSpeakerId(tid)
                    if (liveId != null) {
                        _speakers.update { map ->
                            val prev = map[liveId] ?: return@update map
                            if (prev.isTalking) map + (liveId to prev.copy(isTalking = false)) else map
                        }
                    }
                }
                if (inFlightTranslatingCount.decrementAndGet().coerceAtLeast(0) == 0 &&
                    _acousticState.value == AcousticState.TRANSLATING
                ) {
                    _acousticState.value = if (_isListening.value) AcousticState.LISTENING else AcousticState.IDLE
                }
            }
        }
        inFlightTurnJobs[turnId] = outerJob
        outerJob.start()
    }

    private data class Tuple5<A, B, C, D, E>(
        val first: A,
        val second: B,
        val third: C,
        val fourth: D,
        val fifth: E,
    )

    private fun normalizeVoiceReference16k(pcm16k: FloatArray): FloatArray {
        val clipped = if (pcm16k.size > 96_000) pcm16k.copyOfRange(0, 96_000) else pcm16k.copyOf()
        val (rms, _) = estimateRmsAndPeak(clipped)
        if (!rms.isFinite() || rms <= 1e-4f) return clipped
        val gain = (0.12f / rms).coerceIn(0.35f, 5.0f)
        for (i in clipped.indices) {
            clipped[i] = (clipped[i] * gain).coerceIn(-0.95f, 0.95f)
        }
        return clipped
    }

    private fun maybeEnrollVoiceProfileAsync(
        trackId: Int,
        cleanSoloSpeech: FloatArray?,
        snrDb: Float,
        settings: InterpreterSettings,
    ) {
        if (trackId < 0 || !settings.voiceCloningEnabled) return
        if (cleanSoloSpeech == null || cleanSoloSpeech.size < 40_000) return
        val (rms, peak) = estimateRmsAndPeak(cleanSoloSpeech)
        if (rms < 0.012f || peak > 0.995f || snrDb < 6.5f) return
        val durSec = cleanSoloSpeech.size.coerceAtMost(96_000) / 16_000f
        val newQuality = durSec * snrDb.coerceIn(6.5f, 30f)
        val prevQuality = speakerVoiceQuality[trackId] ?: 0f
        val alreadyEnrolled = speakerVoiceProfiles.containsKey(trackId)
        if (alreadyEnrolled && (prevQuality >= 70f || newQuality <= prevQuality * 1.35f)) {
            return
        }
        if (!enrollingSpeakers.add(trackId)) return

        val enrollCopy = normalizeVoiceReference16k(cleanSoloSpeech)
        val profileName = "${sessionProfilePrefix}_spk_$trackId"
        scope.launch(Dispatchers.IO) {
            try {
                val enrolled = onlineEngine.enrollVoiceProfile(
                    serverUrl = settings.serverUrl,
                    apiKey = settings.apiKey,
                    profileName = profileName,
                    pcm16kSpeech = enrollCopy,
                )
                if (enrolled) {
                    val liveId = resolveLiveSpeakerId(trackId)
                    if (liveId != null) {
                        speakerVoiceProfiles[liveId] = profileName
                        speakerVoiceQuality[liveId] = newQuality
                        _speakers.update { map ->
                            val prev = map[liveId] ?: return@update map
                            map + (liveId to prev.copy(isVoiceCloned = true))
                        }
                        Log.i(
                            "LibreTransSpeaker",
                            "Async enrolled clean-core voice profile '$profileName' for Speaker ${liveId + 1} (${enrollCopy.size / 16}ms, snr=${"%.1f".format(snrDb)}dB, upgrade=$alreadyEnrolled)",
                        )
                    }
                }
            } finally {
                enrollingSpeakers.remove(trackId)
            }
        }
    }

    private suspend fun runTurnWithAutoFallback(
        pcm16k: FloatArray,
        srcLang: String,
        tgtLang: String,
        turnId: String,
        epoch: Long,
        turnBargeInEpoch: Long = bargeInEpoch.get(),
        trackId: Int,
        trackEpoch: Long,
        assignment: SpeakerAssignmentResult,
        thermal: ThermalLevel,
        isReplyAloud: Boolean,
        transcriptHint: String?,
        suppressPlayback: Boolean = false,
        preTrimmedVad: VadResult? = null,
        requireListening: Boolean = true,
        voiceCloneSource: FloatArray? = null,
        voiceCloneSnrDb: Float = 14f,
    ): EngineTurnResult {
        val s = _settings.value
        val trackEpochCounter = trackEpochs.computeIfAbsent(trackId) { AtomicLong(trackEpoch) }
        val isCancelled: () -> Boolean = {
            trackEpochCounter.get() != trackEpoch ||
                bargeInEpoch.get() != turnBargeInEpoch ||
                (requireListening && transcriptHint == null && !_isListening.value) ||
                (trackId >= 0 && resolveLiveSpeakerId(trackId) == null)
        }
        var trackStarted = false
        var chunkIsOffline = s.runtimeMode == RuntimeMode.OFFLINE_SME2

        val clonedVoiceProfile: String? = if (trackId >= 0) speakerVoiceProfiles[trackId] else null
        if (!suppressPlayback && trackId >= 0 && s.runtimeMode == RuntimeMode.ONLINE_SPEACHES && voiceCloneSource != null) {
            maybeEnrollVoiceProfileAsync(trackId, voiceCloneSource, voiceCloneSnrDb, s)
        }

        val turnAudioAcc = FloatArrayBuilder(24_000)
        val onPcmFloatChunk: (FloatArray, Boolean) -> Unit = { floats24k, isFirst ->
            if (floats24k.isNotEmpty()) {
                turnAudioAcc.append(floats24k)
            }
            if (!suppressPlayback && !isCancelled() && trackId >= 0) {
                recordTrackTurnPcm(trackId, turnId, floats24k.size)
                nativeSession.pushTrackPcm24k(
                    trackId = trackId,
                    epoch = trackEpoch,
                    pcm24k = floats24k,
                    azimuthDeg = assignment.azimuthDeg,
                    cloned = clonedVoiceProfile != null,
                    offline = chunkIsOffline,
                    speakerId = trackId,
                )
                if (isFirst || !trackStarted) {
                    trackStarted = true
                    nativeSession.beginResponseStreaming("resp_$turnId", "item_$turnId")
                    _acousticState.value = AcousticState.SPEAKING
                    ensureSpatialOutputRunning(isReplyAloud)
                }
            }
        }

        val onPcmChunk: (ByteArray, Boolean) -> Unit = { chunk, isFirst ->
            if (!suppressPlayback && !isCancelled() && trackId >= 0) {
                onPcmFloatChunk(WavCodec.pcm16LeBytesToFloat(chunk), isFirst)
            }
        }

        val effectiveVad = preTrimmedVad ?: vadAndEou.detectSpeech(pcm16k, threshold = 0.35f)

        try {
        if (s.runtimeMode == RuntimeMode.ONLINE_SPEACHES) {
            val speechInput = if (effectiveVad.speechDetected && effectiveVad.speechSamples.size >= 1600) {
                nativeSession.processVadAndAgc(effectiveVad.speechSamples, s.postVadAgcEnabled)
            } else {
                pcm16k
            }
            val onlineRes = onlineEngine.translateTurnStreaming(
                pcm16kSpeech = speechInput,
                srcLang = srcLang,
                tgtLang = tgtLang,
                settings = s,
                nativeSession = nativeSession,
                vadMs = effectiveVad.elapsedMs,
                thermal = thermal,
                epoch = epoch,
                trackId = trackId,
                voiceOverride = clonedVoiceProfile,
                activeSpeechMs = effectiveVad.activeSpeechMs,
                suppressPlayback = suppressPlayback,
                callbacks = OnlineTurnCallbacks(
                    onTranscriptReady = { txt, _ ->
                        if (!isCancelled()) {
                            _turns.update { list ->
                                list.map { if (it.id == turnId) it.copy(sourceCommitted = txt, sourceUnstable = "") else it }
                            }
                        }
                    },
                    onTranslationDelta = { partial ->
                        if (!isCancelled()) {
                            _turns.update { list ->
                                list.map { if (it.id == turnId) it.copy(translatedText = partial) else it }
                            }
                        }
                    },
                    onPcm24kChunk = onPcmChunk,
                    onWordSpansUpdated = { spans ->
                        if (!isCancelled()) {
                            _turns.update { list ->
                                list.map { if (it.id == turnId) it.copy(wordSpans = spans) else it }
                            }
                        }
                    },
                    isEpochCancelled = isCancelled,
                ),
            )
            if (onlineRes.ok || isCancelled()) {
                return onlineRes
            }
            val onlineTtsOnlyFailure = onlineRes.translatedText.isNotBlank() &&
                onlineRes.error?.startsWith("Online TTS failed") == true
            if (onlineTtsOnlyFailure) {
                if (!suppressPlayback && s.autoOfflineFallback) {
                    val localTts = offlineEngine.synthesizeText24k(
                        text = onlineRes.translatedText,
                        lang = tgtLang,
                        speed = s.speechRate,
                        voiceSlot = assignment.voiceSlot,
                        speakerId = trackId.takeIf { it >= 0 },
                    )
                    if (localTts != null && localTts.isNotEmpty() && !isCancelled()) {
                        chunkIsOffline = true
                        onPcmFloatChunk(localTts, true)
                        val audioMs = (localTts.size * 1000L) / 24_000L
                        val spans = nativeSession.alignWordSpans(onlineRes.translatedText, audioMs, 24_000)
                        return onlineRes.copy(
                            ok = true,
                            wordSpans = spans,
                            totalAudioMs = audioMs,
                            error = null,
                            telemetry = onlineRes.telemetry.copy(fallbackTriggered = true),
                        )
                    }
                }
                return onlineRes.copy(ok = true, error = null)
            }
            if (!s.autoOfflineFallback) {
                return onlineRes
            }
            chunkIsOffline = true
            turnAudioAcc.clear()
            emitNotice("Server unreachable — seamless fallback to Offline SME2")
            val offlineFallback = offlineEngine.translateTurnOffline(
                pcm16k = pcm16k,
                srcLang = srcLang,
                tgtLang = tgtLang,
                settings = s,
                nativeSession = nativeSession,
                thermal = thermal,
                epoch = epoch,
                transcriptHint = transcriptHint,
                voiceSlot = assignment.voiceSlot,
                speakerId = trackId.takeIf { it >= 0 },
                onTurnTextReady = { srcTxt, tgtTxt, spans ->
                    if (!isCancelled()) {
                        _turns.update { list ->
                            list.map {
                                if (it.id == turnId) {
                                    it.copy(
                                        sourceCommitted = srcTxt,
                                        sourceUnstable = "",
                                        translatedText = tgtTxt,
                                        wordSpans = spans,
                                        engineMode = RuntimeMode.OFFLINE_SME2,
                                    )
                                } else {
                                    it
                                }
                            }
                        }
                    }
                },
                onPcm24kChunk = onPcmChunk,
                isCancelled = isCancelled,
                preTrimmedVad = effectiveVad,
                suppressPlayback = suppressPlayback,
                onPcm24kFloatChunk = { floats, isFirst -> onPcmFloatChunk(floats, isFirst) },
            )
            return offlineFallback.copy(
                telemetry = offlineFallback.telemetry.copy(fallbackTriggered = true)
            )
        }

        chunkIsOffline = true
        return offlineEngine.translateTurnOffline(
            pcm16k = pcm16k,
            srcLang = srcLang,
            tgtLang = tgtLang,
            settings = s,
            nativeSession = nativeSession,
            thermal = thermal,
            epoch = epoch,
            transcriptHint = transcriptHint,
            voiceSlot = assignment.voiceSlot,
            speakerId = trackId.takeIf { it >= 0 },
            onTurnTextReady = { srcTxt, tgtTxt, spans ->
                if (!isCancelled()) {
                    _turns.update { list ->
                        list.map {
                            if (it.id == turnId) {
                                it.copy(
                                    sourceCommitted = srcTxt,
                                    sourceUnstable = "",
                                    translatedText = tgtTxt,
                                    wordSpans = spans,
                                    engineMode = RuntimeMode.OFFLINE_SME2,
                                )
                            } else {
                                it
                            }
                        }
                    }
                }
            },
            onPcm24kChunk = onPcmChunk,
            isCancelled = isCancelled,
            preTrimmedVad = effectiveVad,
            suppressPlayback = suppressPlayback,
            onPcm24kFloatChunk = { floats, isFirst -> onPcmFloatChunk(floats, isFirst) },
        )
        } finally {
            if (turnAudioAcc.size > 0) {
                cacheTurnAudio(turnId, turnAudioAcc.toFloatArray())
            }
        }
    }

    private fun updateActiveWordHighlight(turnId: String, playedMs: Long) {
        if (!_settings.value.audioLockedWordHighlight) return
        val current = _turns.value
        val existing = current.firstOrNull { it.id == turnId } ?: return
        if (existing.wordSpans.isEmpty()) return
        val activeIdx = existing.wordSpans.indexOfFirst { it.containsMs(playedMs) }
        val spokenCount = existing.wordSpans.count { it.endMs <= playedMs }
        if (existing.activeWordIndex == activeIdx &&
            existing.spokenWordCount == spokenCount &&
            existing.stage == TurnStage.PLAYING
        ) {
            return
        }
        _turns.update { list ->
            list.map { turn ->
                if (turn.id != turnId) {
                    turn
                } else {
                    turn.copy(
                        activeWordIndex = activeIdx,
                        spokenWordCount = spokenCount,
                        stage = TurnStage.PLAYING,
                    )
                }
            }
        }
    }

    fun testServerConnection() {
        val s = _settings.value
        _connectionHealth.value = ConnectionHealth(checking = true)
        scope.launch {
            _connectionHealth.value = onlineEngine.probeHealth(s.serverUrl, s.apiKey)
        }
    }

    private data class LoopbackClip(val resId: Int, val src: String, val tgt: String, val label: String)

    fun runBuiltInFleursLoopback(pairKey: String = "de>en") {
        val (resId, src, tgt, label) = when (pairKey) {
            "es>en" -> LoopbackClip(R.raw.fleurs_es_sample, "es", "en", "Spanish es → en (speech sample)")
            "es>de" -> LoopbackClip(R.raw.fleurs_es_sample, "es", "de", "Spanish es → de (speech sample)")
            "fr>en" -> LoopbackClip(R.raw.fleurs_fr_en, "fr", "en", "FLEURS fr → en (human speech)")
            "en>es" -> LoopbackClip(R.raw.fleurs_en_es, "en", "es", "FLEURS en → es (human speech)")
            else -> LoopbackClip(R.raw.fleurs_de_en, "de", "en", "German de → en (speech sample)")
        }

        _loopbackResult.value = LoopbackResult(running = true, clipLabel = label, modeUsed = _settings.value.runtimeMode)
        scope.launch(Dispatchers.IO) {
            try {
                val wavBytes = context.resources.openRawResource(resId).use { it.readBytes() }
                val decoded = WavCodec.decodeWav(wavBytes)
                val pcm16k = WavCodec.resampleLinear(decoded.samples, decoded.sampleRate, 16_000)

                val epoch = activeEpoch.incrementAndGet()
                val thermal = audioRouter.currentThermalLevel()
                val turnId = "loopback_$epoch"
                val (assignment, trackId, trackEpoch) = assignMutex.withLock {
                    val emb = speakerEmbedding.extractEmbedding16k(pcm16k)
                    val assigned = nativeSession.assignSpeaker(emb, pcm16k, 0f, 0f)
                    val tid = assigned.speakerId
                    val tEpoch = trackEpochs.computeIfAbsent(tid) { AtomicLong(0L) }.incrementAndGet()
                    nativeSession.bargeInTrack(tid)
                    clearTrackSegments(tid)
                    lastPlayedMsByTrack.remove(tid)
                    Triple(assigned, tid, tEpoch)
                }
                val turnRes = runTurnWithAutoFallback(
                    pcm16k = pcm16k,
                    srcLang = src,
                    tgtLang = tgt,
                    turnId = turnId,
                    epoch = epoch,
                    trackId = trackId,
                    trackEpoch = trackEpoch,
                    assignment = assignment,
                    thermal = thermal,
                    isReplyAloud = false,
                    transcriptHint = null,
                    requireListening = false,
                )

                if (turnRes.ok && !turnRes.bailedBackchannel) {
                    val nowMs = System.currentTimeMillis()
                    val spkLabel = speakerNames[trackId] ?: "Speaker ${trackId + 1}"
                    _speakers.update { map ->
                        map + (
                            trackId to SpeakerProfile(
                                id = trackId,
                                customName = speakerNames[trackId],
                                azimuthDeg = assignment.azimuthDeg,
                                uncertaintyDeg = assignment.uncertaintyDeg,
                                altAzimuthDeg = assignment.altAzimuthDeg,
                                seatLabel = assignment.seatLabel,
                                lastHeardMs = nowMs,
                                isTalking = false,
                                isVoicePlaying = false,
                                isVoiceCloned = turnRes.telemetry.modeUsed == RuntimeMode.ONLINE_SPEACHES &&
                                    speakerVoiceProfiles.containsKey(trackId),
                            )
                        )
                    }
                    val turn = ConversationTurn(
                        id = turnId,
                        sourceLang = src,
                        targetLang = tgt,
                        sourceCommitted = turnRes.sourceTranscript,
                        translatedText = turnRes.translatedText,
                        wordSpans = turnRes.wordSpans,
                        engineMode = turnRes.telemetry.modeUsed,
                        ttfaMs = turnRes.telemetry.ttfaMs,
                        speakerId = trackId,
                        speakerLabel = spkLabel,
                        seatLabel = assignment.seatLabel,
                        azimuthDeg = assignment.azimuthDeg,
                        hasDirection = true,
                        uncertaintyDeg = assignment.uncertaintyDeg,
                        altAzimuthDeg = assignment.altAzimuthDeg,
                        capturedHeadingDeg = headingTracker.headingDeg.value,
                        isVoiceCloned = turnRes.telemetry.modeUsed == RuntimeMode.ONLINE_SPEACHES &&
                            speakerVoiceProfiles.containsKey(trackId),
                        stage = TurnStage.DONE,
                    )
                    appendTurnCapped(turn)
                    _telemetry.value = turnRes.telemetry
                }

                _loopbackResult.value = LoopbackResult(
                    running = false,
                    clipLabel = label,
                    modeUsed = turnRes.telemetry.modeUsed,
                    sourceTranscript = turnRes.sourceTranscript,
                    translatedText = turnRes.translatedText,
                    wordCount = turnRes.wordSpans.size,
                    ttfaMs = turnRes.telemetry.ttfaMs,
                    totalMs = turnRes.telemetry.totalMs,
                    error = turnRes.error,
                )

                val audioMs = turnRes.totalAudioMs
                if (audioMs > 0L) {
                    delay(audioMs.coerceAtMost(3500L))
                }
                nativeSession.bargeInTrack(trackId)
                nativeSession.retireResponse()
                clearTrackSegments(trackId)
                lastPlayedMsByTrack.remove(trackId)
                audioRouter.stopSpatialMixerLoop()
                audioRouter.stopPlaybackImmediate()
                _acousticState.value = if (_isListening.value) AcousticState.LISTENING else AcousticState.IDLE
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                _loopbackResult.value = LoopbackResult(
                    running = false,
                    clipLabel = label,
                    modeUsed = _settings.value.runtimeMode,
                    error = t.message ?: t.javaClass.simpleName,
                )
                _acousticState.value = if (_isListening.value) AcousticState.LISTENING else AcousticState.IDLE
            }
        }
    }

    private fun refreshModelPlanAndStorage() {
        _storageStatus.value = packManager.getStorageStatus()
        _modelDownloadPlan.value = ModelRequirementsResolver.resolve(
            settings = _settings.value,
            packs = packManager.packs.value,
            triggerReason = lastPlanTriggerReason,
        )
    }

    fun refreshStorageStatus() {
        scope.launch(Dispatchers.IO) {
            _storageStatus.value = packManager.getStorageStatus()
        }
    }

    fun refreshRecordedSessions() {
        scope.launch(Dispatchers.IO) {
            _recordedSessions.value = sessionRecorder.listSessions()
        }
    }

    fun cancelSessionReplay() {
        sessionReplayJob?.cancel()
        sessionReplayJob = null
        if (_sessionReplayProgress.value.active) {
            _sessionReplayProgress.value = SessionReplayProgress()
        }
    }

    fun replaySavedSession(sessionId: String) {
        cancelSessionReplay()
        if (_isListening.value) {
            stopListening()
        }
        clearConversation()
        val s = _settings.value
        launchWarmUpWithProgress(s, resetVadStream = false)
        sessionReplayJob = scope.launch(Dispatchers.Default) {
            try {
                val turnsToReplay = withContext(Dispatchers.IO) {
                    sessionRecorder.loadSessionTurns(sessionId)
                }
                if (turnsToReplay.isEmpty()) {
                    emitNotice("Saved session has no audio turns")
                    return@launch
                }
                val total = turnsToReplay.size
                for ((idx, pair) in turnsToReplay.withIndex()) {
                    val (meta, pcm16k) = pair
                    _sessionReplayProgress.value = SessionReplayProgress(
                        active = true,
                        sessionId = sessionId,
                        currentTurn = idx + 1,
                        totalTurns = total,
                        statusLabel = "Replaying turn ${idx + 1}/$total",
                    )
                    dispatchTurnWithOptionalDiarization(
                        captured = pcm16k,
                        isReply = meta.isReplyAloud,
                        skipRedundantDiarization = false,
                        captureGen = 0L,
                        inflightMidDiarizeTask = null,
                        isSessionReplay = true,
                    )
                    delay(150L)
                    var waitedMs = 0L
                    while (inFlightTranslatingCount.get() > 0 && waitedMs < 30_000L) {
                        delay(100L)
                        waitedMs += 100L
                    }
                    delay(250L)
                }
                emitNotice("Finished replaying $total turn(s)")
            } catch (e: CancellationException) {
                throw e
            } catch (t: Throwable) {
                Log.w("LibreTrans", "Session replay failed: ${t.message}")
                emitNotice("Replay failed: ${t.message ?: "error"}")
            } finally {
                _sessionReplayProgress.value = SessionReplayProgress()
            }
        }
    }

    fun exportSavedSessionToFile(sessionId: String, destFile: File, onComplete: (Boolean) -> Unit = {}) {
        scope.launch(Dispatchers.IO) {
            val ok = sessionRecorder.exportSessionBundleToZip(sessionId, destFile)
            if (ok) {
                emitNotice("Exported eval bundle ${destFile.name}")
            } else {
                emitNotice("Failed to export session")
            }
            onComplete(ok)
        }
    }

    fun deleteSavedSession(sessionId: String) {
        if (_sessionReplayProgress.value.sessionId == sessionId) {
            cancelSessionReplay()
        }
        scope.launch(Dispatchers.IO) {
            sessionRecorder.deleteSession(sessionId)
            _recordedSessions.value = sessionRecorder.listSessions()
            emitNotice("Deleted saved session")
        }
    }

    fun deleteAllSavedSessions() {
        cancelSessionReplay()
        scope.launch(Dispatchers.IO) {
            sessionRecorder.deleteAllSessions()
            _recordedSessions.value = emptyList()
            emitNotice("Cleared all saved sessions")
        }
    }

    fun dismissOfflineSwitchPrompt() {
        _offlineSwitchPromptPlan.value = null
    }

    private fun invalidateAllModelCaches() {
        offlineEngine.invalidateModelCache()
        speechSeparator.invalidateModelCache()
        speakerEmbedding.invalidateCache()
        localDiarizer.invalidateCache()
        scope.launch(Dispatchers.IO) {
            refreshAvailableOfflinePairs()
            refreshModelPlanAndStorage()
        }
    }

    fun deleteModelPack(packId: String) {
        scope.launch(Dispatchers.IO) {
            packManager.deletePack(packId)
            invalidateAllModelCaches()
        }
    }

    fun downloadModelPack(packId: String) {
        scope.launch {
            val res = packManager.downloadPack(packId, _settings.value.modelPackBaseUrl)
            res.onSuccess {
                invalidateAllModelCaches()
                emitNotice("Verified & installed ${it.name}")
            }.onFailure { err ->
                refreshStorageStatus()
                emitNotice("Download failed: ${err.message}")
            }
        }
    }

    fun downloadMissingModels(includeRecommended: Boolean = false) {
        val plan = ModelRequirementsResolver.resolve(
            settings = _settings.value,
            packs = packManager.packs.value,
            triggerReason = lastPlanTriggerReason,
        )
        val ids = if (includeRecommended) plan.allMissingIds else plan.requiredMissingIds
        if (ids.isEmpty()) {
            emitNotice("All needed offline models are already installed")
            return
        }
        downloadModelPacks(ids)
    }

    fun downloadModelPacks(packIds: List<String>) {
        if (packIds.isEmpty()) return
        if (batchDownloadJob?.isActive == true) {
            emitNotice("Model download already in progress")
            return
        }
        val baseUrl = _settings.value.modelPackBaseUrl
        batchDownloadJob = scope.launch {
            val result = packManager.downloadPacks(packIds, baseUrl)
            if (result.succeededIds.isNotEmpty()) {
                invalidateAllModelCaches()
            } else {
                refreshStorageStatus()
            }
            when {
                result.insufficientSpace != null -> {
                    val sp = result.insufficientSpace
                    emitNotice("Not enough storage: need ${sp.totalNeededMb} MB, ${sp.availableMb} MB free")
                }
                result.cancelled -> emitNotice("Model downloads cancelled")
                result.allSucceeded -> {
                    emitNotice("Installed ${result.succeededIds.size} offline model pack(s)")
                    if (_settings.value.runtimeMode == RuntimeMode.OFFLINE_SME2) {
                        launchWarmUpWithProgress(_settings.value, resetVadStream = false)
                    }
                }
                else -> {
                    val failCount = result.failedErrors.size
                    val firstErr = result.failedErrors.values.firstOrNull().orEmpty()
                    emitNotice(
                        if (failCount == 1) "Download failed: $firstErr"
                        else "$failCount packs failed — tap Retry or import from file"
                    )
                }
            }
        }
    }

    fun cancelModelDownloads() {
        packManager.cancelAllDownloads()
        batchDownloadJob?.cancel()
        batchDownloadJob = null
    }

    fun cancelSingleModelDownload(packId: String) {
        packManager.cancelPackDownload(packId)
    }

    fun retryFailedModelDownloads() {
        val failedIds = packManager.queueState.value.failedPackErrors.keys.toList()
            .ifEmpty {
                packManager.packs.value
                    .filter {
                        it.state == com.libretrans.domain.ModelPackState.FAILED ||
                            it.state == com.libretrans.domain.ModelPackState.CHECKSUM_MISMATCH
                    }
                    .map { it.id }
            }
        if (failedIds.isNotEmpty()) {
            downloadModelPacks(failedIds)
        } else {
            downloadMissingModels(includeRecommended = false)
        }
    }

    fun importModelPack(packId: String, file: File) {
        scope.launch {
            val res = packManager.importFromFile(packId, file)
            res.onSuccess {
                invalidateAllModelCaches()
                emitNotice("Imported & verified ${it.name}")
            }.onFailure { err ->
                refreshStorageStatus()
                emitNotice("Import failed: ${err.message}")
            }
        }
    }

    override fun close() {
        val pendingSave = settingsSaveJob?.isActive == true
        settingsSaveJob?.cancel()
        if (pendingSave) {
            runCatching {
                kotlinx.coroutines.runBlocking(Dispatchers.IO) {
                    settingsRepo.save(_settings.value)
                }
            }
        }
        stopListening()
        turnDispatchChannel.close()
        scope.cancel()
        headingTracker.stop()
        audioRouter.close()
        onlineEngine.cancelAllCalls()
        offlineEngine.close()
        localDiarizer.close()
        speakerEmbedding.close()
        vadAndEou.close()
        nativeSession.close()
    }
}
