package com.libretrans.engine

import android.content.Context
import android.util.Log
import com.libretrans.audio.WavCodec
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.ModelWarmupStageStatus
import com.libretrans.domain.OfflineAsrModel
import com.libretrans.domain.OfflineTranslationMode
import com.libretrans.domain.PipelineTelemetry
import com.libretrans.domain.RuntimeMode
import com.libretrans.domain.ThermalLevel
import com.libretrans.nativecore.HostCapabilities
import com.libretrans.nativecore.LibreTransNative
import com.libretrans.nativecore.NativeSessionHandle
import com.libretrans.nativecore.WordAudioSpan
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors

class OfflineSme2Engine(
    private val modelsDir: File,
    private val vadAndEou: OnnxVadAndEou,
    appContext: Context? = null,
) : AutoCloseable {
    private val parakeetEngine = SherpaParakeetTdtAsr(modelsDir)
    private val cohereEngine = SherpaCohereTranscribeAsr(modelsDir)
    private val zipformerEngine = SherpaZipformerAsr(modelsDir)
    private val mtEngine = ExecuTorchMarianMt(modelsDir)
    private val universalMtEngine = UniversalGgufMtEngine(modelsDir, appContext)
    private val neuTtsEngine = NeuTtsEngine(modelsDir, appContext)
    private val ttsEngine = SherpaPiperTts(modelsDir)
    private val decodeMutex = Mutex()
    private val fastComputeExecutor = Executors.newCachedThreadPool { r ->
        Thread({
            LibreTransNative.pinThreadRole(LibreTransNative.THREAD_ROLE_COMPUTE_FAST)
            r.run()
        }, "LibreTransFastCompute").apply { isDaemon = true }
    }
    private val fastComputeDispatcher = fastComputeExecutor.asCoroutineDispatcher()

    @Volatile
    private var cachedHostCapabilities: HostCapabilities? = null
    @Volatile
    private var lastDetectedForeignLang: String? = null
    private val lastForeignLangBySpeaker = ConcurrentHashMap<Int, String>()

    init {
        appContext?.let { NeuralLanguageId.ensureInitialized(it) }
    }

    companion object {
        private val PTE_ENCODER_REGEX = Regex("^opus_mt_([a-z]{2})_([a-z]{2})_(?:encoder|enc_kv_int8|enc_kv_int4)\\.pte$")

        internal fun hasCjkChars(text: String): Boolean = text.any { ch ->
            when (Character.UnicodeScript.of(ch.code)) {
                Character.UnicodeScript.HAN,
                Character.UnicodeScript.HIRAGANA,
                Character.UnicodeScript.KATAKANA,
                Character.UnicodeScript.HANGUL -> true
                else -> false
            }
        }

        internal fun detectSpokenLangOrAuto(
            transcript: String,
            candidates: List<String>,
            tgtLang: String,
        ): String {
            val cleaned = transcript.trim()
            if (cleaned.isEmpty()) return "auto"
            val pred = NeuralLanguageId.detect(cleaned, emptyList()) ?: return "auto"
            if (pred.topProb < 0.35f) return "auto"
            if (candidates.isEmpty() || pred.topLang in candidates) {
                return pred.topLang
            }
            val candPred = NeuralLanguageId.detect(cleaned, candidates) ?: return "auto"
            return if (candPred.prob >= 0.65f && pred.topProb < 0.70f) candPred.lang else "auto"
        }

        internal fun detectSpokenLangFromTranscript(
            transcript: String,
            candidates: List<String>,
            tgtLang: String,
            stickyForeignLang: String? = null,
            speakerStickyLang: String? = null,
        ): String {
            if (candidates.size == 1) return candidates.first()
            val foreignCandidates = candidates.filter { it != tgtLang }
            val preferredSticky = speakerStickyLang?.takeIf { it in foreignCandidates }
                ?: stickyForeignLang?.takeIf { it in foreignCandidates }
            val cleaned = transcript.trim()
            if (cleaned.isNotEmpty()) {
                val wordCount = cleaned.split(Regex("\\s+")).count { it.any(Char::isLetter) }
                val isShortFragment = wordCount <= 3
                val pred = NeuralLanguageId.detect(cleaned, candidates)
                if (pred != null) {
                    val minTgtProb = if (isShortFragment && preferredSticky != null) 0.65f else 0.45f
                    if (pred.topLang == tgtLang && tgtLang in candidates && pred.topProb >= minTgtProb) {
                        return tgtLang
                    }
                    val minForeignProb = if (isShortFragment && preferredSticky != null) 0.50f else 0.30f
                    if (pred.lang in foreignCandidates && pred.prob >= minForeignProb) {
                        return pred.lang
                    }
                    if (pred.lang == tgtLang && tgtLang in candidates && pred.prob >= (if (isShortFragment && preferredSticky != null) 0.72f else 0.55f)) {
                        return tgtLang
                    }
                }
            }
            if (preferredSticky != null) {
                return preferredSticky
            }
            return foreignCandidates.firstOrNull() ?: tgtLang
        }
    }

    private fun hostCapabilities(nativeSession: NativeSessionHandle): HostCapabilities =
        cachedHostCapabilities ?: nativeSession.detectHostCapabilities().also { cachedHostCapabilities = it }

    fun invalidateModelCache() {
        parakeetEngine.invalidateCache()
        cohereEngine.invalidateCache()
        zipformerEngine.invalidateCache()
        mtEngine.invalidateCache()
        universalMtEngine.invalidateCache()
        neuTtsEngine.close()
        ttsEngine.invalidateCache()
    }

    fun resetLanguageMemory() {
        lastDetectedForeignLang = null
        lastForeignLangBySpeaker.clear()
    }

    fun hasClonedOfflineVoice(speakerId: Int): Boolean = neuTtsEngine.hasClonedVoice(speakerId)

    fun isOfflineVoiceCloningAvailable(): Boolean =
        neuTtsEngine.isModelInstalled() && neuTtsEngine.isEncoderInstalled()

    fun enrollOfflineSpeakerVoice(
        speakerId: Int,
        pcm16k: FloatArray,
        transcript: String,
        sourceLang: String,
        forceUpgrade: Boolean = false,
    ): Boolean = neuTtsEngine.enrollSpeakerVoice(
        speakerId = speakerId,
        pcm16k = pcm16k,
        transcript = transcript,
        sourceLang = sourceLang,
        forceUpgrade = forceUpgrade,
    )

    fun forgetOfflineSpeakerVoice(speakerId: Int) {
        lastForeignLangBySpeaker.remove(speakerId)
        neuTtsEngine.forgetSpeakerVoice(speakerId)
    }

    fun clearClonedOfflineVoices() = neuTtsEngine.clearClonedVoices()

    fun availableSourceLanguagesForTarget(tgtLang: String): List<String> {
        val found = linkedSetOf<String>()
        modelsDir.listFiles()?.forEach { f ->
            val m = PTE_ENCODER_REGEX.matchEntire(f.name) ?: return@forEach
            val src = m.groupValues[1]
            val tgt = m.groupValues[2]
            if (tgt == tgtLang && mtEngine.isAvailable(src, tgt)) {
                found.add(src)
            }
        }
        return found.toList()
    }

    suspend fun synthesizeText24k(
        text: String,
        lang: String,
        speed: Float = 1.0f,
        voiceSlot: Int = 0,
        speakerId: Int? = null,
    ): FloatArray? = withContext(Dispatchers.Default) {
        if (text.isBlank()) return@withContext null
        if (neuTtsEngine.isAvailableForLanguage(lang)) {
            neuTtsEngine.synthesizeText24k(
                text = text,
                targetLang = lang,
                voiceSlot = voiceSlot,
                speakerId = speakerId,
            )?.let { return@withContext it }
        }
        if (!ttsEngine.isAvailable(lang)) return@withContext null
        val synth = ttsEngine.synthesize(
            text = text,
            lang = lang,
            speed = speed,
            numThreads = 3,
            voiceSlot = voiceSlot,
        )?.takeIf { it.first.isNotEmpty() && it.second > 0 } ?: return@withContext null
        WavCodec.resampleLinear(synth.first, synth.second, 24_000)
    }

    fun hasRealModelsForPair(srcLang: String, tgtLang: String): Boolean {
        val hasAsr = parakeetEngine.isAvailable() ||
            cohereEngine.isAvailable() ||
            zipformerEngine.isAvailable(srcLang)
        val hasMt = srcLang == tgtLang ||
            mtEngine.isAvailable(srcLang, tgtLang) ||
            (srcLang != "en" && tgtLang != "en" && mtEngine.isAvailable(srcLang, "en") && mtEngine.isAvailable("en", tgtLang)) ||
            universalMtEngine.isAvailable()
        val hasTts = neuTtsEngine.isAvailableForLanguage(tgtLang) || ttsEngine.isAvailable(tgtLang)
        return hasAsr && hasMt && hasTts
    }

    fun hasUniversalTranslator(): Boolean = universalMtEngine.isAvailable()

    data class OfflineWarmupStagePlan(
        val id: String,
        val label: String,
        val modelDetail: String,
        val alreadyLoaded: Boolean,
    )

    fun describeWarmupStages(srcLang: String, tgtLang: String, settings: InterpreterSettings): List<OfflineWarmupStagePlan> {
        val stages = mutableListOf<OfflineWarmupStagePlan>()
        val zipLang = resolveZipformerLang(srcLang, tgtLang, settings)
        when {
            settings.offlineAsrModel == OfflineAsrModel.COHERE_TRANSCRIBE_NANO && cohereEngine.isAvailable() && srcLang != "auto" -> {
                stages.add(OfflineWarmupStagePlan("asr", "Speech Recognition", "Cohere 2.0 Nano", cohereEngine.isLoaded(srcLang)))
            }
            settings.offlineAsrModel == OfflineAsrModel.ZIPFORMER_STREAMING && zipLang != null -> {
                stages.add(OfflineWarmupStagePlan("asr", "Speech Recognition", "Zipformer (${zipLang.uppercase()})", zipformerEngine.isLoaded(zipLang)))
            }
            parakeetEngine.isAvailable() -> {
                stages.add(OfflineWarmupStagePlan("asr", "Speech Recognition", "Parakeet TDT v3", parakeetEngine.isLoaded()))
            }
            cohereEngine.isAvailable() -> {
                val hint = if (srcLang == "auto") {
                    settings.heardLanguages.firstOrNull()
                        ?: availableSourceLanguagesForTarget(tgtLang).firstOrNull()
                        ?: "de"
                } else {
                    srcLang
                }
                stages.add(OfflineWarmupStagePlan("asr", "Speech Recognition", "Cohere 2.0 Nano", cohereEngine.isLoaded(hint)))
            }
            zipLang != null -> {
                stages.add(OfflineWarmupStagePlan("asr", "Speech Recognition", "Zipformer (${zipLang.uppercase()})", zipformerEngine.isLoaded(zipLang)))
            }
        }

        val pairs = if (srcLang == "auto") {
            settings.heardLanguages.filter { it != tgtLang }.ifEmpty { availableSourceLanguagesForTarget(tgtLang) }
        } else {
            listOf(srcLang).filter { it != tgtLang }
        }
        val primarySrc = pairs.firstOrNull { mtEngine.isAvailable(it, tgtLang) }
        val preferUniversal = settings.offlineTranslationMode == OfflineTranslationMode.UNIVERSAL_MULTILINGUAL
        if (preferUniversal && universalMtEngine.isAvailable()) {
            val modelLabel = universalMtEngine.activeModelLabel(srcLang, tgtLang, settings.heardLanguages) ?: "GGUF"
            stages.add(
                OfflineWarmupStagePlan(
                    id = "mt",
                    label = "Translation",
                    modelDetail = "Universal Multilingual ($modelLabel)",
                    alreadyLoaded = universalMtEngine.isLoaded(srcLang, tgtLang, settings.heardLanguages),
                ),
            )
        } else if (primarySrc != null) {
            stages.add(
                OfflineWarmupStagePlan(
                    id = "mt",
                    label = "Translation",
                    modelDetail = "MarianMT ${primarySrc.uppercase()}→${tgtLang.uppercase()}",
                    alreadyLoaded = mtEngine.isLoaded(primarySrc, tgtLang),
                ),
            )
        } else if (universalMtEngine.isAvailable()) {
            val modelLabel = universalMtEngine.activeModelLabel(srcLang, tgtLang, settings.heardLanguages) ?: "GGUF"
            stages.add(
                OfflineWarmupStagePlan(
                    id = "mt",
                    label = "Translation",
                    modelDetail = "Universal Multilingual ($modelLabel)",
                    alreadyLoaded = universalMtEngine.isLoaded(srcLang, tgtLang, settings.heardLanguages),
                ),
            )
        }

        if (settings.readAloud) {
            if (neuTtsEngine.isAvailableForLanguage(tgtLang)) {
                stages.add(OfflineWarmupStagePlan("tts", "Voice Generation", "NeuTTS Mini 1", neuTtsEngine.isLoaded()))
            } else if (ttsEngine.isAvailable(tgtLang)) {
                stages.add(OfflineWarmupStagePlan("tts", "Voice Generation", "Piper ${tgtLang.uppercase()}", ttsEngine.isLoaded(tgtLang)))
            }
        }
        return stages
    }

    suspend fun warmUp(
        srcLang: String,
        tgtLang: String,
        settings: InterpreterSettings,
        onStageUpdate: (id: String, label: String, modelDetail: String, status: ModelWarmupStageStatus, elapsedMs: Long) -> Unit = { _, _, _, _, _ -> },
    ) =
        withContext(fastComputeDispatcher) {
            LibreTransNative.pinThreadRole(LibreTransNative.THREAD_ROLE_COMPUTE_FAST)
            val pairs = if (srcLang == "auto") {
                settings.heardLanguages.filter { it != tgtLang }.ifEmpty { availableSourceLanguagesForTarget(tgtLang) }
            } else {
                listOf(srcLang).filter { it != tgtLang }
            }
            val zipLang = resolveZipformerLang(srcLang, tgtLang, settings)
            coroutineScope {
                launch {
                    val t0 = System.nanoTime()
                    when {
                        settings.offlineAsrModel == OfflineAsrModel.COHERE_TRANSCRIBE_NANO &&
                            cohereEngine.isAvailable() &&
                            srcLang != "auto" -> {
                            onStageUpdate("asr", "Speech Recognition", "Cohere 2.0 Nano", ModelWarmupStageStatus.LOADING, 0L)
                            cohereEngine.warmUp(srcLang, 4)
                            val ms = (System.nanoTime() - t0) / 1_000_000L
                            onStageUpdate(
                                "asr",
                                "Speech Recognition",
                                "Cohere 2.0 Nano",
                                if (cohereEngine.isLoaded(srcLang)) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                                ms,
                            )
                        }
                        settings.offlineAsrModel == OfflineAsrModel.ZIPFORMER_STREAMING && zipLang != null -> {
                            val detail = "Zipformer (${zipLang.uppercase()})"
                            onStageUpdate("asr", "Speech Recognition", detail, ModelWarmupStageStatus.LOADING, 0L)
                            zipformerEngine.warmUp(zipLang, 3)
                            val ms = (System.nanoTime() - t0) / 1_000_000L
                            onStageUpdate(
                                "asr",
                                "Speech Recognition",
                                detail,
                                if (zipformerEngine.isLoaded(zipLang)) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                                ms,
                            )
                        }
                        parakeetEngine.isAvailable() -> {
                            onStageUpdate("asr", "Speech Recognition", "Parakeet TDT v3", ModelWarmupStageStatus.LOADING, 0L)
                            parakeetEngine.warmUp(4)
                            val ms = (System.nanoTime() - t0) / 1_000_000L
                            onStageUpdate(
                                "asr",
                                "Speech Recognition",
                                "Parakeet TDT v3",
                                if (parakeetEngine.isLoaded()) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                                ms,
                            )
                        }
                        cohereEngine.isAvailable() -> {
                            val hint = if (srcLang == "auto") {
                                settings.heardLanguages.firstOrNull()
                                    ?: availableSourceLanguagesForTarget(tgtLang).firstOrNull()
                                    ?: "de"
                            } else {
                                srcLang
                            }
                            onStageUpdate("asr", "Speech Recognition", "Cohere 2.0 Nano", ModelWarmupStageStatus.LOADING, 0L)
                            cohereEngine.warmUp(hint, 4)
                            val ms = (System.nanoTime() - t0) / 1_000_000L
                            onStageUpdate(
                                "asr",
                                "Speech Recognition",
                                "Cohere 2.0 Nano",
                                if (cohereEngine.isLoaded(hint)) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                                ms,
                            )
                        }
                        zipLang != null -> {
                            val detail = "Zipformer (${zipLang.uppercase()})"
                            onStageUpdate("asr", "Speech Recognition", detail, ModelWarmupStageStatus.LOADING, 0L)
                            zipformerEngine.warmUp(zipLang, 3)
                            val ms = (System.nanoTime() - t0) / 1_000_000L
                            onStageUpdate(
                                "asr",
                                "Speech Recognition",
                                detail,
                                if (zipformerEngine.isLoaded(zipLang)) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                                ms,
                            )
                        }
                    }
                }
                launch {
                    val primarySrc = pairs.firstOrNull { mtEngine.isAvailable(it, tgtLang) }
                    val preferUniversal = settings.offlineTranslationMode == OfflineTranslationMode.UNIVERSAL_MULTILINGUAL
                    if ((preferUniversal || primarySrc == null) && universalMtEngine.isAvailable()) {
                        val modelLabel = universalMtEngine.activeModelLabel(srcLang, tgtLang, settings.heardLanguages) ?: "GGUF"
                        val detail = "Universal Multilingual ($modelLabel)"
                        val t0 = System.nanoTime()
                        onStageUpdate("mt", "Translation", detail, ModelWarmupStageStatus.LOADING, 0L)
                        val ok = universalMtEngine.warmUp(srcLang, tgtLang, 4, settings.heardLanguages)
                        val ms = (System.nanoTime() - t0) / 1_000_000L
                        onStageUpdate(
                            "mt",
                            "Translation",
                            detail,
                            if (ok) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                            ms,
                        )
                    } else if (primarySrc != null) {
                        val detail = "MarianMT ${primarySrc.uppercase()}→${tgtLang.uppercase()}"
                        val t0 = System.nanoTime()
                        onStageUpdate("mt", "Translation", detail, ModelWarmupStageStatus.LOADING, 0L)
                        mtEngine.warmUp(primarySrc, tgtLang)
                        val ms = (System.nanoTime() - t0) / 1_000_000L
                        onStageUpdate(
                            "mt",
                            "Translation",
                            detail,
                            if (mtEngine.isLoaded(primarySrc, tgtLang)) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                            ms,
                        )
                    }
                }
                launch {
                    if (settings.readAloud) {
                        val t0 = System.nanoTime()
                        if (neuTtsEngine.isAvailableForLanguage(tgtLang)) {
                            onStageUpdate("tts", "Voice Generation", "NeuTTS Mini 1", ModelWarmupStageStatus.LOADING, 0L)
                            val ok = neuTtsEngine.warmUp(4)
                            val ms = (System.nanoTime() - t0) / 1_000_000L
                            onStageUpdate(
                                "tts",
                                "Voice Generation",
                                "NeuTTS Mini 1",
                                if (ok) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                                ms,
                            )
                        } else if (ttsEngine.isAvailable(tgtLang)) {
                            val detail = "Piper ${tgtLang.uppercase()}"
                            onStageUpdate("tts", "Voice Generation", detail, ModelWarmupStageStatus.LOADING, 0L)
                            ttsEngine.warmUp(tgtLang, 3)
                            val ms = (System.nanoTime() - t0) / 1_000_000L
                            onStageUpdate(
                                "tts",
                                "Voice Generation",
                                detail,
                                if (ttsEngine.isLoaded(tgtLang)) ModelWarmupStageStatus.READY else ModelWarmupStageStatus.FAILED,
                                ms,
                            )
                        }
                    }
                }
            }
        }

    suspend fun evictIdleModelsSafely(activeAsr: OfflineAsrModel? = null) {
        decodeMutex.withLock {
            evictIdleModels(activeAsr)
        }
    }

    fun evictIdleModels(activeAsr: OfflineAsrModel? = null) {
        if (activeAsr == null) {
            parakeetEngine.close()
            cohereEngine.close()
            zipformerEngine.close()
            mtEngine.close()
            universalMtEngine.close()
            neuTtsEngine.close()
            ttsEngine.close()
            return
        }
        if (activeAsr != OfflineAsrModel.PARAKEET_TDT_V3) parakeetEngine.close()
        if (activeAsr != OfflineAsrModel.COHERE_TRANSCRIBE_NANO) cohereEngine.close()
        if (activeAsr != OfflineAsrModel.ZIPFORMER_STREAMING) zipformerEngine.close()
    }

    suspend fun evictUnusedMtSafely(mode: OfflineTranslationMode) {
        decodeMutex.withLock {
            when (mode) {
                OfflineTranslationMode.UNIVERSAL_MULTILINGUAL -> mtEngine.close()
                OfflineTranslationMode.FAST_PER_PAIR -> universalMtEngine.close()
            }
        }
    }

    private fun resolveZipformerLang(srcLang: String, tgtLang: String, settings: InterpreterSettings): String? {
        if (srcLang != "auto") {
            return srcLang.takeIf { zipformerEngine.isAvailable(it) }
        }
        val candidates = (
            settings.heardLanguages.filter { it != tgtLang } +
                availableSourceLanguagesForTarget(tgtLang) +
                listOf("fr", "en", "de", "es")
            ).distinct()
        return candidates.firstOrNull { it != tgtLang && zipformerEngine.isAvailable(it) }
            ?: candidates.firstOrNull { zipformerEngine.isAvailable(it) }
    }

    suspend fun translateTurnOffline(
        pcm16k: FloatArray,
        srcLang: String,
        tgtLang: String,
        settings: InterpreterSettings,
        nativeSession: NativeSessionHandle,
        thermal: ThermalLevel,
        epoch: Long,
        transcriptHint: String? = null,
        voiceSlot: Int = 0,
        speakerId: Int? = null,
        onTurnTextReady: (String, String, List<WordAudioSpan>) -> Unit = { _, _, _ -> },
        onPcm24kChunk: (ByteArray, Boolean) -> Unit = { _, _ -> },
        isCancelled: () -> Boolean = { false },
        preTrimmedVad: VadResult? = null,
        suppressPlayback: Boolean = false,
        onPcm24kFloatChunk: ((FloatArray, Boolean) -> Unit)? = null,
    ): EngineTurnResult = decodeMutex.withLock { withContext(fastComputeDispatcher) {
        LibreTransNative.pinThreadRole(LibreTransNative.THREAD_ROLE_COMPUTE_FAST)
        val tStart = System.nanoTime()
        if (isCancelled()) {
            return@withContext EngineTurnResult(
                ok = true,
                sourceTranscript = "",
                translatedText = "",
                sampleRate = 24_000,
                wordSpans = emptyList(),
                telemetry = PipelineTelemetry(modeUsed = RuntimeMode.OFFLINE_SME2, epoch = epoch),
                bailedBackchannel = true,
            )
        }
        val effectiveThermal = if (settings.thermalGuardEnabled) thermal else ThermalLevel.NOMINAL
        val numThreads = when (effectiveThermal) {
            ThermalLevel.NOMINAL -> 4
            ThermalLevel.FAIR -> 3
            ThermalLevel.SERIOUS -> 2
            ThermalLevel.CRITICAL -> 1
        }
        val ttsThreads = numThreads.coerceAtMost(3)
        val effectiveBeam = if (effectiveThermal == ThermalLevel.SERIOUS || effectiveThermal == ThermalLevel.CRITICAL) {
            1
        } else {
            settings.mtBeamWidth
        }

        val vad = preTrimmedVad ?: vadAndEou.detectSpeech(pcm16k, threshold = 0.35f)
        if (!vad.speechDetected || vad.speechSamples.size < 1600) {
            return@withContext EngineTurnResult(
                ok = true,
                sourceTranscript = "",
                translatedText = "",
                sampleRate = 24_000,
                wordSpans = emptyList(),
                telemetry = PipelineTelemetry(
                    modeUsed = RuntimeMode.OFFLINE_SME2,
                    vadMs = vad.elapsedMs,
                    totalMs = (System.nanoTime() - tStart) / 1_000_000L,
                    epoch = epoch,
                    thermal = effectiveThermal,
                ),
                bailedBackchannel = true,
            )
        }

        val normalizedSpeech = nativeSession.processVadAndAgc(
            vad.speechSamples,
            speechActive = settings.postVadAgcEnabled,
        )

        val skipTts = suppressPlayback || !settings.readAloud
        val hasParakeet = parakeetEngine.isAvailable()
        val hasCohere = cohereEngine.isAvailable()
        val zipformerLang = resolveZipformerLang(srcLang, tgtLang, settings)
        val hasZipformer = zipformerLang != null

        val hasUniversalMt = universalMtEngine.isAvailable()
        val missing = mutableListOf<String>()
        if (!hasParakeet && !hasCohere && !hasZipformer) {
            missing.add("Offline ASR (Parakeet TDT v3 / Cohere 2.0 Nano / Zipformer)")
        }
        val hasDirectOrPivotForPinned = srcLang == "auto" ||
            srcLang == tgtLang ||
            mtEngine.isAvailable(srcLang, tgtLang) ||
            (srcLang != "en" && tgtLang != "en" && mtEngine.isAvailable(srcLang, "en") && mtEngine.isAvailable("en", tgtLang))
        if (!hasDirectOrPivotForPinned && !hasUniversalMt) {
            missing.add("Offline Translation ($srcLang->$tgtLang)")
        }
        val useNeuTts = !skipTts && neuTtsEngine.isAvailableForLanguage(tgtLang)
        val ttsAvailable = !skipTts && (useNeuTts || ttsEngine.isAvailable(tgtLang))
        if (!skipTts && !ttsAvailable) {
            Log.w("LibreTransOffline", "No offline TTS voice for '$tgtLang'; continuing with text-only translation")
        }

        if (missing.isNotEmpty()) {
            val errMsg = "Missing offline model packs: ${missing.joinToString(", ")}."
            Log.w("LibreTransOffline", errMsg)
            return@withContext EngineTurnResult(
                ok = false,
                sourceTranscript = "",
                translatedText = "",
                sampleRate = 24_000,
                wordSpans = emptyList(),
                telemetry = PipelineTelemetry(
                    modeUsed = RuntimeMode.OFFLINE_SME2,
                    vadMs = vad.elapsedMs,
                    epoch = epoch,
                    thermal = effectiveThermal,
                ),
                error = errMsg,
            )
        }

        val tSttStart = System.nanoTime()
        val (asrLabel, rawAsr) = LibreTransNative.withAdpfBurst(12) {
            when {
                settings.offlineAsrModel == OfflineAsrModel.COHERE_TRANSCRIBE_NANO && hasCohere && srcLang != "auto" ->
                    "Cohere-2.0-Nano" to cohereEngine.transcribe16k(normalizedSpeech, srcLang, numThreads).orEmpty()
                settings.offlineAsrModel == OfflineAsrModel.ZIPFORMER_STREAMING && zipformerLang != null ->
                    "Zipformer" to zipformerEngine.transcribe16k(normalizedSpeech, zipformerLang, ttsThreads).orEmpty()
                hasParakeet ->
                    "Parakeet-TDT-v3" to parakeetEngine.transcribe16k(normalizedSpeech, numThreads).orEmpty()
                hasCohere ->
                    "Cohere-2.0-Nano" to cohereEngine.transcribe16k(
                        normalizedSpeech,
                        if (srcLang == "auto") settings.heardLanguages.firstOrNull() ?: "de" else srcLang,
                        numThreads,
                    ).orEmpty()
                zipformerLang != null ->
                    "Zipformer" to zipformerEngine.transcribe16k(normalizedSpeech, zipformerLang, ttsThreads).orEmpty()
                else ->
                    "ASR" to ""
            }
        }
        val sourceTranscript = if (asrLabel == "Zipformer") {
            nativeSession.normalizeAsrCasing(rawAsr)
        } else {
            rawAsr.trim()
        }
        val sttMs = (System.nanoTime() - tSttStart) / 1_000_000L
        Log.i("LibreTransOffline", "$asrLabel ASR ($srcLang) in ${sttMs}ms: '$sourceTranscript'")

        val tEouStart = System.nanoTime()
        val pAudioEou = vadAndEou.scoreSmartTurnAudioEou(normalizedSpeech)
        val speechMs = vad.activeSpeechMs.coerceAtMost((normalizedSpeech.size * 1000L) / 16_000L)
        val pText = if (sourceTranscript.endsWith(".") || sourceTranscript.endsWith("?") || sourceTranscript.endsWith("!")) 0.92f else 0.74f
        val fusedEou = nativeSession.scoreEou(
            pText = pText,
            pAudio = pAudioEou,
            transcript = sourceTranscript,
            audioMs = speechMs.toInt(),
        )
        val eouMs = (System.nanoTime() - tEouStart) / 1_000_000L

        val meaningfulChars = sourceTranscript.count { it.isLetterOrDigit() }
        val isCjk = hasCjkChars(sourceTranscript)
        val shouldBailNoise = sourceTranscript.isBlank() ||
            (fusedEou.suppressBackchannel && !isCjk && meaningfulChars < 2)
        if (isCancelled() || shouldBailNoise) {
            Log.i(
                "LibreTransOffline",
                "Offline turn bailed (cancelled=${isCancelled()}, blank=${sourceTranscript.isBlank()}, backchannel=${fusedEou.suppressBackchannel}, chars=$meaningfulChars, speechMs=$speechMs)",
            )
            return@withContext EngineTurnResult(
                ok = true,
                sourceTranscript = sourceTranscript,
                translatedText = "",
                sampleRate = 24_000,
                wordSpans = emptyList(),
                telemetry = PipelineTelemetry(
                    modeUsed = RuntimeMode.OFFLINE_SME2,
                    vadMs = vad.elapsedMs,
                    sttMs = sttMs,
                    eouMs = eouMs,
                    totalMs = (System.nanoTime() - tStart) / 1_000_000L,
                    eouScore = fusedEou.probability,
                    epoch = epoch,
                    thermal = effectiveThermal,
                ),
                bailedBackchannel = true,
            )
        }
        onTurnTextReady(sourceTranscript, "", emptyList())

        val resolvedSrc = if (srcLang == "auto") {
            val installedForTarget = availableSourceLanguagesForTarget(tgtLang)
            val unrestricted = NeuralLanguageId.detect(sourceTranscript, emptyList())
            val wordCount = sourceTranscript.trim().split(Regex("\\s+")).count { it.any(Char::isLetter) }
            val confidentTopLang = unrestricted
                ?.takeIf { it.topProb >= (if (wordCount <= 3) 0.62f else 0.48f) }
                ?.topLang
            val detected = if (confidentTopLang != null &&
                confidentTopLang != tgtLang &&
                confidentTopLang !in installedForTarget
            ) {
                confidentTopLang
            } else {
                val baseCandidates = settings.heardLanguages
                    .filter { it != tgtLang && (installedForTarget.isEmpty() || it in installedForTarget) }
                    .ifEmpty { installedForTarget }
                    .ifEmpty { listOf("en", "de", "es", "fr", "lt", "ru").filter { it != tgtLang } }
                val candidates = (baseCandidates + tgtLang).distinct()
                val spkSticky = speakerId?.takeIf { it >= 0 }?.let { lastForeignLangBySpeaker[it] }
                detectSpokenLangFromTranscript(
                    transcript = sourceTranscript,
                    candidates = candidates,
                    tgtLang = tgtLang,
                    stickyForeignLang = lastDetectedForeignLang,
                    speakerStickyLang = spkSticky,
                )
            }
            if (detected != tgtLang) {
                lastDetectedForeignLang = detected
                if (speakerId != null && speakerId >= 0) {
                    lastForeignLangBySpeaker[speakerId] = detected
                }
            }
            detected
        } else {
            if (srcLang != tgtLang) {
                lastDetectedForeignLang = srcLang
                if (speakerId != null && speakerId >= 0) {
                    lastForeignLangBySpeaker[speakerId] = srcLang
                }
            }
            srcLang
        }

        val hasDirectMt = resolvedSrc == tgtLang || mtEngine.isAvailable(resolvedSrc, tgtLang)
        val canPivotViaEn = !hasDirectMt &&
            resolvedSrc != "en" &&
            tgtLang != "en" &&
            mtEngine.isAvailable(resolvedSrc, "en") &&
            mtEngine.isAvailable("en", tgtLang)
        val preferUniversal = settings.offlineTranslationMode == OfflineTranslationMode.UNIVERSAL_MULTILINGUAL
        val useUniversalMt = resolvedSrc != tgtLang && hasUniversalMt && (preferUniversal || (!hasDirectMt && !canPivotViaEn))

        if (!useUniversalMt && !hasDirectMt && !canPivotViaEn) {
            val errMsg = "No offline translation pack for ${resolvedSrc.uppercase()} → ${tgtLang.uppercase()}. Download it or a Universal Multilingual model in Settings, or switch to Server mode."
            Log.w("LibreTransOffline", "$errMsg (transcript='$sourceTranscript')")
            return@withContext EngineTurnResult(
                ok = false,
                sourceTranscript = sourceTranscript,
                translatedText = "",
                sampleRate = 24_000,
                wordSpans = emptyList(),
                telemetry = PipelineTelemetry(
                    modeUsed = RuntimeMode.OFFLINE_SME2,
                    vadMs = vad.elapsedMs,
                    sttMs = sttMs,
                    eouMs = eouMs,
                    totalMs = (System.nanoTime() - tStart) / 1_000_000L,
                    eouScore = fusedEou.probability,
                    epoch = epoch,
                    thermal = effectiveThermal,
                ),
                error = errMsg,
                detectedSourceLang = resolvedSrc,
            )
        }

        val skipSameLangTts = settings.skipSameLanguageSpeech && resolvedSrc.equals(tgtLang, ignoreCase = true)
        val effectiveSkipTts = skipTts || skipSameLangTts
        val effectiveUseNeuTts = !effectiveSkipTts && useNeuTts
        val effectiveTtsAvailable = !effectiveSkipTts && ttsAvailable
        val sentences = ExecuTorchMarianMt.splitSentences(sourceTranscript).ifEmpty { listOf(sourceTranscript) }
        val translatedParts = ArrayList<String>(sentences.size)
        val allSpans = ArrayList<WordAudioSpan>()
        var mtMs = 0L
        var ttsMs = 0L
        var emittedAudioMs = 0L
        var emittedSamples = 0
        var nextWordIndex = 0
        var firstAudioAtNs = 0L
        var firstChunk = true

        for ((sentIdx, sentence) in sentences.withIndex()) {
            if (isCancelled()) {
                return@withContext EngineTurnResult(
                    ok = true,
                    sourceTranscript = sourceTranscript,
                    translatedText = translatedParts.joinToString(" "),
                    sampleRate = 24_000,
                    wordSpans = allSpans,
                    telemetry = PipelineTelemetry(
                        modeUsed = RuntimeMode.OFFLINE_SME2,
                        vadMs = vad.elapsedMs,
                        sttMs = sttMs,
                        eouMs = eouMs,
                        mtMs = mtMs,
                        ttsMs = ttsMs,
                        epoch = epoch,
                        thermal = effectiveThermal,
                    ),
                    bailedBackchannel = true,
                    totalAudioMs = emittedAudioMs,
                )
            }

            val tMtStart = System.nanoTime()
            val sentTranslated = if (resolvedSrc == tgtLang) {
                sentence
            } else if (useUniversalMt) {
                val sentenceWords = sentence.trim().split(' ').count { it.isNotEmpty() }
                val dynamicMaxTokens = (sentenceWords * 3 + 24).coerceIn(32, 160)
                LibreTransNative.withAdpfBurst(12) {
                    runCatching {
                        universalMtEngine.translate(
                            text = sentence,
                            srcLang = resolvedSrc,
                            tgtLang = tgtLang,
                            nThreads = numThreads,
                            maxTokens = dynamicMaxTokens,
                            isCancelled = isCancelled,
                        )
                    }.onFailure { err ->
                        Log.w("LibreTransOffline", "Universal GGUF MT error ($resolvedSrc->$tgtLang): ${err.message}")
                    }.getOrNull().orEmpty().trim()
                }
            } else if (hasDirectMt) {
                LibreTransNative.withAdpfBurst(10) {
                    runCatching {
                        mtEngine.translate(
                            text = sentence,
                            src = resolvedSrc,
                            tgt = tgtLang,
                            beamWidth = effectiveBeam,
                            isCancelled = isCancelled,
                        )
                    }.onFailure { err ->
                        Log.w("LibreTransOffline", "MarianMT error ($resolvedSrc->$tgtLang): ${err.message}")
                    }.getOrNull().orEmpty().trim()
                }
            } else {
                LibreTransNative.withAdpfBurst(10) {
                    runCatching {
                        val englishPivot = mtEngine.translate(
                            text = sentence,
                            src = resolvedSrc,
                            tgt = "en",
                            beamWidth = effectiveBeam,
                            isCancelled = isCancelled,
                        )?.trim().orEmpty()
                        if (englishPivot.isBlank() || isCancelled()) {
                            ""
                        } else {
                            mtEngine.translate(
                                text = englishPivot,
                                src = "en",
                                tgt = tgtLang,
                                beamWidth = effectiveBeam,
                                isCancelled = isCancelled,
                            ).orEmpty().trim()
                        }
                    }.onFailure { err ->
                        Log.w("LibreTransOffline", "MarianMT pivot error ($resolvedSrc->en->$tgtLang): ${err.message}")
                    }.getOrNull().orEmpty().trim()
                }
            }
            mtMs += (System.nanoTime() - tMtStart) / 1_000_000L

            if (isCancelled()) {
                return@withContext EngineTurnResult(
                    ok = true,
                    sourceTranscript = sourceTranscript,
                    translatedText = translatedParts.joinToString(" "),
                    sampleRate = 24_000,
                    wordSpans = allSpans,
                    telemetry = PipelineTelemetry(
                        modeUsed = RuntimeMode.OFFLINE_SME2,
                        vadMs = vad.elapsedMs,
                        sttMs = sttMs,
                        eouMs = eouMs,
                        mtMs = mtMs,
                        ttsMs = ttsMs,
                        epoch = epoch,
                        thermal = effectiveThermal,
                    ),
                    bailedBackchannel = true,
                    totalAudioMs = emittedAudioMs,
                )
            }

            if (sentTranslated.isBlank()) continue
            translatedParts.add(sentTranslated)
            val translatedSoFar = translatedParts.joinToString(" ")
            onTurnTextReady(sourceTranscript, translatedSoFar, allSpans.toList())

            if (!effectiveTtsAvailable) continue

            if (effectiveUseNeuTts) {
                val prevSpansSnapshot = allSpans.toList()
                val neuRes = neuTtsEngine.synthesizeStreaming(
                    text = sentTranslated,
                    targetLang = tgtLang,
                    voiceSlot = voiceSlot,
                    speakerId = speakerId,
                    sentenceIndex = sentIdx,
                    wordIndexOffset = nextWordIndex,
                    audioTimeOffsetMs = emittedAudioMs,
                    audioSampleOffset = emittedSamples,
                    numThreads = numThreads,
                    onPcm24kChunk = { chunk24k, _ ->
                        if (firstAudioAtNs == 0L) firstAudioAtNs = System.nanoTime()
                        if (onPcm24kFloatChunk != null) {
                            onPcm24kFloatChunk(chunk24k, firstChunk)
                        } else {
                            onPcm24kChunk(WavCodec.floatToPcm16LeBytes(chunk24k), firstChunk)
                        }
                        firstChunk = false
                    },
                    onWordSpansLive = { sentLiveSpans ->
                        if (!isCancelled()) {
                            onTurnTextReady(sourceTranscript, translatedSoFar, prevSpansSnapshot + sentLiveSpans)
                        }
                    },
                    isCancelled = isCancelled,
                )
                if (neuRes.ok && neuRes.totalSamples > 0) {
                    ttsMs += neuRes.totalMs
                    val finalSentSpans = if (neuRes.wordSpans.isNotEmpty()) {
                        neuRes.wordSpans
                    } else {
                        nativeSession.alignWordSpans(sentTranslated, neuRes.totalAudioMs, 24_000).map { sp ->
                            sp.copy(
                                sentenceIndex = sentIdx,
                                wordIndex = nextWordIndex++,
                                startMs = sp.startMs + emittedAudioMs,
                                endMs = sp.endMs + emittedAudioMs,
                                startSample = sp.startSample + emittedSamples,
                                endSample = sp.endSample + emittedSamples,
                            )
                        }
                    }
                    if (neuRes.wordSpans.isNotEmpty()) {
                        nextWordIndex += neuRes.wordSpans.size
                    }
                    allSpans.addAll(finalSentSpans)
                    if (!isCancelled()) {
                        onTurnTextReady(sourceTranscript, translatedSoFar, allSpans.toList())
                    }
                    emittedAudioMs += neuRes.totalAudioMs
                    emittedSamples += neuRes.totalSamples
                    continue
                }
                if (isCancelled() || neuRes.totalSamples > 0) {
                    emittedAudioMs += neuRes.totalAudioMs
                    emittedSamples += neuRes.totalSamples
                    continue
                }
                if (!neuRes.ok) {
                    Log.w("LibreTransOffline", "NeuTTS failed (${neuRes.error}); falling back to Piper VITS")
                }
            }

            if (isCancelled() || !ttsEngine.isAvailable(tgtLang)) continue

            val tTtsStart = System.nanoTime()
            val synth = runCatching {
                ttsEngine.synthesize(
                    text = sentTranslated,
                    lang = tgtLang,
                    speed = settings.speechRate,
                    numThreads = ttsThreads,
                    voiceSlot = voiceSlot,
                )
            }.getOrNull()?.takeIf { it.first.isNotEmpty() && it.second > 0 } ?: run {
                Log.w("LibreTransOffline", "Piper VITS synthesis failed for sentence $sentIdx ($tgtLang); keeping text")
                continue
            }
            val sentTtsMs = (System.nanoTime() - tTtsStart) / 1_000_000L
            ttsMs += sentTtsMs
            Log.i("LibreTransOffline", "Piper VITS TTS ($tgtLang, voiceSlot=$voiceSlot, sent=$sentIdx) in ${sentTtsMs}ms: ${synth.first.size} samples @ ${synth.second}Hz")

            val audio24k = WavCodec.resampleLinear(synth.first, synth.second, 24_000)
            val sentAudioMs = (audio24k.size * 1000L) / 24_000L
            val sentSpans = nativeSession.alignWordSpans(sentTranslated, sentAudioMs, 24_000)
            for (sp in sentSpans) {
                allSpans.add(
                    sp.copy(
                        sentenceIndex = sentIdx,
                        wordIndex = nextWordIndex++,
                        startMs = sp.startMs + emittedAudioMs,
                        endMs = sp.endMs + emittedAudioMs,
                        startSample = sp.startSample + emittedSamples,
                        endSample = sp.endSample + emittedSamples,
                    )
                )
            }
            if (!isCancelled()) {
                onTurnTextReady(sourceTranscript, translatedSoFar, allSpans.toList())
            }

            if (onPcm24kFloatChunk != null) {
                val chunkSamples = 2400
                var offset = 0
                while (offset < audio24k.size && !isCancelled()) {
                    val end = (offset + chunkSamples).coerceAtMost(audio24k.size)
                    if (firstAudioAtNs == 0L) firstAudioAtNs = System.nanoTime()
                    onPcm24kFloatChunk(audio24k.copyOfRange(offset, end), firstChunk)
                    firstChunk = false
                    offset = end
                }
            } else {
                val pcmBytes = WavCodec.floatToPcm16LeBytes(audio24k)
                val chunkBytes = 4800
                var offset = 0
                while (offset < pcmBytes.size && !isCancelled()) {
                    val end = (offset + chunkBytes).coerceAtMost(pcmBytes.size)
                    if (firstAudioAtNs == 0L) firstAudioAtNs = System.nanoTime()
                    onPcm24kChunk(pcmBytes.copyOfRange(offset, end), firstChunk)
                    firstChunk = false
                    offset = end
                }
            }

            emittedAudioMs += sentAudioMs
            emittedSamples += audio24k.size
        }

        val translatedText = translatedParts.joinToString(" ").trim()
        val mtEngineLabel = if (useUniversalMt) {
            universalMtEngine.activeModelLabel(resolvedSrc, tgtLang) ?: "Universal GGUF MT"
        } else {
            "ExecuTorch .pte MarianMT"
        }
        Log.i("LibreTransOffline", "$mtEngineLabel ($resolvedSrc->$tgtLang, beam=$effectiveBeam) in ${mtMs}ms: '$translatedText'")

        if (translatedText.isBlank()) {
            return@withContext EngineTurnResult(
                ok = false,
                sourceTranscript = sourceTranscript,
                translatedText = "",
                sampleRate = 24_000,
                wordSpans = emptyList(),
                telemetry = PipelineTelemetry(
                    modeUsed = RuntimeMode.OFFLINE_SME2,
                    vadMs = vad.elapsedMs,
                    sttMs = sttMs,
                    eouMs = eouMs,
                    mtMs = mtMs,
                    epoch = epoch,
                    thermal = effectiveThermal,
                ),
                error = "$mtEngineLabel produced empty translation for '$sourceTranscript'",
                detectedSourceLang = resolvedSrc,
            )
        }

        if (effectiveSkipTts && !isCancelled()) {
            onTurnTextReady(sourceTranscript, translatedText, emptyList())
        }

        val totalMs = ((System.nanoTime() - tStart) / 1_000_000L).coerceAtLeast(1L)
        val ttfaMs = if (firstAudioAtNs > 0L) {
            ((firstAudioAtNs - tStart) / 1_000_000L).coerceAtLeast(1L)
        } else {
            totalMs
        }
        val caps = hostCapabilities(nativeSession)

        EngineTurnResult(
            ok = true,
            sourceTranscript = sourceTranscript,
            translatedText = translatedText,
            sampleRate = 24_000,
            wordSpans = allSpans,
            telemetry = PipelineTelemetry(
                modeUsed = RuntimeMode.OFFLINE_SME2,
                ttfaMs = ttfaMs,
                vadMs = vad.elapsedMs,
                sttMs = sttMs,
                eouMs = eouMs,
                mtMs = mtMs,
                ttsMs = ttsMs,
                totalMs = totalMs,
                eouScore = fusedEou.probability,
                epoch = epoch,
                ramMb = settings.offlineAsrModel.ramMb + 420,
                thermal = effectiveThermal,
                isaLabel = "${caps.isa} · ${if (useNeuTts) "NeuTTS-Mini-1" else "VITS"}",
                kernelLabel = when {
                    useUniversalMt && useNeuTts -> "llama.cpp GGML + NeuTTS"
                    useUniversalMt -> "llama.cpp GGML + Sherpa-ONNX"
                    useNeuTts -> "NeuTTS GGML i8mm + ExecuTorch"
                    else -> "ExecuTorch XNNPACK + Sherpa-ONNX"
                },
            ),
            bailedBackchannel = false,
            totalAudioMs = emittedAudioMs,
            detectedSourceLang = resolvedSrc,
        )
    } }

    override fun close() {
        parakeetEngine.close()
        cohereEngine.close()
        zipformerEngine.close()
        mtEngine.close()
        universalMtEngine.close()
        neuTtsEngine.close()
        ttsEngine.close()
        runCatching { fastComputeExecutor.shutdown() }
    }
}
