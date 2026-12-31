package com.libretrans.nativecore

import org.json.JSONArray
import org.json.JSONObject

data class EouDecision(
    val probability: Float,
    val delayMs: Long,
    val suppressBackchannel: Boolean,
)

data class BluetoothNegotiation(
    val profile: String,
    val wideband: Boolean,
    val scoWarning: Boolean,
    val aecEnabled: Boolean,
)

data class BargeInResult(
    val bargeIn: Boolean,
    val cancelledResponseId: String,
    val playedMs: Long,
    val epoch: Long,
)

data class WordAudioSpan(
    val word: String,
    val sentenceIndex: Int,
    val wordIndex: Int,
    val startMs: Long,
    val endMs: Long,
    val startSample: Int,
    val endSample: Int,
) {
    fun containsMs(ms: Long): Boolean = ms >= startMs && ms < endMs
}

data class HostCapabilities(
    val isa: String,
    val tileBytes: Int,
    val encoderKernel: String,
    val decoderKernel: String,
    val fallbackChain: List<String>,
)

data class OfflineTurnNativeResult(
    val ok: Boolean,
    val error: String?,
    val sourceTranscript: String,
    val translatedText: String,
    val bailedBackchannel: Boolean,
    val eouProb: Float,
    val committedDelayMs: Long,
    val isa: String,
    val encoderKernel: String,
    val decoderKernel: String,
    val threads: Int,
    val thermalThrottled: Boolean,
    val vadMs: Long,
    val sttMs: Long,
    val eouMs: Long,
    val translationMs: Long,
    val ttsFirstChunkMs: Long,
    val firstAudioMs: Long,
    val totalMs: Long,
    val peakRamMb: Int,
    val epoch: Long,
    val wordSpans: List<WordAudioSpan>,
)

data class SpeakerAssignmentResult(
    val speakerId: Int,
    val isNew: Boolean,
    val azimuthDeg: Float,
    val uncertaintyDeg: Float = 22f,
    val hasDirection: Boolean = true,
    val altAzimuthDeg: Float? = null,
    val seatLabel: String,
    val cosineSimilarity: Float,
    val f0Hz: Float,
    val voiceSlot: Int,
    val possibleMatchSpeakerId: Int? = null,
    val possibleMatchSimilarity: Float = 0f,
    val possibleMatchConfidence: Float = 0f,
)

data class UndoMergeResult(
    val ok: Boolean,
    val restoredSpeakerId: Int,
    val targetSpeakerId: Int,
)

data class DoaEstimateResult(
    val azimuthDeg: Float,
    val confidence: Float,
    val uncertaintyDeg: Float = 45f,
    val altAzimuthDeg: Float? = null,
    val tdoaUs: Float,
    val channelsIndependent: Boolean,
)

data class TrackPlaybackState(
    val trackId: Int,
    val playedMs: Long,
    val remainingMs: Long,
    val azimuthDeg: Float,
    val active: Boolean,
    val waitingForTurn: Boolean = false,
)

data class SpatialBlockResult(
    val hasActive: Boolean,
    val watermarkU16: Int,
    val tracks: List<TrackPlaybackState>,
)

data class SortformerSegment(
    val startSample: Int,
    val endSample: Int,
    val localSpeaker: Int,
)

data class SortformerSwitch(
    val boundarySample: Long,
    val prevSpeaker: Int,
    val nextSpeaker: Int,
)

data class SortformerChunkResult(
    val ok: Boolean,
    val frames: Int = 0,
    val hasOverlap: Boolean = false,
    val overlapMs: Long = 0L,
    val elapsedMs: Long = 0L,
    val segments: List<SortformerSegment> = emptyList(),
    val switches: List<SortformerSwitch> = emptyList(),
    val error: String? = null,
)

data class NeuralLidResult(
    val lang: String,
    val prob: Float,
    val topLang: String,
    val topProb: Float,
)

interface NeuTtsStreamCallback {
    fun onAudioChunk(pcm24k: FloatArray, isFirst: Boolean): Boolean
    fun onWordTiming(index: Int, word: String, startMs: Long, endMs: Long)
}

object LibreTransNative {
    @Volatile
    private var loaded: Boolean = false

    @Volatile
    private var loadError: String? = null

    init {
        try {
            System.loadLibrary("libretrans_jni")
            loaded = true
        } catch (t: UnsatisfiedLinkError) {
            loadError = t.message
            loaded = false
        }
    }

    fun isLoaded(): Boolean = loaded
    fun loadError(): String? = loadError

    @JvmStatic
    external fun nativeCreateSession(
        enableSme2: Boolean,
        isaOverride: String?,
        pteDir: String?,
        arenaBytes: Int,
    ): Long

    @JvmStatic
    external fun nativeDestroySession(handle: Long)

    @JvmStatic
    external fun nativeConfigure(
        handle: Long,
        eagerness: String,
        minDelayMs: Int,
        maxDelayMs: Int,
        hardCapMs: Int,
        clauseMinWords: Int,
        sentenceOnly: Boolean,
        enableAgc: Boolean,
        btProfile: String,
        allowScoFallback: Boolean,
        enableAec: Boolean,
    ): Boolean

    @JvmStatic
    external fun nativeProcessVadAndAgc(
        handle: Long,
        pcm16k: FloatArray,
        speechActive: Boolean,
    ): FloatArray

    @JvmStatic
    external fun nativeNormalizeAsrCasing(text: String): String

    @JvmStatic
    external fun nativeStabilizePrefix(handle: Long, hypothesis: String): String

    @JvmStatic
    external fun nativeFlushPrefix(handle: Long): String

    @JvmStatic
    external fun nativeFeedClauseChunker(handle: Long, delta: String): String

    @JvmStatic
    external fun nativeFlushClauseChunker(handle: Long): String

    @JvmStatic
    external fun nativeScoreEou(
        handle: Long,
        pText: Float,
        pAudio: Float,
        transcript: String,
        audioMs: Int,
    ): String

    @JvmStatic
    external fun nativeNegotiateBluetooth(
        handle: Long,
        peerLeAudio: Boolean,
        hasNearbyPeer: Boolean,
    ): String

    @JvmStatic
    external fun nativeOnVadSpeechStarted(
        handle: Long,
        itemId: String,
        audioStartMs: Long,
        currentPlayedMs: Long,
    ): String

    @JvmStatic
    external fun nativeOnVadSpeechStopped(
        handle: Long,
        itemId: String,
        audioEndMs: Long,
    ): Long

    @JvmStatic
    external fun nativeBeginResponseStreaming(
        handle: Long,
        respId: String,
        itemId: String,
    ): Long

    @JvmStatic
    external fun nativeRetireResponse(handle: Long): Long

    @JvmStatic
    external fun nativeAlignWordSpans(
        handle: Long,
        translatedText: String,
        totalAudioMs: Long,
        sampleRate: Int,
    ): String

    @JvmStatic
    external fun nativeTruncateActiveSpans(handle: Long, playedMs: Long): String

    @JvmStatic
    external fun nativeExecuteOfflineTurn(
        handle: Long,
        pcm16k: FloatArray,
        srcLang: String,
        tgtLang: String,
        transcriptHint: String?,
        thermalLevel: Int,
    ): String

    @JvmStatic
    external fun nativeDetectHostCapabilities(): String

    @JvmStatic
    external fun nativeAssignSpeaker(
        handle: Long,
        embedding: FloatArray,
        pcm16kForF0: FloatArray,
        doaHintDeg: Float,
        doaConf: Float,
    ): String

    @JvmStatic
    external fun nativeAssignSpeakerWithQuality(
        handle: Long,
        embedding: FloatArray,
        pcm16kForF0: FloatArray,
        speechMs: Int,
        snrDb: Float,
        overlapRatio: Float,
        doaHintDeg: Float,
        doaConf: Float,
    ): String

    @JvmStatic
    external fun nativeCreateExplicitSpeaker(
        handle: Long,
        embedding: FloatArray,
        pcm16kForF0: FloatArray,
        doaHintDeg: Float,
        doaConf: Float,
    ): String

    @JvmStatic
    external fun nativeSetSpeakerEmbeddingProfile(handle: Long, profile: String)

    @JvmStatic
    external fun nativeMarkSpeakersDifferent(handle: Long, aSpeakerId: Int, bSpeakerId: Int): Boolean

    @JvmStatic
    external fun nativeUndoLastSpeakerMerge(handle: Long): String

    @JvmStatic
    external fun nativeExtractRedimnet2Embedding16k(
        modelPath: String,
        pcm16k: FloatArray,
        numThreads: Int,
    ): FloatArray

    @JvmStatic
    external fun nativeEstimateDoa48k(
        left48k: FloatArray,
        right48k: FloatArray,
        micSpacingM: Float,
    ): String

    @JvmStatic
    external fun nativeSetSpatialConfig(
        handle: Long,
        policy: String,
        spatialBypass: Boolean,
        watermarkEnabled: Boolean,
    )

    @JvmStatic
    external fun nativeSetFocusTrack(handle: Long, trackId: Int)

    @JvmStatic
    external fun nativePushTrackPcm24k(
        handle: Long,
        trackId: Int,
        epoch: Long,
        pcm24k: FloatArray,
        azimuthDeg: Float,
        cloned: Boolean,
        offline: Boolean,
        speakerId: Int,
    )

    @JvmStatic
    external fun nativeRenderSpatialBlock48k(handle: Long, outStereoF32: FloatArray): String

    @JvmStatic
    external fun nativeBargeInTrack(handle: Long, trackId: Int): Long

    @JvmStatic
    external fun nativeStopSpatialMixer(handle: Long)

    @JvmStatic
    external fun nativeFeedTrackClauseChunker(handle: Long, trackId: Int, delta: String): String

    @JvmStatic
    external fun nativeFlushTrackClauseChunker(handle: Long, trackId: Int): String

    @JvmStatic
    external fun nativeResetSpeakers(handle: Long)

    @JvmStatic
    external fun nativeMergeSpeakers(handle: Long, fromSpeakerId: Int, intoSpeakerId: Int): Boolean

    @JvmStatic
    external fun nativeForgetSpeaker(handle: Long, speakerId: Int): Boolean

    @JvmStatic
    external fun nativeSeparateTiger16k(
        modelPath: String,
        mixture16k: FloatArray,
        numThreads: Int,
    ): FloatArray

    @JvmStatic
    external fun nativeExtractTargetSpeaker16k(
        modelPath: String,
        mixture16k: FloatArray,
        reference16k: FloatArray,
        numThreads: Int,
    ): FloatArray

    @JvmStatic
    private external fun nativeEvictSeparationSessions(maxIdleMs: Long): Int

    @JvmStatic
    private external fun nativeCreateStreamingDiarizer(
        modelPath: String,
        numThreads: Int,
        hopFrames: Int,
    ): Long

    @JvmStatic
    private external fun nativeDestroyStreamingDiarizer(handle: Long)

    @JvmStatic
    private external fun nativeResetStreamingDiarizer(handle: Long)

    @JvmStatic
    private external fun nativeFeedStreamingDiar16k(
        handle: Long,
        pcm16k: FloatArray,
        flushTail: Boolean,
    ): String

    @JvmStatic
    private external fun nativeDiarizeChunkSortformer16k(
        modelPath: String,
        pcm16k: FloatArray,
        numThreads: Int,
    ): String

    @JvmStatic
    private external fun nativeEvictDiarSessions(maxIdleMs: Long): Int

    @JvmStatic
    private external fun nativeNeuttsIsRuntimeAvailable(libDir: String?): Boolean

    @JvmStatic
    private external fun nativeNeuttsWarmUp(
        libDir: String?,
        backbonePath: String,
        decoderPath: String,
        dataDir: String,
        nThreads: Int,
    ): String

    @JvmStatic
    private external fun nativeNeuttsCreateVoice(
        libDir: String?,
        backbonePath: String,
        decoderPath: String,
        dataDir: String,
        encoderPath: String,
        samples: FloatArray,
        sampleRate: Int,
        transcript: String,
        language: String,
        outMtvPath: String,
        nThreads: Int,
    ): String

    @JvmStatic
    private external fun nativeNeuttsSynthesizeStream(
        libDir: String?,
        backbonePath: String,
        decoderPath: String,
        dataDir: String,
        voicePath: String,
        voiceTranscript: String,
        voiceLanguage: String,
        text: String,
        language: String,
        seed: Long,
        nThreads: Int,
        callback: NeuTtsStreamCallback?,
    ): String

    @JvmStatic
    private external fun nativeNeuttsClose()

    @JvmStatic
    private external fun nativeGgufMtIsRuntimeAvailable(libDir: String?): Boolean

    @JvmStatic
    private external fun nativeGgufMtWarmUp(
        libDir: String?,
        modelPath: String,
        nThreads: Int,
    ): String

    @JvmStatic
    private external fun nativeGgufMtTranslate(
        libDir: String?,
        modelPath: String,
        srcCode: String,
        srcName: String,
        tgtCode: String,
        tgtName: String,
        text: String,
        nThreads: Int,
        maxTokens: Int,
    ): String

    @JvmStatic
    private external fun nativeGgufMtClose()

    @JvmStatic
    private external fun nativePinThreadRole(role: Int): Boolean

    @JvmStatic
    private external fun nativePrefaultFileParallel(path: String, numThreads: Int): Long

    @JvmStatic
    private external fun nativeAdpfBeginBurst(targetMs: Int): Long

    @JvmStatic
    private external fun nativeAdpfEndBurst(startNs: Long)

    @JvmStatic
    private external fun nativeDetectLanguage(modelPath: String, text: String, candidatesCsv: String): String

    @JvmStatic
    external fun nativeAecFeedFarEnd16k(handle: Long, pcm16k: FloatArray)

    @JvmStatic
    external fun nativeAecProcessNearEnd16k(handle: Long, micPcm16k: FloatArray): Boolean

    @JvmStatic
    external fun nativeAecReset(handle: Long)

    const val THREAD_ROLE_ALL = -1
    const val THREAD_ROLE_AUDIO_LITTLE = 0
    const val THREAD_ROLE_COMPUTE_FAST = 1
    const val THREAD_ROLE_COMPUTE_SPLIT_4T = 2
    const val THREAD_ROLE_PARTITION_A = 3
    const val THREAD_ROLE_PARTITION_B = 4

    fun pinThreadRole(role: Int): Boolean =
        if (loaded) runCatching { nativePinThreadRole(role) }.getOrDefault(false) else false

    fun prefaultFileParallel(path: String, numThreads: Int = 4): Long =
        if (loaded) runCatching { nativePrefaultFileParallel(path, numThreads) }.getOrDefault(-1L) else -1L

    fun adpfBeginBurst(targetMs: Int = 10): Long =
        if (loaded) runCatching { nativeAdpfBeginBurst(targetMs) }.getOrDefault(0L) else 0L

    fun adpfEndBurst(startNs: Long) {
        if (loaded && startNs != 0L) {
            runCatching { nativeAdpfEndBurst(startNs) }
        }
    }

    inline fun <T> withAdpfBurst(targetMs: Int = 10, block: () -> T): T {
        val t0 = adpfBeginBurst(targetMs)
        return try {
            block()
        } finally {
            adpfEndBurst(t0)
        }
    }

    fun neuttsIsRuntimeAvailable(libDir: String? = null): Boolean =
        if (loaded) runCatching { nativeNeuttsIsRuntimeAvailable(libDir) }.getOrDefault(false) else false

    fun neuttsWarmUp(
        libDir: String?,
        backbonePath: String,
        decoderPath: String,
        dataDir: String,
        nThreads: Int = 0,
    ): String = if (loaded) {
        runCatching {
            nativeNeuttsWarmUp(libDir, backbonePath, decoderPath, dataDir, nThreads)
        }.getOrElse { "{\"ok\":false,\"error\":\"${it.message}\"}" }
    } else {
        "{\"ok\":false,\"error\":\"jni not loaded\"}"
    }

    fun neuttsCreateVoice(
        libDir: String?,
        backbonePath: String,
        decoderPath: String,
        dataDir: String,
        encoderPath: String,
        samples: FloatArray,
        sampleRate: Int,
        transcript: String,
        language: String,
        outMtvPath: String,
        nThreads: Int = 0,
    ): String = if (loaded) {
        runCatching {
            nativeNeuttsCreateVoice(
                libDir,
                backbonePath,
                decoderPath,
                dataDir,
                encoderPath,
                samples,
                sampleRate,
                transcript,
                language,
                outMtvPath,
                nThreads,
            )
        }.getOrElse { "{\"ok\":false,\"error\":\"${it.message}\"}" }
    } else {
        "{\"ok\":false,\"error\":\"jni not loaded\"}"
    }

    fun neuttsSynthesizeStream(
        libDir: String?,
        backbonePath: String,
        decoderPath: String,
        dataDir: String,
        voicePath: String,
        voiceTranscript: String,
        voiceLanguage: String,
        text: String,
        language: String,
        seed: Long = 42L,
        nThreads: Int = 0,
        callback: NeuTtsStreamCallback?,
    ): String = if (loaded) {
        runCatching {
            nativeNeuttsSynthesizeStream(
                libDir,
                backbonePath,
                decoderPath,
                dataDir,
                voicePath,
                voiceTranscript,
                voiceLanguage,
                text,
                language,
                seed,
                nThreads,
                callback,
            )
        }.getOrElse { "{\"ok\":false,\"error\":\"${it.message}\"}" }
    } else {
        "{\"ok\":false,\"error\":\"jni not loaded\"}"
    }

    fun neuttsClose() {
        if (loaded) runCatching { nativeNeuttsClose() }
    }

    fun ggufMtIsRuntimeAvailable(libDir: String? = null): Boolean =
        if (loaded) runCatching { nativeGgufMtIsRuntimeAvailable(libDir) }.getOrDefault(false) else false

    fun ggufMtWarmUp(
        libDir: String?,
        modelPath: String,
        nThreads: Int = 4,
    ): String = if (loaded) {
        runCatching {
            nativeGgufMtWarmUp(libDir, modelPath, nThreads)
        }.getOrElse { "{\"ok\":false,\"error\":\"${it.message}\"}" }
    } else {
        "{\"ok\":false,\"error\":\"jni not loaded\"}"
    }

    fun ggufMtTranslate(
        libDir: String?,
        modelPath: String,
        srcCode: String,
        srcName: String,
        tgtCode: String,
        tgtName: String,
        text: String,
        nThreads: Int = 4,
        maxTokens: Int = 128,
    ): String = if (loaded) {
        runCatching {
            nativeGgufMtTranslate(
                libDir,
                modelPath,
                srcCode,
                srcName,
                tgtCode,
                tgtName,
                text,
                nThreads,
                maxTokens,
            )
        }.getOrElse { "{\"ok\":false,\"error\":\"${it.message}\"}" }
    } else {
        "{\"ok\":false,\"error\":\"jni not loaded\"}"
    }

    fun ggufMtClose() {
        if (loaded) runCatching { nativeGgufMtClose() }
    }

    fun evictSeparationSessions(maxIdleMs: Long = 0L): Int =
        if (loaded) runCatching { nativeEvictSeparationSessions(maxIdleMs) }.getOrDefault(0) else 0

    fun evictDiarSessions(maxIdleMs: Long = 0L): Int =
        if (loaded) runCatching { nativeEvictDiarSessions(maxIdleMs) }.getOrDefault(0) else 0

    fun detectLanguage(modelPath: String, text: String, candidates: List<String> = emptyList()): NeuralLidResult? {
        if (!loaded || modelPath.isBlank() || text.isBlank()) return null
        val csv = candidates.joinToString(",")
        val raw = runCatching { nativeDetectLanguage(modelPath, text, csv) }.getOrNull() ?: return null
        return runCatching {
            val obj = JSONObject(raw)
            if (!obj.optBoolean("ok", false)) return@runCatching null
            NeuralLidResult(
                lang = obj.optString("lang", ""),
                prob = obj.optDouble("prob", 0.0).toFloat(),
                topLang = obj.optString("top_lang", ""),
                topProb = obj.optDouble("top_prob", 0.0).toFloat(),
            )
        }.getOrNull()
    }

    fun createStreamingDiarizer(modelPath: String, numThreads: Int = 2, hopFrames: Int = 6): Long =
        if (loaded) runCatching { nativeCreateStreamingDiarizer(modelPath, numThreads, hopFrames) }.getOrDefault(0L) else 0L

    fun destroyStreamingDiarizer(handle: Long) {
        if (loaded && handle != 0L) runCatching { nativeDestroyStreamingDiarizer(handle) }
    }

    fun resetStreamingDiarizer(handle: Long) {
        if (loaded && handle != 0L) runCatching { nativeResetStreamingDiarizer(handle) }
    }

    fun feedStreamingDiar16k(handle: Long, pcm16k: FloatArray, flushTail: Boolean = false): String =
        if (loaded && handle != 0L) {
            runCatching { nativeFeedStreamingDiar16k(handle, pcm16k, flushTail) }
                .getOrElse { "{\"ok\":false,\"error\":\"${it.message}\"}" }
        } else {
            "{\"ok\":false,\"error\":\"not_loaded\"}"
        }

    fun diarizeChunkSortformer16k(
        modelPath: String,
        pcm16k: FloatArray,
        numThreads: Int = 4,
    ): SortformerChunkResult {
        if (!loaded || pcm16k.size < 1600) {
            return SortformerChunkResult(ok = false, error = "short_or_unloaded")
        }
        val raw = runCatching {
            nativeDiarizeChunkSortformer16k(modelPath, pcm16k, numThreads)
        }.getOrElse {
            return SortformerChunkResult(ok = false, error = it.message)
        }
        return runCatching {
            val obj = JSONObject(raw)
            if (!obj.optBoolean("ok", false)) {
                return SortformerChunkResult(ok = false, error = obj.optString("error", "failed"))
            }
            val segArr = obj.optJSONArray("segments")
            val segs = ArrayList<SortformerSegment>(segArr?.length() ?: 0)
            if (segArr != null) {
                for (i in 0 until segArr.length()) {
                    val item = segArr.optJSONObject(i) ?: continue
                    val s = item.optInt("start", 0)
                    val e = item.optInt("end", 0)
                    val spk = item.optInt("speaker", 0)
                    if (e > s) segs.add(SortformerSegment(s, e, spk))
                }
            }
            val swArr = obj.optJSONArray("switches")
            val sws = ArrayList<SortformerSwitch>(swArr?.length() ?: 0)
            if (swArr != null) {
                for (i in 0 until swArr.length()) {
                    val item = swArr.optJSONObject(i) ?: continue
                    sws.add(
                        SortformerSwitch(
                            boundarySample = item.optLong("boundary_sample", 0L),
                            prevSpeaker = item.optInt("prev_speaker", 0),
                            nextSpeaker = item.optInt("next_speaker", 0),
                        )
                    )
                }
            }
            SortformerChunkResult(
                ok = true,
                frames = obj.optInt("frames", 0),
                hasOverlap = obj.optBoolean("has_overlap", false),
                overlapMs = obj.optLong("overlap_ms", 0L),
                elapsedMs = obj.optLong("elapsed_ms", 0L),
                segments = segs,
                switches = sws,
            )
        }.getOrElse {
            SortformerChunkResult(ok = false, error = it.message)
        }
    }

    fun separateTiger16k(
        modelPath: String,
        mixture16k: FloatArray,
        numThreads: Int = 4,
    ): Pair<FloatArray, FloatArray>? {
        if (!loaded || mixture16k.size < 640) return null
        val packed = runCatching { nativeSeparateTiger16k(modelPath, mixture16k, numThreads) }.getOrNull()
            ?: return null
        val half = packed.size / 2
        if (half < 320) return null
        return packed.copyOfRange(0, half) to packed.copyOfRange(half, half * 2)
    }

    fun extractTargetSpeaker16k(
        modelPath: String,
        mixture16k: FloatArray,
        reference16k: FloatArray,
        numThreads: Int = 4,
    ): FloatArray? {
        if (!loaded || mixture16k.size < 640 || reference16k.size < 3200) return null
        val out = runCatching {
            nativeExtractTargetSpeaker16k(modelPath, mixture16k, reference16k, numThreads)
        }.getOrNull() ?: return null
        return out.takeIf { it.size >= 320 }
    }

    fun extractRedimnet2Embedding16k(
        modelPath: String,
        pcm16k: FloatArray,
        numThreads: Int = 2,
    ): FloatArray {
        if (!loaded || pcm16k.size < 3200) return FloatArray(0)
        return runCatching {
            nativeExtractRedimnet2Embedding16k(modelPath, pcm16k, numThreads)
        }.getOrDefault(FloatArray(0))
    }

    fun parseUndoMergeResult(json: String): UndoMergeResult = runCatching {
        val obj = JSONObject(json)
        UndoMergeResult(
            ok = obj.optBoolean("ok", false),
            restoredSpeakerId = obj.optInt("restored_speaker_id", -1),
            targetSpeakerId = obj.optInt("target_speaker_id", -1),
        )
    }.getOrElse {
        UndoMergeResult(false, -1, -1)
    }

    fun parseSpeakerAssignment(json: String): SpeakerAssignmentResult = runCatching {
        val obj = JSONObject(json)
        val altAz = if (obj.isNull("alt_azimuth_deg")) null else obj.optDouble("alt_azimuth_deg").toFloat()
        val matchIdRaw = obj.optInt("possible_match_speaker_id", -1)
        SpeakerAssignmentResult(
            speakerId = obj.optInt("speaker_id", 0),
            isNew = obj.optBoolean("is_new", true),
            azimuthDeg = obj.optDouble("azimuth_deg", -35.0).toFloat(),
            uncertaintyDeg = obj.optDouble("uncertainty_deg", 22.0).toFloat(),
            hasDirection = obj.optBoolean("has_direction", true),
            altAzimuthDeg = altAz,
            seatLabel = obj.optString("seat_label", "L"),
            cosineSimilarity = obj.optDouble("cosine_similarity", 0.0).toFloat(),
            f0Hz = obj.optDouble("f0_hz", 0.0).toFloat(),
            voiceSlot = obj.optInt("voice_slot", 0),
            possibleMatchSpeakerId = if (matchIdRaw >= 0) matchIdRaw else null,
            possibleMatchSimilarity = obj.optDouble("possible_match_similarity", 0.0).toFloat(),
            possibleMatchConfidence = obj.optDouble("possible_match_confidence", 0.0).toFloat(),
        )
    }.getOrElse {
        SpeakerAssignmentResult(
            speakerId = 0,
            isNew = true,
            azimuthDeg = -35f,
            uncertaintyDeg = 22f,
            hasDirection = true,
            altAzimuthDeg = null,
            seatLabel = "L",
            cosineSimilarity = 0f,
            f0Hz = 0f,
            voiceSlot = 0,
        )
    }

    fun parseDoaEstimate(json: String): DoaEstimateResult = runCatching {
        val obj = JSONObject(json)
        val altAz = if (obj.isNull("alt_azimuth_deg")) null else obj.optDouble("alt_azimuth_deg").toFloat()
        DoaEstimateResult(
            azimuthDeg = obj.optDouble("azimuth_deg", 0.0).toFloat(),
            confidence = obj.optDouble("confidence", 0.0).toFloat(),
            uncertaintyDeg = obj.optDouble("uncertainty_deg", 45.0).toFloat(),
            altAzimuthDeg = altAz,
            tdoaUs = obj.optDouble("tdoa_us", 0.0).toFloat(),
            channelsIndependent = obj.optBoolean("channels_independent", false),
        )
    }.getOrElse {
        DoaEstimateResult(
            azimuthDeg = 0f,
            confidence = 0f,
            uncertaintyDeg = 45f,
            altAzimuthDeg = null,
            tdoaUs = 0f,
            channelsIndependent = false,
        )
    }

    fun parseSpatialBlock(json: String): SpatialBlockResult = runCatching {
        val obj = JSONObject(json)
        val arr = obj.optJSONArray("tracks")
        val tracks = ArrayList<TrackPlaybackState>(arr?.length() ?: 0)
        if (arr != null) {
            for (i in 0 until arr.length()) {
                val t = arr.optJSONObject(i) ?: continue
                tracks.add(
                    TrackPlaybackState(
                        trackId = t.optInt("track_id", 0),
                        playedMs = t.optLong("played_ms", 0L),
                        remainingMs = t.optLong("remaining_ms", 0L),
                        azimuthDeg = t.optDouble("azimuth_deg", 0.0).toFloat(),
                        active = t.optBoolean("active", false),
                        waitingForTurn = t.optBoolean("waiting_for_turn", false),
                    )
                )
            }
        }
        SpatialBlockResult(
            hasActive = obj.optBoolean("has_active", false),
            watermarkU16 = obj.optInt("watermark_u16", 0),
            tracks = tracks,
        )
    }.getOrElse {
        SpatialBlockResult(
            hasActive = false,
            watermarkU16 = 0,
            tracks = emptyList(),
        )
    }

    fun parseEouDecision(json: String): EouDecision = runCatching {
        val obj = JSONObject(json)
        EouDecision(
            probability = obj.optDouble("prob", 0.0).toFloat(),
            delayMs = obj.optLong("delay_ms", 500L),
            suppressBackchannel = obj.optBoolean("suppress_backchannel", false),
        )
    }.getOrElse {
        EouDecision(
            probability = 0f,
            delayMs = 500L,
            suppressBackchannel = false,
        )
    }

    fun parseBluetoothNegotiation(json: String): BluetoothNegotiation = runCatching {
        val obj = JSONObject(json)
        BluetoothNegotiation(
            profile = obj.optString("profile", "asymmetric_phone_mic_a2dp_out"),
            wideband = obj.optBoolean("wideband", true),
            scoWarning = obj.optBoolean("sco_warning", false),
            aecEnabled = obj.optBoolean("aec", true),
        )
    }.getOrElse {
        BluetoothNegotiation(
            profile = "asymmetric_phone_mic_a2dp_out",
            wideband = true,
            scoWarning = false,
            aecEnabled = true,
        )
    }

    fun parseBargeInResult(json: String): BargeInResult = runCatching {
        val obj = JSONObject(json)
        BargeInResult(
            bargeIn = obj.optBoolean("barge_in", false),
            cancelledResponseId = obj.optString("cancelled_response_id", ""),
            playedMs = obj.optLong("played_ms", 0L),
            epoch = obj.optLong("epoch", 0L),
        )
    }.getOrElse {
        BargeInResult(
            bargeIn = false,
            cancelledResponseId = "",
            playedMs = 0L,
            epoch = 0L,
        )
    }

    fun parseWordSpans(json: String): List<WordAudioSpan> = runCatching {
        val arr = JSONArray(json)
        val out = ArrayList<WordAudioSpan>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            out.add(
                WordAudioSpan(
                    word = o.optString("word", ""),
                    sentenceIndex = o.optInt("sentence_index", 0),
                    wordIndex = o.optInt("word_index", i),
                    startMs = o.optLong("start_ms", 0L),
                    endMs = o.optLong("end_ms", 0L),
                    startSample = o.optInt("start_sample", 0),
                    endSample = o.optInt("end_sample", 0),
                )
            )
        }
        out
    }.getOrElse {
        emptyList()
    }

    fun parseHostCapabilities(json: String): HostCapabilities = runCatching {
        val obj = JSONObject(json)
        val chainArr = obj.optJSONArray("fallback_chain")
        val chain = mutableListOf<String>()
        if (chainArr != null) {
            for (i in 0 until chainArr.length()) {
                chain.add(chainArr.optString(i))
            }
        }
        HostCapabilities(
            isa = obj.optString("isa", "portable-scalar"),
            tileBytes = obj.optInt("tile_bytes", 16),
            encoderKernel = obj.optString("encoder_kernel", "kleidiai_matmul_qc8w_scalar"),
            decoderKernel = obj.optString("decoder_kernel", "kleidiai_gemm_int4_packed_scalar"),
            fallbackChain = chain,
        )
    }.getOrElse {
        HostCapabilities(
            isa = "portable-scalar",
            tileBytes = 16,
            encoderKernel = "kleidiai_matmul_qc8w_scalar",
            decoderKernel = "kleidiai_gemm_int4_packed_scalar",
            fallbackChain = listOf("portable-scalar"),
        )
    }

    fun parseOfflineTurn(json: String): OfflineTurnNativeResult = runCatching {
        val obj = JSONObject(json)
        val ok = obj.optBoolean("ok", false)
        if (!ok) {
            OfflineTurnNativeResult(
                ok = false,
                error = obj.optString("error", "unknown_error"),
                sourceTranscript = "",
                translatedText = "",
                bailedBackchannel = false,
                eouProb = 0f,
                committedDelayMs = 0L,
                isa = "portable-scalar",
                encoderKernel = "",
                decoderKernel = "",
                threads = 1,
                thermalThrottled = false,
                vadMs = 0L,
                sttMs = 0L,
                eouMs = 0L,
                translationMs = 0L,
                ttsFirstChunkMs = 0L,
                firstAudioMs = 0L,
                totalMs = 0L,
                peakRamMb = 0,
                epoch = 0L,
                wordSpans = emptyList(),
            )
        } else {
            val spansArr = obj.optJSONArray("word_spans")?.toString() ?: "[]"
            OfflineTurnNativeResult(
                ok = true,
                error = null,
                sourceTranscript = obj.optString("source_transcript", ""),
                translatedText = obj.optString("translated_text", ""),
                bailedBackchannel = obj.optBoolean("bailed_backchannel", false),
                eouProb = obj.optDouble("eou_prob", 0.0).toFloat(),
                committedDelayMs = obj.optLong("committed_delay_ms", 0L),
                isa = obj.optString("isa", "armv9-sme2"),
                encoderKernel = obj.optString("encoder_kernel", ""),
                decoderKernel = obj.optString("decoder_kernel", ""),
                threads = obj.optInt("threads", 4),
                thermalThrottled = obj.optBoolean("thermal_throttled", false),
                vadMs = obj.optLong("vad_ms", 0L),
                sttMs = obj.optLong("stt_ms", 0L),
                eouMs = obj.optLong("eou_ms", 0L),
                translationMs = obj.optLong("translation_ms", 0L),
                ttsFirstChunkMs = obj.optLong("tts_first_chunk_ms", 0L),
                firstAudioMs = obj.optLong("first_audio_ms", 0L),
                totalMs = obj.optLong("total_ms", 0L),
                peakRamMb = obj.optInt("peak_ram_mb", 0),
                epoch = obj.optLong("epoch", 0L),
                wordSpans = parseWordSpans(spansArr),
            )
        }
    }.getOrElse {
        OfflineTurnNativeResult(
            ok = false,
            error = "parse_error",
            sourceTranscript = "",
            translatedText = "",
            bailedBackchannel = false,
            eouProb = 0f,
            committedDelayMs = 0L,
            isa = "portable-scalar",
            encoderKernel = "",
            decoderKernel = "",
            threads = 1,
            thermalThrottled = false,
            vadMs = 0L,
            sttMs = 0L,
            eouMs = 0L,
            translationMs = 0L,
            ttsFirstChunkMs = 0L,
            firstAudioMs = 0L,
            totalMs = 0L,
            peakRamMb = 0,
            epoch = 0L,
            wordSpans = emptyList(),
        )
    }
}

class NativeSessionHandle(
    enableSme2: Boolean = true,
    isaOverride: String? = null,
    pteDir: String? = null,
    arenaBytes: Int = 0,
) : AutoCloseable {
    @Volatile
    private var ptr: Long = if (LibreTransNative.isLoaded()) {
        LibreTransNative.nativeCreateSession(enableSme2, isaOverride, pteDir, arenaBytes)
    } else {
        0L
    }

    val isNativeActive: Boolean get() = ptr != 0L

    @Synchronized
    fun configure(
        eagerness: String,
        minDelayMs: Int,
        maxDelayMs: Int,
        hardCapMs: Int,
        clauseMinWords: Int,
        sentenceOnly: Boolean,
        enableAgc: Boolean,
        btProfile: String,
        allowScoFallback: Boolean,
        enableAec: Boolean,
    ) {
        if (ptr == 0L) return
        LibreTransNative.nativeConfigure(
            ptr,
            eagerness,
            minDelayMs,
            maxDelayMs,
            hardCapMs,
            clauseMinWords,
            sentenceOnly,
            enableAgc,
            btProfile,
            allowScoFallback,
            enableAec,
        )
    }

    @Synchronized
    fun processVadAndAgc(pcm16k: FloatArray, speechActive: Boolean): FloatArray {
        if (ptr == 0L) return pcm16k
        return LibreTransNative.nativeProcessVadAndAgc(ptr, pcm16k, speechActive)
    }

    fun normalizeAsrCasing(text: String): String {
        if (!LibreTransNative.isLoaded()) return text.trim()
        return LibreTransNative.nativeNormalizeAsrCasing(text)
    }

    @Synchronized
    fun stabilizePrefix(hypothesis: String): String {
        if (ptr == 0L) return ""
        return LibreTransNative.nativeStabilizePrefix(ptr, hypothesis)
    }

    @Synchronized
    fun flushPrefix(): String {
        if (ptr == 0L) return ""
        return LibreTransNative.nativeFlushPrefix(ptr)
    }

    @Synchronized
    fun feedClauseChunker(delta: String): List<String> {
        if (ptr == 0L) return emptyList()
        val raw = LibreTransNative.nativeFeedClauseChunker(ptr, delta)
        return raw.split('\n').map { it.trim() }.filter { it.isNotEmpty() }
    }

    @Synchronized
    fun flushClauseChunker(): String? {
        if (ptr == 0L) return null
        val tail = LibreTransNative.nativeFlushClauseChunker(ptr).trim()
        return tail.ifEmpty { null }
    }

    @Synchronized
    fun scoreEou(pText: Float, pAudio: Float, transcript: String, audioMs: Int): EouDecision {
        if (ptr == 0L) {
            return EouDecision(
                probability = ((pText + pAudio) * 0.5f).coerceIn(0f, 1f),
                delayMs = 500L,
                suppressBackchannel = audioMs < 400 || transcript.isBlank(),
            )
        }
        return LibreTransNative.parseEouDecision(
            LibreTransNative.nativeScoreEou(ptr, pText, pAudio, transcript, audioMs)
        )
    }

    @Synchronized
    fun negotiateBluetooth(peerLeAudio: Boolean, hasNearbyPeer: Boolean): BluetoothNegotiation {
        if (ptr == 0L) {
            return BluetoothNegotiation(
                profile = if (peerLeAudio) "le_audio_isochronous_lc3" else "asymmetric_phone_mic_a2dp_out",
                wideband = true,
                scoWarning = false,
                aecEnabled = true,
            )
        }
        return LibreTransNative.parseBluetoothNegotiation(
            LibreTransNative.nativeNegotiateBluetooth(ptr, peerLeAudio, hasNearbyPeer)
        )
    }

    @Synchronized
    fun onVadSpeechStarted(itemId: String, audioStartMs: Long, currentPlayedMs: Long): BargeInResult {
        if (ptr == 0L) return BargeInResult(false, "", 0L, 0L)
        return LibreTransNative.parseBargeInResult(
            LibreTransNative.nativeOnVadSpeechStarted(ptr, itemId, audioStartMs, currentPlayedMs)
        )
    }

    @Synchronized
    fun onVadSpeechStopped(itemId: String, audioEndMs: Long): Long {
        if (ptr == 0L) return 0L
        return LibreTransNative.nativeOnVadSpeechStopped(ptr, itemId, audioEndMs)
    }

    @Synchronized
    fun beginResponseStreaming(respId: String, itemId: String): Long {
        if (ptr == 0L) return 0L
        return LibreTransNative.nativeBeginResponseStreaming(ptr, respId, itemId)
    }

    @Synchronized
    fun retireResponse(): Long {
        if (ptr == 0L) return 0L
        return LibreTransNative.nativeRetireResponse(ptr)
    }

    @Synchronized
    fun alignWordSpans(translatedText: String, totalAudioMs: Long, sampleRate: Int = 24_000): List<WordAudioSpan> {
        if (ptr == 0L) return emptyList()
        return LibreTransNative.parseWordSpans(
            LibreTransNative.nativeAlignWordSpans(ptr, translatedText, totalAudioMs, sampleRate)
        )
    }

    @Synchronized
    fun truncateActiveSpans(playedMs: Long): List<WordAudioSpan> {
        if (ptr == 0L) return emptyList()
        return LibreTransNative.parseWordSpans(
            LibreTransNative.nativeTruncateActiveSpans(ptr, playedMs)
        )
    }

    @Synchronized
    fun executeOfflineTurn(
        pcm16k: FloatArray,
        srcLang: String,
        tgtLang: String,
        transcriptHint: String? = null,
        thermalLevel: Int = 0,
    ): OfflineTurnNativeResult {
        if (ptr == 0L) {
            return LibreTransNative.parseOfflineTurn("{\"ok\":false,\"error\":\"jni_not_loaded\"}")
        }
        return LibreTransNative.parseOfflineTurn(
            LibreTransNative.nativeExecuteOfflineTurn(
                ptr,
                pcm16k,
                srcLang,
                tgtLang,
                transcriptHint,
                thermalLevel,
            )
        )
    }

    fun detectHostCapabilities(): HostCapabilities {
        if (!LibreTransNative.isLoaded()) {
            return HostCapabilities(
                isa = "portable-scalar",
                tileBytes = 16,
                encoderKernel = "kleidiai_matmul_qc8w_scalar",
                decoderKernel = "kleidiai_gemm_int4_packed_scalar",
                fallbackChain = listOf("portable-scalar"),
            )
        }
        return LibreTransNative.parseHostCapabilities(
            LibreTransNative.nativeDetectHostCapabilities()
        )
    }

    @Synchronized
    fun assignSpeaker(
        embedding: FloatArray,
        pcm16kForF0: FloatArray,
        doaHintDeg: Float = 0f,
        doaConf: Float = 0f,
    ): SpeakerAssignmentResult {
        if (ptr == 0L) {
            return SpeakerAssignmentResult(
                speakerId = 0,
                isNew = true,
                azimuthDeg = -35f,
                uncertaintyDeg = 24f,
                hasDirection = true,
                altAzimuthDeg = null,
                seatLabel = "L",
                cosineSimilarity = 0f,
                f0Hz = 0f,
                voiceSlot = 0,
                possibleMatchSpeakerId = null,
                possibleMatchSimilarity = 0f,
                possibleMatchConfidence = 0f,
            )
        }
        return LibreTransNative.parseSpeakerAssignment(
            LibreTransNative.nativeAssignSpeaker(ptr, embedding, pcm16kForF0, doaHintDeg, doaConf)
        )
    }

    @Synchronized
    fun assignSpeakerWithQuality(
        embedding: FloatArray,
        pcm16kForF0: FloatArray,
        speechMs: Int,
        snrDb: Float,
        overlapRatio: Float = 0f,
        doaHintDeg: Float = 0f,
        doaConf: Float = 0f,
    ): SpeakerAssignmentResult {
        if (ptr == 0L) {
            return assignSpeaker(embedding, pcm16kForF0, doaHintDeg, doaConf)
        }
        return LibreTransNative.parseSpeakerAssignment(
            LibreTransNative.nativeAssignSpeakerWithQuality(
                ptr,
                embedding,
                pcm16kForF0,
                speechMs,
                snrDb,
                overlapRatio,
                doaHintDeg,
                doaConf,
            )
        )
    }

    @Synchronized
    fun createExplicitSpeaker(
        embedding: FloatArray,
        pcm16kForF0: FloatArray,
        doaHintDeg: Float = 0f,
        doaConf: Float = 0f,
    ): SpeakerAssignmentResult {
        if (ptr == 0L) {
            return assignSpeaker(embedding, pcm16kForF0, doaHintDeg, doaConf)
        }
        return LibreTransNative.parseSpeakerAssignment(
            LibreTransNative.nativeCreateExplicitSpeaker(ptr, embedding, pcm16kForF0, doaHintDeg, doaConf)
        )
    }

    @Synchronized
    fun setSpeakerEmbeddingProfile(profile: String) {
        if (ptr == 0L) return
        LibreTransNative.nativeSetSpeakerEmbeddingProfile(ptr, profile)
    }

    @Synchronized
    fun markSpeakersDifferent(aSpeakerId: Int, bSpeakerId: Int): Boolean {
        if (ptr == 0L) return false
        return LibreTransNative.nativeMarkSpeakersDifferent(ptr, aSpeakerId, bSpeakerId)
    }

    @Synchronized
    fun undoLastSpeakerMerge(): UndoMergeResult {
        if (ptr == 0L) return UndoMergeResult(false, -1, -1)
        return LibreTransNative.parseUndoMergeResult(
            LibreTransNative.nativeUndoLastSpeakerMerge(ptr)
        )
    }

    fun estimateDoa48k(left48k: FloatArray, right48k: FloatArray, micSpacingM: Float = 0.15f): DoaEstimateResult {
        if (!LibreTransNative.isLoaded()) {
            return DoaEstimateResult(0f, 0f, 45f, null, 0f, false)
        }
        return LibreTransNative.parseDoaEstimate(
            LibreTransNative.nativeEstimateDoa48k(left48k, right48k, micSpacingM)
        )
    }

    @Synchronized
    fun setSpatialConfig(policy: String, spatialBypass: Boolean, watermarkEnabled: Boolean) {
        if (ptr == 0L) return
        LibreTransNative.nativeSetSpatialConfig(ptr, policy, spatialBypass, watermarkEnabled)
    }

    @Synchronized
    fun setFocusTrack(trackId: Int?) {
        if (ptr == 0L) return
        LibreTransNative.nativeSetFocusTrack(ptr, trackId ?: -1)
    }

    @Synchronized
    fun pushTrackPcm24k(
        trackId: Int,
        epoch: Long,
        pcm24k: FloatArray,
        azimuthDeg: Float,
        cloned: Boolean,
        offline: Boolean,
        speakerId: Int,
    ) {
        if (ptr == 0L || pcm24k.isEmpty()) return
        LibreTransNative.nativePushTrackPcm24k(
            ptr,
            trackId,
            epoch,
            pcm24k,
            azimuthDeg,
            cloned,
            offline,
            speakerId,
        )
    }

    @Synchronized
    fun renderSpatialBlock48k(outStereoF32: FloatArray): SpatialBlockResult {
        if (ptr == 0L) return SpatialBlockResult(false, 0, emptyList())
        return LibreTransNative.parseSpatialBlock(
            LibreTransNative.nativeRenderSpatialBlock48k(ptr, outStereoF32)
        )
    }

    @Synchronized
    fun bargeInTrack(trackId: Int): Long {
        if (ptr == 0L) return 0L
        return LibreTransNative.nativeBargeInTrack(ptr, trackId)
    }

    @Synchronized
    fun stopSpatialMixer() {
        if (ptr == 0L) return
        LibreTransNative.nativeStopSpatialMixer(ptr)
    }

    @Synchronized
    fun feedTrackClauseChunker(trackId: Int, delta: String): List<String> {
        if (ptr == 0L) return emptyList()
        val raw = LibreTransNative.nativeFeedTrackClauseChunker(ptr, trackId, delta)
        return raw.split('\n').map { it.trim() }.filter { it.isNotEmpty() }
    }

    @Synchronized
    fun flushTrackClauseChunker(trackId: Int): String? {
        if (ptr == 0L) return null
        val tail = LibreTransNative.nativeFlushTrackClauseChunker(ptr, trackId).trim()
        return tail.ifEmpty { null }
    }

    @Synchronized
    fun resetSpeakers() {
        if (ptr == 0L) return
        LibreTransNative.nativeResetSpeakers(ptr)
    }

    @Synchronized
    fun mergeSpeakers(fromSpeakerId: Int, intoSpeakerId: Int): Boolean {
        if (ptr == 0L) return false
        return LibreTransNative.nativeMergeSpeakers(ptr, fromSpeakerId, intoSpeakerId)
    }

    @Synchronized
    fun forgetSpeaker(speakerId: Int): Boolean {
        if (ptr == 0L) return false
        return LibreTransNative.nativeForgetSpeaker(ptr, speakerId)
    }

    @Synchronized
    fun aecFeedFarEnd16k(pcm16k: FloatArray) {
        if (ptr == 0L || pcm16k.isEmpty()) return
        LibreTransNative.nativeAecFeedFarEnd16k(ptr, pcm16k)
    }

    @Synchronized
    fun aecProcessNearEnd16k(micPcm16k: FloatArray): Boolean {
        if (ptr == 0L || micPcm16k.isEmpty()) return false
        return LibreTransNative.nativeAecProcessNearEnd16k(ptr, micPcm16k)
    }

    @Synchronized
    fun aecReset() {
        if (ptr == 0L) return
        LibreTransNative.nativeAecReset(ptr)
    }

    @Synchronized
    override fun close() {
        if (ptr != 0L) {
            LibreTransNative.nativeDestroySession(ptr)
            ptr = 0L
        }
    }
}
