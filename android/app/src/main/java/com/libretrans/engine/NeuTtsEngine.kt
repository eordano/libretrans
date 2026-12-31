package com.libretrans.engine

import android.content.Context
import android.util.Log
import com.libretrans.nativecore.LibreTransNative
import com.libretrans.nativecore.NeuTtsStreamCallback
import com.libretrans.nativecore.WordAudioSpan
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong

data class NeuTtsStreamResult(
    val ok: Boolean,
    val wordSpans: List<WordAudioSpan> = emptyList(),
    val totalSamples: Int = 0,
    val totalAudioMs: Long = 0L,
    val firstChunkMs: Long = 0L,
    val totalMs: Long = 0L,
    val usedClonedVoice: Boolean = false,
    val error: String? = null,
)

class NeuTtsEngine(
    private val modelsDir: File,
    private val appContext: Context? = null,
) : AutoCloseable {
    private data class VoiceSpec(
        val mtvPath: String,
        val transcript: String,
        val language: String,
    )

    private val neuttsDir = File(modelsDir, "neutts")
    private val dataDir = File(neuttsDir, "neutts-data")
    private val voicesDir = File(neuttsDir, "voices")
    private val clonedDir = File(neuttsDir, "cloned")
    private val libDir: String? = appContext?.applicationInfo?.nativeLibraryDir

    @Volatile
    private var assetsExtracted = false
    @Volatile
    private var warmedUp = false
    @Volatile
    private var stockVoicesByLang: Map<String, List<VoiceSpec>> = emptyMap()
    private val clonedVoicesBySpeaker = ConcurrentHashMap<Int, VoiceSpec>()
    private val enrollingSpeakers = ConcurrentHashMap.newKeySet<Int>()
    private val voiceGeneration = AtomicLong(0L)
    private val speakerGenerations = ConcurrentHashMap<Int, Long>()

    companion object {
        private const val TAG = "LibreTransNeuTTS"
        private const val BACKBONE_FILE = "neutts-backbone-q8_0.gguf"
        private const val DECODER_FILE = "neutts-decoder-q8_0.gguf"
        private const val ENCODER_FILE = "neutts-voice-encoder-q8_0.gguf"
        val SUPPORTED_LANGUAGES = setOf("en", "fr", "de", "es", "pt", "it", "ko", "zh", "ja")
    }

    private fun resolveModelFile(name: String): File? {
        val direct = File(modelsDir, name)
        if (direct.isFile && direct.length() > 1024L) return direct
        val nested = File(neuttsDir, name)
        if (nested.isFile && nested.length() > 1024L) return nested
        return null
    }

    @Synchronized
    private fun ensureAssetsReady() {
        if (assetsExtracted && dataDir.isDirectory && voicesDir.isDirectory && stockVoicesByLang.isNotEmpty()) {
            return
        }
        val ctx = appContext
        if (ctx != null) {
            val marker = File(neuttsDir, ".assets_v1")
            if (!marker.exists() || !dataDir.isDirectory || !File(voicesDir, "voices.json").exists()) {
                runCatching {
                    neuttsDir.mkdirs()
                    copyAssetTree(ctx, "neutts/neutts-data", dataDir)
                    copyAssetTree(ctx, "neutts/voices", voicesDir)
                    marker.writeText("1")
                }.onFailure { err ->
                    Log.w(TAG, "Asset extraction failed: ${err.message}")
                }
            }
        }
        loadStockVoices()
        assetsExtracted = dataDir.isDirectory && stockVoicesByLang.isNotEmpty()
    }

    private fun copyAssetTree(ctx: Context, assetPath: String, target: File) {
        val entries = ctx.assets.list(assetPath) ?: return
        if (entries.isEmpty()) {
            target.parentFile?.mkdirs()
            ctx.assets.open(assetPath).use { input ->
                target.outputStream().use { output -> input.copyTo(output) }
            }
        } else {
            target.mkdirs()
            for (name in entries) {
                copyAssetTree(ctx, "$assetPath/$name", File(target, name))
            }
        }
    }

    private fun loadStockVoices() {
        val jsonFile = File(voicesDir, "voices.json")
        if (!jsonFile.isFile) return
        val map = LinkedHashMap<String, MutableList<VoiceSpec>>()
        runCatching {
            val root = JSONObject(jsonFile.readText())
            val keys = root.keys()
            while (keys.hasNext()) {
                val voiceName = keys.next()
                val obj = root.optJSONObject(voiceName) ?: continue
                val lang = obj.optString("language", "").lowercase()
                val transcript = obj.optString("transcript", "")
                val mtv = File(voicesDir, "$voiceName.mtv")
                if (lang.isNotEmpty() && transcript.isNotEmpty() && mtv.isFile) {
                    map.getOrPut(lang) { ArrayList() }.add(
                        VoiceSpec(
                            mtvPath = mtv.absolutePath,
                            transcript = transcript,
                            language = lang,
                        )
                    )
                }
            }
        }
        stockVoicesByLang = map
    }

    fun isModelInstalled(): Boolean =
        resolveModelFile(BACKBONE_FILE) != null && resolveModelFile(DECODER_FILE) != null

    fun isLoaded(): Boolean = warmedUp

    fun isEncoderInstalled(): Boolean = resolveModelFile(ENCODER_FILE) != null

    fun isAvailableForLanguage(lang: String): Boolean {
        val iso = lang.lowercase().substringBefore('-').substringBefore('_')
        if (iso !in SUPPORTED_LANGUAGES) return false
        if (iso == "ja") {
            val jaDic = File(modelsDir, "japanese/sys.dic").takeIf { it.isFile }
                ?: File(neuttsDir, "japanese/sys.dic").takeIf { it.isFile }
            if (jaDic == null) return false
        }
        if (!isModelInstalled()) return false
        if (!LibreTransNative.neuttsIsRuntimeAvailable(libDir)) return false
        ensureAssetsReady()
        return dataDir.isDirectory && stockVoicesByLang.isNotEmpty()
    }

    fun warmUp(nThreads: Int = 4): Boolean {
        if (warmedUp) return true
        val backbone = resolveModelFile(BACKBONE_FILE) ?: return false
        val decoder = resolveModelFile(DECODER_FILE) ?: return false
        if (!LibreTransNative.neuttsIsRuntimeAvailable(libDir)) return false
        ensureAssetsReady()
        if (!dataDir.isDirectory) return false
        LibreTransNative.prefaultFileParallel(backbone.absolutePath, 4)
        LibreTransNative.prefaultFileParallel(decoder.absolutePath, 4)
        val res = LibreTransNative.neuttsWarmUp(
            libDir = libDir,
            backbonePath = backbone.absolutePath,
            decoderPath = decoder.absolutePath,
            dataDir = dataDir.absolutePath,
            nThreads = nThreads,
        )
        val obj = runCatching { JSONObject(res) }.getOrNull()
        val ok = obj != null && obj.optBoolean("ok", false)
        if (ok) {
            warmedUp = true
            Log.i(
                TAG,
                "NeuTTS Mini 1 v${obj.optString("version", "?")} ready in ${obj.optLong("elapsed_ms", 0L)}ms (threads=$nThreads, encoder=${isEncoderInstalled()})",
            )
        } else {
            Log.w(TAG, "NeuTTS warmUp failed: $res")
        }
        return ok
    }

    fun hasClonedVoice(speakerId: Int): Boolean = clonedVoicesBySpeaker.containsKey(speakerId)

    fun enrollSpeakerVoice(
        speakerId: Int,
        pcm16k: FloatArray,
        transcript: String,
        sourceLang: String,
        nThreads: Int = 0,
        forceUpgrade: Boolean = false,
    ): Boolean {
        if (speakerId < 0 || pcm16k.size < 40_000 || transcript.isBlank()) return false
        val iso = sourceLang.lowercase().substringBefore('-').substringBefore('_')
        if (iso !in SUPPORTED_LANGUAGES) return false
        if (!forceUpgrade && clonedVoicesBySpeaker.containsKey(speakerId)) return true
        val backbone = resolveModelFile(BACKBONE_FILE) ?: return false
        val decoder = resolveModelFile(DECODER_FILE) ?: return false
        val encoder = resolveModelFile(ENCODER_FILE) ?: return false
        if (!enrollingSpeakers.add(speakerId)) return false
        val startGlobalGen = voiceGeneration.get()
        val startSpeakerGen = speakerGenerations[speakerId] ?: 0L
        try {
            ensureAssetsReady()
            if (!dataDir.isDirectory) return false
            clonedDir.mkdirs()
            val maxSamples = 128_000
            val rawSlice = if (pcm16k.size > maxSamples) pcm16k.copyOfRange(0, maxSamples) else pcm16k
            var sumSq = 0.0
            for (v in rawSlice) sumSq += (v * v).toDouble()
            val rms = kotlin.math.sqrt(sumSq / rawSlice.size.coerceAtLeast(1)).toFloat()
            val clipped = if (rms.isFinite() && rms > 1e-4f) {
                val gain = (0.12f / rms).coerceIn(0.35f, 5.0f)
                FloatArray(rawSlice.size) { i -> (rawSlice[i] * gain).coerceIn(-0.95f, 0.95f) }
            } else {
                rawSlice
            }
            val outMtv = File(clonedDir, "spk_$speakerId.mtv")
            val tmpMtv = File(clonedDir, "spk_${speakerId}_${System.nanoTime()}.mtv.tmp")
            val raw = LibreTransNative.neuttsCreateVoice(
                libDir = libDir,
                backbonePath = backbone.absolutePath,
                decoderPath = decoder.absolutePath,
                dataDir = dataDir.absolutePath,
                encoderPath = encoder.absolutePath,
                samples = clipped,
                sampleRate = 16_000,
                transcript = transcript.trim(),
                language = iso,
                outMtvPath = tmpMtv.absolutePath,
                nThreads = if (warmedUp) 0 else nThreads,
            )
            val obj = runCatching { JSONObject(raw) }.getOrNull()
            if (obj?.optBoolean("ok", false) == true && tmpMtv.isFile) {
                if (voiceGeneration.get() != startGlobalGen ||
                    (speakerGenerations[speakerId] ?: 0L) != startSpeakerGen
                ) {
                    runCatching { tmpMtv.delete() }
                    return false
                }
                if (outMtv.exists()) runCatching { outMtv.delete() }
                if (!tmpMtv.renameTo(outMtv)) {
                    runCatching { tmpMtv.copyTo(outMtv, overwrite = true) }
                    runCatching { tmpMtv.delete() }
                }
                if (!outMtv.isFile) return false
                clonedVoicesBySpeaker[speakerId] = VoiceSpec(
                    mtvPath = outMtv.absolutePath,
                    transcript = transcript.trim(),
                    language = iso,
                )
                Log.i(
                    TAG,
                    "On-device cloned voice for Speaker ${speakerId + 1} ($iso, upgrade=$forceUpgrade) in ${obj.optLong("elapsed_ms", 0L)}ms (warnings=${obj.optInt("warnings", 0)})",
                )
                return true
            }
            runCatching { tmpMtv.delete() }
            Log.w(TAG, "On-device voice clone failed for Speaker ${speakerId + 1}: $raw")
            return false
        } finally {
            enrollingSpeakers.remove(speakerId)
        }
    }

    fun forgetSpeakerVoice(speakerId: Int) {
        speakerGenerations.compute(speakerId) { _, prev -> (prev ?: 0L) + 1L }
        clonedVoicesBySpeaker.remove(speakerId)?.let { runCatching { File(it.mtvPath).delete() } }
    }

    fun clearClonedVoices() {
        voiceGeneration.incrementAndGet()
        speakerGenerations.clear()
        clonedVoicesBySpeaker.values.forEach { runCatching { File(it.mtvPath).delete() } }
        clonedVoicesBySpeaker.clear()
    }

    private fun selectVoice(targetLang: String, voiceSlot: Int, speakerId: Int?): Pair<VoiceSpec?, Boolean> {
        val iso = targetLang.lowercase().substringBefore('-').substringBefore('_')
        if (speakerId != null && speakerId >= 0) {
            clonedVoicesBySpeaker[speakerId]?.let { cloned ->
                return cloned to true
            }
        }
        val list = stockVoicesByLang[iso]?.takeIf { it.isNotEmpty() }
            ?: stockVoicesByLang["en"]?.takeIf { it.isNotEmpty() }
            ?: stockVoicesByLang.values.firstOrNull()
            ?: return null to false
        val idx = ((voiceSlot % list.size) + list.size) % list.size
        return list[idx] to false
    }

    fun synthesizeStreaming(
        text: String,
        targetLang: String,
        voiceSlot: Int = 0,
        speakerId: Int? = null,
        sentenceIndex: Int = 0,
        wordIndexOffset: Int = 0,
        audioTimeOffsetMs: Long = 0L,
        audioSampleOffset: Int = 0,
        numThreads: Int = 0,
        onPcm24kChunk: (FloatArray, Boolean) -> Unit,
        onWordSpansLive: (List<WordAudioSpan>) -> Unit = {},
        isCancelled: () -> Boolean = { false },
    ): NeuTtsStreamResult {
        val backbone = resolveModelFile(BACKBONE_FILE)
            ?: return NeuTtsStreamResult(ok = false, error = "NeuTTS backbone missing")
        val decoder = resolveModelFile(DECODER_FILE)
            ?: return NeuTtsStreamResult(ok = false, error = "NeuTTS decoder missing")
        ensureAssetsReady()
        if (!dataDir.isDirectory) {
            return NeuTtsStreamResult(ok = false, error = "NeuTTS data_dir missing")
        }
        val iso = targetLang.lowercase().substringBefore('-').substringBefore('_')
        val (voice, usedCloned) = selectVoice(iso, voiceSlot, speakerId)
        if (voice == null) {
            return NeuTtsStreamResult(ok = false, error = "No NeuTTS voice available for $iso")
        }

        val liveSpans = ArrayList<WordAudioSpan>()
        val cb = object : NeuTtsStreamCallback {
            override fun onAudioChunk(pcm24k: FloatArray, isFirst: Boolean): Boolean {
                if (isCancelled()) return false
                onPcm24kChunk(pcm24k, isFirst)
                return !isCancelled()
            }

            override fun onWordTiming(index: Int, word: String, startMs: Long, endMs: Long) {
                if (isCancelled() || word.isBlank()) return
                val clampedEndMs = endMs.coerceAtLeast(startMs + 20L)
                val absStartMs = audioTimeOffsetMs + startMs
                val absEndMs = audioTimeOffsetMs + clampedEndMs
                val absStartSample = audioSampleOffset + ((startMs * 24_000L) / 1000L).toInt()
                val absEndSample = audioSampleOffset + ((clampedEndMs * 24_000L) / 1000L).toInt()
                liveSpans.add(
                    WordAudioSpan(
                        word = word,
                        sentenceIndex = sentenceIndex,
                        wordIndex = wordIndexOffset + liveSpans.size,
                        startMs = absStartMs,
                        endMs = absEndMs,
                        startSample = absStartSample,
                        endSample = absEndSample,
                    )
                )
                onWordSpansLive(liveSpans.toList())
            }
        }

        val raw = LibreTransNative.neuttsSynthesizeStream(
            libDir = libDir,
            backbonePath = backbone.absolutePath,
            decoderPath = decoder.absolutePath,
            dataDir = dataDir.absolutePath,
            voicePath = voice.mtvPath,
            voiceTranscript = voice.transcript,
            voiceLanguage = voice.language,
            text = text,
            language = iso,
            seed = 42L + (voiceSlot.toLong() and 0xFFL),
            nThreads = if (warmedUp) 0 else numThreads,
            callback = cb,
        )
        val obj = runCatching { JSONObject(raw) }.getOrNull()
            ?: return NeuTtsStreamResult(ok = false, error = "Invalid NeuTTS response")
        if (!obj.optBoolean("ok", false)) {
            return NeuTtsStreamResult(
                ok = false,
                error = obj.optString("error", "NeuTTS synthesis failed"),
            )
        }
        val totalSamples = obj.optInt("total_samples", 0)
        val totalAudioMs = (totalSamples * 1000L) / 24_000L
        val firstChunkMs = obj.optLong("first_chunk_ms", 0L)
        val totalMs = obj.optLong("total_ms", 0L)
        Log.i(
            TAG,
            "NeuTTS Mini 1 ($iso, cloned=$usedCloned, sent=$sentenceIndex) TTFA=${firstChunkMs}ms total=${totalMs}ms: ${totalSamples} samples @ 24kHz (${liveSpans.size} native words)",
        )
        return NeuTtsStreamResult(
            ok = true,
            wordSpans = liveSpans,
            totalSamples = totalSamples,
            totalAudioMs = totalAudioMs,
            firstChunkMs = firstChunkMs,
            totalMs = totalMs,
            usedClonedVoice = usedCloned,
        )
    }

    fun synthesizeText24k(
        text: String,
        targetLang: String,
        voiceSlot: Int = 0,
        speakerId: Int? = null,
        numThreads: Int = 0,
    ): FloatArray? {
        if (text.isBlank() || !isAvailableForLanguage(targetLang)) return null
        val chunks = ArrayList<FloatArray>()
        var total = 0
        val res = synthesizeStreaming(
            text = text,
            targetLang = targetLang,
            voiceSlot = voiceSlot,
            speakerId = speakerId,
            numThreads = numThreads,
            onPcm24kChunk = { chunk, _ ->
                chunks.add(chunk)
                total += chunk.size
            },
        )
        if (!res.ok || total <= 0) return null
        val out = FloatArray(total)
        var pos = 0
        for (c in chunks) {
            System.arraycopy(c, 0, out, pos, c.size)
            pos += c.size
        }
        return out
    }

    override fun close() {
        warmedUp = false
        LibreTransNative.neuttsClose()
    }
}
