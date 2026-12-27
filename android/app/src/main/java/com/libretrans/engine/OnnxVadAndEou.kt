package com.libretrans.engine

import android.content.Context
import android.util.Log
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.io.File
import java.io.FileOutputStream
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class VadResult(
    val speechSamples: FloatArray,
    val maxProb: Float,
    val speechDetected: Boolean,
    val elapsedMs: Long,
    val usedOnnx: Boolean,
    val activeSpeechMs: Long = (speechSamples.size * 1000L) / 16_000L,
)

class OnnxVadAndEou(
    private val modelsDir: File,
    private val appContext: Context? = null,
) : AutoCloseable {
    @Volatile
    private var sileroVad: Vad? = null

    @Volatile
    private var batchSileroVad: Vad? = null

    private val streamLock = Any()
    private val batchLock = Any()
    private val assetExtractLock = Any()

    private fun buildVadConfig(sileroFile: File): VadModelConfig = VadModelConfig(
        sileroVadModelConfig = SileroVadModelConfig(
            model = sileroFile.absolutePath,
            threshold = 0.38f,
            minSilenceDuration = 0.25f,
            minSpeechDuration = 0.08f,
            windowSize = 512,
            maxSpeechDuration = 20.0f,
        ),
        sampleRate = 16_000,
        numThreads = 1,
        provider = "cpu",
    )

    private fun resolveSileroFile(): File? {
        val sileroFile = File(modelsDir, "silero_vad.onnx")
        if (sileroFile.exists() && sileroFile.length() > 100_000L) return sileroFile
        synchronized(assetExtractLock) {
            if (sileroFile.exists() && sileroFile.length() > 100_000L) return sileroFile
            appContext?.let { ctx ->
                runCatching {
                    modelsDir.mkdirs()
                    val tmpFile = File(modelsDir, "silero_vad.onnx.tmp")
                    ctx.assets.open("models/silero_vad.onnx").use { inp ->
                        FileOutputStream(tmpFile).use { out -> inp.copyTo(out) }
                    }
                    if (tmpFile.length() > 100_000L) {
                        if (!tmpFile.renameTo(sileroFile)) {
                            tmpFile.copyTo(sileroFile, overwrite = true)
                            tmpFile.delete()
                        }
                    } else {
                        tmpFile.delete()
                    }
                }
            }
            return sileroFile.takeIf { it.exists() && it.length() > 100_000L }
        }
    }

    fun ensureLoaded() {
        if (sileroVad != null) return
        val sileroFile = resolveSileroFile() ?: return
        synchronized(streamLock) {
            if (sileroVad == null) {
                runCatching {
                    sileroVad = Vad(assetManager = null, config = buildVadConfig(sileroFile))
                    Log.i("LibreTransAudio", "Silero VAD v6 ONNX loaded via sherpa-onnx C++ runtime (streaming)")
                }.onFailure { err ->
                    Log.w("LibreTransAudio", "Silero VAD streaming load failed: ${err.message}")
                }
            }
        }
    }

    private fun ensureBatchLoadedLocked(): Vad? {
        batchSileroVad?.let { return it }
        val sileroFile = resolveSileroFile() ?: return null
        return runCatching {
            Vad(assetManager = null, config = buildVadConfig(sileroFile)).also {
                batchSileroVad = it
                Log.i("LibreTransAudio", "Silero VAD v6 ONNX loaded lazily (batch)")
            }
        }.onFailure { err ->
            Log.w("LibreTransAudio", "Silero VAD batch load failed: ${err.message}")
        }.getOrNull()
    }

    fun isSileroLoaded(): Boolean = sileroVad != null

    fun resetStreamingState() {
        synchronized(streamLock) {
            runCatching { sileroVad?.reset() }
        }
    }

    fun scoreFrame512(frame512: FloatArray): Float {
        synchronized(streamLock) {
            val vad = sileroVad
            if (vad != null && frame512.size == 512) {
                return runCatching {
                    vad.acceptWaveform(frame512)
                    val speaking = vad.isSpeechDetected()
                    while (!vad.empty()) {
                        vad.pop()
                    }
                    if (speaking) 0.92f else 0.05f
                }.getOrElse { err ->
                    Log.w("LibreTransAudio", "Silero VAD frame error: ${err.message}")
                    energyVadProb(frame512)
                }
            }
            return energyVadProb(frame512)
        }
    }

    fun detectSpeech(audio16k: FloatArray, threshold: Float = 0.40f): VadResult {
        synchronized(batchLock) {
            val t0 = System.nanoTime()
            val vad = ensureBatchLoadedLocked()
            val usedOnnx = vad != null
            runCatching { vad?.reset() }
            val win = 512
            val nWins = (audio16k.size + win - 1) / win
            if (nWins == 0) {
                return VadResult(FloatArray(0), 0f, false, 0L, usedOnnx)
            }
            val chunk = FloatArray(win)
            var maxP = 0f
            var firstActive = -1
            var lastActive = -1

            for (i in 0 until nWins) {
                val start = i * win
                val len = min(win, audio16k.size - start)
                System.arraycopy(audio16k, start, chunk, 0, len)
                if (len < win) chunk.fill(0f, len, win)
                val p = if (vad != null) {
                    runCatching {
                        vad.acceptWaveform(chunk)
                        val sp = vad.isSpeechDetected()
                        while (!vad.empty()) vad.pop()
                        if (sp) 0.92f else 0.05f
                    }.getOrElse { energyVadProb(chunk) }
                } else {
                    energyVadProb(chunk)
                }
                if (p > maxP) maxP = p
                if (p >= threshold) {
                    if (firstActive == -1) firstActive = i
                    lastActive = i
                }
            }

            if (vad != null) {
                runCatching {
                    vad.flush()
                    var hadFlushed = false
                    while (!vad.empty()) {
                        vad.pop()
                        hadFlushed = true
                    }
                    if (hadFlushed) {
                        if (maxP < 0.92f) maxP = 0.92f
                        if (firstActive == -1) firstActive = (nWins - 1).coerceAtLeast(0)
                        lastActive = (nWins - 1).coerceAtLeast(lastActive)
                    }
                }
            }

            val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
            runCatching { vad?.reset() }
            if (firstActive == -1) {
                return VadResult(FloatArray(0), maxP, false, elapsedMs, usedOnnx)
            }
            val padWins = 10
            val s0 = max(0, (firstActive - padWins) * win)
            val s1 = min(audio16k.size, (lastActive + 1 + padWins) * win)
            val activeMs = ((lastActive - firstActive + 1).coerceAtLeast(0) * win * 1000L) / 16_000L
            return VadResult(
                speechSamples = audio16k.copyOfRange(s0, s1),
                maxProb = maxP,
                speechDetected = true,
                elapsedMs = elapsedMs,
                usedOnnx = usedOnnx,
                activeSpeechMs = activeMs,
            )
        }
    }

    fun scoreSmartTurnAudioEou(speech16k: FloatArray, length: Int = speech16k.size): Float {
        val n = length.coerceIn(0, speech16k.size)
        if (n < 3200) return 0.35f
        val tailLen = (n / 6).coerceAtLeast(1600).coerceAtMost(n)
        val bodyRms = rmsOf(speech16k, 0, n - tailLen)
        val tailRms = rmsOf(speech16k, n - tailLen, n)
        if (bodyRms < 0.002f) return 0.25f
        val ratio = (tailRms / bodyRms).coerceIn(0f, 2f)
        return (1f - 0.45f * ratio).coerceIn(0.15f, 0.96f)
    }

    private fun energyVadProb(frame: FloatArray): Float {
        if (frame.isEmpty()) return 0f
        var sumSq = 0.0
        var zeroCrossings = 0
        for (i in frame.indices) {
            val s = frame[i]
            sumSq += (s * s).toDouble()
            if (i > 0 && ((frame[i - 1] >= 0f) != (s >= 0f))) {
                zeroCrossings++
            }
        }
        val rms = sqrt(sumSq / frame.size).toFloat()
        if (rms < 0.0012f) return 0f
        val zcr = zeroCrossings.toFloat() / frame.size
        val speechPenalty = if (zcr > 0.48f) 0.55f else 1.0f
        return (rms * 36f * speechPenalty).coerceIn(0f, 1f)
    }

    private fun rmsOf(a: FloatArray, start: Int, end: Int): Float {
        if (end <= start) return 0f
        var acc = 0.0
        for (i in start until end) {
            val v = a[i].toDouble()
            acc += v * v
        }
        return sqrt(acc / (end - start)).toFloat()
    }

    override fun close() {
        synchronized(streamLock) {
            runCatching { sileroVad?.release() }
            sileroVad = null
        }
        synchronized(batchLock) {
            runCatching { batchSileroVad?.release() }
            batchSileroVad = null
        }
    }
}
