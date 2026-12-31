package com.libretrans.engine

import android.util.Log
import com.libretrans.audio.OpusAudioEncoder
import com.libretrans.audio.WavCodec
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.RuntimeMode
import com.libretrans.nativecore.LibreTransNative
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.Callback
import okhttp3.ConnectionPool
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.sqrt

data class SeparationResult(
    val stems16k: List<FloatArray>,
    val engineName: String,
    val elapsedMs: Long,
    val speakerHintIds: List<Int?> = List(stems16k.size) { null },
)

data class SeparationCapabilities(
    val tigerAvailable: Boolean,
    val tseAvailable: Boolean,
    val tigerPath: String?,
    val tsePath: String?,
)

class SpeechSeparationEngine(
    private val modelsDir: File,
    baseClient: OkHttpClient? = null,
) {
    private val httpClient: OkHttpClient = (
        baseClient?.newBuilder() ?: OkHttpClient.Builder()
            .connectionPool(ConnectionPool(4, 5, TimeUnit.MINUTES))
            .connectTimeout(2500, TimeUnit.MILLISECONDS)
            .writeTimeout(6_000, TimeUnit.MILLISECONDS)
        )
        .readTimeout(25, TimeUnit.SECONDS)
        .build()

    private val unavailableHostsUntilMs = ConcurrentHashMap<String, Long>()
    private val rawPcmUnsupportedUntilMs = ConcurrentHashMap<String, Long>()

    @Volatile
    private var cachedTigerModel: File? = null

    @Volatile
    private var cachedTseModel: File? = null

    companion object {
        private const val NEGATIVE_CACHE_MS = 60_000L
        private const val TRANSPORT_NEGATIVE_CACHE_MS = 15_000L
        private const val RAW_PCM_FALLBACK_TTL_MS = 300_000L
        private const val MAX_TSE_REF_SAMPLES = 48_000

        private fun JSONObject.optNonNullString(key: String): String =
            if (isNull(key)) "" else optString(key, "")
    }

    fun invalidateModelCache() {
        cachedTigerModel = null
        cachedTseModel = null
    }

    fun resolveTigerModel(): File? {
        cachedTigerModel?.takeIf { it.exists() && it.length() > 100_000L }?.let { return it }
        val resolved = listOf(
            "separation/tiger_small_16k_opt.onnx",
            "separation/tiger-speech-small/tiger_small_16k_opt.onnx",
            "separation/tiger_ss_16k.onnx",
            "separation/tiger-speech/tiger_ss_16k.onnx",
            "tiger_small_16k_opt.onnx",
            "tiger_ss_16k.onnx",
        ).map { File(modelsDir, it) }.firstOrNull { it.exists() && it.length() > 100_000L }
        if (resolved != null) cachedTigerModel = resolved
        return resolved
    }

    fun resolveTseModel(): File? {
        cachedTseModel?.takeIf { it.exists() && it.length() > 1_000_000L }?.let { return it }
        val resolved = listOf(
            "separation/wesep_tse_full_int8.onnx",
            "separation/wesep-bsrnn-ecapa-onnx/wesep_tse_full_int8.onnx",
            "separation/wesep_bsrnn_ecapa_tse.onnx",
            "separation/wesep-bsrnn-ecapa-onnx/model.onnx",
            "wesep_tse_full_int8.onnx",
            "wesep_bsrnn_ecapa_tse.onnx",
        ).map { File(modelsDir, it) }.firstOrNull { it.exists() && it.length() > 1_000_000L }
        if (resolved != null) cachedTseModel = resolved
        return resolved
    }

    fun capabilities(): SeparationCapabilities {
        val tiger = resolveTigerModel()
        val tse = resolveTseModel()
        return SeparationCapabilities(
            tigerAvailable = tiger != null,
            tseAvailable = tse != null,
            tigerPath = tiger?.absolutePath,
            tsePath = tse?.absolutePath,
        )
    }

    private fun rmsOf(samples: FloatArray): Float {
        if (samples.isEmpty()) return 0f
        var acc = 0.0
        for (v in samples) acc += (v * v).toDouble()
        return sqrt(acc / samples.size).toFloat()
    }

    private fun sanitizeHeaderValue(raw: String): String =
        raw.trim().replace("\r", "").replace("\n", "")

    private fun Request.Builder.withAuth(apiKey: String): Request.Builder {
        val cleanKey = sanitizeHeaderValue(apiKey)
        if (cleanKey.isNotEmpty()) {
            header("Authorization", "Bearer $cleanKey")
        }
        return this
    }

    private fun separatorCandidates(settings: InterpreterSettings): List<String> {
        val base = OnlineSpeachesEngine.normalizeServerUrl(settings.serverUrl)
        return if (base.isNotEmpty()) listOf(base) else emptyList()
    }

    private suspend fun <T> executeCancellable(req: Request, block: (Response) -> T): T {
        if (!currentCoroutineContext().isActive) {
            throw CancellationException("Separation request cancelled")
        }
        val call = httpClient.newCall(req)
        val resumed = AtomicBoolean(false)
        val pendingResponse = AtomicReference<Response?>(null)
        val response = suspendCancellableCoroutine<Response> { cont ->
            cont.invokeOnCancellation {
                runCatching { call.cancel() }
                pendingResponse.getAndSet(null)?.let { runCatching { it.close() } }
            }
            call.enqueue(object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    if (resumed.compareAndSet(false, true) && cont.isActive) {
                        cont.resumeWithException(e)
                    }
                }

                override fun onResponse(call: Call, response: Response) {
                    if (resumed.compareAndSet(false, true) && cont.isActive) {
                        pendingResponse.set(response)
                        cont.resume(response)
                        if (cont.isCancelled) {
                            pendingResponse.getAndSet(null)?.let { runCatching { it.close() } }
                        }
                    } else {
                        runCatching { response.close() }
                    }
                }
            })
        }
        val ownedResponse = pendingResponse.getAndSet(null) ?: response
        val cancelHandle = currentCoroutineContext()[Job]?.invokeOnCompletion { cause ->
            if (cause != null) runCatching { call.cancel() }
        }
        try {
            return ownedResponse.use { resp -> block(resp) }
        } finally {
            cancelHandle?.dispose()
        }
    }

    private fun decodeBinaryLsep(
        bytes: ByteArray,
        t0: Long,
        base: String,
        modelHeader: String?,
        providerHeader: String?,
    ): SeparationResult? {
        if (bytes.size < 16) return null
        if (bytes[0] != 'L'.code.toByte() ||
            bytes[1] != 'S'.code.toByte() ||
            bytes[2] != 'E'.code.toByte() ||
            bytes[3] != 'P'.code.toByte()
        ) {
            return null
        }
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val sr = bb.getInt(4)
        val numStems = bb.getInt(8)
        val numSamples = bb.getInt(12)
        if (sr !in 8_000..96_000 || numStems !in 1..16 || numSamples <= 0) return null
        val requiredBytes = 16L + numStems.toLong() * numSamples.toLong() * 2L
        if (bytes.size.toLong() < requiredBytes) return null

        val stems = ArrayList<FloatArray>(numStems)
        var offset = 16
        for (s in 0 until numStems) {
            val raw = FloatArray(numSamples)
            for (i in 0 until numSamples) {
                raw[i] = bb.getShort(offset) / 32768f
                offset += 2
            }
            val pcm = if (sr == 16_000) raw else WavCodec.resampleLinear(raw, sr, 16_000)
            if (rmsOf(pcm) >= 0.004f) {
                stems.add(pcm)
            }
        }
        if (stems.size < 2) return null
        val elapsed = (System.nanoTime() - t0) / 1_000_000L
        val model = modelHeader?.takeIf { it.isNotBlank() } ?: "MossFormer2_SS_16K"
        val providerLabel = if (providerHeader.equals("cpu", ignoreCase = true)) "Server CPU" else "GPU"
        Log.i(
            "LibreTransSep",
            "$providerLabel $model separated ${stems.size} overlapping stems (LSEP binary) via $base in ${elapsed}ms",
        )
        return SeparationResult(
            stems16k = stems,
            engineName = "$model ($providerLabel)",
            elapsedMs = elapsed,
        )
    }

    private fun decodeJsonStems(raw: String, t0: Long, base: String): SeparationResult? {
        val obj = JSONObject(raw)
        val arr = obj.optJSONArray("stems") ?: return null
        val stems = mutableListOf<FloatArray>()
        for (i in 0 until arr.length()) {
            val item = arr.optJSONObject(i) ?: continue
            val b64 = item.optNonNullString("wav_b64")
            if (b64.isBlank()) continue
            val decodedBytes = runCatching { Base64.getDecoder().decode(b64) }.getOrNull() ?: continue
            val decoded = WavCodec.decodeWav(decodedBytes)
            val pcm = if (decoded.sampleRate == 16_000) {
                decoded.samples
            } else {
                WavCodec.resampleLinear(decoded.samples, decoded.sampleRate, 16_000)
            }
            if (rmsOf(pcm) >= 0.004f) {
                stems.add(pcm)
            }
        }
        if (stems.size < 2) return null
        val elapsed = (System.nanoTime() - t0) / 1_000_000L
        val model = obj.optNonNullString("model").ifBlank { "MossFormer2_SS_16K" }
        val providerLabel = if (obj.optNonNullString("provider").equals("cpu", ignoreCase = true)) "Server CPU" else "GPU"
        Log.i(
            "LibreTransSep",
            "$providerLabel $model separated ${stems.size} overlapping stems (JSON) via $base in ${elapsed}ms",
        )
        return SeparationResult(
            stems16k = stems,
            engineName = "$model ($providerLabel)",
            elapsedMs = elapsed,
        )
    }

    private fun parseSeparationResponse(resp: Response, t0: Long, base: String): SeparationResult? {
        val bodyBytes = resp.body?.bytes() ?: return null
        if (bodyBytes.isEmpty()) return null
        val contentType = resp.header("Content-Type").orEmpty()
        val isLsepMagic = bodyBytes.size >= 4 &&
            bodyBytes[0] == 'L'.code.toByte() &&
            bodyBytes[1] == 'S'.code.toByte() &&
            bodyBytes[2] == 'E'.code.toByte() &&
            bodyBytes[3] == 'P'.code.toByte()
        if (isLsepMagic || contentType.contains("application/octet-stream", ignoreCase = true)) {
            return decodeBinaryLsep(
                bodyBytes,
                t0,
                base,
                resp.header("X-Separation-Model"),
                resp.header("X-Separation-Provider"),
            )
        }
        return decodeJsonStems(String(bodyBytes, Charsets.UTF_8), t0, base)
    }

    private fun normalizeMixtureForServer(mixture16k: FloatArray): FloatArray {
        val rms = rmsOf(mixture16k)
        if (!rms.isFinite() || rms <= 1e-4f) return mixture16k
        val gain = (0.08f / rms).coerceIn(0.25f, 4.0f)
        if (gain in 0.85f..1.15f) return mixture16k
        return FloatArray(mixture16k.size) { i ->
            val v = mixture16k[i]
            if (v.isFinite()) (v * gain).coerceIn(-0.90f, 0.90f) else 0f
        }
    }

    suspend fun separateOnlineMossFormer2(
        mixture16k: FloatArray,
        settings: InterpreterSettings,
        preferJson: Boolean = false,
    ): SeparationResult? = withContext(Dispatchers.IO) {
        if (mixture16k.size < 1600) return@withContext null
        val t0 = System.nanoTime()
        val prepared = normalizeMixtureForServer(mixture16k)
        val encodedUpload = OpusAudioEncoder.encodeForUpload(
            pcm = prepared,
            sampleRate = 16_000,
            bitrateBps = OpusAudioEncoder.HIGH_FIDELITY_SPEECH_BITRATE_BPS,
        )
        var cachedRawPcmBytes: ByteArray? = null
        val acceptHeader = if (preferJson) "application/json" else "application/octet-stream, application/json"

        for (base in separatorCandidates(settings)) {
            val nowMs = System.currentTimeMillis()
            val blockedUntil = unavailableHostsUntilMs[base] ?: 0L
            if (nowMs < blockedUntil) continue

            val tryRawBody = nowMs >= (rawPcmUnsupportedUntilMs[base] ?: 0L)
            if (tryRawBody) {
                val (rawBytes, rawContentType) = if (encodedUpload.isOpus) {
                    encodedUpload.bytes to encodedUpload.contentType
                } else {
                    val pcmBytes = cachedRawPcmBytes ?: WavCodec.floatToPcm16LeBytes(prepared).also {
                        cachedRawPcmBytes = it
                    }
                    pcmBytes to "audio/pcm"
                }
                var fallbackToMultipart = false
                val parsed = try {
                    val reqBuilder = Request.Builder()
                        .url("$base/v1/audio/separate")
                        .header("Accept", acceptHeader)
                        .withAuth(settings.apiKey)
                    if (!encodedUpload.isOpus) {
                        reqBuilder.header("X-Sample-Rate", "16000")
                    }
                    val req = reqBuilder
                        .post(rawBytes.toRequestBody(rawContentType.toMediaType()))
                        .build()
                    executeCancellable(req) { resp ->
                        when {
                            resp.code == 404 || resp.code == 501 -> {
                                unavailableHostsUntilMs[base] = System.currentTimeMillis() + NEGATIVE_CACHE_MS
                                null
                            }
                            resp.code == 503 -> {
                                unavailableHostsUntilMs[base] = System.currentTimeMillis() + TRANSPORT_NEGATIVE_CACHE_MS
                                null
                            }
                            resp.code == 400 || resp.code == 415 || resp.code == 422 -> {
                                rawPcmUnsupportedUntilMs[base] = System.currentTimeMillis() + RAW_PCM_FALLBACK_TTL_MS
                                fallbackToMultipart = true
                                null
                            }
                            !resp.isSuccessful -> null
                            else -> parseSeparationResponse(resp, t0, base)
                        }
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (_: Exception) {
                    unavailableHostsUntilMs[base] = System.currentTimeMillis() + TRANSPORT_NEGATIVE_CACHE_MS
                    null
                }
                if (parsed != null) return@withContext parsed
                if (!fallbackToMultipart) continue
            }

            val body = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart(
                    "file",
                    "overlap.${encodedUpload.extension}",
                    encodedUpload.bytes.toRequestBody(encodedUpload.contentType.toMediaType()),
                )
                .build()
            val parsed = try {
                val req = Request.Builder()
                    .url("$base/v1/audio/separate")
                    .header("Accept", acceptHeader)
                    .withAuth(settings.apiKey)
                    .post(body)
                    .build()
                executeCancellable(req) { resp ->
                    when {
                        resp.code == 404 || resp.code == 501 -> {
                            unavailableHostsUntilMs[base] = System.currentTimeMillis() + NEGATIVE_CACHE_MS
                            null
                        }
                        resp.code == 503 -> {
                            unavailableHostsUntilMs[base] = System.currentTimeMillis() + TRANSPORT_NEGATIVE_CACHE_MS
                            null
                        }
                        !resp.isSuccessful -> null
                        else -> parseSeparationResponse(resp, t0, base)
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                unavailableHostsUntilMs[base] = System.currentTimeMillis() + TRANSPORT_NEGATIVE_CACHE_MS
                null
            }
            if (parsed != null) return@withContext parsed
        }
        null
    }

    suspend fun separateOfflineTiger(
        mixture16k: FloatArray,
        numThreads: Int = 4,
    ): SeparationResult? = withContext(Dispatchers.Default) {
        val modelFile = resolveTigerModel() ?: return@withContext null
        if (mixture16k.size < 1600) return@withContext null
        val t0 = System.nanoTime()
        val pair = LibreTransNative.separateTiger16k(
            modelPath = modelFile.absolutePath,
            mixture16k = mixture16k,
            numThreads = numThreads,
        ) ?: return@withContext null
        val stems = listOf(pair.first, pair.second).filter { rmsOf(it) >= 0.004f }
        if (stems.isEmpty()) return@withContext null
        val elapsed = (System.nanoTime() - t0) / 1_000_000L
        Log.i(
            "LibreTransSep",
            "Offline TIGER separated ${stems.size} stems (${mixture16k.size / 16}ms audio) in ${elapsed}ms",
        )
        SeparationResult(
            stems16k = stems,
            engineName = "TIGER (On-Device)",
            elapsedMs = elapsed,
        )
    }

    suspend fun extractTargetSpeakerOffline(
        mixture16k: FloatArray,
        reference16k: FloatArray,
        speakerIdHint: Int? = null,
        numThreads: Int = 4,
    ): SeparationResult? = withContext(Dispatchers.Default) {
        val modelFile = resolveTseModel() ?: return@withContext null
        if (mixture16k.size < 1600 || reference16k.size < 16_000) return@withContext null
        val t0 = System.nanoTime()
        val refClip = if (reference16k.size > MAX_TSE_REF_SAMPLES) {
            reference16k.copyOfRange(0, MAX_TSE_REF_SAMPLES)
        } else {
            reference16k
        }
        val extracted = LibreTransNative.extractTargetSpeaker16k(
            modelPath = modelFile.absolutePath,
            mixture16k = mixture16k,
            reference16k = refClip,
            numThreads = numThreads,
        ) ?: return@withContext null
        if (rmsOf(extracted) < 0.003f) return@withContext null
        val elapsed = (System.nanoTime() - t0) / 1_000_000L
        Log.i(
            "LibreTransSep",
            "Offline WeSep BSRNN TSE extracted speaker=${speakerIdHint ?: -1} (${mixture16k.size / 16}ms) in ${elapsed}ms",
        )
        SeparationResult(
            stems16k = listOf(extracted),
            engineName = "WeSep BSRNN TSE (On-Device)",
            elapsedMs = elapsed,
            speakerHintIds = listOf(speakerIdHint),
        )
    }

    suspend fun separateOverlappingSpeech(
        mixture16k: FloatArray,
        settings: InterpreterSettings,
        overlappingSpeakerCount: Int,
        speakerReferences: Map<Int, FloatArray>,
        focusedSpeakerId: Int?,
        numThreads: Int = 4,
        orderedSpeakerReferences: List<Pair<Int, FloatArray>>? = null,
    ): SeparationResult? {
        if (settings.runtimeMode == RuntimeMode.ONLINE_SPEACHES) {
            val online = separateOnlineMossFormer2(mixture16k, settings)
            if (online != null) return online
        }

        val orderedRefs: List<Pair<Int, FloatArray>> = orderedSpeakerReferences
            ?: speakerReferences.entries.map { it.key to it.value }

        val tseReady = resolveTseModel() != null
        val eligibleRefs = orderedRefs.filter { it.second.size >= 32_000 }
        val prioritizedRefs = if (focusedSpeakerId != null) {
            val focusedRef = eligibleRefs.firstOrNull { it.first == focusedSpeakerId }
                ?: speakerReferences[focusedSpeakerId]?.takeIf { it.size >= 32_000 }?.let { focusedSpeakerId to it }
            if (focusedRef != null) {
                listOf(focusedRef) + eligibleRefs.filter { it.first != focusedSpeakerId }
            } else {
                eligibleRefs
            }
        } else {
            eligibleRefs
        }

        if (tseReady && overlappingSpeakerCount >= 2 && prioritizedRefs.size >= 2) {
            val maxPasses = if (numThreads <= 2) 2 else overlappingSpeakerCount.coerceIn(2, 4)
            val targets = prioritizedRefs.take(maxPasses)
            if (targets.size >= 2) {
                val t0 = System.nanoTime()
                val stems = mutableListOf<FloatArray>()
                val hints = mutableListOf<Int?>()
                if (numThreads >= 3) {
                    val perPassThreads = (numThreads / 2).coerceAtLeast(2)
                    for (batch in targets.chunked(2)) {
                        val batchRes = coroutineScope {
                            batch.map { (spkId, ref) ->
                                async(Dispatchers.Default) {
                                    spkId to extractTargetSpeakerOffline(
                                        mixture16k = mixture16k,
                                        reference16k = ref,
                                        speakerIdHint = spkId,
                                        numThreads = perPassThreads,
                                    )
                                }
                            }.awaitAll()
                        }
                        for ((spkId, one) in batchRes) {
                            if (one != null && one.stems16k.isNotEmpty()) {
                                stems.add(one.stems16k.first())
                                hints.add(spkId)
                            }
                        }
                    }
                } else {
                    for ((spkId, ref) in targets) {
                        val one = extractTargetSpeakerOffline(
                            mixture16k = mixture16k,
                            reference16k = ref,
                            speakerIdHint = spkId,
                            numThreads = numThreads,
                        )
                        if (one != null && one.stems16k.isNotEmpty()) {
                            stems.add(one.stems16k.first())
                            hints.add(spkId)
                        }
                    }
                }
                if (stems.size >= 2) {
                    return SeparationResult(
                        stems16k = stems,
                        engineName = "WeSep BSRNN TSE INT8 x${stems.size} (On-Device)",
                        elapsedMs = (System.nanoTime() - t0) / 1_000_000L,
                        speakerHintIds = hints,
                    )
                }
            }
        }

        if (tseReady && focusedSpeakerId != null && prioritizedRefs.size == 1 && prioritizedRefs.first().first == focusedSpeakerId) {
            val tseRes = extractTargetSpeakerOffline(
                mixture16k = mixture16k,
                reference16k = prioritizedRefs.first().second,
                speakerIdHint = focusedSpeakerId,
                numThreads = numThreads,
            )
            if (tseRes != null) return tseRes
        }

        return separateOfflineTiger(mixture16k, numThreads = numThreads)
    }
}
