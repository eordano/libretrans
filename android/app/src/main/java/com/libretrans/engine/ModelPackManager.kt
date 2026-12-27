package com.libretrans.engine

import android.content.Context
import com.libretrans.domain.ModelPackDescriptor
import com.libretrans.domain.ModelPackState
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

class ModelPackManager(
    private val modelsDir: File,
    baseClient: OkHttpClient? = null,
    private val appContext: Context? = null,
) {
    private val httpClient: OkHttpClient = (
        baseClient?.newBuilder() ?: OkHttpClient.Builder()
        )
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(180, TimeUnit.SECONDS)
        .build()

    private val _packs = MutableStateFlow(defaultCatalog())
    val packs: StateFlow<List<ModelPackDescriptor>> = _packs.asStateFlow()

    init {
        modelsDir.mkdirs()
        refreshInstalledStates()
    }

    fun refreshInstalledStates() {
        _packs.value = _packs.value.map { pack ->
            val target = File(modelsDir, pack.fileName)
            val bundledAsset = BUNDLED_ASSET_PATHS[pack.id]
            when {
                target.exists() && target.length() > 1024L -> {
                    pack.copy(
                        state = ModelPackState.INSTALLED,
                        progress = 1f,
                        localPath = target.absolutePath,
                    )
                }
                bundledAsset != null -> {
                    val extracted = extractBundledAssetIfAvailable(bundledAsset, target)
                    when {
                        extracted != null -> pack.copy(
                            state = ModelPackState.INSTALLED,
                            progress = 1f,
                            localPath = extracted.absolutePath,
                        )
                        appContext == null -> pack.copy(
                            state = ModelPackState.INSTALLED,
                            progress = 1f,
                            localPath = "asset://$bundledAsset",
                        )
                        else -> pack.copy(
                            state = ModelPackState.NOT_INSTALLED,
                            progress = 0f,
                            localPath = null,
                        )
                    }
                }
                else -> {
                    pack.copy(
                        state = ModelPackState.NOT_INSTALLED,
                        progress = 0f,
                        localPath = null,
                    )
                }
            }
        }
    }

    private fun extractBundledAssetIfAvailable(assetPath: String, target: File): File? {
        val ctx = appContext ?: return null
        if (target.exists() && target.length() > 1024L) return target
        val parent = target.parentFile ?: modelsDir
        parent.mkdirs()
        val tmp = File(parent, "${target.name}.tmp")
        return runCatching {
            if (tmp.exists()) tmp.delete()
            ctx.assets.open(assetPath).use { input ->
                FileOutputStream(tmp).use { output ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        output.write(buf, 0, n)
                    }
                    output.flush()
                }
            }
            if (tmp.length() <= 1024L) {
                tmp.delete()
                return@runCatching null
            }
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            target.takeIf { it.exists() && it.length() > 1024L }
        }.onFailure {
            runCatching { tmp.delete() }
        }.getOrNull()
    }

    suspend fun downloadPack(packId: String, baseUrl: String): Result<File> = withContext(Dispatchers.IO) {
        val pack = _packs.value.firstOrNull { it.id == packId }
            ?: return@withContext Result.failure(IllegalArgumentException("Unknown pack $packId"))

        updatePack(packId) { it.copy(state = ModelPackState.DOWNLOADING, progress = 0.02f) }
        val url = "${baseUrl.trim().trimEnd('/')}/${pack.downloadRelativePath}"
        val finalFile = File(modelsDir, pack.fileName)
        val parentDir = finalFile.parentFile ?: modelsDir
        parentDir.mkdirs()
        val tempFile = File.createTempFile("dl_${pack.id}_", ".part", parentDir)

        return@withContext try {
            val req = Request.Builder().url(url).get().build()
            httpClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) {
                    throw IllegalStateException("HTTP ${resp.code} downloading ${pack.fileName}")
                }
                val body = resp.body ?: throw IllegalStateException("Empty body")
                val total = body.contentLength().coerceAtLeast(1L)
                var copied = 0L
                var lastEmitMs = System.currentTimeMillis()
                var lastEmitPct = 0.02f
                body.byteStream().use { input ->
                    FileOutputStream(tempFile).use { output ->
                        val buf = ByteArray(32 * 1024)
                        while (true) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            output.write(buf, 0, n)
                            copied += n
                            val pct = (copied.toFloat() / total.toFloat()).coerceIn(0.02f, 0.96f)
                            val nowMs = System.currentTimeMillis()
                            if (nowMs - lastEmitMs >= PROGRESS_THROTTLE_MS || pct - lastEmitPct >= PROGRESS_MIN_DELTA) {
                                lastEmitMs = nowMs
                                lastEmitPct = pct
                                updatePack(packId) { it.copy(progress = pct) }
                            }
                        }
                    }
                }
            }

            updatePack(packId) { it.copy(state = ModelPackState.VERIFYING, progress = 0.98f) }
            val sha = computeSha256Hex(tempFile)
            val prefixOk = pack.expectedSha256Prefix.isBlank() ||
                sha.startsWith(pack.expectedSha256Prefix, ignoreCase = true)
            if (!prefixOk) {
                tempFile.delete()
                updatePack(packId) { it.copy(state = ModelPackState.CHECKSUM_MISMATCH, progress = 0f) }
                return@withContext Result.failure(IllegalStateException("SHA-256 mismatch: $sha"))
            }

            if (finalFile.exists()) finalFile.delete()
            if (!tempFile.renameTo(finalFile)) {
                tempFile.copyTo(finalFile, overwrite = true)
                tempFile.delete()
            }
            updatePack(packId) {
                it.copy(
                    state = ModelPackState.INSTALLED,
                    progress = 1f,
                    localPath = finalFile.absolutePath,
                )
            }
            Result.success(finalFile)
        } catch (e: CancellationException) {
            tempFile.delete()
            updatePack(packId) { it.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f) }
            throw e
        } catch (e: Exception) {
            tempFile.delete()
            updatePack(packId) { it.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f) }
            Result.failure(e)
        }
    }

    suspend fun importFromFile(packId: String, sourceFile: File): Result<File> = withContext(Dispatchers.IO) {
        val pack = _packs.value.firstOrNull { it.id == packId }
            ?: return@withContext Result.failure(IllegalArgumentException("Unknown pack $packId"))
        if (!sourceFile.exists() || !sourceFile.canRead()) {
            return@withContext Result.failure(IllegalStateException("Cannot read ${sourceFile.absolutePath}"))
        }
        updatePack(packId) { it.copy(state = ModelPackState.VERIFYING, progress = 0.5f) }
        val dest = File(modelsDir, pack.fileName)
        val parentDir = dest.parentFile ?: modelsDir
        parentDir.mkdirs()
        val tempFile = File.createTempFile("imp_${pack.id}_", ".part", parentDir)
        return@withContext try {
            sourceFile.copyTo(tempFile, overwrite = true)
            val sha = computeSha256Hex(tempFile)
            val prefixOk = pack.expectedSha256Prefix.isBlank() ||
                sha.startsWith(pack.expectedSha256Prefix, ignoreCase = true)
            if (!prefixOk) {
                tempFile.delete()
                updatePack(packId) { it.copy(state = ModelPackState.CHECKSUM_MISMATCH, progress = 0f) }
                Result.failure(IllegalStateException("SHA-256 mismatch for imported file"))
            } else {
                if (dest.exists()) dest.delete()
                if (!tempFile.renameTo(dest)) {
                    tempFile.copyTo(dest, overwrite = true)
                    tempFile.delete()
                }
                updatePack(packId) {
                    it.copy(
                        state = ModelPackState.INSTALLED,
                        progress = 1f,
                        localPath = dest.absolutePath,
                    )
                }
                Result.success(dest)
            }
        } catch (e: CancellationException) {
            tempFile.delete()
            updatePack(packId) { it.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f) }
            throw e
        } catch (e: Exception) {
            tempFile.delete()
            updatePack(packId) { it.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f) }
            Result.failure(e)
        }
    }

    fun deletePack(packId: String) {
        val pack = _packs.value.firstOrNull { it.id == packId } ?: return
        File(modelsDir, pack.fileName).delete()
        val bundledAsset = BUNDLED_ASSET_PATHS[packId]
        if (bundledAsset != null) {
            updatePack(packId) {
                it.copy(
                    state = ModelPackState.INSTALLED,
                    progress = 1f,
                    localPath = "asset://$bundledAsset",
                )
            }
        } else {
            updatePack(packId) {
                it.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f, localPath = null)
            }
        }
    }

    private fun updatePack(id: String, transform: (ModelPackDescriptor) -> ModelPackDescriptor) {
        _packs.value = _packs.value.map { if (it.id == id) transform(it) else it }
    }

    companion object {
        private const val PROGRESS_THROTTLE_MS = 150L
        private const val PROGRESS_MIN_DELTA = 0.01f
        val BUNDLED_ASSET_PATHS: Map<String, String> = mapOf(
            "speaker_redimnet2_b3" to SherpaSpeakerEmbedding.BUNDLED_REDIMNET_ASSET_PATH,
        )

        fun computeSha256Hex(file: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { fis ->
                val buf = ByteArray(16 * 1024)
                while (true) {
                    val n = fis.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }

        fun defaultCatalog(): List<ModelPackDescriptor> = listOf(
            ModelPackDescriptor(
                id = "vad_eou_core",
                title = "Silero VAD v6 + Smart-Turn v3",
                subtitle = "16 kHz speech gate & audio-text turn-taking ONNX",
                fileName = "silero_vad.onnx",
                diskMb = 11,
                ramMb = 35,
                expectedSha256Prefix = "",
                downloadRelativePath = "silero_vad.onnx",
            ),
            ModelPackDescriptor(
                id = "parakeet_tdt_v3",
                title = "NVIDIA Parakeet TDT 0.6B v3 (INT8)",
                subtitle = "Primary on-device ASR · 25 European languages auto-detected",
                fileName = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx",
                diskMb = 640,
                ramMb = 520,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx",
            ),
            ModelPackDescriptor(
                id = "cohere_transcribe_nano",
                title = "Cohere Transcribe 2.0 Nano (INT8)",
                subtitle = "Max Accuracy on-device ASR · 14 languages",
                fileName = "sherpa-onnx-cohere-transcribe-2.0-nano-int8/encoder.int8.onnx",
                diskMb = 680,
                ramMb = 560,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/sherpa-onnx-cohere-transcribe-2.0-nano-int8/encoder.int8.onnx",
            ),
            ModelPackDescriptor(
                id = "zipformer_streaming_fr",
                title = "Streaming Zipformer (FR/EN INT8)",
                subtitle = "Ultra-low RAM streaming transducer fallback",
                fileName = "sherpa-onnx-streaming-zipformer-fr-2023-04-14/encoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
                diskMb = 120,
                ramMb = 220,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-fr-2023-04-14/encoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
            ),
            ModelPackDescriptor(
                id = "marian_fr_en_pte",
                title = "MarianMT FR → EN (KV-INT4 .pte)",
                subtitle = "ExecuTorch XNNPACK/KleidiAI pruned KV-cache INT4 (~68 MB)",
                fileName = "opus_mt_fr_en_enc_kv_int4.pte",
                diskMb = 68,
                ramMb = 120,
                expectedSha256Prefix = "",
                downloadRelativePath = "executorch/opus_mt_fr_en_enc_kv_int4.pte",
            ),
            ModelPackDescriptor(
                id = "marian_de_en_pte",
                title = "MarianMT DE → EN (KV-INT4 .pte)",
                subtitle = "ExecuTorch XNNPACK/KleidiAI pruned KV-cache INT4 (~68 MB)",
                fileName = "opus_mt_de_en_enc_kv_int4.pte",
                diskMb = 68,
                ramMb = 120,
                expectedSha256Prefix = "",
                downloadRelativePath = "executorch/opus_mt_de_en_enc_kv_int4.pte",
            ),
            ModelPackDescriptor(
                id = "marian_es_en_pte",
                title = "MarianMT ES → EN (KV-INT4 .pte)",
                subtitle = "ExecuTorch XNNPACK/KleidiAI pruned KV-cache INT4 (~68 MB)",
                fileName = "opus_mt_es_en_enc_kv_int4.pte",
                diskMb = 68,
                ramMb = 120,
                expectedSha256Prefix = "",
                downloadRelativePath = "executorch/opus_mt_es_en_enc_kv_int4.pte",
            ),
            ModelPackDescriptor(
                id = "marian_es_de_pte",
                title = "MarianMT ES → DE (KV-INT4 .pte)",
                subtitle = "ExecuTorch XNNPACK/KleidiAI pruned KV-cache INT4 (~68 MB)",
                fileName = "opus_mt_es_de_enc_kv_int4.pte",
                diskMb = 68,
                ramMb = 120,
                expectedSha256Prefix = "",
                downloadRelativePath = "executorch/opus_mt_es_de_enc_kv_int4.pte",
            ),
            ModelPackDescriptor(
                id = "marian_en_es_pte",
                title = "MarianMT EN → ES (KV-INT4 .pte)",
                subtitle = "ExecuTorch XNNPACK/KleidiAI pruned KV-cache INT4 (~67 MB)",
                fileName = "opus_mt_en_es_enc_kv_int4.pte",
                diskMb = 67,
                ramMb = 120,
                expectedSha256Prefix = "",
                downloadRelativePath = "executorch/opus_mt_en_es_enc_kv_int4.pte",
            ),
            ModelPackDescriptor(
                id = "sep_tiger_small",
                title = "TIGER-small 16k Speech Separator",
                subtitle = "Blind 2-speaker overlap separation (+13.2 dB SI-SDRi, ~8 MB)",
                fileName = "separation/tiger_small_16k_opt.onnx",
                diskMb = 8,
                ramMb = 45,
                expectedSha256Prefix = "",
                downloadRelativePath = "separation/tiger-speech-small/tiger_small_16k_opt.onnx",
            ),
            ModelPackDescriptor(
                id = "sep_wesep_tse_int8",
                title = "WeSep BSRNN Target Speaker Extraction (INT8)",
                subtitle = "Voiceprint-guided 3+ speaker / focused extraction (+14.0 dB SI-SDRi)",
                fileName = "separation/wesep_tse_full_int8.onnx",
                diskMb = 17,
                ramMb = 70,
                expectedSha256Prefix = "",
                downloadRelativePath = "separation/wesep-bsrnn-ecapa-onnx/wesep_tse_full_int8.onnx",
            ),
            ModelPackDescriptor(
                id = "neutts_mini_backbone",
                title = "NeuTTS Mini 1 Backbone (Q8_0)",
                subtitle = "9-language streaming TTS + native word timings (~52 MB)",
                fileName = "neutts-backbone-q8_0.gguf",
                diskMb = 52,
                ramMb = 120,
                expectedSha256Prefix = "",
                downloadRelativePath = "neutts/neutts-backbone-q8_0.gguf",
            ),
            ModelPackDescriptor(
                id = "neutts_mini_decoder",
                title = "NeuTTS Mini 1 Decoder (Q8_0)",
                subtitle = "24 kHz neural audio codec decoder (~29 MB)",
                fileName = "neutts-decoder-q8_0.gguf",
                diskMb = 29,
                ramMb = 86,
                expectedSha256Prefix = "",
                downloadRelativePath = "neutts/neutts-decoder-q8_0.gguf",
            ),
            ModelPackDescriptor(
                id = "neutts_mini_voice_encoder",
                title = "NeuTTS Mini 1 Voice Cloner (Q8_0)",
                subtitle = "Zero-shot on-device ~3 s speaker voice cloning (~47 MB, Apache 2.0)",
                fileName = "neutts-voice-encoder-q8_0.gguf",
                diskMb = 47,
                ramMb = 90,
                expectedSha256Prefix = "",
                downloadRelativePath = "neutts/neutts-voice-encoder-q8_0.gguf",
            ),
            ModelPackDescriptor(
                id = "piper_vits_pack",
                title = "Piper VITS Voices (EN / ES / FR)",
                subtitle = "Phoneme-aligned neural TTS with word-span lock",
                fileName = "vits-piper-en_US-amy-medium.onnx",
                diskMb = 64,
                ramMb = 95,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/vits-piper-en_US-amy-medium/en_US-amy-medium.onnx",
            ),
            ModelPackDescriptor(
                id = "diar_sortformer_v21_int8",
                title = "Streaming Sortformer v2.1 (INT8)",
                subtitle = "4-speaker frame-streaming diarizer & overlap detector (~173 MB)",
                fileName = "sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.int8.onnx",
                diskMb = 173,
                ramMb = 210,
                expectedSha256Prefix = "",
                downloadRelativePath = "diarization/sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.int8.onnx",
            ),
            ModelPackDescriptor(
                id = "speaker_redimnet2_b3",
                title = "ReDimNet2-B3 Speaker ID (2026 SOTA)",
                subtitle = "192-d multi-prototype voiceprint ID (Bundled in APK · ~18 MB)",
                fileName = "redimnet2-b3-vox2-lm.onnx",
                diskMb = 18,
                ramMb = 48,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/redimnet2-b3-vox2-lm.onnx",
                state = ModelPackState.INSTALLED,
                progress = 1f,
                localPath = "asset://${SherpaSpeakerEmbedding.BUNDLED_REDIMNET_ASSET_PATH}",
            ),
            ModelPackDescriptor(
                id = "speaker_campplus",
                title = "3D-Speaker CAM++ Diarization (Fallback)",
                subtitle = "192-d voiceprint clustering fallback (~27 MB)",
                fileName = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
                diskMb = 27,
                ramMb = 65,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
            ),
            ModelPackDescriptor(
                id = "nllb_200_int8",
                title = "NLLB-200 Distilled 600M (INT8)",
                subtitle = "Optional Max Accuracy multilingual MT tier (200 languages)",
                fileName = "nllb-200-distilled-600M-int8.bin",
                diskMb = 604,
                ramMb = 760,
                expectedSha256Prefix = "",
                downloadRelativePath = "nllb-200-distilled-600M-ct2-int8/model.bin",
            ),
        )
    }
}
