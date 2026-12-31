package com.libretrans.engine

import android.content.Context
import android.os.StatFs
import com.libretrans.domain.ModelDownloadQueueState
import com.libretrans.domain.ModelPackCategory
import com.libretrans.domain.ModelPackDescriptor
import com.libretrans.domain.ModelPackFile
import com.libretrans.domain.ModelPackState
import com.libretrans.domain.StorageStatus
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.zip.GZIPInputStream
import java.util.zip.ZipInputStream

data class DiskSpaceCheck(
    val sufficient: Boolean,
    val requiredMb: Int,
    val bufferMb: Int,
    val availableMb: Int,
) {
    val totalNeededMb: Int
        get() = requiredMb + bufferMb
}

data class BatchDownloadResult(
    val succeededIds: List<String>,
    val failedErrors: Map<String, String>,
    val cancelled: Boolean = false,
    val insufficientSpace: DiskSpaceCheck? = null,
) {
    val allSucceeded: Boolean
        get() = !cancelled && insufficientSpace == null && failedErrors.isEmpty()
}

class ModelPackManager(
    private val modelsDir: File,
    baseClient: OkHttpClient? = null,
    private val appContext: Context? = null,
    private val availableBytesProvider: (() -> Long)? = null,
) {
    private val httpClient: OkHttpClient = (
        baseClient?.newBuilder() ?: OkHttpClient.Builder()
        )
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(180, TimeUnit.SECONDS)
        .build()

    private val _packs = MutableStateFlow(defaultCatalog())
    val packs: StateFlow<List<ModelPackDescriptor>> = _packs.asStateFlow()

    private val _queueState = MutableStateFlow(ModelDownloadQueueState())
    val queueState: StateFlow<ModelDownloadQueueState> = _queueState.asStateFlow()

    private val activeCallRef = AtomicReference<Call?>(null)
    private val batchCancelRequested = AtomicBoolean(false)
    private val cancelledPackIds = ConcurrentHashMap.newKeySet<String>()

    init {
        modelsDir.mkdirs()
        refreshInstalledStates()
    }

    fun getStorageStatus(): StorageStatus {
        modelsDir.mkdirs()
        val availBytes = queryAvailableBytes()
        val totalBytes = queryTotalBytes(availBytes)
        val usedBytes = computeDirectoryBytes(modelsDir)
        return StorageStatus(
            availableMb = (availBytes / BYTES_PER_MB).toInt().coerceAtLeast(0),
            totalMb = (totalBytes / BYTES_PER_MB).toInt().coerceAtLeast(0),
            modelsUsedMb = (usedBytes / BYTES_PER_MB).toInt().coerceAtLeast(0),
        )
    }

    fun checkDiskSpaceForPacks(packIds: List<String>): DiskSpaceCheck {
        val byId = _packs.value.associateBy { it.id }
        val pending = packIds.distinct()
            .mapNotNull { byId[it] }
            .filter { it.state != ModelPackState.INSTALLED }
        val reqMb = pending.sumOf { it.diskMb.coerceAtLeast(1) }
        val availMb = (queryAvailableBytes() / BYTES_PER_MB).toInt().coerceAtLeast(0)
        val ok = reqMb == 0 || availMb >= reqMb + DISK_SAFETY_BUFFER_MB
        return DiskSpaceCheck(
            sufficient = ok,
            requiredMb = reqMb,
            bufferMb = DISK_SAFETY_BUFFER_MB,
            availableMb = availMb,
        )
    }

    private fun queryAvailableBytes(): Long {
        availableBytesProvider?.let { provider ->
            return runCatching { provider().coerceAtLeast(0L) }.getOrDefault(0L)
        }
        return runCatching {
            val stat = StatFs(modelsDir.absolutePath)
            stat.availableBytes.coerceAtLeast(0L)
        }.getOrElse {
            runCatching { modelsDir.usableSpace.coerceAtLeast(0L) }.getOrDefault(0L)
        }
    }

    private fun queryTotalBytes(fallbackAvail: Long): Long {
        if (availableBytesProvider != null) {
            return fallbackAvail
        }
        return runCatching {
            val stat = StatFs(modelsDir.absolutePath)
            stat.totalBytes.coerceAtLeast(fallbackAvail)
        }.getOrElse {
            runCatching { modelsDir.totalSpace.coerceAtLeast(fallbackAvail) }.getOrDefault(fallbackAvail)
        }
    }

    private fun computeDirectoryBytes(dir: File): Long {
        if (!dir.exists()) return 0L
        return runCatching {
            dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
        }.getOrDefault(0L)
    }

    fun refreshInstalledStates() {
        _packs.update { current ->
            current.map { pack ->
                if (pack.state in ACTIVE_TRANSITION_STATES) {
                    return@map pack
                }
                resolvePackStatus(pack)
            }
        }
    }

    private fun resolvePackStatus(pack: ModelPackDescriptor): ModelPackDescriptor {
        val detectedPath = detectInstalledPath(pack)
        val bundledAsset = BUNDLED_ASSET_PATHS[pack.id]
        return when {
            detectedPath != null -> pack.copy(
                state = ModelPackState.INSTALLED,
                progress = 1f,
                localPath = detectedPath,
                errorMessage = null,
            )
            bundledAsset != null -> {
                val target = File(modelsDir, pack.fileName)
                val extracted = extractBundledAssetIfAvailable(bundledAsset, target)
                when {
                    extracted != null -> pack.copy(
                        state = ModelPackState.INSTALLED,
                        progress = 1f,
                        localPath = extracted.absolutePath,
                        errorMessage = null,
                    )
                    appContext == null -> pack.copy(
                        state = ModelPackState.INSTALLED,
                        progress = 1f,
                        localPath = "asset://$bundledAsset",
                        errorMessage = null,
                    )
                    else -> pack.copy(
                        state = ModelPackState.NOT_INSTALLED,
                        progress = 0f,
                        localPath = null,
                    )
                }
            }
            pack.state == ModelPackState.FAILED || pack.state == ModelPackState.CHECKSUM_MISMATCH -> pack
            else -> pack.copy(
                state = ModelPackState.NOT_INSTALLED,
                progress = 0f,
                localPath = null,
                downloadedBytes = 0L,
                totalBytes = 0L,
                errorMessage = null,
            )
        }
    }

    private fun detectInstalledPath(pack: ModelPackDescriptor): String? {
        ModelRequirementsResolver.MARIAN_PAIR_BY_PACK_ID[pack.id]?.let { pair ->
            return detectMarianPair(pair.src, pair.tgt)?.absolutePath
        }
        return when (pack.id) {
            ModelRequirementsResolver.PACK_PARAKEET_TDT_V3 -> detectParakeetDir()?.absolutePath
            ModelRequirementsResolver.PACK_COHERE_NANO -> detectCohereDir()?.absolutePath
            ModelRequirementsResolver.PACK_ZIPFORMER_FR -> detectZipformerDir("fr")?.absolutePath
            ModelRequirementsResolver.PACK_ZIPFORMER_EN -> detectZipformerDir("en")?.absolutePath
            ModelRequirementsResolver.PACK_ZIPFORMER_DE -> detectZipformerDir("de")?.absolutePath
            ModelRequirementsResolver.PACK_ZIPFORMER_ES -> detectZipformerDir("es")?.absolutePath
            ModelRequirementsResolver.PACK_MT_UNIVERSAL_HYMT -> UniversalGgufMtEngine.detectHyMtFile(modelsDir, MIN_MODEL_FILE_BYTES)?.absolutePath
            ModelRequirementsResolver.PACK_MT_UNIVERSAL_GEMMA -> UniversalGgufMtEngine.detectTranslateGemmaFile(modelsDir, MIN_MODEL_FILE_BYTES)?.absolutePath
            ModelRequirementsResolver.PACK_NEUTTS_BACKBONE -> detectNeuTtsFile("neutts-backbone-q8_0.gguf")?.absolutePath
            ModelRequirementsResolver.PACK_NEUTTS_DECODER -> detectNeuTtsFile("neutts-decoder-q8_0.gguf")?.absolutePath
            ModelRequirementsResolver.PACK_NEUTTS_VOICE_ENCODER -> detectNeuTtsFile("neutts-voice-encoder-q8_0.gguf")?.absolutePath
            ModelRequirementsResolver.PACK_PIPER_EN -> detectPiperVoice("en", legacyFile = pack.fileName)?.absolutePath
            ModelRequirementsResolver.PACK_PIPER_DE -> detectPiperVoice("de")?.absolutePath
            ModelRequirementsResolver.PACK_PIPER_ES -> detectPiperVoice("es")?.absolutePath
            ModelRequirementsResolver.PACK_PIPER_FR -> detectPiperVoice("fr")?.absolutePath
            ModelRequirementsResolver.PACK_PIPER_RU -> detectPiperVoice("ru")?.absolutePath
            ModelRequirementsResolver.PACK_PIPER_LT -> detectPiperVoice("lt")?.absolutePath
            ModelRequirementsResolver.PACK_SORTFORMER_V21 -> detectFirstExistingFile(SORTFORMER_CANDIDATES)?.absolutePath
            ModelRequirementsResolver.PACK_TIGER_SMALL -> detectFirstExistingFile(TIGER_CANDIDATES)?.absolutePath
            ModelRequirementsResolver.PACK_WESEP_TSE -> detectFirstExistingFile(WESEP_TSE_CANDIDATES)?.absolutePath
            "speaker_redimnet2_b3" -> detectFirstExistingFile(REDIMNET_CANDIDATES)?.absolutePath
            "speaker_campplus" -> detectFirstExistingFile(CAMPPLUS_CANDIDATES)?.absolutePath
            else -> {
                val target = File(modelsDir, pack.fileName)
                target.takeIf { it.isFile && it.length() > MIN_MODEL_FILE_BYTES }?.absolutePath
            }
        }
    }

    private fun detectFirstExistingFile(relativeCandidates: List<String>, minBytes: Long = MIN_MODEL_FILE_BYTES): File? =
        relativeCandidates.map { File(modelsDir, it) }.firstOrNull { it.isFile && it.length() > minBytes }

    private fun detectParakeetDir(): File? {
        val dirs = listOf("parakeet-tdt-v3", "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
        for (rel in dirs) {
            val dir = File(modelsDir, rel)
            if (!dir.isDirectory) continue
            val files = dir.listFiles()?.toList().orEmpty()
            val hasEnc = files.any { it.isFile && it.name.startsWith("encoder") && it.name.endsWith(".onnx") && it.length() > MIN_MODEL_FILE_BYTES }
            val hasDec = files.any { it.isFile && it.name.startsWith("decoder") && it.name.endsWith(".onnx") && it.length() > MIN_MODEL_FILE_BYTES }
            val hasJoin = files.any { it.isFile && it.name.startsWith("joiner") && it.name.endsWith(".onnx") && it.length() > MIN_MODEL_FILE_BYTES }
            val hasTok = File(dir, "tokens.txt").let { it.isFile && it.length() > 0L }
            if (hasEnc && hasDec && hasJoin && hasTok) return dir
        }
        return null
    }

    private fun detectCohereDir(): File? {
        val dirs = listOf(
            "cohere-transcribe-2.0-nano",
            "sherpa-onnx-cohere-transcribe-2.0-nano-int8",
            "sherpa-onnx-cohere-transcribe-2.0-nano",
        )
        for (rel in dirs) {
            val dir = File(modelsDir, rel)
            if (!dir.isDirectory) continue
            val files = dir.listFiles()?.toList().orEmpty()
            val hasEnc = files.any { it.isFile && it.name.contains("encoder") && it.name.endsWith(".onnx") && it.length() > MIN_MODEL_FILE_BYTES }
            val hasDec = files.any { it.isFile && it.name.contains("decoder") && it.name.endsWith(".onnx") && it.length() > MIN_MODEL_FILE_BYTES }
            val hasTok = File(dir, "tokens.txt").let { it.isFile && it.length() > 0L }
            if (hasEnc && hasDec && hasTok) return dir
        }
        return null
    }

    private fun detectZipformerDir(lang: String): File? {
        for (rel in ModelRequirementsResolver.zipformerCandidateDirs(lang)) {
            val dir = File(modelsDir, rel)
            if (!dir.isDirectory) continue
            val files = dir.listFiles()?.toList().orEmpty()
            val hasEnc = files.any { it.isFile && it.name.startsWith("encoder") && it.name.endsWith(".onnx") && it.length() > MIN_MODEL_FILE_BYTES }
            val hasDec = files.any { it.isFile && it.name.startsWith("decoder") && it.name.endsWith(".onnx") && it.length() > MIN_MODEL_FILE_BYTES }
            val hasJoin = files.any { it.isFile && it.name.startsWith("joiner") && it.name.endsWith(".onnx") && it.length() > MIN_MODEL_FILE_BYTES }
            val hasTok = File(dir, "tokens.txt").let { it.isFile && it.length() > 0L }
            if (hasEnc && hasDec && hasJoin && hasTok) return dir
        }
        return null
    }

    private fun detectMarianPair(src: String, tgt: String): File? {
        val sp = File(modelsDir, "opus_mt_${src}_${tgt}_sp.json")
        if (!sp.isFile || sp.length() <= 64L) return null
        val variants = listOf(
            "opus_mt_${src}_${tgt}_enc_kv_int4.pte" to "opus_mt_${src}_${tgt}_dec_kv_int4.pte",
            "opus_mt_${src}_${tgt}_enc_kv_int8.pte" to "opus_mt_${src}_${tgt}_dec_kv_int8.pte",
            "opus_mt_${src}_${tgt}_encoder.pte" to "opus_mt_${src}_${tgt}_decoder.pte",
        )
        for ((encName, decName) in variants) {
            val enc = File(modelsDir, encName)
            val dec = File(modelsDir, decName)
            if (enc.isFile && enc.length() > MIN_MODEL_FILE_BYTES &&
                dec.isFile && dec.length() > MIN_MODEL_FILE_BYTES
            ) {
                return enc
            }
        }
        return null
    }

    private fun detectNeuTtsFile(fileName: String): File? =
        detectFirstExistingFile(listOf(fileName, "neutts/$fileName"))

    private fun detectPiperVoice(lang: String, legacyFile: String? = null): File? {
        for (rel in ModelRequirementsResolver.piperCandidateDirs(lang)) {
            val dir = File(modelsDir, rel)
            if (!dir.isDirectory) continue
            val hasOnnx = dir.listFiles()?.any { it.isFile && it.name.endsWith(".onnx") && it.length() > MIN_MODEL_FILE_BYTES } == true
            val hasTok = File(dir, "tokens.txt").let { it.isFile && it.length() > 0L }
            val hasData = File(dir, "espeak-ng-data").isDirectory
            if (hasOnnx && hasTok && hasData) return dir
        }
        if (legacyFile != null) {
            val f = File(modelsDir, legacyFile)
            if (f.isFile && f.length() > MIN_MODEL_FILE_BYTES) return f
        }
        return null
    }

    private fun extractBundledAssetIfAvailable(assetPath: String, target: File): File? {
        val ctx = appContext ?: return null
        if (target.exists() && target.length() > MIN_MODEL_FILE_BYTES) return target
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
            if (tmp.length() <= MIN_MODEL_FILE_BYTES) {
                tmp.delete()
                return@runCatching null
            }
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            target.takeIf { it.exists() && it.length() > MIN_MODEL_FILE_BYTES }
        }.onFailure {
            runCatching { tmp.delete() }
        }.getOrNull()
    }

    fun cancelAllDownloads() {
        batchCancelRequested.set(true)
        activeCallRef.getAndSet(null)?.let { runCatching { it.cancel() } }
        _packs.update { list ->
            list.map { p ->
                if (p.state in ACTIVE_TRANSITION_STATES) {
                    p.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f, downloadedBytes = 0L, totalBytes = 0L)
                } else {
                    p
                }
            }
        }
        _queueState.update {
            it.copy(
                active = false,
                activePackId = null,
                activePackTitle = "",
                activePackProgress = 0f,
                queuedPackIds = emptyList(),
            )
        }
    }

    fun cancelPackDownload(packId: String) {
        cancelledPackIds.add(packId)
        if (_queueState.value.activePackId == packId) {
            activeCallRef.getAndSet(null)?.let { runCatching { it.cancel() } }
        }
        updatePack(packId) { p ->
            if (p.state == ModelPackState.QUEUED || p.state == ModelPackState.DOWNLOADING) {
                p.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f, downloadedBytes = 0L, totalBytes = 0L)
            } else {
                p
            }
        }
        _queueState.update { q ->
            q.copy(queuedPackIds = q.queuedPackIds.filterNot { it == packId })
        }
    }

    fun clearQueueError() {
        _queueState.update {
            it.copy(
                lastError = null,
                failedPackErrors = emptyMap(),
                insufficientStorageRequiredMb = null,
                insufficientStorageAvailableMb = null,
            )
        }
    }

    suspend fun downloadPacks(packIds: List<String>, baseUrl: String): BatchDownloadResult {
        val byId = _packs.value.associateBy { it.id }
        val toDownload = packIds.distinct()
            .mapNotNull { byId[it] }
            .filter { it.state != ModelPackState.INSTALLED }
        if (toDownload.isEmpty()) {
            return BatchDownloadResult(succeededIds = emptyList(), failedErrors = emptyMap())
        }

        val spaceCheck = checkDiskSpaceForPacks(toDownload.map { it.id })
        if (!spaceCheck.sufficient) {
            val msg = "Not enough storage: need ${spaceCheck.requiredMb} MB (+${spaceCheck.bufferMb} MB free buffer), only ${spaceCheck.availableMb} MB available."
            _queueState.value = ModelDownloadQueueState(
                active = false,
                lastError = msg,
                insufficientStorageRequiredMb = spaceCheck.totalNeededMb,
                insufficientStorageAvailableMb = spaceCheck.availableMb,
            )
            return BatchDownloadResult(
                succeededIds = emptyList(),
                failedErrors = emptyMap(),
                insufficientSpace = spaceCheck,
            )
        }

        batchCancelRequested.set(false)
        cancelledPackIds.clear()

        val totalEstimateBytes = toDownload.sumOf { it.diskMb.coerceAtLeast(1).toLong() * BYTES_PER_MB }
        val ids = toDownload.map { it.id }
        for (id in ids) {
            updatePack(id) { it.copy(state = ModelPackState.QUEUED, progress = 0f, errorMessage = null) }
        }
        _queueState.value = ModelDownloadQueueState(
            active = true,
            activePackId = ids.firstOrNull(),
            activePackTitle = toDownload.firstOrNull()?.title.orEmpty(),
            activePackProgress = 0f,
            completedCount = 0,
            totalCount = toDownload.size,
            queuedPackIds = ids,
            downloadedBytes = 0L,
            totalBytesEstimate = totalEstimateBytes,
        )

        val succeeded = mutableListOf<String>()
        val failed = LinkedHashMap<String, String>()
        var completedBytes = 0L
        var completedCount = 0

        try {
            for (pack in toDownload) {
                if (batchCancelRequested.get()) break
                if (cancelledPackIds.remove(pack.id)) {
                    updatePack(pack.id) { it.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f) }
                    continue
                }
                val packEstimateBytes = pack.diskMb.coerceAtLeast(1).toLong() * BYTES_PER_MB
                _queueState.update { q ->
                    q.copy(
                        active = true,
                        activePackId = pack.id,
                        activePackTitle = pack.title,
                        activePackProgress = 0f,
                        completedCount = completedCount,
                        queuedPackIds = q.queuedPackIds.dropWhile { it == pack.id },
                    )
                }

                val res = try {
                    downloadPackInternal(
                        packId = pack.id,
                        baseUrl = baseUrl,
                        skipSpaceCheck = true,
                        onBytesProgress = { packDownloaded, packTotal, pct ->
                            val estTotal = maxOf(totalEstimateBytes, completedBytes + packTotal)
                            _queueState.update { q ->
                                q.copy(
                                    activePackProgress = pct,
                                    downloadedBytes = completedBytes + packDownloaded,
                                    totalBytesEstimate = estTotal,
                                )
                            }
                        },
                    )
                } catch (ce: CancellationException) {
                    if (batchCancelRequested.get()) {
                        break
                    }
                    if (cancelledPackIds.remove(pack.id)) {
                        updatePack(pack.id) {
                            it.copy(
                                state = ModelPackState.NOT_INSTALLED,
                                progress = 0f,
                                downloadedBytes = 0L,
                                totalBytes = 0L,
                                errorMessage = null,
                            )
                        }
                        continue
                    }
                    throw ce
                }
                if (res.isSuccess) {
                    succeeded.add(pack.id)
                    completedBytes += packEstimateBytes
                } else {
                    val err = res.exceptionOrNull()
                    if (err is CancellationException || batchCancelRequested.get()) {
                        break
                    }
                    failed[pack.id] = err?.message ?: "Download failed"
                }
                completedCount++
                _queueState.update { q ->
                    q.copy(
                        completedCount = completedCount,
                        downloadedBytes = completedBytes,
                        failedPackErrors = failed.toMap(),
                    )
                }
            }
        } catch (e: CancellationException) {
            batchCancelRequested.set(true)
            for (id in ids) {
                updatePack(id) { p ->
                    if (p.state in ACTIVE_TRANSITION_STATES) {
                        p.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f, downloadedBytes = 0L, totalBytes = 0L)
                    } else {
                        p
                    }
                }
            }
            _queueState.value = ModelDownloadQueueState(active = false)
            throw e
        }

        val wasCancelled = batchCancelRequested.get()
        if (wasCancelled) {
            for (id in ids) {
                updatePack(id) { p ->
                    if (p.state in ACTIVE_TRANSITION_STATES) {
                        p.copy(state = ModelPackState.NOT_INSTALLED, progress = 0f, downloadedBytes = 0L, totalBytes = 0L)
                    } else {
                        p
                    }
                }
            }
        }
        val summaryErr = when {
            wasCancelled -> null
            failed.isEmpty() -> null
            failed.size == 1 -> failed.values.first()
            else -> "${failed.size} packs failed to download. Check your server URL or connection."
        }
        _queueState.value = ModelDownloadQueueState(
            active = false,
            completedCount = succeeded.size,
            totalCount = toDownload.size,
            failedPackErrors = failed.toMap(),
            lastError = summaryErr,
        )
        return BatchDownloadResult(
            succeededIds = succeeded,
            failedErrors = failed,
            cancelled = wasCancelled,
        )
    }

    suspend fun retryFailedPacks(baseUrl: String): BatchDownloadResult {
        val failedIds = _queueState.value.failedPackErrors.keys.toList()
            .ifEmpty { _packs.value.filter { it.state == ModelPackState.FAILED || it.state == ModelPackState.CHECKSUM_MISMATCH }.map { it.id } }
        return downloadPacks(failedIds, baseUrl)
    }

    suspend fun downloadPack(packId: String, baseUrl: String): Result<File> =
        downloadPackInternal(packId, baseUrl, skipSpaceCheck = false, onBytesProgress = null)

    private suspend fun downloadPackInternal(
        packId: String,
        baseUrl: String,
        skipSpaceCheck: Boolean,
        onBytesProgress: ((downloadedBytes: Long, totalBytes: Long, progress: Float) -> Unit)?,
    ): Result<File> = withContext(Dispatchers.IO) {
        val pack = _packs.value.firstOrNull { it.id == packId }
            ?: return@withContext Result.failure(IllegalArgumentException("Unknown pack $packId"))

        if (!skipSpaceCheck) {
            val spaceCheck = checkDiskSpaceForPacks(listOf(packId))
            if (!spaceCheck.sufficient) {
                val msg = "Not enough storage: need ${spaceCheck.requiredMb} MB (+${spaceCheck.bufferMb} MB buffer), ${spaceCheck.availableMb} MB free"
                updatePack(packId) { it.copy(state = ModelPackState.FAILED, progress = 0f, errorMessage = msg) }
                _queueState.update {
                    it.copy(
                        lastError = msg,
                        insufficientStorageRequiredMb = spaceCheck.totalNeededMb,
                        insufficientStorageAvailableMb = spaceCheck.availableMb,
                    )
                }
                return@withContext Result.failure(IllegalStateException(msg))
            }
        }

        val packFiles = resolvePackFiles(pack)
        val estimatedPackBytes = pack.diskMb.coerceAtLeast(1).toLong() * BYTES_PER_MB
        updatePack(packId) {
            it.copy(
                state = ModelPackState.DOWNLOADING,
                progress = 0.02f,
                downloadedBytes = 0L,
                totalBytes = estimatedPackBytes,
                errorMessage = null,
            )
        }

        val cleanBase = baseUrl.trim().trimEnd('/')
        var completedFilesBytes = 0L
        val stagedTemps = mutableListOf<File>()
        var lastResultFile = File(modelsDir, pack.fileName)

        return@withContext try {
            for ((fileIdx, fileSpec) in packFiles.withIndex()) {
                currentCoroutineContext().ensureActive()
                if (batchCancelRequested.get() || cancelledPackIds.contains(packId)) {
                    throw CancellationException("Download cancelled")
                }

                val finalFile = File(modelsDir, fileSpec.localRelativePath)
                val parentDir = finalFile.parentFile ?: modelsDir
                parentDir.mkdirs()

                // Resume-friendly: skip files inside a multi-file pack that are already present and valid.
                val minValidSize = if (fileSpec.localRelativePath.endsWith(".txt") || fileSpec.localRelativePath.endsWith(".json")) 64L else MIN_MODEL_FILE_BYTES
                if (packFiles.size > 1 && finalFile.isFile && finalFile.length() > minValidSize) {
                    val existingOk = fileSpec.expectedSha256Prefix.isBlank() ||
                        computeSha256Hex(finalFile).startsWith(fileSpec.expectedSha256Prefix, ignoreCase = true)
                    if (existingOk) {
                        completedFilesBytes += finalFile.length()
                        lastResultFile = finalFile
                        continue
                    }
                }

                val url = "$cleanBase/${fileSpec.downloadRelativePath.trimStart('/')}"
                val tempFile = File.createTempFile("dl_${pack.id}_${fileIdx}_", ".part", parentDir)
                stagedTemps.add(tempFile)

                val req = Request.Builder().url(url).get().build()
                val call = httpClient.newCall(req)
                activeCallRef.set(call)
                try {
                    call.execute().use { resp ->
                        if (!resp.isSuccessful) {
                            throw IllegalStateException("HTTP ${resp.code} downloading ${fileSpec.localRelativePath}")
                        }
                        val body = resp.body ?: throw IllegalStateException("Empty body")
                        val contentLen = body.contentLength()
                        val fileTotal = if (contentLen > 0L) contentLen else fileSpec.sizeBytesEstimate.coerceAtLeast(1L)
                        val expectedTotalForPack = if (packFiles.size == 1 && contentLen > 0L) {
                            contentLen
                        } else {
                            maxOf(estimatedPackBytes, completedFilesBytes + fileTotal)
                        }
                        var copied = 0L
                        var lastEmitMs = System.currentTimeMillis()
                        var lastEmitPct = 0.02f

                        body.byteStream().use { input ->
                            FileOutputStream(tempFile).use { output ->
                                val buf = ByteArray(32 * 1024)
                                while (true) {
                                    currentCoroutineContext().ensureActive()
                                    if (batchCancelRequested.get() || cancelledPackIds.contains(packId)) {
                                        throw CancellationException("Download cancelled")
                                    }
                                    val n = input.read(buf)
                                    if (n <= 0) break
                                    output.write(buf, 0, n)
                                    copied += n
                                    val totalCopied = completedFilesBytes + copied
                                    val pct = (totalCopied.toFloat() / expectedTotalForPack.toFloat()).coerceIn(0.02f, 0.95f)
                                    val nowMs = System.currentTimeMillis()
                                    if (nowMs - lastEmitMs >= PROGRESS_THROTTLE_MS || pct - lastEmitPct >= PROGRESS_MIN_DELTA) {
                                        lastEmitMs = nowMs
                                        lastEmitPct = pct
                                        updatePack(packId) {
                                            it.copy(
                                                progress = pct,
                                                downloadedBytes = totalCopied,
                                                totalBytes = expectedTotalForPack,
                                            )
                                        }
                                        onBytesProgress?.invoke(totalCopied, expectedTotalForPack, pct)
                                    }
                                }
                            }
                        }
                        completedFilesBytes += copied
                    }
                } finally {
                    activeCallRef.compareAndSet(call, null)
                }

                updatePack(packId) { it.copy(state = ModelPackState.VERIFYING, progress = 0.96f) }
                val expectedSha = fileSpec.expectedSha256Prefix.ifBlank {
                    if (packFiles.size == 1) pack.expectedSha256Prefix else ""
                }
                val sha = computeSha256Hex(tempFile)
                val prefixOk = expectedSha.isBlank() || sha.startsWith(expectedSha, ignoreCase = true)
                if (!prefixOk) {
                    tempFile.delete()
                    updatePack(packId) {
                        it.copy(
                            state = ModelPackState.CHECKSUM_MISMATCH,
                            progress = 0f,
                            errorMessage = "Checksum mismatch (got ${sha.take(12)}…)",
                        )
                    }
                    return@withContext Result.failure(IllegalStateException("SHA-256 mismatch: $sha"))
                }

                val isArchive = isSupportedArchivePath(fileSpec.downloadRelativePath) ||
                    isSupportedArchivePath(fileSpec.localRelativePath)
                if (isArchive) {
                    updatePack(packId) { it.copy(state = ModelPackState.EXTRACTING, progress = 0.98f) }
                    val extractTargetDir = resolveArchiveTargetDir(pack, finalFile)
                    extractArchiveSafely(tempFile, fileSpec.downloadRelativePath, extractTargetDir)
                    tempFile.delete()
                    lastResultFile = extractTargetDir
                } else {
                    if (finalFile.exists()) finalFile.delete()
                    if (!tempFile.renameTo(finalFile)) {
                        tempFile.copyTo(finalFile, overwrite = true)
                        tempFile.delete()
                    }
                    lastResultFile = finalFile
                }
                stagedTemps.remove(tempFile)
            }

            val detected = detectInstalledPath(pack) ?: lastResultFile.absolutePath
            updatePack(packId) {
                it.copy(
                    state = ModelPackState.INSTALLED,
                    progress = 1f,
                    localPath = detected,
                    downloadedBytes = completedFilesBytes,
                    totalBytes = completedFilesBytes,
                    errorMessage = null,
                )
            }
            Result.success(File(detected))
        } catch (e: CancellationException) {
            stagedTemps.forEach { runCatching { it.delete() } }
            updatePack(packId) {
                it.copy(
                    state = ModelPackState.NOT_INSTALLED,
                    progress = 0f,
                    downloadedBytes = 0L,
                    totalBytes = 0L,
                    errorMessage = null,
                )
            }
            throw e
        } catch (e: Exception) {
            stagedTemps.forEach { runCatching { it.delete() } }
            if (batchCancelRequested.get() || cancelledPackIds.contains(packId)) {
                updatePack(packId) {
                    it.copy(
                        state = ModelPackState.NOT_INSTALLED,
                        progress = 0f,
                        downloadedBytes = 0L,
                        totalBytes = 0L,
                        errorMessage = null,
                    )
                }
                throw CancellationException("Download cancelled", e)
            }
            val friendlyMsg = friendlyDownloadError(e)
            updatePack(packId) {
                it.copy(
                    state = ModelPackState.FAILED,
                    progress = 0f,
                    downloadedBytes = 0L,
                    totalBytes = 0L,
                    errorMessage = friendlyMsg,
                )
            }
            Result.failure(IllegalStateException(friendlyMsg, e))
        }
    }

    suspend fun importFromFile(packId: String, sourceFile: File): Result<File> = withContext(Dispatchers.IO) {
        val pack = _packs.value.firstOrNull { it.id == packId }
            ?: return@withContext Result.failure(IllegalArgumentException("Unknown pack $packId"))
        if (!sourceFile.exists() || !sourceFile.canRead()) {
            return@withContext Result.failure(IllegalStateException("Cannot read ${sourceFile.absolutePath}"))
        }
        updatePack(packId) { it.copy(state = ModelPackState.VERIFYING, progress = 0.5f, errorMessage = null) }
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
                updatePack(packId) {
                    it.copy(
                        state = ModelPackState.CHECKSUM_MISMATCH,
                        progress = 0f,
                        errorMessage = "SHA-256 mismatch for imported file",
                    )
                }
                Result.failure(IllegalStateException("SHA-256 mismatch for imported file"))
            } else if (isSupportedArchivePath(sourceFile.name)) {
                updatePack(packId) { it.copy(state = ModelPackState.EXTRACTING, progress = 0.85f) }
                val targetDir = resolveArchiveTargetDir(pack, dest)
                extractArchiveSafely(tempFile, sourceFile.name, targetDir)
                tempFile.delete()
                val detected = detectInstalledPath(pack) ?: targetDir.absolutePath
                updatePack(packId) {
                    it.copy(
                        state = ModelPackState.INSTALLED,
                        progress = 1f,
                        localPath = detected,
                        errorMessage = null,
                    )
                }
                Result.success(File(detected))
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
                        errorMessage = null,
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
            updatePack(packId) {
                it.copy(
                    state = ModelPackState.FAILED,
                    progress = 0f,
                    errorMessage = e.message ?: "Import failed",
                )
            }
            Result.failure(e)
        }
    }

    fun deletePack(packId: String) {
        val pack = _packs.value.firstOrNull { it.id == packId } ?: return
        val targets = collectPackPathsForDeletion(pack)
        for (f in targets) {
            if (f.isDirectory) {
                runCatching { f.deleteRecursively() }
            } else if (f.exists()) {
                runCatching { f.delete() }
            }
        }
        val bundledAsset = BUNDLED_ASSET_PATHS[packId]
        if (bundledAsset != null) {
            updatePack(packId) {
                it.copy(
                    state = ModelPackState.INSTALLED,
                    progress = 1f,
                    localPath = "asset://$bundledAsset",
                    downloadedBytes = 0L,
                    totalBytes = 0L,
                    errorMessage = null,
                )
            }
        } else {
            updatePack(packId) {
                it.copy(
                    state = ModelPackState.NOT_INSTALLED,
                    progress = 0f,
                    localPath = null,
                    downloadedBytes = 0L,
                    totalBytes = 0L,
                    errorMessage = null,
                )
            }
        }
    }

    private fun collectPackPathsForDeletion(pack: ModelPackDescriptor): List<File> {
        val out = LinkedHashSet<File>()
        out.add(File(modelsDir, pack.fileName))
        for (f in pack.files) {
            out.add(File(modelsDir, f.localRelativePath))
        }
        when (pack.id) {
            ModelRequirementsResolver.PACK_PARAKEET_TDT_V3 -> {
                out.add(File(modelsDir, "parakeet-tdt-v3"))
                out.add(File(modelsDir, "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"))
            }
            ModelRequirementsResolver.PACK_COHERE_NANO -> {
                out.add(File(modelsDir, "cohere-transcribe-2.0-nano"))
                out.add(File(modelsDir, "sherpa-onnx-cohere-transcribe-2.0-nano-int8"))
                out.add(File(modelsDir, "sherpa-onnx-cohere-transcribe-2.0-nano"))
            }
            ModelRequirementsResolver.PACK_ZIPFORMER_FR -> {
                out.add(File(modelsDir, "zipformer-fr"))
                out.add(File(modelsDir, "sherpa-onnx-streaming-zipformer-fr-2023-04-14"))
            }
            ModelRequirementsResolver.PACK_ZIPFORMER_EN -> {
                out.add(File(modelsDir, "zipformer-en"))
                out.add(File(modelsDir, "sherpa-onnx-streaming-zipformer-en-2023-06-26"))
            }
            ModelRequirementsResolver.PACK_ZIPFORMER_DE -> out.add(File(modelsDir, "zipformer-de"))
            ModelRequirementsResolver.PACK_ZIPFORMER_ES -> out.add(File(modelsDir, "zipformer-es"))
            ModelRequirementsResolver.PACK_NEUTTS_BACKBONE -> {
                out.add(File(modelsDir, "neutts-backbone-q8_0.gguf"))
                out.add(File(modelsDir, "neutts/neutts-backbone-q8_0.gguf"))
            }
            ModelRequirementsResolver.PACK_NEUTTS_DECODER -> {
                out.add(File(modelsDir, "neutts-decoder-q8_0.gguf"))
                out.add(File(modelsDir, "neutts/neutts-decoder-q8_0.gguf"))
            }
            ModelRequirementsResolver.PACK_NEUTTS_VOICE_ENCODER -> {
                out.add(File(modelsDir, "neutts-voice-encoder-q8_0.gguf"))
                out.add(File(modelsDir, "neutts/neutts-voice-encoder-q8_0.gguf"))
            }
            ModelRequirementsResolver.PACK_PIPER_EN -> ModelRequirementsResolver.piperCandidateDirs("en").forEach { out.add(File(modelsDir, it)) }
            ModelRequirementsResolver.PACK_PIPER_DE -> ModelRequirementsResolver.piperCandidateDirs("de").forEach { out.add(File(modelsDir, it)) }
            ModelRequirementsResolver.PACK_PIPER_ES -> ModelRequirementsResolver.piperCandidateDirs("es").forEach { out.add(File(modelsDir, it)) }
            ModelRequirementsResolver.PACK_PIPER_FR -> ModelRequirementsResolver.piperCandidateDirs("fr").forEach { out.add(File(modelsDir, it)) }
            ModelRequirementsResolver.PACK_PIPER_RU -> ModelRequirementsResolver.piperCandidateDirs("ru").forEach { out.add(File(modelsDir, it)) }
            ModelRequirementsResolver.PACK_PIPER_LT -> ModelRequirementsResolver.piperCandidateDirs("lt").forEach { out.add(File(modelsDir, it)) }
            ModelRequirementsResolver.PACK_SORTFORMER_V21 -> {
                SORTFORMER_CANDIDATES.forEach { out.add(File(modelsDir, it)) }
            }
            ModelRequirementsResolver.PACK_TIGER_SMALL -> {
                TIGER_CANDIDATES.forEach { out.add(File(modelsDir, it)) }
            }
            ModelRequirementsResolver.PACK_WESEP_TSE -> {
                WESEP_TSE_CANDIDATES.forEach { out.add(File(modelsDir, it)) }
            }
            ModelRequirementsResolver.PACK_MT_UNIVERSAL_HYMT -> {
                UniversalGgufMtEngine.detectHyMtFile(modelsDir, 0L)?.let { out.add(it) }
                out.add(File(modelsDir, "mt-universal/Hy-MT2-1.8B-Q4_K_M.gguf"))
                out.add(File(modelsDir, "hymt/Hy-MT2-1.8B-Q4_K_M.gguf"))
                out.add(File(modelsDir, "Hy-MT2-1.8B-Q4_K_M.gguf"))
            }
            ModelRequirementsResolver.PACK_MT_UNIVERSAL_GEMMA -> {
                UniversalGgufMtEngine.detectTranslateGemmaFile(modelsDir, 0L)?.let { out.add(it) }
                out.add(File(modelsDir, "mt-universal/translategemma-4b-it.Q4_K_M.gguf"))
                out.add(File(modelsDir, "translategemma/translategemma-4b-it.Q4_K_M.gguf"))
                out.add(File(modelsDir, "translategemma-4b-it.Q4_K_M.gguf"))
            }
        }
        return out.toList()
    }

    private fun resolvePackFiles(pack: ModelPackDescriptor): List<ModelPackFile> =
        if (pack.files.isNotEmpty()) {
            pack.files
        } else {
            listOf(
                ModelPackFile(
                    localRelativePath = pack.fileName,
                    downloadRelativePath = pack.downloadRelativePath,
                    expectedSha256Prefix = pack.expectedSha256Prefix,
                    sizeBytesEstimate = pack.diskMb.coerceAtLeast(1).toLong() * BYTES_PER_MB,
                )
            )
        }

    private fun resolveArchiveTargetDir(pack: ModelPackDescriptor, fallbackFile: File): File = when (pack.id) {
        ModelRequirementsResolver.PACK_PIPER_EN,
        ModelRequirementsResolver.PACK_PIPER_DE,
        ModelRequirementsResolver.PACK_PIPER_ES,
        ModelRequirementsResolver.PACK_PIPER_FR,
        ModelRequirementsResolver.PACK_PIPER_RU,
        ModelRequirementsResolver.PACK_PIPER_LT,
        ModelRequirementsResolver.PACK_PARAKEET_TDT_V3,
        ModelRequirementsResolver.PACK_COHERE_NANO,
        ModelRequirementsResolver.PACK_ZIPFORMER_FR,
        ModelRequirementsResolver.PACK_ZIPFORMER_EN,
        ModelRequirementsResolver.PACK_ZIPFORMER_DE,
        ModelRequirementsResolver.PACK_ZIPFORMER_ES -> modelsDir
        else -> fallbackFile.parentFile ?: modelsDir
    }

    private fun friendlyDownloadError(e: Exception): String {
        val raw = e.message.orEmpty()
        return when {
            raw.contains("HTTP 404") -> "Model file not found on server (404)"
            raw.contains("HTTP 401") || raw.contains("HTTP 403") -> "Server denied access ($raw)"
            raw.contains("Failed to connect") || raw.contains("Unable to resolve host") || raw.contains("Connection refused") ->
                "Model server unreachable — check Pack Server URL or use Import from file"
            raw.contains("timeout", ignoreCase = true) -> "Download timed out — tap Retry to resume"
            raw.isNotBlank() -> raw
            else -> e.javaClass.simpleName
        }
    }

    private fun updatePack(id: String, transform: (ModelPackDescriptor) -> ModelPackDescriptor) {
        _packs.update { list -> list.map { if (it.id == id) transform(it) else it } }
    }

    companion object {
        private const val PROGRESS_THROTTLE_MS = 120L
        private const val PROGRESS_MIN_DELTA = 0.01f
        private const val MIN_MODEL_FILE_BYTES = 1024L
        private const val BYTES_PER_MB = 1024L * 1024L
        const val DISK_SAFETY_BUFFER_MB = 300

        private val ACTIVE_TRANSITION_STATES = setOf(
            ModelPackState.QUEUED,
            ModelPackState.DOWNLOADING,
            ModelPackState.VERIFYING,
            ModelPackState.EXTRACTING,
        )

        val BUNDLED_ASSET_PATHS: Map<String, String> = mapOf(
            "speaker_redimnet2_b3" to SherpaSpeakerEmbedding.BUNDLED_REDIMNET_ASSET_PATH,
        )

        private val SORTFORMER_CANDIDATES = listOf(
            "sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.int8.onnx",
            "diar_streaming_sortformer_4spk-v2.1.int8.onnx",
            "sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.onnx",
            "diar_streaming_sortformer_4spk-v2.1.onnx",
        )

        private val TIGER_CANDIDATES = listOf(
            "separation/tiger_small_16k_opt.onnx",
            "separation/tiger-speech-small/tiger_small_16k_opt.onnx",
            "separation/tiger_ss_16k.onnx",
            "separation/tiger-speech/tiger_ss_16k.onnx",
            "tiger_small_16k_opt.onnx",
            "tiger_ss_16k.onnx",
        )

        private val WESEP_TSE_CANDIDATES = listOf(
            "separation/wesep_tse_full_int8.onnx",
            "separation/wesep-bsrnn-ecapa-onnx/wesep_tse_full_int8.onnx",
            "separation/wesep_bsrnn_ecapa_tse.onnx",
            "separation/wesep-bsrnn-ecapa-onnx/model.onnx",
            "wesep_tse_full_int8.onnx",
            "wesep_bsrnn_ecapa_tse.onnx",
        )

        private val REDIMNET_CANDIDATES = listOf(
            SherpaSpeakerEmbedding.BUNDLED_REDIMNET_FILE_NAME,
            "redimnet2.onnx",
            "sherpa/${SherpaSpeakerEmbedding.BUNDLED_REDIMNET_FILE_NAME}",
        )

        private val CAMPPLUS_CANDIDATES = listOf(
            "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
            "campplus.onnx",
            "wespeaker.onnx",
        )

        fun isSupportedArchivePath(path: String): Boolean {
            val lower = path.lowercase()
            return lower.endsWith(".zip") || lower.endsWith(".tar.gz") || lower.endsWith(".tgz")
        }

        internal fun extractArchiveSafely(archiveFile: File, archiveNameHint: String, targetDir: File) {
            targetDir.mkdirs()
            val canonicalTarget = targetDir.canonicalFile
            val lower = archiveNameHint.lowercase()
            when {
                lower.endsWith(".zip") -> {
                    ZipInputStream(BufferedInputStream(FileInputStream(archiveFile))).use { zis ->
                        while (true) {
                            val entry = zis.nextEntry ?: break
                            val outFile = resolveSafeArchiveEntry(canonicalTarget, entry.name)
                            if (entry.isDirectory) {
                                outFile.mkdirs()
                            } else {
                                outFile.parentFile?.mkdirs()
                                FileOutputStream(outFile).use { fos -> copyStream(zis, fos) }
                            }
                            zis.closeEntry()
                        }
                    }
                }
                lower.endsWith(".tar.gz") || lower.endsWith(".tgz") -> {
                    GZIPInputStream(BufferedInputStream(FileInputStream(archiveFile))).use { gis ->
                        extractTarStreamSafely(gis, canonicalTarget)
                    }
                }
                else -> throw IllegalArgumentException("Unsupported archive format: $archiveNameHint")
            }
        }

        private fun resolveSafeArchiveEntry(canonicalTargetDir: File, entryName: String): File {
            val cleaned = entryName.trimStart('/')
            val outFile = File(canonicalTargetDir, cleaned).canonicalFile
            val targetPrefix = canonicalTargetDir.path + File.separator
            if (outFile.path != canonicalTargetDir.path && !outFile.path.startsWith(targetPrefix)) {
                throw SecurityException("Blocked archive path traversal: $entryName")
            }
            return outFile
        }

        private fun extractTarStreamSafely(input: InputStream, canonicalTargetDir: File) {
            val header = ByteArray(512)
            val buf = ByteArray(32 * 1024)
            while (true) {
                val read = readFullyOrEof(input, header)
                if (read < 512 || header.all { it == 0.toByte() }) break
                val name = parseTarString(header, 0, 100)
                val prefix = parseTarString(header, 345, 155)
                val fullName = if (prefix.isNotEmpty()) "$prefix/$name" else name
                val sizeStr = parseTarString(header, 124, 12).trim()
                val size = if (sizeStr.isEmpty()) 0L else runCatching { sizeStr.toLong(8) }.getOrDefault(0L)
                val typeFlag = header[156].toInt().toChar()

                if (fullName.isNotEmpty()) {
                    val outFile = resolveSafeArchiveEntry(canonicalTargetDir, fullName)
                    if (typeFlag == '5' || fullName.endsWith("/")) {
                        outFile.mkdirs()
                    } else if (typeFlag == '0' || typeFlag == '\u0000') {
                        outFile.parentFile?.mkdirs()
                        FileOutputStream(outFile).use { fos ->
                            var remaining = size
                            while (remaining > 0L) {
                                val want = minOf(buf.size.toLong(), remaining).toInt()
                                val n = input.read(buf, 0, want)
                                if (n <= 0) break
                                fos.write(buf, 0, n)
                                remaining -= n
                            }
                        }
                    } else {
                        skipExact(input, size)
                    }
                } else {
                    skipExact(input, size)
                }
                val padding = (512L - (size % 512L)) % 512L
                if (padding > 0L) skipExact(input, padding)
            }
        }

        private fun readFullyOrEof(input: InputStream, dst: ByteArray): Int {
            var offset = 0
            while (offset < dst.size) {
                val n = input.read(dst, offset, dst.size - offset)
                if (n <= 0) break
                offset += n
            }
            return offset
        }

        private fun skipExact(input: InputStream, bytes: Long) {
            var remaining = bytes
            val sink = ByteArray(4096)
            while (remaining > 0L) {
                val n = input.read(sink, 0, minOf(sink.size.toLong(), remaining).toInt())
                if (n <= 0) break
                remaining -= n
            }
        }

        private fun parseTarString(buf: ByteArray, offset: Int, maxLen: Int): String {
            var end = offset
            val limit = minOf(buf.size, offset + maxLen)
            while (end < limit && buf[end] != 0.toByte()) end++
            return String(buf, offset, end - offset, Charsets.UTF_8).trim()
        }

        private fun copyStream(input: InputStream, output: FileOutputStream) {
            val buf = ByteArray(32 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                output.write(buf, 0, n)
            }
        }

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

        private fun marianPack(spec: ModelRequirementsResolver.MarianPairSpec): ModelPackDescriptor {
            val pair = "${spec.src}_${spec.tgt}"
            return ModelPackDescriptor(
                id = spec.packId,
                title = "MarianMT ${spec.displayLabel} (KV-INT4 .pte)",
                subtitle = "ExecuTorch XNNPACK/KleidiAI pruned KV-cache INT4 (~${spec.diskMb} MB · 3 files)",
                fileName = "opus_mt_${pair}_enc_kv_int4.pte",
                diskMb = spec.diskMb,
                ramMb = spec.ramMb,
                expectedSha256Prefix = "",
                downloadRelativePath = "executorch/opus_mt_${pair}_enc_kv_int4.pte",
                category = ModelPackCategory.TRANSLATION,
                files = listOf(
                    ModelPackFile(
                        localRelativePath = "opus_mt_${pair}_enc_kv_int4.pte",
                        downloadRelativePath = "executorch/opus_mt_${pair}_enc_kv_int4.pte",
                        sizeBytesEstimate = (spec.diskMb * 0.45 * BYTES_PER_MB).toLong(),
                    ),
                    ModelPackFile(
                        localRelativePath = "opus_mt_${pair}_dec_kv_int4.pte",
                        downloadRelativePath = "executorch/opus_mt_${pair}_dec_kv_int4.pte",
                        sizeBytesEstimate = (spec.diskMb * 0.52 * BYTES_PER_MB).toLong(),
                    ),
                    ModelPackFile(
                        localRelativePath = "opus_mt_${pair}_sp.json",
                        downloadRelativePath = "executorch/opus_mt_${pair}_sp.json",
                        sizeBytesEstimate = 2L * BYTES_PER_MB,
                    ),
                ),
            )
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
                category = ModelPackCategory.OPTIONAL,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_PARAKEET_TDT_V3,
                title = "NVIDIA Parakeet TDT 0.6B v3 (INT8)",
                subtitle = "Primary on-device ASR · 25 European languages auto-detected",
                fileName = "parakeet-tdt-v3/encoder.int8.onnx",
                diskMb = 640,
                ramMb = 520,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx",
                category = ModelPackCategory.ASR,
                files = listOf(
                    ModelPackFile(
                        localRelativePath = "parakeet-tdt-v3/encoder.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx",
                        sizeBytesEstimate = 622L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "parakeet-tdt-v3/decoder.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/decoder.int8.onnx",
                        sizeBytesEstimate = 11L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "parakeet-tdt-v3/joiner.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/joiner.int8.onnx",
                        sizeBytesEstimate = 6L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "parakeet-tdt-v3/tokens.txt",
                        downloadRelativePath = "sherpa/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/tokens.txt",
                        sizeBytesEstimate = 128 * 1024L,
                    ),
                ),
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_COHERE_NANO,
                title = "Cohere Transcribe 2.0 Nano (INT8)",
                subtitle = "Max Accuracy on-device ASR · 14 languages",
                fileName = "cohere-transcribe-2.0-nano/cohere-encoder.int8.onnx",
                diskMb = 680,
                ramMb = 560,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx",
                category = ModelPackCategory.ASR,
                files = listOf(
                    ModelPackFile(
                        localRelativePath = "cohere-transcribe-2.0-nano/cohere-encoder.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-encoder.int8.onnx",
                        sizeBytesEstimate = 420L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "cohere-transcribe-2.0-nano/cohere-decoder.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-cohere-transcribe-2.0-nano-int8/cohere-decoder.int8.onnx",
                        sizeBytesEstimate = 259L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "cohere-transcribe-2.0-nano/tokens.txt",
                        downloadRelativePath = "sherpa/sherpa-onnx-cohere-transcribe-2.0-nano-int8/tokens.txt",
                        sizeBytesEstimate = 256 * 1024L,
                    ),
                ),
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_ZIPFORMER_FR,
                title = "Streaming Zipformer (French INT8)",
                subtitle = "Ultra-low RAM streaming transducer fallback for French",
                fileName = "zipformer-fr/encoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
                diskMb = 120,
                ramMb = 220,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-fr-2023-04-14/encoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
                category = ModelPackCategory.ASR,
                files = listOf(
                    ModelPackFile(
                        localRelativePath = "zipformer-fr/encoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-fr-2023-04-14/encoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
                        sizeBytesEstimate = 110L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "zipformer-fr/decoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-fr-2023-04-14/decoder-epoch-29-avg-9-with-averaged-model.int8.onnx",
                        sizeBytesEstimate = 5L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "zipformer-fr/joiner-epoch-29-avg-9-with-averaged-model.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-fr-2023-04-14/joiner-epoch-29-avg-9-with-averaged-model.int8.onnx",
                        sizeBytesEstimate = 4L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "zipformer-fr/tokens.txt",
                        downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-fr-2023-04-14/tokens.txt",
                        sizeBytesEstimate = 64 * 1024L,
                    ),
                ),
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_ZIPFORMER_EN,
                title = "Streaming Zipformer (English INT8)",
                subtitle = "Ultra-low RAM streaming transducer fallback for English",
                fileName = "zipformer-en/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                diskMb = 95,
                ramMb = 210,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-en-2023-06-26/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                category = ModelPackCategory.ASR,
                files = listOf(
                    ModelPackFile(
                        localRelativePath = "zipformer-en/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-en-2023-06-26/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                        sizeBytesEstimate = 88L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "zipformer-en/decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-en-2023-06-26/decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                        sizeBytesEstimate = 4L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "zipformer-en/joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                        downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-en-2023-06-26/joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                        sizeBytesEstimate = 3L * BYTES_PER_MB,
                    ),
                    ModelPackFile(
                        localRelativePath = "zipformer-en/tokens.txt",
                        downloadRelativePath = "sherpa/sherpa-onnx-streaming-zipformer-en-2023-06-26/tokens.txt",
                        sizeBytesEstimate = 64 * 1024L,
                    ),
                ),
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_ZIPFORMER_DE,
                title = "Streaming Zipformer (German INT8)",
                subtitle = "Ultra-low RAM streaming transducer fallback for German",
                fileName = "zipformer-de/encoder.int8.onnx",
                diskMb = 95,
                ramMb = 210,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/zipformer-de/encoder.int8.onnx",
                category = ModelPackCategory.ASR,
                files = listOf(
                    ModelPackFile("zipformer-de/encoder.int8.onnx", "sherpa/zipformer-de/encoder.int8.onnx", sizeBytesEstimate = 88L * BYTES_PER_MB),
                    ModelPackFile("zipformer-de/decoder.int8.onnx", "sherpa/zipformer-de/decoder.int8.onnx", sizeBytesEstimate = 4L * BYTES_PER_MB),
                    ModelPackFile("zipformer-de/joiner.int8.onnx", "sherpa/zipformer-de/joiner.int8.onnx", sizeBytesEstimate = 3L * BYTES_PER_MB),
                    ModelPackFile("zipformer-de/tokens.txt", "sherpa/zipformer-de/tokens.txt", sizeBytesEstimate = 64 * 1024L),
                ),
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_ZIPFORMER_ES,
                title = "Streaming Zipformer (Spanish INT8)",
                subtitle = "Ultra-low RAM streaming transducer fallback for Spanish",
                fileName = "zipformer-es/encoder.int8.onnx",
                diskMb = 95,
                ramMb = 210,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/zipformer-es/encoder.int8.onnx",
                category = ModelPackCategory.ASR,
                files = listOf(
                    ModelPackFile("zipformer-es/encoder.int8.onnx", "sherpa/zipformer-es/encoder.int8.onnx", sizeBytesEstimate = 88L * BYTES_PER_MB),
                    ModelPackFile("zipformer-es/decoder.int8.onnx", "sherpa/zipformer-es/decoder.int8.onnx", sizeBytesEstimate = 4L * BYTES_PER_MB),
                    ModelPackFile("zipformer-es/joiner.int8.onnx", "sherpa/zipformer-es/joiner.int8.onnx", sizeBytesEstimate = 3L * BYTES_PER_MB),
                    ModelPackFile("zipformer-es/tokens.txt", "sherpa/zipformer-es/tokens.txt", sizeBytesEstimate = 64 * 1024L),
                ),
            ),
            *ModelRequirementsResolver.MARIAN_MT_PAIRS.map(::marianPack).toTypedArray(),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_MT_UNIVERSAL_HYMT,
                title = "HY-MT2 1.8B Universal (Q4_K_M)",
                subtitle = "Single fast GGUF for 33+ languages · ~0.7 s · no per-pair packs (~1.1 GB)",
                fileName = "mt-universal/Hy-MT2-1.8B-Q4_K_M.gguf",
                diskMb = 1081,
                ramMb = 1350,
                expectedSha256Prefix = "",
                downloadRelativePath = "mt-universal/Hy-MT2-1.8B-Q4_K_M.gguf",
                category = ModelPackCategory.TRANSLATION,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_MT_UNIVERSAL_GEMMA,
                title = "TranslateGemma 4B Universal (Q4_K_M)",
                subtitle = "Single GGUF for 55+ languages incl. Lithuanian & Russian (~2.4 GB)",
                fileName = "mt-universal/translategemma-4b-it.Q4_K_M.gguf",
                diskMb = 2375,
                ramMb = 2800,
                expectedSha256Prefix = "",
                downloadRelativePath = "mt-universal/translategemma-4b-it.Q4_K_M.gguf",
                category = ModelPackCategory.TRANSLATION,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_NEUTTS_BACKBONE,
                title = "NeuTTS Mini 1 Backbone (Q8_0)",
                subtitle = "9-language streaming TTS + native word timings (~52 MB)",
                fileName = "neutts-backbone-q8_0.gguf",
                diskMb = 52,
                ramMb = 120,
                expectedSha256Prefix = "",
                downloadRelativePath = "neutts/neutts-backbone-q8_0.gguf",
                category = ModelPackCategory.TTS,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_NEUTTS_DECODER,
                title = "NeuTTS Mini 1 Decoder (Q8_0)",
                subtitle = "24 kHz neural audio codec decoder (~29 MB)",
                fileName = "neutts-decoder-q8_0.gguf",
                diskMb = 29,
                ramMb = 86,
                expectedSha256Prefix = "",
                downloadRelativePath = "neutts/neutts-decoder-q8_0.gguf",
                category = ModelPackCategory.TTS,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_NEUTTS_VOICE_ENCODER,
                title = "NeuTTS Mini 1 Voice Cloner (Q8_0)",
                subtitle = "Zero-shot on-device ~3 s speaker voice cloning (~47 MB, Apache 2.0)",
                fileName = "neutts-voice-encoder-q8_0.gguf",
                diskMb = 47,
                ramMb = 90,
                expectedSha256Prefix = "",
                downloadRelativePath = "neutts/neutts-voice-encoder-q8_0.gguf",
                category = ModelPackCategory.TTS,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_PIPER_EN,
                title = "Piper VITS Voice (English · Fallback)",
                subtitle = "Phoneme-aligned neural TTS fallback for English",
                fileName = "vits-piper-en_US-amy-medium.onnx",
                diskMb = 64,
                ramMb = 95,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/vits-piper-en_US-amy-medium.tar.gz",
                category = ModelPackCategory.TTS,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_PIPER_DE,
                title = "Piper VITS Voice (German · Fallback)",
                subtitle = "Phoneme-aligned neural TTS fallback for German",
                fileName = "piper-de/de_DE-thorsten-medium.onnx",
                diskMb = 64,
                ramMb = 95,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/vits-piper-de_DE-thorsten-medium.tar.gz",
                category = ModelPackCategory.TTS,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_PIPER_ES,
                title = "Piper VITS Voice (Spanish · Fallback)",
                subtitle = "Phoneme-aligned neural TTS fallback for Spanish",
                fileName = "piper-es/es_ES-davefx-medium.onnx",
                diskMb = 64,
                ramMb = 95,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/vits-piper-es_ES-davefx-medium.tar.gz",
                category = ModelPackCategory.TTS,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_PIPER_FR,
                title = "Piper VITS Voice (French · Fallback)",
                subtitle = "Phoneme-aligned neural TTS fallback for French",
                fileName = "piper-fr/fr_FR-siwis-medium.onnx",
                diskMb = 64,
                ramMb = 95,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/vits-piper-fr_FR-siwis-medium.tar.gz",
                category = ModelPackCategory.TTS,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_PIPER_RU,
                title = "Piper VITS Voice (Russian)",
                subtitle = "Phoneme-aligned on-device neural TTS for Russian",
                fileName = "piper-ru/ru_RU-irina-medium.onnx",
                diskMb = 64,
                ramMb = 95,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/vits-piper-ru_RU-irina-medium.tar.gz",
                category = ModelPackCategory.TTS,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_PIPER_LT,
                title = "Piper VITS Voice (Lithuanian)",
                subtitle = "Phoneme-aligned on-device neural TTS for Lithuanian",
                fileName = "piper-lt/lt_LT-gytis-medium.onnx",
                diskMb = 64,
                ramMb = 95,
                expectedSha256Prefix = "",
                downloadRelativePath = "sherpa/vits-piper-lt_LT-gytis-medium.tar.gz",
                category = ModelPackCategory.TTS,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_SORTFORMER_V21,
                title = "Streaming Sortformer v2.1 (INT8)",
                subtitle = "4-speaker frame-streaming diarizer & overlap detector (~173 MB)",
                fileName = "sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.int8.onnx",
                diskMb = 173,
                ramMb = 210,
                expectedSha256Prefix = "",
                downloadRelativePath = "diarization/sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.int8.onnx",
                category = ModelPackCategory.DIARIZATION_SEPARATION,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_TIGER_SMALL,
                title = "TIGER-small 16k Speech Separator",
                subtitle = "Blind 2-speaker overlap separation (+13.2 dB SI-SDRi, ~8 MB)",
                fileName = "separation/tiger_small_16k_opt.onnx",
                diskMb = 8,
                ramMb = 45,
                expectedSha256Prefix = "",
                downloadRelativePath = "separation/tiger-speech-small/tiger_small_16k_opt.onnx",
                category = ModelPackCategory.DIARIZATION_SEPARATION,
            ),
            ModelPackDescriptor(
                id = ModelRequirementsResolver.PACK_WESEP_TSE,
                title = "WeSep BSRNN Target Speaker Extraction (INT8)",
                subtitle = "Voiceprint-guided 3+ speaker / focused extraction (+14.0 dB SI-SDRi)",
                fileName = "separation/wesep_tse_full_int8.onnx",
                diskMb = 17,
                ramMb = 70,
                expectedSha256Prefix = "",
                downloadRelativePath = "separation/wesep-bsrnn-ecapa-onnx/wesep_tse_full_int8.onnx",
                category = ModelPackCategory.DIARIZATION_SEPARATION,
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
                category = ModelPackCategory.BUILT_IN,
                isBuiltIn = true,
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
                category = ModelPackCategory.OPTIONAL,
            ),
        )
    }
}
