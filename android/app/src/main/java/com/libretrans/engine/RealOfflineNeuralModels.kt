package com.libretrans.engine

import android.content.Context
import android.util.Log
import com.libretrans.nativecore.LibreTransNative
import com.k2fsa.sherpa.onnx.FastClusteringConfig
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineCohereTranscribeModelConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSpeakerDiarization
import com.k2fsa.sherpa.onnx.OfflineSpeakerDiarizationConfig
import com.k2fsa.sherpa.onnx.OfflineSpeakerSegmentationModelConfig
import com.k2fsa.sherpa.onnx.OfflineSpeakerSegmentationPyannoteModelConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sqrt

class SherpaZipformerAsr(private val modelsDir: File) : AutoCloseable {
    private data class ResolvedFiles(val enc: File, val dec: File, val join: File, val tokens: File)
    private data class CachedRecognizer(val rec: OnlineRecognizer, val threads: Int)

    private val rwLock = ReentrantReadWriteLock()
    private val recognizers = ConcurrentHashMap<String, CachedRecognizer>()
    private val lruOrder = ArrayDeque<String>()
    private val resolvedCache = ConcurrentHashMap<String, ResolvedFiles>()

    companion object {
        private const val MAX_CACHED_LANGS = 2
    }

    fun invalidateCache() {
        resolvedCache.clear()
    }

    private fun resolveDir(lang: String): File? =
        ModelRequirementsResolver.zipformerCandidateDirs(lang)
            .map { File(modelsDir, it) }
            .firstOrNull { it.isDirectory }

    private fun findFile(dir: File, prefix: String, suffix: String): File? {
        val files = dir.listFiles() ?: return null
        return files.firstOrNull { it.name.startsWith(prefix) && it.name.endsWith(suffix) }
            ?: files.firstOrNull { it.name.startsWith(prefix) && it.name.endsWith(".onnx") }
    }

    private fun resolveFiles(lang: String): ResolvedFiles? {
        resolvedCache[lang]?.takeIf { it.enc.exists() && it.dec.exists() && it.join.exists() && it.tokens.exists() }
            ?.let { return it }
        val dir = resolveDir(lang) ?: return null
        val enc = findFile(dir, "encoder", ".int8.onnx") ?: return null
        val dec = findFile(dir, "decoder", ".int8.onnx") ?: return null
        val join = findFile(dir, "joiner", ".int8.onnx") ?: return null
        val tokens = File(dir, "tokens.txt").takeIf { it.exists() } ?: return null
        return ResolvedFiles(enc, dec, join, tokens).also { resolvedCache[lang] = it }
    }

    fun isAvailable(lang: String): Boolean = resolveFiles(lang) != null

    fun isLoaded(lang: String): Boolean = recognizers.containsKey(lang)

    fun warmUp(lang: String, numThreads: Int = 3) {
        val targetThreads = numThreads.coerceIn(1, 3)
        val files = resolveFiles(lang) ?: return
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            val existing = recognizers[lang]
            if (existing == null || existing.threads != targetThreads) {
                if (existing != null) {
                    runCatching { existing.rec.release() }
                    recognizers.remove(lang)
                    synchronized(lruOrder) { lruOrder.remove(lang) }
                }
                while (recognizers.size >= MAX_CACHED_LANGS) {
                    val victim = synchronized(lruOrder) { lruOrder.removeFirstOrNull() } ?: break
                    recognizers.remove(victim)?.let { runCatching { it.rec.release() } }
                }
                recognizers[lang] = CachedRecognizer(createRecognizer(files, targetThreads), targetThreads)
            }
            touchLru(lang)
        } catch (_: Throwable) {
        } finally {
            wl.unlock()
        }
    }

    private fun touchLru(lang: String) {
        synchronized(lruOrder) {
            lruOrder.remove(lang)
            lruOrder.addLast(lang)
        }
    }

    private fun createRecognizer(files: ResolvedFiles, numThreads: Int): OnlineRecognizer {
        val cfg = OnlineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = 16_000, featureDim = 80),
            modelConfig = OnlineModelConfig(
                transducer = OnlineTransducerModelConfig(
                    encoder = files.enc.absolutePath,
                    decoder = files.dec.absolutePath,
                    joiner = files.join.absolutePath,
                ),
                tokens = files.tokens.absolutePath,
                numThreads = numThreads,
                provider = "cpu",
            ),
            decodingMethod = "greedy_search",
            enableEndpoint = false,
        )
        return OnlineRecognizer(assetManager = null, config = cfg)
    }

    fun transcribe16k(pcm16k: FloatArray, lang: String, numThreads: Int = 3): String? {
        val targetThreads = numThreads.coerceIn(1, 3)
        val rl = rwLock.readLock()
        rl.lock()
        val fast = recognizers[lang]
        if (fast != null && fast.threads == targetThreads) {
            return try {
                touchLru(lang)
                runDecode(fast.rec, pcm16k)
            } finally {
                rl.unlock()
            }
        }
        rl.unlock()

        val wl = rwLock.writeLock()
        wl.lock()
        val rec: OnlineRecognizer
        try {
            val existing = recognizers[lang]
            if (existing != null && existing.threads == targetThreads) {
                rec = existing.rec
            } else {
                if (existing != null) {
                    runCatching { existing.rec.release() }
                    recognizers.remove(lang)
                    synchronized(lruOrder) { lruOrder.remove(lang) }
                }
                val files = resolveFiles(lang) ?: return null
                while (recognizers.size >= MAX_CACHED_LANGS) {
                    val victim = synchronized(lruOrder) { lruOrder.removeFirstOrNull() } ?: break
                    recognizers.remove(victim)?.let { runCatching { it.rec.release() } }
                }
                rec = createRecognizer(files, targetThreads)
                recognizers[lang] = CachedRecognizer(rec, targetThreads)
            }
            touchLru(lang)
            rl.lock()
        } finally {
            wl.unlock()
        }
        return try {
            runDecode(rec, pcm16k)
        } finally {
            rl.unlock()
        }
    }

    private fun runDecode(rec: OnlineRecognizer, pcm16k: FloatArray): String {
        val stream = rec.createStream()
        return try {
            stream.acceptWaveform(pcm16k, 16_000)
            stream.acceptWaveform(FloatArray(6400), 16_000)
            stream.inputFinished()
            while (rec.isReady(stream)) {
                rec.decode(stream)
            }
            rec.getResult(stream).text.trim()
        } finally {
            stream.release()
        }
    }

    override fun close() {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            recognizers.values.forEach { runCatching { it.rec.release() } }
            recognizers.clear()
            synchronized(lruOrder) { lruOrder.clear() }
        } finally {
            wl.unlock()
        }
    }
}

class SherpaParakeetTdtAsr(private val modelsDir: File) : AutoCloseable {
    private data class ResolvedFiles(val enc: File, val dec: File, val join: File, val tokens: File)

    private val rwLock = ReentrantReadWriteLock()
    @Volatile
    private var recognizer: OfflineRecognizer? = null
    @Volatile
    private var resolvedCache: ResolvedFiles? = null

    fun invalidateCache() {
        resolvedCache = null
    }

    private fun resolveDir(): File? =
        listOf("parakeet-tdt-v3", "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
            .map { File(modelsDir, it) }
            .firstOrNull { it.isDirectory }

    private fun findByPrefix(files: List<File>, prefix: String): File? =
        files.firstOrNull { it.name.startsWith(prefix) && it.name.endsWith(".int8.onnx") }
            ?: files.firstOrNull { it.name.startsWith(prefix) && it.name.endsWith(".onnx") }

    private fun resolveFiles(): ResolvedFiles? {
        resolvedCache?.takeIf { it.enc.exists() && it.dec.exists() && it.join.exists() && it.tokens.exists() }
            ?.let { return it }
        val dir = resolveDir() ?: return null
        val files = dir.listFiles()?.toList().orEmpty()
        val enc = findByPrefix(files, "encoder") ?: return null
        val dec = findByPrefix(files, "decoder") ?: return null
        val join = findByPrefix(files, "joiner") ?: return null
        val tokens = File(dir, "tokens.txt").takeIf { it.exists() } ?: return null
        return ResolvedFiles(enc, dec, join, tokens).also { resolvedCache = it }
    }

    fun isAvailable(): Boolean = resolveFiles() != null

    fun isLoaded(): Boolean = recognizer != null

    private fun ensureLoadedLocked(numThreads: Int): OfflineRecognizer? {
        recognizer?.let { return it }
        val files = resolveFiles() ?: return null
        LibreTransNative.prefaultFileParallel(files.enc.absolutePath, 4)
        val cfg = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = 16_000, featureDim = 80),
            modelConfig = OfflineModelConfig(
                transducer = OfflineTransducerModelConfig(
                    encoder = files.enc.absolutePath,
                    decoder = files.dec.absolutePath,
                    joiner = files.join.absolutePath,
                ),
                tokens = files.tokens.absolutePath,
                modelType = "nemo_transducer",
                numThreads = numThreads.coerceIn(1, 6),
                provider = "cpu",
            ),
            decodingMethod = "greedy_search",
        )
        return OfflineRecognizer(assetManager = null, config = cfg).also { recognizer = it }
    }

    fun warmUp(numThreads: Int = 4) {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            runCatching { ensureLoadedLocked(numThreads) }
        } finally {
            wl.unlock()
        }
    }

    fun transcribe16k(pcm16k: FloatArray, numThreads: Int = 4): String? {
        val rl = rwLock.readLock()
        rl.lock()
        val fast = recognizer
        if (fast != null) {
            return try {
                runDecode(fast, pcm16k)
            } finally {
                rl.unlock()
            }
        }
        rl.unlock()

        val wl = rwLock.writeLock()
        wl.lock()
        val rec: OfflineRecognizer
        try {
            rec = ensureLoadedLocked(numThreads) ?: return null
            rl.lock()
        } finally {
            wl.unlock()
        }
        return try {
            runDecode(rec, pcm16k)
        } finally {
            rl.unlock()
        }
    }

    private fun runDecode(rec: OfflineRecognizer, pcm16k: FloatArray): String {
        val stream = rec.createStream()
        return try {
            stream.acceptWaveform(pcm16k, 16_000)
            rec.decode(stream)
            rec.getResult(stream).text.trim()
        } finally {
            stream.release()
        }
    }

    override fun close() {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            recognizer?.let { runCatching { it.release() } }
            recognizer = null
        } finally {
            wl.unlock()
        }
    }
}

class SherpaCohereTranscribeAsr(private val modelsDir: File) : AutoCloseable {
    private data class ResolvedFiles(val enc: File, val dec: File, val tokens: File)

    private val rwLock = ReentrantReadWriteLock()
    @Volatile
    private var loadedLang: String? = null
    @Volatile
    private var recognizer: OfflineRecognizer? = null
    @Volatile
    private var resolvedCache: ResolvedFiles? = null

    fun invalidateCache() {
        resolvedCache = null
    }

    private fun resolveDir(): File? =
        listOf(
            "cohere-transcribe-2.0-nano",
            "sherpa-onnx-cohere-transcribe-2.0-nano-int8",
            "sherpa-onnx-cohere-transcribe-2.0-nano",
        ).map { File(modelsDir, it) }.firstOrNull { it.isDirectory }

    private fun findByContains(files: List<File>, needle: String): File? =
        files.firstOrNull { it.name.contains(needle) && it.name.endsWith(".int8.onnx") }
            ?: files.firstOrNull { it.name.contains(needle) && it.name.endsWith(".onnx") }

    private fun resolveFiles(): ResolvedFiles? {
        resolvedCache?.takeIf { it.enc.exists() && it.dec.exists() && it.tokens.exists() }
            ?.let { return it }
        val dir = resolveDir() ?: return null
        val files = dir.listFiles()?.toList().orEmpty()
        val enc = findByContains(files, "encoder") ?: return null
        val dec = findByContains(files, "decoder") ?: return null
        val tokens = File(dir, "tokens.txt").takeIf { it.exists() } ?: return null
        return ResolvedFiles(enc, dec, tokens).also { resolvedCache = it }
    }

    fun isAvailable(): Boolean = resolveFiles() != null

    fun isLoaded(lang: String): Boolean {
        val cleanLang = if (lang == "auto" || lang.isBlank()) "en" else lang
        return recognizer != null && loadedLang == cleanLang
    }

    private fun ensureLoadedLocked(lang: String, numThreads: Int): OfflineRecognizer? {
        val cleanLang = if (lang == "auto" || lang.isBlank()) "en" else lang
        if (loadedLang == cleanLang && recognizer != null) {
            return recognizer
        }
        val files = resolveFiles() ?: return null
        // LRU limit = 1 language: release previous before loading new to cap peak RAM.
        recognizer?.let { runCatching { it.release() } }
        recognizer = null
        loadedLang = null

        val cfg = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = 16_000, featureDim = 80),
            modelConfig = OfflineModelConfig(
                cohereTranscribe = OfflineCohereTranscribeModelConfig(
                    encoder = files.enc.absolutePath,
                    decoder = files.dec.absolutePath,
                    language = cleanLang,
                    usePunct = true,
                    useItn = true,
                ),
                tokens = files.tokens.absolutePath,
                numThreads = numThreads.coerceIn(1, 4),
                provider = "cpu",
            ),
            decodingMethod = "greedy_search",
        )
        val rec = OfflineRecognizer(assetManager = null, config = cfg)
        recognizer = rec
        loadedLang = cleanLang
        return rec
    }

    fun warmUp(lang: String, numThreads: Int = 4) {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            runCatching { ensureLoadedLocked(lang, numThreads) }
        } finally {
            wl.unlock()
        }
    }

    fun transcribe16k(pcm16k: FloatArray, lang: String, numThreads: Int = 4): String? {
        val cleanLang = if (lang == "auto" || lang.isBlank()) "en" else lang
        val rl = rwLock.readLock()
        rl.lock()
        val fast = if (loadedLang == cleanLang) recognizer else null
        if (fast != null) {
            return try {
                runDecode(fast, pcm16k)
            } finally {
                rl.unlock()
            }
        }
        rl.unlock()

        val wl = rwLock.writeLock()
        wl.lock()
        val rec: OfflineRecognizer
        try {
            rec = ensureLoadedLocked(cleanLang, numThreads) ?: return null
            rl.lock()
        } finally {
            wl.unlock()
        }
        return try {
            runDecode(rec, pcm16k)
        } finally {
            rl.unlock()
        }
    }

    private fun runDecode(rec: OfflineRecognizer, pcm16k: FloatArray): String {
        val stream = rec.createStream()
        return try {
            stream.acceptWaveform(pcm16k, 16_000)
            rec.decode(stream)
            rec.getResult(stream).text.trim()
        } finally {
            stream.release()
        }
    }

    override fun close() {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            recognizer?.let { runCatching { it.release() } }
            recognizer = null
            loadedLang = null
        } finally {
            wl.unlock()
        }
    }
}

class ExecuTorchMarianMt(private val modelsDir: File) : AutoCloseable {
    private data class ResolvedPair(val enc: File, val dec: File, val sp: File, val kvCache: Boolean)
    private data class PairBundle(
        val encoder: Module,
        val decoder: Module,
        val sp: MarianSentencePiece,
        val kvCache: Boolean,
    )

    private val rwLock = ReentrantReadWriteLock()
    private val bundles = ConcurrentHashMap<String, PairBundle>()
    private val lruOrder = ArrayDeque<String>()
    private val resolvedCache = ConcurrentHashMap<String, ResolvedPair>()

    companion object {
        private const val MAX_CACHED_PAIRS = 2
        private const val MAX_CHUNK_WORDS = 36
        private val SENTENCE_SPLIT_REGEX = Regex("(?<=[.!?。！？])\\s+")

        fun splitSentences(text: String): List<String> {
            val raw = text.trim()
                .split(SENTENCE_SPLIT_REGEX)
                .map { it.trim() }
                .filter { it.isNotEmpty() }
            if (raw.isEmpty()) return emptyList()
            val out = ArrayList<String>(raw.size)
            for (s in raw) {
                val words = s.split(Regex("\\s+")).filter { it.isNotEmpty() }
                if (words.size <= MAX_CHUNK_WORDS) {
                    out.add(s)
                } else {
                    var i = 0
                    while (i < words.size) {
                        val end = (i + MAX_CHUNK_WORDS).coerceAtMost(words.size)
                        out.add(words.subList(i, end).joinToString(" "))
                        i = end
                    }
                }
            }
            return out
        }

        private fun loadModuleMmap(path: String): Module {
            LibreTransNative.prefaultFileParallel(path, 4)
            return try {
                val mmapField = Module::class.java.getField("LOAD_MODE_MMAP")
                val mmapMode = mmapField.getInt(null)
                val loadMethod = Module::class.java.getMethod(
                    "load",
                    String::class.java,
                    Int::class.javaPrimitiveType,
                )
                loadMethod.invoke(null, path, mmapMode) as Module
            } catch (_: Throwable) {
                Module.load(path)
            }
        }

        private fun hasRepetitionCycle(tokens: List<Int>): Boolean {
            val n = tokens.size
            if (n >= 3 && tokens[n - 1] == tokens[n - 2] && tokens[n - 2] == tokens[n - 3]) {
                return true
            }
            if (n >= 4 && tokens[n - 1] == tokens[n - 3] && tokens[n - 2] == tokens[n - 4]) {
                return true
            }
            return false
        }
    }

    fun invalidateCache() {
        resolvedCache.clear()
    }

    private fun resolvePair(src: String, tgt: String): ResolvedPair? {
        val key = "${src}_${tgt}"
        resolvedCache[key]?.takeIf { it.enc.exists() && it.dec.exists() && it.sp.exists() }
            ?.let { return it }
        val sp = File(modelsDir, "opus_mt_${src}_${tgt}_sp.json")
        if (!sp.exists()) return null
        val kv4Enc = File(modelsDir, "opus_mt_${src}_${tgt}_enc_kv_int4.pte")
        val kv4Dec = File(modelsDir, "opus_mt_${src}_${tgt}_dec_kv_int4.pte")
        if (kv4Enc.exists() && kv4Dec.exists()) {
            return ResolvedPair(kv4Enc, kv4Dec, sp, kvCache = true).also { resolvedCache[key] = it }
        }
        val kvEnc = File(modelsDir, "opus_mt_${src}_${tgt}_enc_kv_int8.pte")
        val kvDec = File(modelsDir, "opus_mt_${src}_${tgt}_dec_kv_int8.pte")
        if (kvEnc.exists() && kvDec.exists()) {
            return ResolvedPair(kvEnc, kvDec, sp, kvCache = true).also { resolvedCache[key] = it }
        }
        val enc = File(modelsDir, "opus_mt_${src}_${tgt}_encoder.pte")
        val dec = File(modelsDir, "opus_mt_${src}_${tgt}_decoder.pte")
        if (!enc.exists() || !dec.exists()) return null
        return ResolvedPair(enc, dec, sp, kvCache = false).also { resolvedCache[key] = it }
    }

    fun isAvailable(src: String, tgt: String): Boolean = resolvePair(src, tgt) != null

    fun isLoaded(src: String, tgt: String): Boolean = bundles.containsKey("${src}_${tgt}")

    private fun touchLru(key: String) {
        synchronized(lruOrder) {
            lruOrder.remove(key)
            lruOrder.addLast(key)
        }
    }

    private fun ensureBundleLocked(src: String, tgt: String): PairBundle? {
        val key = "${src}_${tgt}"
        bundles[key]?.let {
            touchLru(key)
            return it
        }
        val pair = resolvePair(src, tgt) ?: return null
        while (bundles.size >= MAX_CACHED_PAIRS) {
            val victim = synchronized(lruOrder) { lruOrder.removeFirstOrNull() } ?: break
            bundles.remove(victim)?.let {
                runCatching { it.encoder.destroy() }
                runCatching { it.decoder.destroy() }
            }
        }
        val enc = loadModuleMmap(pair.enc.absolutePath)
        val dec = loadModuleMmap(pair.dec.absolutePath)
        val sp = MarianSentencePiece.load(pair.sp)
        val bundle = PairBundle(enc, dec, sp, pair.kvCache)
        bundles[key] = bundle
        touchLru(key)
        return bundle
    }

    fun warmUp(src: String, tgt: String) {
        if (src == tgt || src == "auto") return
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            runCatching { ensureBundleLocked(src, tgt) }
        } finally {
            wl.unlock()
        }
    }

    fun translate(
        text: String,
        src: String,
        tgt: String,
        beamWidth: Int = 1,
        isCancelled: () -> Boolean = { false },
    ): String? {
        if (src == tgt) return text
        if (isCancelled()) return null
        val key = "${src}_${tgt}"
        val rl = rwLock.readLock()
        rl.lock()
        val fast = bundles[key]
        if (fast != null) {
            return try {
                touchLru(key)
                translateWithBundle(fast, text, beamWidth, isCancelled)
            } finally {
                rl.unlock()
            }
        }
        rl.unlock()

        val wl = rwLock.writeLock()
        wl.lock()
        val bundle: PairBundle
        try {
            bundle = ensureBundleLocked(src, tgt) ?: return null
            rl.lock()
        } finally {
            wl.unlock()
        }
        return try {
            translateWithBundle(bundle, text, beamWidth, isCancelled)
        } finally {
            rl.unlock()
        }
    }

    private fun translateWithBundle(
        bundle: PairBundle,
        text: String,
        beamWidth: Int,
        isCancelled: () -> Boolean,
    ): String? = synchronized(bundle) {
        val sentences = splitSentences(text)
        if (sentences.size > 1) {
            val out = ArrayList<String>(sentences.size)
            for (s in sentences) {
                if (isCancelled()) return@synchronized null
                val tr = translateSingle(bundle, s, beamWidth, isCancelled) ?: return@synchronized null
                if (tr.isNotBlank()) out.add(tr)
            }
            return@synchronized out.joinToString(" ")
        }
        translateSingle(bundle, text.trim(), beamWidth, isCancelled)
    }

    private fun translateSingle(
        bundle: PairBundle,
        text: String,
        beamWidth: Int,
        isCancelled: () -> Boolean,
    ): String? {
        if (isCancelled()) return null
        val sp = bundle.sp

        val (encIds, encMask) = sp.encode(text)
        var srcTokens = 0
        for (m in encMask) if (m != 0L) srcTokens++

        val encShape = longArrayOf(1L, sp.encSeqLen.toLong())
        val encIdsTensor = Tensor.fromBlob(encIds, encShape)
        val encMaskTensor = Tensor.fromBlob(encMask, encShape)
        val encMaskEVal = EValue.from(encMaskTensor)
        val encOut = bundle.encoder.forward(EValue.from(encIdsTensor), encMaskEVal)
        if (encOut.isEmpty()) return null

        val capSteps = (sp.decSeqLen - 1).coerceAtLeast(1)
        val maxSteps = (srcTokens * 3 + 12).coerceIn(16.coerceAtMost(capSteps), capSteps)
        val effectiveBeam = beamWidth.coerceIn(1, 3)

        if (bundle.kvCache && encOut.size >= 2) {
            return translateSingleKv(bundle, sp, encOut[0], encOut[1], encMaskEVal, maxSteps, effectiveBeam, isCancelled)
        }

        val hiddenTensor = encOut[0].toTensor()
        val hiddenEVal = EValue.from(hiddenTensor)

        val decShape = longArrayOf(1L, sp.decSeqLen.toLong())
        val stepShape = longArrayOf(1L)
        val stepBuf = LongArray(1)

        if (effectiveBeam == 1) {
            val decIds = LongArray(sp.decSeqLen) { sp.padTokenId.toLong() }
            decIds[0] = sp.decoderStartTokenId.toLong()
            val generated = ArrayList<Int>(maxSteps)
            for (step in 0 until maxSteps) {
                if (isCancelled()) return null
                stepBuf[0] = step.toLong()
                val decTensor = Tensor.fromBlob(decIds, decShape)
                val stepTensor = Tensor.fromBlob(stepBuf, stepShape)
                val decOut = bundle.decoder.forward(
                    EValue.from(decTensor),
                    hiddenEVal,
                    encMaskEVal,
                    EValue.from(stepTensor),
                )
                if (decOut.isEmpty()) break
                val logits = decOut[0].toTensor().dataAsFloatArray

                val nextId = argmax(logits)
                if (nextId == sp.eosTokenId) break
                generated.add(nextId)
                if (hasRepetitionCycle(generated)) break
                if (step + 1 < sp.decSeqLen) decIds[step + 1] = nextId.toLong()
            }
            return sp.decode(generated)
        }

        data class Beam(val tokens: List<Int>, val logProb: Float, val finished: Boolean)
        var beams = listOf(Beam(listOf(sp.decoderStartTokenId), 0f, false))
        val decIds = LongArray(sp.decSeqLen)

        fun beamScore(beam: Beam): Float {
            val genLen = (beam.tokens.size - 1).coerceAtLeast(1) + if (beam.finished) 1 else 0
            val lenPenalty = ((5.0 + genLen.toDouble()) / 6.0).pow(0.6).toFloat()
            return beam.logProb / lenPenalty
        }

        for (step in 0 until maxSteps) {
            if (isCancelled()) return null
            if (beams.all { it.finished }) break
            stepBuf[0] = step.toLong()
            val stepEVal = EValue.from(Tensor.fromBlob(stepBuf, stepShape))
            val candidates = ArrayList<Beam>(beams.size * effectiveBeam)
            for (beam in beams) {
                if (beam.finished) {
                    candidates.add(beam)
                    continue
                }
                decIds.fill(sp.padTokenId.toLong())
                val copyLen = beam.tokens.size.coerceAtMost(sp.decSeqLen)
                for (i in 0 until copyLen) {
                    decIds[i] = beam.tokens[i].toLong()
                }
                val decTensor = Tensor.fromBlob(decIds, decShape)
                val decOut = bundle.decoder.forward(
                    EValue.from(decTensor),
                    hiddenEVal,
                    encMaskEVal,
                    stepEVal,
                )
                if (decOut.isEmpty()) continue
                val logits = decOut[0].toTensor().dataAsFloatArray

                val topK = topKLogSoftmax(logits, effectiveBeam)
                for ((tokId, lp) in topK) {
                    val isEos = tokId == sp.eosTokenId
                    val nextTokens = if (isEos) beam.tokens else beam.tokens + tokId
                    val repeated = !isEos && hasRepetitionCycle(nextTokens)
                    candidates.add(
                        Beam(
                            tokens = nextTokens,
                            logProb = beam.logProb + lp,
                            finished = isEos || repeated,
                        )
                    )
                }
            }
            beams = candidates.sortedByDescending { beamScore(it) }
                .take(effectiveBeam)
        }

        val best = beams.maxByOrNull { beamScore(it) }
            ?: return ""
        return sp.decode(best.tokens.drop(1))
    }

    private fun translateSingleKv(
        bundle: PairBundle,
        sp: MarianSentencePiece,
        crossK: EValue,
        crossV: EValue,
        encMaskEVal: EValue,
        maxSteps: Int,
        effectiveBeam: Int,
        isCancelled: () -> Boolean,
    ): String? {
        val crossShape = crossK.toTensor().shape()
        val nLayers = if (crossShape.size >= 4) crossShape[0] else 6L
        val nHeads = if (crossShape.size >= 4) crossShape[1] else 8L
        val headDim = if (crossShape.size >= 4) crossShape[3] else 64L
        val kvShape = longArrayOf(nLayers, nHeads, sp.decSeqLen.toLong(), headDim)
        val kvElems = (nLayers * nHeads * sp.decSeqLen * headDim).toInt()
        val zeroKv = FloatArray(kvElems)
        val tokShape = longArrayOf(1L, 1L)
        val stepShape = longArrayOf(1L)
        val tokBuf = LongArray(1)
        val stepBuf = LongArray(1)

        if (effectiveBeam == 1) {
            var selfK = EValue.from(Tensor.fromBlob(zeroKv, kvShape))
            var selfV = EValue.from(Tensor.fromBlob(zeroKv, kvShape))
            var curTok = sp.decoderStartTokenId.toLong()
            val generated = ArrayList<Int>(maxSteps)
            for (step in 0 until maxSteps) {
                if (isCancelled()) return null
                tokBuf[0] = curTok
                stepBuf[0] = step.toLong()
                val out = bundle.decoder.forward(
                    EValue.from(Tensor.fromBlob(tokBuf, tokShape)),
                    EValue.from(Tensor.fromBlob(stepBuf, stepShape)),
                    crossK,
                    crossV,
                    encMaskEVal,
                    selfK,
                    selfV,
                )
                val nextId: Int
                if (out.size >= 4) {
                    val topIds = out[0].toTensor().dataAsLongArray
                    selfK = EValue.from(Tensor.fromBlob(out[2].toTensor().dataAsFloatArray, kvShape))
                    selfV = EValue.from(Tensor.fromBlob(out[3].toTensor().dataAsFloatArray, kvShape))
                    nextId = if (topIds.isNotEmpty()) topIds[0].toInt() else sp.eosTokenId
                } else if (out.size >= 3) {
                    val logits = out[0].toTensor().dataAsFloatArray
                    selfK = EValue.from(Tensor.fromBlob(out[1].toTensor().dataAsFloatArray, kvShape))
                    selfV = EValue.from(Tensor.fromBlob(out[2].toTensor().dataAsFloatArray, kvShape))
                    nextId = argmax(logits)
                } else {
                    break
                }
                if (nextId == sp.eosTokenId) break
                generated.add(nextId)
                if (hasRepetitionCycle(generated)) break
                curTok = nextId.toLong()
            }
            return sp.decode(generated)
        }

        data class KvBeam(
            val tokens: List<Int>,
            val logProb: Float,
            val finished: Boolean,
            val selfK: EValue,
            val selfV: EValue,
        )

        val initK = EValue.from(Tensor.fromBlob(zeroKv, kvShape))
        val initV = EValue.from(Tensor.fromBlob(zeroKv, kvShape))
        var beams = listOf(KvBeam(listOf(sp.decoderStartTokenId), 0f, false, initK, initV))

        fun beamScore(beam: KvBeam): Float {
            val genLen = (beam.tokens.size - 1).coerceAtLeast(1) + if (beam.finished) 1 else 0
            val lenPenalty = ((5.0 + genLen.toDouble()) / 6.0).pow(0.6).toFloat()
            return beam.logProb / lenPenalty
        }

        for (step in 0 until maxSteps) {
            if (isCancelled()) return null
            if (beams.all { it.finished }) break
            stepBuf[0] = step.toLong()
            val stepEVal = EValue.from(Tensor.fromBlob(stepBuf, stepShape))
            val candidates = ArrayList<KvBeam>(beams.size * effectiveBeam)
            for (beam in beams) {
                if (beam.finished) {
                    candidates.add(beam)
                    continue
                }
                tokBuf[0] = beam.tokens.last().toLong()
                val out = bundle.decoder.forward(
                    EValue.from(Tensor.fromBlob(tokBuf, tokShape)),
                    stepEVal,
                    crossK,
                    crossV,
                    encMaskEVal,
                    beam.selfK,
                    beam.selfV,
                )
                val nextK: EValue
                val nextV: EValue
                val topK: List<Pair<Int, Float>>
                if (out.size >= 4) {
                    val topIds = out[0].toTensor().dataAsLongArray
                    val topLps = out[1].toTensor().dataAsFloatArray
                    nextK = EValue.from(Tensor.fromBlob(out[2].toTensor().dataAsFloatArray, kvShape))
                    nextV = EValue.from(Tensor.fromBlob(out[3].toTensor().dataAsFloatArray, kvShape))
                    val kCount = effectiveBeam.coerceAtMost(minOf(topIds.size, topLps.size))
                    val list = ArrayList<Pair<Int, Float>>(kCount)
                    for (i in 0 until kCount) {
                        list.add(topIds[i].toInt() to topLps[i])
                    }
                    topK = list
                } else if (out.size >= 3) {
                    val logits = out[0].toTensor().dataAsFloatArray
                    nextK = EValue.from(Tensor.fromBlob(out[1].toTensor().dataAsFloatArray, kvShape))
                    nextV = EValue.from(Tensor.fromBlob(out[2].toTensor().dataAsFloatArray, kvShape))
                    topK = topKLogSoftmax(logits, effectiveBeam)
                } else {
                    continue
                }
                for ((tokId, lp) in topK) {
                    val isEos = tokId == sp.eosTokenId
                    val nextTokens = if (isEos) beam.tokens else beam.tokens + tokId
                    val repeated = !isEos && hasRepetitionCycle(nextTokens)
                    candidates.add(
                        KvBeam(
                            tokens = nextTokens,
                            logProb = beam.logProb + lp,
                            finished = isEos || repeated,
                            selfK = nextK,
                            selfV = nextV,
                        )
                    )
                }
            }
            beams = candidates.sortedByDescending { beamScore(it) }.take(effectiveBeam)
        }
        val best = beams.maxByOrNull { beamScore(it) } ?: return ""
        return sp.decode(best.tokens.drop(1))
    }

    private fun argmax(arr: FloatArray): Int {
        var bestIdx = 0
        var bestVal = Float.NEGATIVE_INFINITY
        for (i in arr.indices) {
            if (arr[i] > bestVal) {
                bestVal = arr[i]
                bestIdx = i
            }
        }
        return bestIdx
    }

    private fun topKLogSoftmax(logits: FloatArray, k: Int): List<Pair<Int, Float>> {
        if (logits.isEmpty() || k <= 0) return emptyList()
        val bestIds = IntArray(k) { -1 }
        val bestLogits = FloatArray(k) { Float.NEGATIVE_INFINITY }
        val last = k - 1
        var maxVal = Float.NEGATIVE_INFINITY

        for (i in logits.indices) {
            val v = logits[i]
            if (v > maxVal) maxVal = v
            if (v > bestLogits[last]) {
                var pos = last
                while (pos > 0 && v > bestLogits[pos - 1]) {
                    bestLogits[pos] = bestLogits[pos - 1]
                    bestIds[pos] = bestIds[pos - 1]
                    pos--
                }
                bestLogits[pos] = v
                bestIds[pos] = i
            }
        }

        val cutoff = maxVal - 16f
        var sumExp = 0.0
        for (v in logits) {
            if (v >= cutoff) {
                sumExp += exp((v - maxVal).toDouble())
            }
        }
        val logDenom = maxVal + ln(sumExp.coerceAtLeast(1e-12)).toFloat()

        val out = ArrayList<Pair<Int, Float>>(k)
        for (i in 0 until k) {
            if (bestIds[i] >= 0) {
                out.add(bestIds[i] to (bestLogits[i] - logDenom))
            }
        }
        return out
    }

    override fun close() {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            bundles.values.forEach {
                runCatching { it.encoder.destroy() }
                runCatching { it.decoder.destroy() }
            }
            bundles.clear()
            synchronized(lruOrder) { lruOrder.clear() }
        } finally {
            wl.unlock()
        }
    }
}

class SherpaPiperTts(private val modelsDir: File) : AutoCloseable {
    private data class ResolvedVoice(val key: String, val onnx: File, val tokens: File, val dataDir: File)
    private data class CachedTts(val tts: OfflineTts, val threads: Int)

    private val rwLock = ReentrantReadWriteLock()
    private val engines = ConcurrentHashMap<String, CachedTts>()
    private val lruOrder = ArrayDeque<String>()
    private val resolvedCache = ConcurrentHashMap<String, ResolvedVoice>()

    companion object {
        private const val MAX_CACHED_VOICES = 2
    }

    fun invalidateCache() {
        resolvedCache.clear()
    }

    private fun resolveDir(lang: String, voiceSlot: Int = 0): File? =
        ModelRequirementsResolver.piperCandidateDirs(lang, voiceSlot)
            .map { File(modelsDir, it) }
            .firstOrNull { it.isDirectory }

    private fun resolveVoice(lang: String, voiceSlot: Int): ResolvedVoice? {
        val cacheKey = "${lang}_${voiceSlot % 2}"
        resolvedCache[cacheKey]?.takeIf { it.onnx.exists() && it.tokens.exists() && it.dataDir.isDirectory }
            ?.let { return it }
        val dir = resolveDir(lang, voiceSlot) ?: return null
        val onnx = dir.listFiles()?.firstOrNull { it.name.endsWith(".onnx") } ?: return null
        val tokens = File(dir, "tokens.txt").takeIf { it.exists() } ?: return null
        val dataDir = File(dir, "espeak-ng-data").takeIf { it.isDirectory } ?: return null
        return ResolvedVoice("${lang}_${dir.name}", onnx, tokens, dataDir).also {
            resolvedCache[cacheKey] = it
        }
    }

    fun isAvailable(lang: String): Boolean = resolveVoice(lang, 0) != null

    fun isLoaded(lang: String): Boolean = resolveVoice(lang, 0)?.let { engines.containsKey(it.key) } == true

    private fun touchLru(key: String) {
        synchronized(lruOrder) {
            lruOrder.remove(key)
            lruOrder.addLast(key)
        }
    }

    private fun createTts(voice: ResolvedVoice, numThreads: Int): OfflineTts {
        val cfg = OfflineTtsConfig(
            model = OfflineTtsModelConfig(
                vits = OfflineTtsVitsModelConfig(
                    model = voice.onnx.absolutePath,
                    tokens = voice.tokens.absolutePath,
                    dataDir = voice.dataDir.absolutePath,
                ),
                numThreads = numThreads,
                provider = "cpu",
            ),
        )
        return OfflineTts(assetManager = null, config = cfg)
    }

    fun warmUp(lang: String, numThreads: Int = 3) {
        val targetThreads = numThreads.coerceIn(1, 3)
        val voice = resolveVoice(lang, 0) ?: return
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            if (!engines.containsKey(voice.key)) {
                while (engines.size >= MAX_CACHED_VOICES) {
                    val victim = synchronized(lruOrder) { lruOrder.removeFirstOrNull() } ?: break
                    engines.remove(victim)?.let { runCatching { it.tts.release() } }
                }
                engines[voice.key] = CachedTts(createTts(voice, targetThreads), targetThreads)
            }
            touchLru(voice.key)
        } catch (_: Throwable) {
        } finally {
            wl.unlock()
        }
    }

    fun synthesize(
        text: String,
        lang: String,
        speed: Float,
        numThreads: Int = 3,
        voiceSlot: Int = 0,
    ): Pair<FloatArray, Int>? {
        val targetThreads = numThreads.coerceIn(1, 3)
        val voice = resolveVoice(lang, voiceSlot) ?: return null

        val rl = rwLock.readLock()
        rl.lock()
        val fast = engines[voice.key]
        if (fast != null && fast.threads == targetThreads) {
            return try {
                touchLru(voice.key)
                synchronized(fast.tts) {
                    val audio = fast.tts.generate(text = text, sid = 0, speed = speed.coerceIn(0.75f, 1.45f))
                    audio.samples to audio.sampleRate
                }
            } finally {
                rl.unlock()
            }
        }
        rl.unlock()

        val wl = rwLock.writeLock()
        wl.lock()
        val tts: OfflineTts
        try {
            val existing = engines[voice.key]
            if (existing != null && existing.threads == targetThreads) {
                tts = existing.tts
            } else {
                if (existing != null) {
                    runCatching { existing.tts.release() }
                    engines.remove(voice.key)
                    synchronized(lruOrder) { lruOrder.remove(voice.key) }
                }
                while (engines.size >= MAX_CACHED_VOICES) {
                    val victim = synchronized(lruOrder) { lruOrder.removeFirstOrNull() } ?: break
                    engines.remove(victim)?.let { runCatching { it.tts.release() } }
                }
                tts = createTts(voice, targetThreads)
                engines[voice.key] = CachedTts(tts, targetThreads)
            }
            touchLru(voice.key)
            rl.lock()
        } finally {
            wl.unlock()
        }
        return try {
            synchronized(tts) {
                val audio = tts.generate(text = text, sid = 0, speed = speed.coerceIn(0.75f, 1.45f))
                audio.samples to audio.sampleRate
            }
        } finally {
            rl.unlock()
        }
    }

    override fun close() {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            engines.values.forEach { runCatching { it.tts.release() } }
            engines.clear()
            synchronized(lruOrder) { lruOrder.clear() }
        } finally {
            wl.unlock()
        }
    }
}

class SherpaSpeakerEmbedding(
    private val modelsDir: File,
    private val context: Context? = null,
) : AutoCloseable {
    companion object {
        const val BUNDLED_REDIMNET_ASSET_PATH = "models/redimnet2-b3-vox2-lm.onnx"
        const val BUNDLED_REDIMNET_FILE_NAME = "redimnet2-b3-vox2-lm.onnx"
        private const val MIN_REDIMNET_BYTES = 1_000_000L
        private const val EXTRACT_BUF_BYTES = 64 * 1024
    }

    private val rwLock = ReentrantReadWriteLock()
    private val assetExtractLock = Any()
    @Volatile
    private var extractor: SpeakerEmbeddingExtractor? = null
    @Volatile
    private var cachedModelFile: File? = null
    @Volatile
    private var cachedRedimnetFile: File? = null
    @Volatile
    private var redimnetFailed: Boolean = false
    @Volatile
    private var redimnetLoggedLoaded: Boolean = false

    fun invalidateCache() {
        cachedModelFile = null
        cachedRedimnetFile = null
        redimnetFailed = false
        redimnetLoggedLoaded = false
    }

    private fun extractBundledRedimnetIfPresent(): File? {
        val ctx = context ?: return null
        return extractStreamAtomically { ctx.assets.open(BUNDLED_REDIMNET_ASSET_PATH) }
    }

    internal fun extractStreamAtomically(openAsset: () -> InputStream): File? {
        val target = File(modelsDir, BUNDLED_REDIMNET_FILE_NAME)
        if (target.exists() && target.length() > MIN_REDIMNET_BYTES) {
            return target
        }
        synchronized(assetExtractLock) {
            if (target.exists() && target.length() > MIN_REDIMNET_BYTES) {
                return target
            }
            val tmp = File(modelsDir, "$BUNDLED_REDIMNET_FILE_NAME.tmp")
            return runCatching {
                modelsDir.mkdirs()
                if (tmp.exists()) tmp.delete()
                openAsset().use { input ->
                    FileOutputStream(tmp).use { output ->
                        val buf = ByteArray(EXTRACT_BUF_BYTES)
                        while (true) {
                            val n = input.read(buf)
                            if (n <= 0) break
                            output.write(buf, 0, n)
                        }
                        output.flush()
                    }
                }
                if (tmp.length() <= MIN_REDIMNET_BYTES) {
                    tmp.delete()
                    return@runCatching null
                }
                if (target.exists() && target.length() > MIN_REDIMNET_BYTES) {
                    tmp.delete()
                    return@runCatching target
                }
                if (!tmp.renameTo(target)) {
                    tmp.copyTo(target, overwrite = true)
                    tmp.delete()
                }
                Log.i(
                    "LibreTransSpeaker",
                    "Extracted bundled ReDimNet2-B3 speaker model (${target.length() / 1024} KB) to ${target.absolutePath}",
                )
                target.takeIf { it.exists() && it.length() > MIN_REDIMNET_BYTES }
            }.onFailure { err ->
                runCatching { tmp.delete() }
                Log.w("LibreTransSpeaker", "Bundled ReDimNet2-B3 extraction skipped/failed: ${err.message}")
            }.getOrNull()
        }
    }

    fun ensureBundledRedimnetExtracted(): File? = extractBundledRedimnetIfPresent()

    private fun resolveRedimnetFile(): File? {
        if (redimnetFailed) return null
        cachedRedimnetFile?.takeIf { it.exists() && it.length() > MIN_REDIMNET_BYTES }?.let { return it }
        val candidates = listOf(
            BUNDLED_REDIMNET_FILE_NAME,
            "redimnet2.onnx",
            "sherpa/$BUNDLED_REDIMNET_FILE_NAME",
        )
        val onDisk = candidates.map { File(modelsDir, it) }
            .firstOrNull { it.exists() && it.length() > MIN_REDIMNET_BYTES }
        val resolved = onDisk ?: extractBundledRedimnetIfPresent()
        return resolved?.also { cachedRedimnetFile = it }
    }

    private fun resolveModelFile(): File? {
        cachedModelFile?.takeIf { it.exists() && it.length() > 100_000L }?.let { return it }
        val candidates = listOf(
            "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
            "campplus.onnx",
            "wespeaker.onnx",
        )
        return candidates.map { File(modelsDir, it) }
            .firstOrNull { it.exists() && it.length() > 100_000L }
            ?.also { cachedModelFile = it }
    }

    fun activeProfileName(): String =
        if (resolveRedimnetFile() != null && LibreTransNative.isLoaded()) "redimnet2" else "campplus"

    fun isAvailable(): Boolean = resolveRedimnetFile() != null || resolveModelFile() != null

    fun isLoaded(): Boolean = redimnetLoggedLoaded || extractor != null

    fun warmUp() {
        val redim = resolveRedimnetFile()
        if (redim != null && LibreTransNative.isLoaded()) {
            val probe = LibreTransNative.extractRedimnet2Embedding16k(redim.absolutePath, FloatArray(16_000) { 0.01f }, 2)
            if (probe.isNotEmpty()) {
                if (!redimnetLoggedLoaded) {
                    redimnetLoggedLoaded = true
                    Log.i("LibreTransSpeaker", "Loaded ReDimNet2-B3 2026 SOTA speaker embedding model (${redim.name}, dim=${probe.size})")
                }
                return
            } else {
                redimnetFailed = true
                Log.w("LibreTransSpeaker", "ReDimNet2-B3 native ORT unavailable, falling back to CAM++")
            }
        }
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            runCatching { ensureLoadedLocked() }
        } finally {
            wl.unlock()
        }
    }

    private fun ensureLoadedLocked(): SpeakerEmbeddingExtractor? {
        extractor?.let { return it }
        val file = resolveModelFile() ?: return null
        return runCatching {
            val cfg = SpeakerEmbeddingExtractorConfig(
                model = file.absolutePath,
                numThreads = 2,
                debug = false,
                provider = "cpu",
            )
            SpeakerEmbeddingExtractor(assetManager = null, config = cfg).also {
                extractor = it
                Log.i("LibreTransSpeaker", "Loaded CAM++ speaker embedding model (${file.name}, dim=${it.dim()})")
            }
        }.onFailure { err ->
            Log.w("LibreTransSpeaker", "Failed to load CAM++ speaker model: ${err.message}")
        }.getOrNull()
    }

    fun extractEmbedding16k(pcm16k: FloatArray): FloatArray {
        if (pcm16k.size < 3200) return FloatArray(0)
        val redim = resolveRedimnetFile()
        if (redim != null && LibreTransNative.isLoaded()) {
            val emb = LibreTransNative.extractRedimnet2Embedding16k(redim.absolutePath, pcm16k, 2)
            if (emb.isNotEmpty()) {
                if (!redimnetLoggedLoaded) {
                    redimnetLoggedLoaded = true
                    Log.i("LibreTransSpeaker", "Loaded ReDimNet2-B3 2026 SOTA speaker embedding model (${redim.name}, dim=${emb.size})")
                }
                return emb
            }
            Log.w("LibreTransSpeaker", "ReDimNet2-B3 returned empty embedding for clip (${pcm16k.size} samples); falling back to CAM++ for this turn")
        }
        val rl = rwLock.readLock()
        rl.lock()
        val fast = extractor
        if (fast != null) {
            return try {
                runExtract(fast, pcm16k)
            } finally {
                rl.unlock()
            }
        }
        rl.unlock()

        val wl = rwLock.writeLock()
        wl.lock()
        val ext: SpeakerEmbeddingExtractor
        try {
            ext = ensureLoadedLocked() ?: return FloatArray(0)
            rl.lock()
        } finally {
            wl.unlock()
        }
        return try {
            runExtract(ext, pcm16k)
        } finally {
            rl.unlock()
        }
    }

    private fun runExtract(ext: SpeakerEmbeddingExtractor, pcm16k: FloatArray): FloatArray {
        val stream = ext.createStream()
        return try {
            stream.acceptWaveform(pcm16k, 16_000)
            stream.inputFinished()
            if (!ext.isReady(stream)) {
                FloatArray(0)
            } else {
                val raw = ext.compute(stream)
                var sumSq = 0.0
                for (v in raw) sumSq += (v * v).toDouble()
                val norm = sqrt(sumSq).toFloat()
                if (norm <= 1e-8f) FloatArray(0) else FloatArray(raw.size) { raw[it] / norm }
            }
        } catch (e: Exception) {
            Log.w("LibreTransSpeaker", "CAM++ embedding failed: ${e.message}")
            FloatArray(0)
        } finally {
            stream.release()
        }
    }

    override fun close() {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            runCatching { extractor?.release() }
            extractor = null
        } finally {
            wl.unlock()
        }
    }
}

data class DiarizedTurnSlice(
    val startSample: Int,
    val endSample: Int,
    val localSpeaker: Int,
    val pcm16k: FloatArray,
    val corePcm16k: FloatArray = pcm16k,
    val overlapRatio: Float = 0f,
)

data class LocalDiarizationResult(
    val slices: List<DiarizedTurnSlice>,
    val hasOverlap: Boolean,
    val overlapMs: Long = 0L,
    val engineName: String = "reverb",
)

class SherpaLocalDiarizer(private val modelsDir: File) : AutoCloseable {
    private val rwLock = ReentrantReadWriteLock()
    @Volatile
    private var diarizer: OfflineSpeakerDiarization? = null
    @Volatile
    private var cachedSortformerModel: File? = null
    @Volatile
    private var sortformerFailed: Boolean = false
    @Volatile
    private var sortformerLoggedLoaded: Boolean = false
    @Volatile
    private var warmedUp: Boolean = false
    @Volatile
    private var cachedSegModel: File? = null
    @Volatile
    private var cachedEmbModel: File? = null

    fun invalidateCache() {
        cachedSortformerModel = null
        sortformerFailed = false
        sortformerLoggedLoaded = false
        warmedUp = false
        cachedSegModel = null
        cachedEmbModel = null
    }

    fun evictNativeSessions(maxIdleMs: Long): Int {
        val evicted = runCatching { LibreTransNative.evictDiarSessions(maxIdleMs) }.getOrDefault(0)
        if (evicted > 0 || maxIdleMs == 0L) {
            warmedUp = false
        }
        return evicted
    }

    private fun resolveSortformerModel(): File? {
        if (sortformerFailed) return null
        cachedSortformerModel?.takeIf { it.exists() && it.length() > 1_000_000L }?.let { return it }
        return listOf(
            "sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.int8.onnx",
            "diar_streaming_sortformer_4spk-v2.1.int8.onnx",
            "sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.onnx",
            "diar_streaming_sortformer_4spk-v2.1.onnx",
        ).map { File(modelsDir, it) }
            .firstOrNull { it.exists() && it.length() > 1_000_000L }
            ?.also { cachedSortformerModel = it }
    }

    private fun resolveSegmentationModel(): File? {
        cachedSegModel?.takeIf { it.exists() && it.length() > 100_000L }?.let { return it }
        return listOf(
            "reverb-diarization-v1/model.onnx",
            "reverb-diarization-v1/model.int8.onnx",
            "sherpa-onnx-reverb-diarization-v1/model.onnx",
            "sherpa-onnx-reverb-diarization-v1/model.int8.onnx",
            "pyannote-segmentation-3-0/model.onnx",
            "pyannote-segmentation-3-0/model.int8.onnx",
            "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx",
        ).map { File(modelsDir, it) }
            .firstOrNull { it.exists() && it.length() > 100_000L }
            ?.also { cachedSegModel = it }
    }

    private fun resolveEmbeddingModel(): File? {
        cachedEmbModel?.takeIf { it.exists() && it.length() > 100_000L }?.let { return it }
        return listOf(
            "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
            "campplus.onnx",
            "wespeaker.onnx",
        ).map { File(modelsDir, it) }
            .firstOrNull { it.exists() && it.length() > 100_000L }
            ?.also { cachedEmbModel = it }
    }

    fun isSortformerAvailable(): Boolean = resolveSortformerModel() != null && LibreTransNative.isLoaded()

    fun isAvailable(): Boolean =
        isSortformerAvailable() || (resolveSegmentationModel() != null && resolveEmbeddingModel() != null)

    fun isLoaded(): Boolean = warmedUp || diarizer != null

    private fun ensureLoadedLocked(): OfflineSpeakerDiarization? {
        diarizer?.let { return it }
        val seg = resolveSegmentationModel() ?: return null
        val emb = resolveEmbeddingModel() ?: return null
        return runCatching {
            val cfg = OfflineSpeakerDiarizationConfig(
                segmentation = OfflineSpeakerSegmentationModelConfig(
                    pyannote = OfflineSpeakerSegmentationPyannoteModelConfig(model = seg.absolutePath),
                    numThreads = 2,
                    debug = false,
                    provider = "cpu",
                ),
                embedding = SpeakerEmbeddingExtractorConfig(
                    model = emb.absolutePath,
                    numThreads = 2,
                    debug = false,
                    provider = "cpu",
                ),
                clustering = FastClusteringConfig(
                    numClusters = -1,
                    threshold = 0.55f,
                ),
                minDurationOn = 0.35f,
                minDurationOff = 0.25f,
            )
            OfflineSpeakerDiarization(assetManager = null, config = cfg).also {
                diarizer = it
                Log.i(
                    "LibreTransDiarize",
                    "Loaded neural local diarizer (${seg.parentFile?.name}/${seg.name} + ${emb.name})",
                )
            }
        }.onFailure { err ->
            Log.w("LibreTransDiarize", "Local diarizer load failed: ${err.message}")
        }.getOrNull()
    }

    fun warmUp() {
        if (warmedUp) return
        val sf = resolveSortformerModel()
        if (sf != null && LibreTransNative.isLoaded()) {
            val probe = LibreTransNative.diarizeChunkSortformer16k(sf.absolutePath, FloatArray(16_000) { 0.001f }, 4)
            if (probe.ok) {
                warmedUp = true
                if (!sortformerLoggedLoaded) {
                    sortformerLoggedLoaded = true
                    Log.i(
                        "LibreTransDiarize",
                        "Loaded Streaming Sortformer v2.1 INT8 neural diarizer (${sf.name}, ${probe.elapsedMs}ms)",
                    )
                }
                return
            } else {
                sortformerFailed = true
                Log.w("LibreTransDiarize", "Sortformer warmUp failed (${probe.error}); falling back to reverb-diarization-v1")
            }
        }
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            if (runCatching { ensureLoadedLocked() }.getOrNull() != null) {
                warmedUp = true
            }
        } finally {
            wl.unlock()
        }
    }

    fun diarize16kDetailed(pcm16k: FloatArray, numThreads: Int = 4): LocalDiarizationResult {
        if (pcm16k.size < 16_000) return LocalDiarizationResult(emptyList(), false, 0L, "none")
        val sf = resolveSortformerModel()
        if (sf != null && LibreTransNative.isLoaded()) {
            val res = LibreTransNative.diarizeChunkSortformer16k(sf.absolutePath, pcm16k, numThreads.coerceIn(1, 4))
            if (res.ok) {
                if (!sortformerLoggedLoaded) {
                    sortformerLoggedLoaded = true
                    Log.i("LibreTransDiarize", "Loaded Streaming Sortformer v2.1 INT8 neural diarizer (${sf.name})")
                }
                val triples = res.segments.map { Triple(it.startSample, it.endSample, it.localSpeaker) }
                val slices = mergeAdjacentSameSpeaker(triples, pcm16k)
                val ov = res.hasOverlap
                Log.i(
                    "LibreTransDiarize",
                    "Sortformer v2.1 diarized ${pcm16k.size / 16}ms in ${res.elapsedMs}ms: " +
                        "slices=${slices.size} distinct=${slices.map { it.localSpeaker }.distinct().size} hasOverlap=$ov overlapMs=${res.overlapMs}",
                )
                return LocalDiarizationResult(
                    slices = slices,
                    hasOverlap = ov,
                    overlapMs = res.overlapMs,
                    engineName = "sortformer-v2.1-int8",
                )
            } else {
                val errMsg = res.error.orEmpty()
                val isShortAudio = errMsg.contains("too short", ignoreCase = true)
                if (!isShortAudio) {
                    sortformerFailed = true
                }
                Log.w("LibreTransDiarize", "Sortformer inference failed ($errMsg); falling back to reverb-diarization-v1")
            }
        }
        val fallbackSlices = diarizeWithSherpaFallback(pcm16k)
        return LocalDiarizationResult(
            slices = fallbackSlices,
            hasOverlap = hasOverlap(fallbackSlices),
            overlapMs = 0L,
            engineName = "reverb-diarization-v1",
        )
    }

    fun diarize16k(pcm16k: FloatArray): List<DiarizedTurnSlice> = diarize16kDetailed(pcm16k).slices

    private fun diarizeWithSherpaFallback(pcm16k: FloatArray): List<DiarizedTurnSlice> {
        if (pcm16k.size < 16_000) return emptyList()
        val rl = rwLock.readLock()
        rl.lock()
        val fast = diarizer
        if (fast != null) {
            return try {
                runDiarize(fast, pcm16k)
            } finally {
                rl.unlock()
            }
        }
        rl.unlock()

        val wl = rwLock.writeLock()
        wl.lock()
        val d: OfflineSpeakerDiarization
        try {
            d = ensureLoadedLocked() ?: return emptyList()
            rl.lock()
        } finally {
            wl.unlock()
        }
        return try {
            runDiarize(d, pcm16k)
        } finally {
            rl.unlock()
        }
    }

    private fun runDiarize(d: OfflineSpeakerDiarization, pcm16k: FloatArray): List<DiarizedTurnSlice> {
        val raw = synchronized(d) { runCatching { d.process(pcm16k) }.getOrNull() } ?: return emptyList()
        if (raw.isEmpty()) return emptyList()
        val triples = raw
            .sortedBy { it.start }
            .map { Triple((it.start * 16_000f).toInt(), (it.end * 16_000f).toInt(), it.speaker) }
        return mergeAdjacentSameSpeaker(triples, pcm16k)
    }

    override fun close() {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            runCatching { diarizer?.release() }
            diarizer = null
            warmedUp = false
            runCatching { LibreTransNative.evictDiarSessions(0L) }
        } finally {
            wl.unlock()
        }
    }

    companion object {
        fun hasOverlap(
            slices: List<DiarizedTurnSlice>,
            minOverlapSamples: Int = 3_200,
        ): Boolean {
            if (slices.size < 2) return false
            for (i in slices.indices) {
                val a = slices[i]
                for (j in i + 1 until slices.size) {
                    val b = slices[j]
                    if (a.localSpeaker == b.localSpeaker) continue
                    val ov = minOf(a.endSample, b.endSample) - maxOf(a.startSample, b.startSample)
                    if (ov >= minOverlapSamples) return true
                }
            }
            return false
        }

        fun mergeAdjacentSameSpeaker(
            rawSegments: List<Triple<Int, Int, Int>>,
            pcm16k: FloatArray,
            minSliceSamples: Int = 3_200,
            padSamples: Int = 800,
            guardCollarSamples: Int = 0,
        ): List<DiarizedTurnSlice> {
            if (rawSegments.isEmpty()) return emptyList()
            val sorted = rawSegments
                .map { (sRaw, eRaw, spk) ->
                    val s = sRaw.coerceIn(0, pcm16k.size)
                    val e = eRaw.coerceIn(s, pcm16k.size)
                    Triple(s, e, spk)
                }
                .filter { (s, e, _) -> e - s >= minSliceSamples / 2 }
                .sortedWith(compareBy<Triple<Int, Int, Int>> { it.first }.thenByDescending { it.second - it.first })
            if (sorted.isEmpty()) return emptyList()

            val merged = mutableListOf<Triple<Int, Int, Int>>()
            for (seg in sorted) {
                val (s, e, spk) = seg
                val sameSpkIdx = merged.indexOfLast { it.third == spk }
                if (sameSpkIdx >= 0) {
                    val prevSame = merged[sameSpkIdx]
                    val overlapsOrClose = s <= prevSame.second + 8_000
                    val noOtherBetween = merged.subList(sameSpkIdx + 1, merged.size).none { it.first >= prevSame.second }
                    if (overlapsOrClose && noOtherBetween) {
                        merged[sameSpkIdx] = Triple(prevSame.first, maxOf(prevSame.second, e), spk)
                        continue
                    }
                }
                merged.add(Triple(s, e, spk))
            }
            merged.sortWith(compareBy<Triple<Int, Int, Int>> { it.first }.thenBy { it.second })

            val collar = guardCollarSamples.coerceAtLeast(0)
            return merged.mapIndexedNotNull { idx, (s, e, spk) ->
                val sliceLen = e - s
                if (sliceLen < minSliceSamples) return@mapIndexedNotNull null
                val lo = (s - padSamples).coerceAtLeast(0)
                val hi = (e + padSamples).coerceAtMost(pcm16k.size)
                var cleanSpans = listOf(s to e)
                for (j in merged.indices) {
                    if (j == idx) continue
                    val (osRaw, oeRaw, ospk) = merged[j]
                    if (ospk == spk) continue
                    val os = (osRaw - collar).coerceAtLeast(0)
                    val oe = (oeRaw + collar).coerceAtMost(pcm16k.size)
                    if (oe <= s || os >= e) continue
                    val nextSpans = ArrayList<Pair<Int, Int>>(cleanSpans.size + 1)
                    for ((a, b) in cleanSpans) {
                        if (oe <= a || os >= b) {
                            nextSpans.add(a to b)
                        } else {
                            if (os > a) nextSpans.add(a to os)
                            if (oe < b) nextSpans.add(oe to b)
                        }
                    }
                    cleanSpans = nextSpans
                    if (cleanSpans.isEmpty()) break
                }
                val rawCleanSamples = cleanSpans.sumOf { (a, b) -> (b - a).coerceAtLeast(0) }
                val overlapRatio = (1f - (rawCleanSamples.toFloat() / sliceLen.toFloat())).coerceIn(0f, 1f)
                val usableSpans = cleanSpans.filter { (a, b) -> (b - a) >= 4_000 }
                val coreSlice = when {
                    usableSpans.isEmpty() -> {
                        val longest = cleanSpans.maxByOrNull { (a, b) -> b - a }
                        if (longest != null && (longest.second - longest.first) >= 3_200) {
                            pcm16k.copyOfRange(longest.first, longest.second)
                        } else {
                            FloatArray(0)
                        }
                    }
                    usableSpans.size == 1 -> {
                        val (a, b) = usableSpans[0]
                        pcm16k.copyOfRange(a, b)
                    }
                    else -> {
                        val longest = usableSpans.maxByOrNull { (a, b) -> b - a }
                        if (longest != null && (longest.second - longest.first) >= 48_000) {
                            pcm16k.copyOfRange(longest.first, longest.second)
                        } else {
                            val totalClean = usableSpans.sumOf { (a, b) -> b - a }.coerceAtMost(96_000)
                            val buf = FloatArray(totalClean)
                            var pos = 0
                            for ((a, b) in usableSpans) {
                                val take = (b - a).coerceAtMost(totalClean - pos)
                                if (take <= 0) break
                                System.arraycopy(pcm16k, a, buf, pos, take)
                                val fade = minOf(160, take / 4)
                                for (k in 0 until fade) {
                                    val w = k.toFloat() / fade.toFloat()
                                    buf[pos + k] *= w
                                    buf[pos + take - 1 - k] *= w
                                }
                                pos += take
                            }
                            if (pos == totalClean) buf else buf.copyOf(pos)
                        }
                    }
                }
                DiarizedTurnSlice(
                    startSample = s,
                    endSample = e,
                    localSpeaker = spk,
                    pcm16k = pcm16k.copyOfRange(lo, hi),
                    corePcm16k = coreSlice,
                    overlapRatio = overlapRatio,
                )
            }
        }
    }
}
