package com.libretrans.engine

import android.content.Context
import android.util.Log
import com.libretrans.domain.LanguageOption
import com.libretrans.nativecore.LibreTransNative
import org.json.JSONObject
import java.io.File
import java.util.concurrent.locks.ReentrantReadWriteLock

class UniversalGgufMtEngine(
    private val modelsDir: File,
    appContext: Context? = null,
    private val libDirOverride: String? = null,
) : AutoCloseable {
    private val rwLock = ReentrantReadWriteLock()
    private val libDir: String? = libDirOverride ?: appContext?.applicationInfo?.nativeLibraryDir

    @Volatile
    private var loadedModelPath: String? = null

    @Volatile
    private var cachedHyMtFile: File? = null

    @Volatile
    private var cachedGemmaFile: File? = null

    @Volatile
    private var discoveryScanned: Boolean = false

    companion object {
        private const val TAG = "LibreTransGgufMT"
        private const val MIN_GGUF_BYTES = 1024L * 1024L

        val HYMT_SUPPORTED_LANGUAGES: Set<String> = setOf(
            "en", "zh", "fr", "pt", "es", "ja", "tr", "ru", "ar", "ko",
            "th", "it", "de", "vi", "ms", "id", "tl", "hi", "pl", "cs",
            "nl", "km", "my", "fa", "gu", "ur", "te", "mr", "he", "bn",
            "ta", "uk", "bo", "kk", "mn", "ug", "yue",
        )

        val TRANSLATEGEMMA_SUPPORTED_LANGUAGES: Set<String> = setOf(
            "en", "fr", "es", "de", "lt", "ru", "it", "pt", "ja", "zh",
            "ko", "ar", "nl", "pl", "vi", "tr", "uk", "cs", "sv", "da",
            "fi", "no", "el", "he", "hi", "th", "id", "ms", "ro", "hu",
            "bg", "hr", "sk", "sl", "sr", "et", "lv", "ca", "gl", "eu",
            "fa", "ur", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa",
            "sw", "af", "is", "mt", "cy", "ga",
        )

        private fun searchDirs(modelsDir: File): List<File> = listOf(
            File(modelsDir, "mt-universal"),
            File(modelsDir, "hymt"),
            File(modelsDir, "translategemma"),
            modelsDir,
        )

        private fun isValidGguf(file: File, minBytes: Long = MIN_GGUF_BYTES): Boolean =
            file.isFile && file.name.endsWith(".gguf", ignoreCase = true) && file.length() > minBytes

        fun detectHyMtFile(modelsDir: File, minBytes: Long = MIN_GGUF_BYTES): File? {
            val candidates = mutableListOf<File>()
            for (dir in searchDirs(modelsDir)) {
                if (!dir.isDirectory) continue
                dir.listFiles()?.forEach { f ->
                    if (!isValidGguf(f, minBytes)) return@forEach
                    val lower = f.name.lowercase()
                    val isHyMt = lower.startsWith("hy-mt") || lower.startsWith("hymt")
                    val isUnsupportedSherry = lower.contains("1.25bit") || lower.contains("sherry")
                    if (isHyMt && !isUnsupportedSherry) {
                        candidates.add(f)
                    }
                }
            }
            return candidates.firstOrNull { it.name.contains("HY-MT2", ignoreCase = true) && it.name.contains("Q4_K_M", ignoreCase = true) }
                ?: candidates.firstOrNull { it.name.contains("HY-MT2", ignoreCase = true) }
                ?: candidates.firstOrNull()
        }

        fun detectTranslateGemmaFile(modelsDir: File, minBytes: Long = MIN_GGUF_BYTES): File? {
            val candidates = mutableListOf<File>()
            for (dir in searchDirs(modelsDir)) {
                if (!dir.isDirectory) continue
                dir.listFiles()?.forEach { f ->
                    if (!isValidGguf(f, minBytes)) return@forEach
                    val lower = f.name.lowercase()
                    if (lower.startsWith("translategemma") || lower.contains("translategemma")) {
                        candidates.add(f)
                    }
                }
            }
            return candidates.firstOrNull { it.name.contains("Q4_K_M", ignoreCase = true) }
                ?: candidates.firstOrNull()
        }

        fun prefersTranslateGemma(srcLang: String, tgtLang: String, heardLanguages: List<String> = emptyList()): Boolean {
            val langs = buildList {
                if (srcLang.isNotBlank() && !srcLang.equals("auto", ignoreCase = true)) add(srcLang.lowercase())
                if (tgtLang.isNotBlank() && !tgtLang.equals("auto", ignoreCase = true)) add(tgtLang.lowercase())
                for (h in heardLanguages) {
                    val clean = h.lowercase().trim()
                    if (clean.isNotEmpty() && clean != "auto") add(clean)
                }
            }
            return langs.any { it !in HYMT_SUPPORTED_LANGUAGES }
        }

        fun modelDisplayLabel(file: File): String {
            val lower = file.name.lowercase()
            return when {
                lower.contains("translategemma") -> "TranslateGemma 4B"
                lower.contains("hy-mt2") || lower.contains("hymt2") -> "HY-MT2 1.8B"
                lower.contains("hy-mt") || lower.contains("hymt") -> "HY-MT 1.8B"
                else -> "Universal GGUF"
            }
        }
    }

    fun invalidateCache() {
        discoveryScanned = false
        cachedHyMtFile = null
        cachedGemmaFile = null
    }

    private fun refreshDiscoveryIfNeeded() {
        if (discoveryScanned) {
            val hyOk = cachedHyMtFile?.isFile != false
            val gemmaOk = cachedGemmaFile?.isFile != false
            if (hyOk && gemmaOk) return
        }
        cachedHyMtFile = detectHyMtFile(modelsDir)
        cachedGemmaFile = detectTranslateGemmaFile(modelsDir)
        discoveryScanned = true
    }

    fun isModelInstalled(): Boolean {
        refreshDiscoveryIfNeeded()
        return cachedHyMtFile != null || cachedGemmaFile != null
    }

    fun isRuntimeAvailable(): Boolean = LibreTransNative.ggufMtIsRuntimeAvailable(libDir)

    fun isAvailable(): Boolean = isModelInstalled() && isRuntimeAvailable()

    fun resolveModelFile(
        srcLang: String,
        tgtLang: String,
        heardLanguages: List<String> = emptyList(),
    ): File? {
        refreshDiscoveryIfNeeded()
        val hy = cachedHyMtFile?.takeIf { it.isFile }
        val gemma = cachedGemmaFile?.takeIf { it.isFile }
        if (hy == null && gemma == null) return null
        return if (prefersTranslateGemma(srcLang, tgtLang, heardLanguages)) {
            gemma ?: hy
        } else {
            hy ?: gemma
        }
    }

    fun activeModelLabel(
        srcLang: String,
        tgtLang: String,
        heardLanguages: List<String> = emptyList(),
    ): String? = resolveModelFile(srcLang, tgtLang, heardLanguages)?.let(::modelDisplayLabel)

    fun isLoaded(
        srcLang: String,
        tgtLang: String,
        heardLanguages: List<String> = emptyList(),
    ): Boolean {
        val target = resolveModelFile(srcLang, tgtLang, heardLanguages) ?: return false
        return loadedModelPath == target.absolutePath
    }

    fun warmUp(
        srcLang: String,
        tgtLang: String,
        nThreads: Int = 4,
        heardLanguages: List<String> = emptyList(),
    ): Boolean {
        val file = resolveModelFile(srcLang, tgtLang, heardLanguages) ?: return false
        if (!isRuntimeAvailable()) return false
        val wl = rwLock.writeLock()
        wl.lock()
        return try {
            if (loadedModelPath == file.absolutePath) {
                return true
            }
            LibreTransNative.prefaultFileParallel(file.absolutePath, 4)
            val raw = LibreTransNative.ggufMtWarmUp(
                libDir = libDir,
                modelPath = file.absolutePath,
                nThreads = nThreads.coerceIn(1, 8),
            )
            val obj = runCatching { JSONObject(raw) }.getOrNull()
            val ok = obj != null && obj.optBoolean("ok", false)
            if (ok) {
                loadedModelPath = file.absolutePath
                Log.i(
                    TAG,
                    "${modelDisplayLabel(file)} ready in ${obj.optLong("elapsed_ms", 0L)}ms (threads=$nThreads)",
                )
            } else {
                Log.w(TAG, "Universal GGUF MT warmUp failed for ${file.name}: $raw")
            }
            ok
        } finally {
            wl.unlock()
        }
    }

    fun translate(
        text: String,
        srcLang: String,
        tgtLang: String,
        nThreads: Int = 4,
        maxTokens: Int = 128,
        isCancelled: () -> Boolean = { false },
    ): String? {
        val clean = text.trim()
        if (clean.isEmpty()) return ""
        val cleanSrc = srcLang.lowercase().substringBefore('-').substringBefore('_')
        val cleanTgt = tgtLang.lowercase().substringBefore('-').substringBefore('_')
        if (cleanSrc == cleanTgt) return clean
        if (isCancelled()) return null

        val file = resolveModelFile(cleanSrc, cleanTgt) ?: return null
        if (!isRuntimeAvailable()) return null

        val srcName = LanguageOption.nameForCode(cleanSrc)
        val tgtName = LanguageOption.nameForCode(cleanTgt)

        val wl = rwLock.writeLock()
        wl.lock()
        return try {
            if (isCancelled()) return null
            val raw = LibreTransNative.ggufMtTranslate(
                libDir = libDir,
                modelPath = file.absolutePath,
                srcCode = cleanSrc,
                srcName = srcName,
                tgtCode = cleanTgt,
                tgtName = tgtName,
                text = clean,
                nThreads = nThreads.coerceIn(1, 8),
                maxTokens = maxTokens.coerceIn(16, 256),
            )
            val obj = runCatching { JSONObject(raw) }.getOrNull() ?: return null
            if (!obj.optBoolean("ok", false)) {
                Log.w(TAG, "Universal GGUF MT error (${file.name}, $cleanSrc->$cleanTgt): ${obj.optString("error", raw)}")
                return null
            }
            loadedModelPath = file.absolutePath
            val translated = obj.optString("text", "").trim()
            Log.i(
                TAG,
                "${modelDisplayLabel(file)} ($cleanSrc->$cleanTgt) in ${obj.optLong("elapsed_ms", 0L)}ms: '$translated'",
            )
            translated
        } finally {
            wl.unlock()
        }
    }

    override fun close() {
        val wl = rwLock.writeLock()
        wl.lock()
        try {
            loadedModelPath = null
            LibreTransNative.ggufMtClose()
        } finally {
            wl.unlock()
        }
    }
}
