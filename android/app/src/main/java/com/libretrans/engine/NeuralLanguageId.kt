package com.libretrans.engine

import android.content.Context
import android.util.Log
import com.libretrans.nativecore.LibreTransNative
import com.libretrans.nativecore.NeuralLidResult
import java.io.File

object NeuralLanguageId {
    private const val ASSET_PATH = "models/lid.176.ftz"
    private const val FILE_NAME = "lid.176.ftz"
    private const val MIN_MODEL_BYTES = 500_000L

    @Volatile
    private var modelPath: String? = null
    private val initLock = Any()

    fun ensureInitialized(context: Context): String? {
        modelPath?.let { existing ->
            if (File(existing).length() >= MIN_MODEL_BYTES) return existing
        }
        synchronized(initLock) {
            modelPath?.let { existing ->
                if (File(existing).length() >= MIN_MODEL_BYTES) return existing
            }
            val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
            val dest = File(modelsDir, FILE_NAME)
            if (!dest.exists() || dest.length() < MIN_MODEL_BYTES) {
                runCatching {
                    val tmp = File(modelsDir, "$FILE_NAME.tmp")
                    context.assets.open(ASSET_PATH).use { input ->
                        tmp.outputStream().use { output -> input.copyTo(output) }
                    }
                    if (!tmp.renameTo(dest)) {
                        tmp.copyTo(dest, overwrite = true)
                        tmp.delete()
                    }
                    Log.i("LibreTransLid", "Extracted bundled fastText neural LID model (${dest.length()} bytes)")
                }.onFailure { err ->
                    Log.w("LibreTransLid", "Failed extracting $ASSET_PATH: ${err.message}")
                }
            }
            if (dest.exists() && dest.length() >= MIN_MODEL_BYTES) {
                modelPath = dest.absolutePath
                return modelPath
            }
            return null
        }
    }

    private fun resolveModelPath(): String? {
        modelPath?.let { existing ->
            if (File(existing).length() >= MIN_MODEL_BYTES) return existing
        }
        val repoRoot = System.getProperty("libretrans.repo.root")?.let { File(it) } ?: File("..")
        val candidates = listOf(
            File(repoRoot, "models/lid/$FILE_NAME"),
            File(repoRoot, "android/app/src/main/assets/models/$FILE_NAME"),
            File("app/src/main/assets/models/$FILE_NAME"),
            File("models/lid/$FILE_NAME"),
        )
        val found = candidates.firstOrNull { it.exists() && it.length() >= MIN_MODEL_BYTES }
        if (found != null) {
            modelPath = found.absolutePath
            return modelPath
        }
        return null
    }

    fun detect(text: String, candidates: List<String> = emptyList()): NeuralLidResult? {
        val path = resolveModelPath() ?: return null
        return LibreTransNative.detectLanguage(path, text, candidates)
    }
}
