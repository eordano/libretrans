package com.libretrans.data

import com.libretrans.audio.WavCodec
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.RecordedSessionSummary
import com.libretrans.domain.RecordedTurnMetadata
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class SessionRecorderRepository(
    private val sessionsRootDir: File,
    private val maxStoredBytes: Long = DEFAULT_MAX_STORED_BYTES,
    private val maxStoredSessions: Int = DEFAULT_MAX_STORED_SESSIONS,
) {
    companion object {
        const val SCHEMA_VERSION = 1
        private const val SESSION_MANIFEST_FILE = "session.json"
        private const val DEFAULT_MAX_STORED_BYTES = 500L * 1024L * 1024L
        private const val DEFAULT_MAX_STORED_SESSIONS = 50
    }

    private val ioLock = Any()

    @Volatile
    private var activeSessionId: String? = null
    @Volatile
    private var activeSessionStartedMs: Long = 0L

    fun startNewSession() {
        synchronized(ioLock) {
            activeSessionId = null
            activeSessionStartedMs = 0L
        }
    }

    fun currentSessionId(): String? = activeSessionId

    private fun ensureActiveSessionLocked(nowMs: Long): Pair<String, Long> {
        val cur = activeSessionId
        if (cur != null) {
            return cur to activeSessionStartedMs
        }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date(nowMs))
        val id = "sess_${stamp}_${UUID.randomUUID().toString().take(6)}"
        activeSessionId = id
        activeSessionStartedMs = nowMs
        return id to nowMs
    }

    fun recordTurn(
        pcm16k: FloatArray,
        turnId: String,
        speakerId: Int,
        speakerLabel: String,
        sourceLang: String,
        targetLang: String,
        sourceTranscript: String,
        translatedText: String,
        engineMode: String,
        isReplyAloud: Boolean,
        settings: InterpreterSettings,
        timestampMs: Long = System.currentTimeMillis(),
    ): RecordedSessionSummary? {
        if (pcm16k.size < 800) return null
        return synchronized(ioLock) {
            sessionsRootDir.mkdirs()
            val (sessionId, startedAtMs) = ensureActiveSessionLocked(timestampMs)
            val sessionDir = File(sessionsRootDir, sessionId)
            sessionDir.mkdirs()

            val manifestFile = File(sessionDir, SESSION_MANIFEST_FILE)
            val existingObj = if (manifestFile.isFile) {
                runCatching { JSONObject(manifestFile.readText()) }.getOrNull()
            } else {
                null
            }
            val turnsArr = existingObj?.optJSONArray("turns") ?: JSONArray()
            val nextIdx = turnsArr.length() + 1
            val wavFileName = "turn_%03d.wav".format(Locale.US, nextIdx)
            val wavFile = File(sessionDir, wavFileName)
            val wavBytes = WavCodec.encodePcm16Wav(pcm16k, 16_000)
            writeAtomically(wavFile, wavBytes)

            val durationMs = (pcm16k.size * 1000L) / 16_000L
            val offsetMs = (timestampMs - startedAtMs).coerceAtLeast(0L)
            val turnJson = JSONObject()
                .put("index", nextIdx)
                .put("turnId", turnId)
                .put("timestampMs", timestampMs)
                .put("offsetMs", offsetMs)
                .put("durationMs", durationMs)
                .put("wavFile", wavFileName)
                .put("speakerId", speakerId)
                .put("speakerLabel", speakerLabel)
                .put("sourceLang", sourceLang)
                .put("targetLang", targetLang)
                .put("sourceTranscript", sourceTranscript)
                .put("translatedText", translatedText)
                .put("engineMode", engineMode)
                .put("isReplyAloud", isReplyAloud)
            turnsArr.put(turnJson)

            val rootJson = (existingObj ?: JSONObject())
                .put("schemaVersion", SCHEMA_VERSION)
                .put("sessionId", sessionId)
                .put("startedAtMs", existingObj?.optLong("startedAtMs", startedAtMs) ?: startedAtMs)
                .put("updatedAtMs", timestampMs)
                .put("sourceLang", settings.sourceLang)
                .put("targetLang", settings.targetLang)
                .put("runtimeMode", settings.runtimeMode.id)
                .put("preset", settings.preset.id)
                .put("turns", turnsArr)

            writeAtomically(manifestFile, rootJson.toString(2).toByteArray(Charsets.UTF_8))
            pruneOldSessionsLocked(protectSessionId = sessionId)
            parseSummary(sessionDir)
        }
    }

    fun listSessions(): List<RecordedSessionSummary> = synchronized(ioLock) {
        if (!sessionsRootDir.isDirectory) return@synchronized emptyList()
        sessionsRootDir.listFiles()
            ?.filter { it.isDirectory }
            ?.mapNotNull { parseSummary(it) }
            ?.filter { it.turnCount > 0 }
            ?.sortedByDescending { it.updatedAtMs }
            .orEmpty()
    }

    fun loadSessionTurns(sessionId: String): List<Pair<RecordedTurnMetadata, FloatArray>> = synchronized(ioLock) {
        val dir = safeSessionDir(sessionId) ?: return@synchronized emptyList()
        val manifest = File(dir, SESSION_MANIFEST_FILE)
        if (!manifest.isFile) return@synchronized emptyList()
        val root = runCatching { JSONObject(manifest.readText()) }.getOrNull() ?: return@synchronized emptyList()
        val arr = root.optJSONArray("turns") ?: return@synchronized emptyList()
        val result = ArrayList<Pair<RecordedTurnMetadata, FloatArray>>(arr.length())
        for (i in 0 until arr.length()) {
            val item = arr.optJSONObject(i) ?: continue
            val wavName = item.optString("wavFile", "")
            if (wavName.isBlank() || wavName.contains("..") || wavName.contains('/')) continue
            val wavFile = File(dir, wavName)
            if (!wavFile.isFile) continue
            val decoded = runCatching { WavCodec.decodeWav(wavFile.readBytes()) }.getOrNull() ?: continue
            val pcm16k = if (decoded.sampleRate == 16_000) {
                decoded.samples
            } else {
                WavCodec.resampleLinear(decoded.samples, decoded.sampleRate, 16_000)
            }
            if (pcm16k.isEmpty()) continue
            val meta = RecordedTurnMetadata(
                index = item.optInt("index", i + 1),
                turnId = item.optString("turnId", "rec_$i"),
                timestampMs = item.optLong("timestampMs", 0L),
                offsetMs = item.optLong("offsetMs", 0L),
                durationMs = item.optLong("durationMs", (pcm16k.size * 1000L) / 16_000L),
                wavFileName = wavName,
                speakerId = item.optInt("speakerId", 0),
                speakerLabel = item.optString("speakerLabel", "Speaker 1"),
                sourceLang = item.optString("sourceLang", "auto"),
                targetLang = item.optString("targetLang", "en"),
                sourceTranscript = item.optString("sourceTranscript", ""),
                translatedText = item.optString("translatedText", ""),
                engineMode = item.optString("engineMode", ""),
                isReplyAloud = item.optBoolean("isReplyAloud", false),
            )
            result.add(meta to pcm16k)
        }
        result
    }

    fun exportSessionBundleToZip(sessionId: String, destZip: File): Boolean = synchronized(ioLock) {
        val dir = safeSessionDir(sessionId) ?: return@synchronized false
        val files = dir.listFiles()?.filter { it.isFile && !it.name.endsWith(".tmp") }?.sortedBy { it.name }.orEmpty()
        if (files.isEmpty()) return@synchronized false
        destZip.parentFile?.mkdirs()
        val tmpZip = File(destZip.parentFile, "${destZip.name}.tmp")
        val ok = runCatching {
            ZipOutputStream(FileOutputStream(tmpZip)).use { zos ->
                for (f in files) {
                    zos.putNextEntry(ZipEntry("$sessionId/${f.name}"))
                    f.inputStream().use { inp -> inp.copyTo(zos) }
                    zos.closeEntry()
                }
            }
            if (destZip.exists()) destZip.delete()
            tmpZip.renameTo(destZip) || run {
                tmpZip.copyTo(destZip, overwrite = true)
                tmpZip.delete()
                true
            }
        }.getOrDefault(false)
        if (!ok) runCatching { tmpZip.delete() }
        ok
    }

    fun deleteSession(sessionId: String): Boolean = synchronized(ioLock) {
        val dir = safeSessionDir(sessionId) ?: return@synchronized false
        if (activeSessionId == sessionId) {
            activeSessionId = null
            activeSessionStartedMs = 0L
        }
        dir.deleteRecursively()
    }

    fun deleteAllSessions() = synchronized(ioLock) {
        activeSessionId = null
        activeSessionStartedMs = 0L
        sessionsRootDir.listFiles()?.forEach { runCatching { it.deleteRecursively() } }
    }

    private fun safeSessionDir(sessionId: String): File? {
        if (sessionId.isBlank() || sessionId.contains("..") || sessionId.contains('/') || sessionId.contains('\\')) {
            return null
        }
        val dir = File(sessionsRootDir, sessionId)
        val rootCanonical = runCatching { sessionsRootDir.canonicalFile }.getOrNull() ?: return null
        val dirCanonical = runCatching { dir.canonicalFile }.getOrNull() ?: return null
        if (!dirCanonical.path.startsWith(rootCanonical.path + File.separator)) return null
        return dir.takeIf { it.isDirectory }
    }

    private fun parseSummary(dir: File): RecordedSessionSummary? {
        val manifest = File(dir, SESSION_MANIFEST_FILE)
        if (!manifest.isFile) return null
        val root = runCatching { JSONObject(manifest.readText()) }.getOrNull() ?: return null
        val turns = root.optJSONArray("turns") ?: JSONArray()
        var totalAudioMs = 0L
        var preview = ""
        for (i in 0 until turns.length()) {
            val t = turns.optJSONObject(i) ?: continue
            totalAudioMs += t.optLong("durationMs", 0L).coerceAtLeast(0L)
            if (preview.isBlank()) {
                preview = t.optString("translatedText", "").ifBlank { t.optString("sourceTranscript", "") }.trim()
            }
        }
        val sizeBytes = dir.listFiles()?.sumOf { if (it.isFile) it.length() else 0L } ?: 0L
        return RecordedSessionSummary(
            sessionId = root.optString("sessionId", dir.name),
            startedAtMs = root.optLong("startedAtMs", dir.lastModified()),
            updatedAtMs = root.optLong("updatedAtMs", dir.lastModified()),
            turnCount = turns.length(),
            totalAudioMs = totalAudioMs,
            sizeBytes = sizeBytes,
            sourceLang = root.optString("sourceLang", "auto"),
            targetLang = root.optString("targetLang", "en"),
            runtimeMode = root.optString("runtimeMode", ""),
            previewText = preview.take(90),
            directoryPath = dir.absolutePath,
        )
    }

    private fun pruneOldSessionsLocked(protectSessionId: String) {
        val all = sessionsRootDir.listFiles()
            ?.filter { it.isDirectory }
            ?.mapNotNull { parseSummary(it) }
            ?.sortedByDescending { it.updatedAtMs }
            .orEmpty()
        var totalBytes = all.sumOf { it.sizeBytes }
        var remaining = all.size
        for (summary in all.asReversed()) {
            if (summary.sessionId == protectSessionId) continue
            if (remaining <= maxStoredSessions && totalBytes <= maxStoredBytes) break
            val dir = safeSessionDir(summary.sessionId) ?: continue
            if (dir.deleteRecursively()) {
                totalBytes -= summary.sizeBytes
                remaining--
            }
        }
    }

    private fun writeAtomically(target: File, bytes: ByteArray) {
        val parent = target.parentFile ?: sessionsRootDir
        parent.mkdirs()
        val tmp = File(parent, "${target.name}.tmp")
        tmp.writeBytes(bytes)
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
    }
}
