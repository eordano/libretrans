package com.libretrans.data

import android.content.Context
import android.util.Log
import com.libretrans.BuildConfig
import com.libretrans.domain.BluetoothRouteStatus
import com.libretrans.domain.ConversationTurn
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.PipelineTelemetry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID

enum class FeedbackCategory(val wireValue: String, val label: String) {
    WRONG_LANGUAGE("wrong_language", "Wrong language"),
    BAD_TRANSLATION("bad_translation", "Bad translation"),
    LOST_TEXT("lost_text", "Missing / lost text"),
    WRONG_SPEAKER("wrong_speaker", "Wrong speaker"),
    AUDIO_ISSUE("audio_issue", "Audio / playback"),
    OTHER("other", "Other"),
}

data class FeedbackEntry(
    val id: String,
    val timestampMs: Long,
    val category: FeedbackCategory,
    val note: String,
    val turnId: String? = null,
)

class FeedbackRepository(context: Context) {
    private val feedbackDir = File(context.filesDir, "feedback")
    val feedbackFile = File(feedbackDir, "feedback.jsonl")
    private val writeLock = Any()
    private val ioScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private val _openCount = MutableStateFlow(0)
    val openCount: StateFlow<Int> = _openCount.asStateFlow()

    init {
        ioScope.launch {
            _openCount.value = synchronized(writeLock) { countOpenEntriesLocked() }
        }
    }

    private fun countOpenEntriesLocked(): Int = runCatching {
        if (!feedbackFile.exists()) return 0
        feedbackFile.bufferedReader(Charsets.UTF_8).useLines { lines ->
            lines.count { line ->
                val trimmed = line.trim()
                if (trimmed.isEmpty()) {
                    false
                } else {
                    val status = runCatching { JSONObject(trimmed).optString("status", "open") }.getOrDefault("open")
                    status != "resolved"
                }
            }
        }
    }.getOrDefault(0)

    private fun trimFileIfNeededLocked() {
        if (!feedbackFile.exists()) return
        val maxBytes = 2L * 1024L * 1024L
        val maxEntries = 500
        if (feedbackFile.length() <= maxBytes) {
            val lineCount = runCatching {
                feedbackFile.bufferedReader(Charsets.UTF_8).useLines { it.count() }
            }.getOrDefault(0)
            if (lineCount <= maxEntries) return
        }
        runCatching {
            val recent = ArrayDeque<String>(maxEntries + 1)
            feedbackFile.bufferedReader(Charsets.UTF_8).useLines { lines ->
                for (line in lines) {
                    if (line.isBlank()) continue
                    if (recent.size >= maxEntries) recent.removeFirst()
                    recent.addLast(line)
                }
            }
            val tmp = File(feedbackDir, "feedback.jsonl.tmp")
            FileOutputStream(tmp, false).use { fos ->
                for (line in recent) {
                    fos.write((line + "\n").toByteArray(Charsets.UTF_8))
                }
                fos.flush()
            }
            if (!tmp.renameTo(feedbackFile)) {
                tmp.copyTo(feedbackFile, overwrite = true)
                tmp.delete()
            }
        }
    }

    suspend fun recordFeedbackAsync(
        category: FeedbackCategory,
        note: String,
        turn: ConversationTurn?,
        settings: InterpreterSettings,
        telemetry: PipelineTelemetry,
        routeStatus: BluetoothRouteStatus,
        micSilenced: Boolean,
        speakersCount: Int,
        turnsCount: Int,
    ): Result<FeedbackEntry> = withContext(Dispatchers.IO) {
        runCatching {
            recordFeedback(
                category = category,
                note = note,
                turn = turn,
                settings = settings,
                telemetry = telemetry,
                routeStatus = routeStatus,
                micSilenced = micSilenced,
                speakersCount = speakersCount,
                turnsCount = turnsCount,
            )
        }
    }

    fun recordFeedback(
        category: FeedbackCategory,
        note: String,
        turn: ConversationTurn?,
        settings: InterpreterSettings,
        telemetry: PipelineTelemetry,
        routeStatus: BluetoothRouteStatus,
        micSilenced: Boolean,
        speakersCount: Int,
        turnsCount: Int,
    ): FeedbackEntry {
        val nowMs = System.currentTimeMillis()
        val id = "fb_${nowMs}_${UUID.randomUUID().toString().take(6)}"
        val isoFmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        val payload = JSONObject()
            .put("id", id)
            .put("timestamp_ms", nowMs)
            .put("iso_time", isoFmt.format(Date(nowMs)))
            .put("status", "open")
            .put("category", category.wireValue)
            .put("note", note.trim())
            .put(
                "context",
                JSONObject()
                    .put("runtime_mode", settings.runtimeMode.name)
                    .put("server_url", settings.serverUrl)
                    .put("source_lang_setting", settings.sourceLang)
                    .put("target_lang_setting", settings.targetLang)
                    .put("heard_languages", settings.heardLanguages.joinToString(","))
                    .put("read_aloud", settings.readAloud)
                    .put("voice_cloning", settings.voiceCloningEnabled)
                    .put("spatial_audio", settings.spatialAudioEnabled)
                    .put("route_profile", routeStatus.profileCode)
                    .put("route_output", routeStatus.outputLabel)
                    .put("mic_silenced", micSilenced)
                    .put("speakers_count", speakersCount)
                    .put("turns_count", turnsCount)
                    .put("last_ttfa_ms", telemetry.ttfaMs)
                    .put("last_mode_used", telemetry.modeUsed.name)
                    .put("last_fallback_triggered", telemetry.fallbackTriggered),
            )
        if (turn != null) {
            payload.put(
                "turn",
                JSONObject()
                    .put("turn_id", turn.id)
                    .put("speaker_id", turn.speakerId)
                    .put("speaker_label", turn.speakerLabel)
                    .put("source_lang", turn.sourceLang)
                    .put("target_lang", turn.targetLang)
                    .put("source_text", turn.sourceCommitted)
                    .put("translated_text", turn.translatedText)
                    .put("stage", turn.stage.name)
                    .put("engine_mode", turn.engineMode.name)
                    .put("ttfa_ms", turn.ttfaMs),
            )
        }
        synchronized(writeLock) {
            feedbackDir.mkdirs()
            FileOutputStream(feedbackFile, true).use { fos ->
                fos.write((payload.toString() + "\n").toByteArray(Charsets.UTF_8))
                fos.flush()
            }
            trimFileIfNeededLocked()
            _openCount.value = countOpenEntriesLocked()
        }
        if (BuildConfig.DEBUG) {
            Log.i(
                "LibreTransFeedback",
                "Recorded feedback id=$id cat=${category.wireValue} turnId=${turn?.id ?: "general"} note='${note.trim().take(80)}'",
            )
        } else {
            Log.i(
                "LibreTransFeedback",
                "Recorded feedback id=$id cat=${category.wireValue} turnId=${turn?.id ?: "general"}",
            )
        }
        return FeedbackEntry(
            id = id,
            timestampMs = nowMs,
            category = category,
            note = note.trim(),
            turnId = turn?.id,
        )
    }
}
