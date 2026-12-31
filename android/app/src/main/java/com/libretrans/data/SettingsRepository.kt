package com.libretrans.data

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.core.handlers.ReplaceFileCorruptionHandler
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.libretrans.domain.BargeInSensitivity
import com.libretrans.domain.BluetoothPolicyOption
import com.libretrans.domain.EouEagerness
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.OfflineAsrModel
import com.libretrans.domain.OfflineTranslationMode
import com.libretrans.domain.OnlineTransport
import com.libretrans.domain.RuntimeMode
import com.libretrans.domain.SpatialMixPolicy
import com.libretrans.domain.SpeedQualityPreset
import com.libretrans.domain.ThemePreference
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.map
import java.io.IOException

private val Context.settingsDataStore: DataStore<Preferences> by preferencesDataStore(
    name = "libretrans_settings",
    corruptionHandler = ReplaceFileCorruptionHandler { emptyPreferences() },
)

class SettingsRepository(private val context: Context) {
    private object Keys {
        val RUNTIME_MODE = stringPreferencesKey("runtime_mode")
        val SERVER_URL = stringPreferencesKey("server_url")
        val API_KEY = stringPreferencesKey("api_key")
        val ONLINE_TRANSPORT = stringPreferencesKey("online_transport")
        val AUTO_OFFLINE_FALLBACK = booleanPreferencesKey("auto_offline_fallback")
        val FALLBACK_RTT_MS = intPreferencesKey("fallback_rtt_ms")
        val PRESET = stringPreferencesKey("preset")
        val EOU_EAGERNESS = stringPreferencesKey("eou_eagerness")
        val SILENCE_TIMEOUT_MS = intPreferencesKey("silence_timeout_ms")
        val HARD_CAP_TIMEOUT_MS = intPreferencesKey("hard_cap_timeout_ms")
        val ASR_CHUNK_WINDOW_MS = intPreferencesKey("asr_chunk_window_ms")
        val OFFLINE_ASR_MODEL = stringPreferencesKey("offline_asr_model")
        val OFFLINE_TRANSLATION_MODE = stringPreferencesKey("offline_translation_mode")
        val POST_VAD_AGC = booleanPreferencesKey("post_vad_agc")
        val MT_BEAM_WIDTH = intPreferencesKey("mt_beam_width")
        val PREFIX_STABILITY_K = intPreferencesKey("prefix_stability_k")
        val CLAUSE_MIN_WORDS = intPreferencesKey("clause_min_words")
        val SENTENCE_ONLY_FLUSH = booleanPreferencesKey("sentence_only_flush")
        val SPEECH_RATE = floatPreferencesKey("speech_rate")
        val VOICE_ID = stringPreferencesKey("voice_id")
        val WORD_HIGHLIGHT = booleanPreferencesKey("word_highlight")
        val BARGE_IN_SENSITIVITY = stringPreferencesKey("barge_in_sensitivity")
        val HARDWARE_AEC = booleanPreferencesKey("hardware_aec")
        val BT_POLICY = stringPreferencesKey("bt_policy")
        val ALLOW_SCO_FALLBACK = booleanPreferencesKey("allow_sco_fallback")
        val THERMAL_GUARD = booleanPreferencesKey("thermal_guard")
        val MODEL_PACK_BASE_URL = stringPreferencesKey("model_pack_base_url")
        val SOURCE_LANG = stringPreferencesKey("source_lang")
        val TARGET_LANG = stringPreferencesKey("target_lang")
        val HEARD_LANGUAGES = stringPreferencesKey("heard_languages")
        val READ_ALOUD = booleanPreferencesKey("read_aloud")
        val SKIP_SAME_LANG_SPEECH = booleanPreferencesKey("skip_same_lang_speech")
        val SHOW_ORIGINAL_WORDS = booleanPreferencesKey("show_original_words")
        val LARGE_TEXT = booleanPreferencesKey("large_text")
        val HAS_COMPLETED_SETUP = booleanPreferencesKey("has_completed_setup")
        val MOTION_TRACKING = booleanPreferencesKey("motion_tracking")
        val THEME_PREF = stringPreferencesKey("theme_pref")
        val SPATIAL_AUDIO = booleanPreferencesKey("spatial_audio")
        val SPATIAL_POLICY = stringPreferencesKey("spatial_policy")
        val VOICE_CLONING = booleanPreferencesKey("voice_cloning")
        val AUDIO_WATERMARK = booleanPreferencesKey("audio_watermark")
        val TABLE_STEREO_ASSIST = booleanPreferencesKey("table_stereo_assist")
        val AUTO_MANAGE_JABRA = booleanPreferencesKey("auto_manage_jabra")
        val OVERLAP_SEPARATION = booleanPreferencesKey("overlap_separation")
        val SPEAKER_MERGE_PROMPTS = booleanPreferencesKey("speaker_merge_prompts")
        val RECORD_SESSIONS_FOR_REPLAY = booleanPreferencesKey("record_sessions_for_replay")
    }

    val settingsFlow: Flow<InterpreterSettings> = context.settingsDataStore.data
        .catch { err ->
            if (err is IOException) emit(emptyPreferences()) else throw err
        }
        .map { p ->
        val defaults = InterpreterSettings()
        InterpreterSettings(
            runtimeMode = RuntimeMode.entries.firstOrNull { it.id == p[Keys.RUNTIME_MODE] }
                ?: defaults.runtimeMode,
            serverUrl = p[Keys.SERVER_URL] ?: defaults.serverUrl,
            apiKey = p[Keys.API_KEY] ?: defaults.apiKey,
            onlineTransport = OnlineTransport.entries.firstOrNull { it.id == p[Keys.ONLINE_TRANSPORT] }
                ?: defaults.onlineTransport,
            autoOfflineFallback = p[Keys.AUTO_OFFLINE_FALLBACK] ?: defaults.autoOfflineFallback,
            fallbackRttThresholdMs = p[Keys.FALLBACK_RTT_MS] ?: defaults.fallbackRttThresholdMs,
            preset = SpeedQualityPreset.entries.firstOrNull { it.id == p[Keys.PRESET] }
                ?: defaults.preset,
            eouEagerness = EouEagerness.entries.firstOrNull { it.wireValue == p[Keys.EOU_EAGERNESS] }
                ?: defaults.eouEagerness,
            silenceTimeoutMs = p[Keys.SILENCE_TIMEOUT_MS] ?: defaults.silenceTimeoutMs,
            hardCapTimeoutMs = p[Keys.HARD_CAP_TIMEOUT_MS] ?: defaults.hardCapTimeoutMs,
            asrChunkWindowMs = p[Keys.ASR_CHUNK_WINDOW_MS] ?: defaults.asrChunkWindowMs,
            offlineAsrModel = OfflineAsrModel.entries.firstOrNull { it.id == p[Keys.OFFLINE_ASR_MODEL] }
                ?: defaults.offlineAsrModel,
            offlineTranslationMode = OfflineTranslationMode.entries.firstOrNull { it.id == p[Keys.OFFLINE_TRANSLATION_MODE] }
                ?: defaults.offlineTranslationMode,
            postVadAgcEnabled = p[Keys.POST_VAD_AGC] ?: defaults.postVadAgcEnabled,
            mtBeamWidth = p[Keys.MT_BEAM_WIDTH] ?: defaults.mtBeamWidth,
            prefixStabilityK = p[Keys.PREFIX_STABILITY_K] ?: defaults.prefixStabilityK,
            clauseMinWords = p[Keys.CLAUSE_MIN_WORDS] ?: defaults.clauseMinWords,
            sentenceOnlyClauseFlush = p[Keys.SENTENCE_ONLY_FLUSH] ?: defaults.sentenceOnlyClauseFlush,
            speechRate = p[Keys.SPEECH_RATE] ?: defaults.speechRate,
            voiceId = p[Keys.VOICE_ID] ?: defaults.voiceId,
            audioLockedWordHighlight = p[Keys.WORD_HIGHLIGHT] ?: defaults.audioLockedWordHighlight,
            bargeInSensitivity = BargeInSensitivity.entries.firstOrNull { it.id == p[Keys.BARGE_IN_SENSITIVITY] }
                ?: defaults.bargeInSensitivity,
            hardwareAecEnabled = p[Keys.HARDWARE_AEC] ?: defaults.hardwareAecEnabled,
            bluetoothPolicy = BluetoothPolicyOption.entries.firstOrNull { it.wireValue == p[Keys.BT_POLICY] }
                ?: defaults.bluetoothPolicy,
            allowLegacyScoFallback = p[Keys.ALLOW_SCO_FALLBACK] ?: defaults.allowLegacyScoFallback,
            thermalGuardEnabled = p[Keys.THERMAL_GUARD] ?: defaults.thermalGuardEnabled,
            modelPackBaseUrl = p[Keys.MODEL_PACK_BASE_URL]
                ?.takeIf { it.isNotBlank() && it != "http://127.0.0.1:1327/models" }
                ?: defaults.modelPackBaseUrl,
            sourceLang = p[Keys.SOURCE_LANG] ?: defaults.sourceLang,
            targetLang = p[Keys.TARGET_LANG] ?: defaults.targetLang,
            heardLanguages = p[Keys.HEARD_LANGUAGES]
                ?.split(',')
                ?.map { it.trim() }
                ?.filter { it.isNotEmpty() }
                ?: defaults.heardLanguages,
            readAloud = p[Keys.READ_ALOUD] ?: defaults.readAloud,
            skipSameLanguageSpeech = p[Keys.SKIP_SAME_LANG_SPEECH] ?: defaults.skipSameLanguageSpeech,
            showOriginalWords = p[Keys.SHOW_ORIGINAL_WORDS] ?: defaults.showOriginalWords,
            largeText = p[Keys.LARGE_TEXT] ?: defaults.largeText,
            hasCompletedSetup = p[Keys.HAS_COMPLETED_SETUP] ?: defaults.hasCompletedSetup,
            motionTrackingEnabled = p[Keys.MOTION_TRACKING] ?: defaults.motionTrackingEnabled,
            themePreference = ThemePreference.entries.firstOrNull { it.id == p[Keys.THEME_PREF] }
                ?: defaults.themePreference,
            spatialAudioEnabled = p[Keys.SPATIAL_AUDIO] ?: defaults.spatialAudioEnabled,
            spatialMixPolicy = SpatialMixPolicy.entries.firstOrNull { it.wireValue == p[Keys.SPATIAL_POLICY] }
                ?: defaults.spatialMixPolicy,
            voiceCloningEnabled = p[Keys.VOICE_CLONING] ?: defaults.voiceCloningEnabled,
            audioWatermarkEnabled = p[Keys.AUDIO_WATERMARK] ?: defaults.audioWatermarkEnabled,
            tableStereoAssistEnabled = p[Keys.TABLE_STEREO_ASSIST] ?: defaults.tableStereoAssistEnabled,
            autoManageJabraSpatial = p[Keys.AUTO_MANAGE_JABRA] ?: defaults.autoManageJabraSpatial,
            overlapSeparationEnabled = p[Keys.OVERLAP_SEPARATION] ?: defaults.overlapSeparationEnabled,
            speakerMergePromptsEnabled = p[Keys.SPEAKER_MERGE_PROMPTS] ?: defaults.speakerMergePromptsEnabled,
            recordSessionsForReplay = p[Keys.RECORD_SESSIONS_FOR_REPLAY] ?: defaults.recordSessionsForReplay,
        )
    }

    suspend fun save(settings: InterpreterSettings) {
        context.settingsDataStore.edit { p ->
            p[Keys.RUNTIME_MODE] = settings.runtimeMode.id
            p[Keys.SERVER_URL] = settings.serverUrl
            p[Keys.API_KEY] = settings.apiKey
            p[Keys.ONLINE_TRANSPORT] = settings.onlineTransport.id
            p[Keys.AUTO_OFFLINE_FALLBACK] = settings.autoOfflineFallback
            p[Keys.FALLBACK_RTT_MS] = settings.fallbackRttThresholdMs
            p[Keys.PRESET] = settings.preset.id
            p[Keys.EOU_EAGERNESS] = settings.eouEagerness.wireValue
            p[Keys.SILENCE_TIMEOUT_MS] = settings.silenceTimeoutMs
            p[Keys.HARD_CAP_TIMEOUT_MS] = settings.hardCapTimeoutMs
            p[Keys.ASR_CHUNK_WINDOW_MS] = settings.asrChunkWindowMs
            p[Keys.OFFLINE_ASR_MODEL] = settings.offlineAsrModel.id
            p[Keys.OFFLINE_TRANSLATION_MODE] = settings.offlineTranslationMode.id
            p[Keys.POST_VAD_AGC] = settings.postVadAgcEnabled
            p[Keys.MT_BEAM_WIDTH] = settings.mtBeamWidth
            p[Keys.PREFIX_STABILITY_K] = settings.prefixStabilityK
            p[Keys.CLAUSE_MIN_WORDS] = settings.clauseMinWords
            p[Keys.SENTENCE_ONLY_FLUSH] = settings.sentenceOnlyClauseFlush
            p[Keys.SPEECH_RATE] = settings.speechRate
            p[Keys.VOICE_ID] = settings.voiceId
            p[Keys.WORD_HIGHLIGHT] = settings.audioLockedWordHighlight
            p[Keys.BARGE_IN_SENSITIVITY] = settings.bargeInSensitivity.id
            p[Keys.HARDWARE_AEC] = settings.hardwareAecEnabled
            p[Keys.BT_POLICY] = settings.bluetoothPolicy.wireValue
            p[Keys.ALLOW_SCO_FALLBACK] = settings.allowLegacyScoFallback
            p[Keys.THERMAL_GUARD] = settings.thermalGuardEnabled
            p[Keys.MODEL_PACK_BASE_URL] = settings.modelPackBaseUrl
            p[Keys.SOURCE_LANG] = settings.sourceLang
            p[Keys.TARGET_LANG] = settings.targetLang
            p[Keys.HEARD_LANGUAGES] = settings.heardLanguages.joinToString(",")
            p[Keys.READ_ALOUD] = settings.readAloud
            p[Keys.SKIP_SAME_LANG_SPEECH] = settings.skipSameLanguageSpeech
            p[Keys.SHOW_ORIGINAL_WORDS] = settings.showOriginalWords
            p[Keys.LARGE_TEXT] = settings.largeText
            p[Keys.HAS_COMPLETED_SETUP] = settings.hasCompletedSetup
            p[Keys.MOTION_TRACKING] = settings.motionTrackingEnabled
            p[Keys.THEME_PREF] = settings.themePreference.id
            p[Keys.SPATIAL_AUDIO] = settings.spatialAudioEnabled
            p[Keys.SPATIAL_POLICY] = settings.spatialMixPolicy.wireValue
            p[Keys.VOICE_CLONING] = settings.voiceCloningEnabled
            p[Keys.AUDIO_WATERMARK] = settings.audioWatermarkEnabled
            p[Keys.TABLE_STEREO_ASSIST] = settings.tableStereoAssistEnabled
            p[Keys.AUTO_MANAGE_JABRA] = settings.autoManageJabraSpatial
            p[Keys.OVERLAP_SEPARATION] = settings.overlapSeparationEnabled
            p[Keys.SPEAKER_MERGE_PROMPTS] = settings.speakerMergePromptsEnabled
            p[Keys.RECORD_SESSIONS_FOR_REPLAY] = settings.recordSessionsForReplay
        }
    }
}
