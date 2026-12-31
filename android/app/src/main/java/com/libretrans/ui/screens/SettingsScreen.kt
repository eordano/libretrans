package com.libretrans.ui.screens

import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.Feedback
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.libretrans.data.FeedbackCategory
import com.libretrans.domain.BargeInSensitivity
import com.libretrans.domain.BluetoothPolicyOption
import com.libretrans.domain.ConnectionHealth
import com.libretrans.domain.EouEagerness
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.JabraHeadsetStatus
import com.libretrans.domain.JabraSpatialMode
import com.libretrans.domain.LanguageOption
import com.libretrans.domain.ModelDownloadPlan
import com.libretrans.domain.ModelDownloadQueueState
import com.libretrans.domain.ModelPackDescriptor
import com.libretrans.domain.ModelPackState
import com.libretrans.domain.ModelWarmupState
import com.libretrans.domain.OfflineAsrModel
import com.libretrans.domain.OfflineTranslationMode
import com.libretrans.domain.OnlineTransport
import com.libretrans.domain.RecordedSessionSummary
import com.libretrans.domain.RuntimeMode
import com.libretrans.domain.SessionReplayProgress
import com.libretrans.domain.SpatialMixPolicy
import com.libretrans.domain.SpeedQualityPreset
import com.libretrans.domain.StorageStatus
import com.libretrans.domain.ThemePreference
import com.libretrans.engine.LoopbackResult
import com.libretrans.engine.ModelRequirementsResolver
import com.libretrans.nativecore.HostCapabilities
import com.libretrans.ui.components.BuiltInModelsStrip
import com.libretrans.ui.components.ModelReadinessCard
import com.libretrans.ui.components.ModelStatusChip
import com.libretrans.ui.components.ModelWarmupStrip
import com.libretrans.ui.components.SettingsFloatingModelPrompt
import com.libretrans.ui.components.formatByteCount
import com.libretrans.ui.components.formatStorageMb
import com.libretrans.ui.theme.LocalAcousticPalette
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

private val JABRA_SELECTABLE_MODES = listOf(
    JabraSpatialMode.OFF,
    JabraSpatialMode.SPATIAL,
    JabraSpatialMode.HEAD_TRACKING,
)

private enum class SettingsPickerDialog {
    TARGET_LANG,
    INPUT_LANG,
    SPATIAL_POLICY,
    BT_POLICY,
    OFFLINE_ASR,
    EOU_EAGERNESS,
    BARGE_IN,
    ONLINE_TRANSPORT,
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    settings: InterpreterSettings,
    availableOfflinePairs: Set<String>,
    connectionHealth: ConnectionHealth,
    loopbackResult: LoopbackResult,
    modelPacks: List<ModelPackDescriptor>,
    hostCapabilities: HostCapabilities,
    hasMotionSensor: Boolean,
    jabraStatus: JabraHeadsetStatus = JabraHeadsetStatus(),
    onBack: () -> Unit,
    onSwitchMode: (RuntimeMode) -> Unit,
    onApplyPreset: (SpeedQualityPreset) -> Unit,
    onUpdateSettings: ((InterpreterSettings) -> InterpreterSettings) -> Unit,
    onTestConnection: () -> Unit,
    onRunFleursLoopback: (String) -> Unit,
    onDownloadPack: (String) -> Unit,
    onImportPackFromDownloads: (String, File) -> Unit,
    onDeletePack: (String) -> Unit,
    onSetTwelveOClock: () -> Unit,
    onRefreshJabra: () -> Unit = {},
    onSetJabraSpatialMode: (JabraSpatialMode) -> Unit = {},
    onClearConversation: () -> Unit,
    feedbackCount: Int = 0,
    onSubmitFeedback: (FeedbackCategory, String) -> Unit = { _, _ -> },
    modelDownloadPlan: ModelDownloadPlan = ModelRequirementsResolver.resolve(settings, modelPacks),
    modelDownloadQueue: ModelDownloadQueueState = ModelDownloadQueueState(),
    modelWarmupState: ModelWarmupState = ModelWarmupState(),
    onWarmUpModels: () -> Unit = {},
    storageStatus: StorageStatus = StorageStatus(),
    onDownloadMissingModels: (Boolean) -> Unit = {},
    onDownloadPacks: (List<String>) -> Unit = {},
    onCancelModelDownloads: () -> Unit = {},
    onCancelSingleModelDownload: (String) -> Unit = {},
    onRetryFailedModelDownloads: () -> Unit = {},
    recordedSessions: List<RecordedSessionSummary> = emptyList(),
    sessionReplayProgress: SessionReplayProgress = SessionReplayProgress(),
    onReplaySavedSession: (String) -> Unit = {},
    onCancelSessionReplay: () -> Unit = {},
    onExportSavedSession: (String, File, (Boolean) -> Unit) -> Unit = { _, _, cb -> cb(false) },
    onDeleteSavedSession: (String) -> Unit = {},
    onDeleteAllSavedSessions: () -> Unit = {},
    modifier: Modifier = Modifier,
) {
    BackHandler(onBack = onBack)

    var apiKeyVisible by remember { mutableStateOf(false) }
    var pendingImportPackId by remember { mutableStateOf<String?>(null) }
    var pendingExportSessionId by remember { mutableStateOf<String?>(null) }
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val exportSessionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/zip"),
    ) { uri ->
        val sid = pendingExportSessionId
        pendingExportSessionId = null
        if (uri != null && sid != null) {
            val tmpZip = File(context.cacheDir, "${sid}.zip")
            onExportSavedSession(sid, tmpZip) { ok ->
                if (ok && tmpZip.isFile) {
                    scope.launch(Dispatchers.IO) {
                        runCatching {
                            context.contentResolver.openOutputStream(uri)?.use { out ->
                                tmpZip.inputStream().use { inp -> inp.copyTo(out) }
                            }
                        }
                        runCatching { tmpZip.delete() }
                    }
                } else {
                    runCatching { tmpZip.delete() }
                }
            }
        }
    }
    val importDocLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri ->
        val packId = pendingImportPackId
        pendingImportPackId = null
        if (uri != null && packId != null) {
            scope.launch {
                val staged = withContext(Dispatchers.IO) {
                    runCatching {
                        val tmp = File.createTempFile("pack_import_", ".bin", context.cacheDir)
                        context.contentResolver.openInputStream(uri)?.use { input ->
                            tmp.outputStream().use { output -> input.copyTo(output) }
                        } ?: return@runCatching null
                        tmp
                    }.getOrNull()
                }
                if (staged != null) {
                    onImportPackFromDownloads(packId, staged)
                }
            }
        }
    }

    val palette = LocalAcousticPalette.current
    val listState = rememberLazyListState()
    var activeDialog by remember { mutableStateOf<SettingsPickerDialog?>(null) }
    var packsExpanded by rememberSaveable { mutableStateOf(false) }
    var savedSessionsExpanded by rememberSaveable { mutableStateOf(false) }
    var tuningExpanded by rememberSaveable { mutableStateOf(false) }
    var diagnosticsExpanded by rememberSaveable { mutableStateOf(false) }
    var showFeedbackDialog by remember { mutableStateOf(false) }
    val initialTriggerReason = remember { modelDownloadPlan.triggerReason }
    var dismissedTriggerReason by remember { mutableStateOf("") }
    val isScrolledPastReadiness by remember(listState) {
        derivedStateOf { listState.firstVisibleItemIndex > 3 }
    }
    val requiredPackIds = remember(modelDownloadPlan.requiredMissing) {
        modelDownloadPlan.requiredMissing.map { it.id }.toSet()
    }
    val recommendedPackIds = remember(modelDownloadPlan.recommendedMissing) {
        modelDownloadPlan.recommendedMissing.map { it.id }.toSet()
    }

    val targetLangObj = remember(settings.targetLang) { LanguageOption.byCode(settings.targetLang) }
    val isPhoneOnly = settings.runtimeMode == RuntimeMode.OFFLINE_SME2
    val readySourcesForTarget = remember(availableOfflinePairs, settings.targetLang) {
        availableOfflinePairs
            .mapNotNull { pair ->
                val parts = pair.split(">")
                if (parts.size == 2 && parts[1] == settings.targetLang) {
                    LanguageOption.byCode(parts[0]).shortCode
                } else {
                    null
                }
            }
            .distinct()
            .sorted()
    }
    val inputLangSummary = remember(settings.sourceLang, readySourcesForTarget, targetLangObj) {
        val base = if (settings.sourceLang == "auto") {
            "Auto-detect (all languages)"
        } else {
            val opt = LanguageOption.byCode(settings.sourceLang)
            "${opt.displayName} (${opt.nativeName})"
        }
        if (readySourcesForTarget.isNotEmpty()) {
            "$base · On-device: ${readySourcesForTarget.joinToString(", ")} → ${targetLangObj.shortCode}"
        } else {
            base
        }
    }
    val installedPackCount = remember(modelPacks) {
        modelPacks.count { it.state == ModelPackState.INSTALLED }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background)
            .statusBarsPadding()
            .navigationBarsPadding()
            .imePadding(),
    ) {
        TopAppBar(
            title = {
                Text(
                    text = "Settings",
                    style = MaterialTheme.typography.titleLarge,
                )
            },
            navigationIcon = {
                IconButton(
                    onClick = onBack,
                    modifier = Modifier.testTag("settings_done_btn"),
                ) {
                    Icon(
                        imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                        contentDescription = "Back",
                    )
                }
            },
            colors = TopAppBarDefaults.topAppBarColors(
                containerColor = MaterialTheme.colorScheme.background,
                titleContentColor = MaterialTheme.colorScheme.onSurface,
                navigationIconContentColor = MaterialTheme.colorScheme.onSurface,
            ),
        )
        HorizontalDivider(thickness = 1.dp, color = palette.hairline)

        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
        ) {
        LazyColumn(
            state = listState,
            modifier = Modifier.fillMaxSize(),
            contentPadding = PaddingValues(bottom = 28.dp),
        ) {
            item(key = "sec_translation") {
                SettingsCategoryHeader("Translation")
            }

            item(key = "pref_target_lang") {
                PreferenceRow(
                    title = "My language",
                    summary = "${targetLangObj.displayName} (${targetLangObj.nativeName})",
                    onClick = { activeDialog = SettingsPickerDialog.TARGET_LANG },
                    modifier = Modifier.testTag("target_lang_selector"),
                )
            }

            item(key = "pref_input_lang") {
                PreferenceRow(
                    title = "Input language",
                    summary = inputLangSummary,
                    onClick = { activeDialog = SettingsPickerDialog.INPUT_LANG },
                    modifier = Modifier.testTag("input_lang_selector"),
                )
            }

            item(key = "pref_engine") {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        text = "Translation engine",
                        style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                        SegmentedButton(
                            selected = isPhoneOnly,
                            onClick = { onSwitchMode(RuntimeMode.OFFLINE_SME2) },
                            shape = SegmentedButtonDefaults.itemShape(index = 0, count = 2),
                            modifier = Modifier.testTag("mode_offline_card"),
                        ) {
                            Text("On-Device", maxLines = 1)
                        }
                        SegmentedButton(
                            selected = !isPhoneOnly,
                            onClick = { onSwitchMode(RuntimeMode.ONLINE_SPEACHES) },
                            shape = SegmentedButtonDefaults.itemShape(index = 1, count = 2),
                            modifier = Modifier.testTag("mode_online_card"),
                        ) {
                            Text("Server", maxLines = 1)
                        }
                    }
                    Text(
                        text = if (isPhoneOnly) {
                            "100% on-device · nothing leaves your phone"
                        } else {
                            "Streams audio to your server (${settings.serverHostLabel()})"
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = palette.dimInk,
                        modifier = Modifier.testTag("where_status_note"),
                    )
                }
            }

            if (isPhoneOnly || settings.autoOfflineFallback) {
                item(key = "pref_offline_mt_mode") {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = "Offline translation",
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                        SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                            OfflineTranslationMode.entries.forEachIndexed { idx, mode ->
                                SegmentedButton(
                                    selected = settings.offlineTranslationMode == mode,
                                    onClick = { onUpdateSettings { it.copy(offlineTranslationMode = mode) } },
                                    shape = SegmentedButtonDefaults.itemShape(
                                        index = idx,
                                        count = OfflineTranslationMode.entries.size,
                                    ),
                                    modifier = Modifier.testTag("offline_mt_mode_${mode.id}"),
                                ) {
                                    Text(
                                        text = when (mode) {
                                            OfflineTranslationMode.FAST_PER_PAIR -> "Fast Per-Pair"
                                            OfflineTranslationMode.UNIVERSAL_MULTILINGUAL -> "One Universal"
                                        },
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                }
                            }
                        }
                        Text(
                            text = settings.offlineTranslationMode.summary,
                            style = MaterialTheme.typography.bodySmall,
                            color = palette.dimInk,
                        )
                    }
                }
            }

            if (modelWarmupState.visible && modelWarmupState.stages.isNotEmpty()) {
                item(key = "pref_model_warmup") {
                    ModelWarmupStrip(
                        state = modelWarmupState,
                        showModelDetails = true,
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
                    )
                }
            }

            item(key = "pref_model_readiness") {
                ModelReadinessCard(
                    plan = modelDownloadPlan,
                    queue = modelDownloadQueue,
                    storageStatus = storageStatus,
                    onDownloadMissing = onDownloadMissingModels,
                    onDownloadRecommendedOnly = {
                        onDownloadPacks(modelDownloadPlan.recommendedMissing.map { it.id })
                    },
                    onCancelDownloads = onCancelModelDownloads,
                    onRetryFailed = onRetryFailedModelDownloads,
                    onOpenPacks = {
                        packsExpanded = true
                        scope.launch {
                            val idx = listState.layoutInfo.totalItemsCount - 6
                            if (idx > 0) {
                                listState.animateScrollToItem(idx.coerceAtLeast(0))
                            }
                        }
                    },
                    onWarmUpModels = onWarmUpModels,
                    isWarmingUp = modelWarmupState.active,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
                )
            }

            if (!isPhoneOnly) {
                item(key = "pref_server_config") {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 6.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            OutlinedTextField(
                                value = settings.serverUrl,
                                onValueChange = { url -> onUpdateSettings { it.copy(serverUrl = url) } },
                                label = { Text("Server URL") },
                                placeholder = { Text("http://localhost:8000") },
                                textStyle = MaterialTheme.typography.bodyMedium,
                                singleLine = true,
                                modifier = Modifier
                                    .weight(1f)
                                    .testTag("server_url_input"),
                            )
                            FilledTonalButton(
                                onClick = onTestConnection,
                                enabled = !connectionHealth.checking,
                                contentPadding = PaddingValues(horizontal = 14.dp),
                                modifier = Modifier
                                    .height(48.dp)
                                    .testTag("test_connection_btn"),
                            ) {
                                if (connectionHealth.checking) {
                                    CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                                } else {
                                    Text("Test")
                                }
                            }
                        }
                        when (connectionHealth.reachable) {
                            true -> Text(
                                text = "Connected · ${connectionHealth.rttMs} ms RTT (${connectionHealth.models.size} models)",
                                style = MaterialTheme.typography.labelMedium,
                                color = palette.speaking,
                            )
                            false -> Text(
                                text = connectionHealth.error ?: "Unreachable",
                                style = MaterialTheme.typography.labelMedium,
                                color = palette.bargeIn,
                            )
                            null -> Unit
                        }
                    }
                }

                item(key = "pref_auto_fallback") {
                    SwitchPreferenceRow(
                        title = "Automatic offline fallback",
                        summary = "Fall back to on-device models if the server is unreachable",
                        checked = settings.autoOfflineFallback,
                        onCheckedChange = { on -> onUpdateSettings { it.copy(autoOfflineFallback = on) } },
                    )
                }
            }

            item(key = "pref_preset") {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "Speed & quality",
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                        Text(
                            text = settings.preset.targetTtfaLabel,
                            style = MaterialTheme.typography.labelMedium,
                            color = palette.dimInk,
                        )
                    }
                    SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                        SpeedQualityPreset.entries.forEachIndexed { idx, preset ->
                            SegmentedButton(
                                selected = settings.preset == preset,
                                onClick = { onApplyPreset(preset) },
                                shape = SegmentedButtonDefaults.itemShape(
                                    index = idx,
                                    count = SpeedQualityPreset.entries.size,
                                ),
                                modifier = Modifier.testTag("preset_${preset.id}"),
                            ) {
                                Text(
                                    text = when (preset) {
                                        SpeedQualityPreset.ULTRA_FAST -> "Fast"
                                        SpeedQualityPreset.BALANCED -> "Balanced"
                                        SpeedQualityPreset.MAX_ACCURACY -> "Accurate"
                                    },
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                    Text(
                        text = settings.preset.summary,
                        style = MaterialTheme.typography.bodySmall,
                        color = palette.dimInk,
                    )
                }
            }

            item(key = "div_audio") { SectionDivider() }

            item(key = "sec_audio") {
                SettingsCategoryHeader("Audio & Spatial")
            }

            item(key = "pref_read_aloud") {
                SwitchPreferenceRow(
                    title = "Read translations aloud",
                    summary = "Speak translated audio into your earbuds",
                    checked = settings.readAloud,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(readAloud = on) } },
                    modifier = Modifier.testTag("read_aloud_toggle"),
                )
            }

            item(key = "pref_skip_same_lang_speech") {
                SwitchPreferenceRow(
                    title = "Don’t speak over my language",
                    summary = "Show text only when someone is already speaking your language",
                    checked = settings.skipSameLanguageSpeech,
                    enabled = settings.readAloud,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(skipSameLanguageSpeech = on) } },
                    modifier = Modifier.testTag("skip_same_lang_speech_toggle"),
                )
            }

            item(key = "pref_spatial") {
                SwitchPreferenceRow(
                    title = "Spatial 3D speaker placement",
                    summary = "Pan each voice around your head in stereo earbuds",
                    checked = settings.spatialAudioEnabled,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(spatialAudioEnabled = on) } },
                )
            }

            item(key = "pref_spatial_policy") {
                PreferenceRow(
                    title = "Overlap mixing",
                    summary = settings.spatialMixPolicy.label,
                    onClick = { activeDialog = SettingsPickerDialog.SPATIAL_POLICY },
                )
            }

            item(key = "pref_overlap_sep") {
                SwitchPreferenceRow(
                    title = "Separate overlapping voices",
                    summary = if (isPhoneOnly) {
                        "On-device WeSep TSE INT8 + TIGER-small"
                    } else {
                        "MossFormer2 GPU on server (falls back to on-device)"
                    },
                    checked = settings.overlapSeparationEnabled,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(overlapSeparationEnabled = on) } },
                )
            }

            item(key = "pref_voice_cloning") {
                SwitchPreferenceRow(
                    title = "Voice cloning",
                    summary = if (isPhoneOnly) {
                        "Match each speaker’s voice on-device via NeuTTS Mini 1"
                    } else {
                        "Match each speaker’s vocal tone via Qwen3-TTS"
                    },
                    checked = settings.voiceCloningEnabled,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(voiceCloningEnabled = on) } },
                )
            }

            item(key = "pref_merge_prompts") {
                SwitchPreferenceRow(
                    title = "Voice merge suggestions",
                    summary = "Ask whether a new voice sounds like an existing speaker",
                    checked = settings.speakerMergePromptsEnabled,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(speakerMergePromptsEnabled = on) } },
                    modifier = Modifier.testTag("merge_prompts_toggle"),
                )
            }

            item(key = "div_sessions") { SectionDivider() }

            item(key = "sec_sessions") {
                SettingsCategoryHeader("Sessions & Evals")
            }

            item(key = "pref_record_sessions") {
                SwitchPreferenceRow(
                    title = "Record sessions for replay & evals",
                    summary = "Store 16 kHz turn audio & transcripts on phone to retry later or export",
                    checked = settings.recordSessionsForReplay,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(recordSessionsForReplay = on) } },
                    modifier = Modifier.testTag("record_sessions_toggle"),
                )
            }

            item(key = "pref_saved_sessions_header") {
                val totalSessionBytes = remember(recordedSessions) {
                    recordedSessions.sumOf { it.sizeBytes }
                }
                val summaryText = when {
                    sessionReplayProgress.active -> sessionReplayProgress.statusLabel.ifBlank { "Replaying session…" }
                    recordedSessions.isEmpty() -> "No saved sessions yet"
                    else -> "${recordedSessions.size} saved · ${formatByteCount(totalSessionBytes)}"
                }
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { savedSessionsExpanded = !savedSessionsExpanded }
                        .padding(horizontal = 16.dp, vertical = 12.dp)
                        .testTag("saved_sessions_header"),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            text = "Saved sessions",
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                        Text(
                            text = summaryText,
                            style = MaterialTheme.typography.bodySmall,
                            color = if (sessionReplayProgress.active) palette.listening else palette.dimInk,
                        )
                    }
                    Icon(
                        imageVector = if (savedSessionsExpanded) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                        contentDescription = null,
                        tint = palette.dimInk,
                    )
                }
            }

            if (savedSessionsExpanded) {
                if (recordedSessions.isEmpty()) {
                    item(key = "saved_sessions_empty") {
                        Text(
                            text = "Enable recording above to capture live turns as portable WAV + JSON eval bundles.",
                            style = MaterialTheme.typography.bodySmall,
                            color = palette.dimInk,
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
                        )
                    }
                } else {
                    items(recordedSessions, key = { "sess_${it.sessionId}" }) { session ->
                        val dateLabel = remember(session.startedAtMs) {
                            SimpleDateFormat("MMM d, HH:mm", Locale.getDefault()).format(Date(session.startedAtMs))
                        }
                        val durSec = (session.totalAudioMs / 1000L).coerceAtLeast(1L)
                        val isThisReplaying = sessionReplayProgress.active && sessionReplayProgress.sessionId == session.sessionId
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 16.dp, vertical = 5.dp)
                                .clip(RoundedCornerShape(12.dp))
                                .background(palette.radarCard)
                                .padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween,
                            ) {
                                Text(
                                    text = "$dateLabel · ${session.turnCount} turns · ${durSec}s",
                                    style = MaterialTheme.typography.labelLarge,
                                    color = MaterialTheme.colorScheme.onSurface,
                                    modifier = Modifier.weight(1f),
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                Text(
                                    text = formatByteCount(session.sizeBytes),
                                    style = MaterialTheme.typography.labelSmall,
                                    color = palette.dimInk,
                                )
                            }
                            val pairInfo = "${LanguageOption.byCode(session.sourceLang).shortCode} → ${LanguageOption.byCode(session.targetLang).shortCode}"
                            Text(
                                text = if (session.previewText.isNotBlank()) "$pairInfo · “${session.previewText}”" else pairInfo,
                                style = MaterialTheme.typography.bodySmall,
                                color = palette.dimInk,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                FilledTonalButton(
                                    onClick = {
                                        if (isThisReplaying) onCancelSessionReplay() else onReplaySavedSession(session.sessionId)
                                    },
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                                    modifier = Modifier.heightIn(min = 36.dp),
                                ) {
                                    Icon(
                                        imageVector = if (isThisReplaying) Icons.Rounded.Close else Icons.Rounded.PlayArrow,
                                        contentDescription = null,
                                        modifier = Modifier.size(15.dp),
                                    )
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text(if (isThisReplaying) "Stop" else "Replay")
                                }
                                OutlinedButton(
                                    onClick = {
                                        pendingExportSessionId = session.sessionId
                                        exportSessionLauncher.launch("${session.sessionId}.zip")
                                    },
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                                    modifier = Modifier.heightIn(min = 36.dp),
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.Download,
                                        contentDescription = null,
                                        modifier = Modifier.size(15.dp),
                                    )
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text("Export .zip")
                                }
                                Spacer(modifier = Modifier.weight(1f))
                                IconButton(
                                    onClick = { onDeleteSavedSession(session.sessionId) },
                                    modifier = Modifier.size(36.dp),
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.DeleteOutline,
                                        contentDescription = "Delete session",
                                        tint = palette.dimInk,
                                        modifier = Modifier.size(18.dp),
                                    )
                                }
                            }
                        }
                    }
                    if (recordedSessions.size > 1) {
                        item(key = "saved_sessions_clear_all") {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 16.dp, vertical = 2.dp),
                                horizontalArrangement = Arrangement.End,
                            ) {
                                TextButton(onClick = onDeleteAllSavedSessions) {
                                    Text("Clear all saved sessions", color = palette.bargeIn)
                                }
                            }
                        }
                    }
                }
            }

            item(key = "pref_motion") {
                SwitchPreferenceRow(
                    title = "Phone motion compass",
                    summary = if (hasMotionSensor) {
                        "Rotate speaker directions smoothly as you turn"
                    } else {
                        "No orientation sensor on this device"
                    },
                    checked = settings.motionTrackingEnabled && hasMotionSensor,
                    enabled = hasMotionSensor,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(motionTrackingEnabled = on) } },
                )
            }

            item(key = "pref_bt_policy") {
                PreferenceRow(
                    title = "Bluetooth routing",
                    summary = settings.bluetoothPolicy.label,
                    onClick = { activeDialog = SettingsPickerDialog.BT_POLICY },
                )
            }

            item(key = "div_jabra") { SectionDivider() }

            item(key = "sec_jabra") {
                SettingsCategoryHeader("Jabra Earbuds")
            }

            item(key = "pref_jabra_controls") {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 6.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    val statusColor = when {
                        jabraStatus.busy -> palette.translating
                        jabraStatus.connected -> palette.speaking
                        jabraStatus.lastError != null -> palette.bargeIn
                        else -> palette.dimInk
                    }
                    val statusText = when {
                        jabraStatus.busy -> "Talking to ${jabraStatus.deviceName ?: "Jabra"}…"
                        jabraStatus.connected -> buildString {
                            append(jabraStatus.deviceName ?: "Jabra")
                            append(" · ${jabraStatus.mode.label}")
                            jabraStatus.firmware?.let { append(" · fw $it") }
                            if (jabraStatus.autoPausedForTranslation) append(" (auto-paused)")
                        }
                        jabraStatus.lastError != null -> "${jabraStatus.deviceName ?: "Jabra"}: ${jabraStatus.lastError}"
                        jabraStatus.detected -> "${jabraStatus.deviceName ?: "Jabra"} bonded · tap refresh"
                        else -> "Direct RFCOMM control (no Jabra app required)"
                    }
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .testTag("jabra_status_chip"),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Box(modifier = Modifier.size(7.dp).clip(CircleShape).background(statusColor))
                        Text(
                            text = statusText,
                            style = MaterialTheme.typography.bodySmall,
                            color = statusColor,
                            modifier = Modifier
                                .weight(1f)
                                .testTag("jabra_status_text"),
                        )
                        IconButton(
                            onClick = onRefreshJabra,
                            enabled = !jabraStatus.busy,
                            modifier = Modifier.testTag("jabra_refresh_btn"),
                        ) {
                            if (jabraStatus.busy) {
                                CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                            } else {
                                Icon(Icons.Rounded.Refresh, contentDescription = "Refresh Jabra")
                            }
                        }
                    }
                    SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                        JABRA_SELECTABLE_MODES.forEachIndexed { idx, mode ->
                            SegmentedButton(
                                selected = jabraStatus.connected && jabraStatus.mode == mode,
                                onClick = { onSetJabraSpatialMode(mode) },
                                enabled = !jabraStatus.busy,
                                shape = SegmentedButtonDefaults.itemShape(idx, JABRA_SELECTABLE_MODES.size),
                                modifier = Modifier.testTag("jabra_mode_${mode.name.lowercase()}"),
                            ) {
                                Text(
                                    text = if (mode == JabraSpatialMode.HEAD_TRACKING) "Head Track" else mode.label,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }
            }

            item(key = "pref_jabra_auto") {
                SwitchPreferenceRow(
                    title = "Auto-pause Jabra Dolby during translation",
                    summary = "Avoids double-spatialization and restores Head Tracking on pause",
                    checked = settings.autoManageJabraSpatial,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(autoManageJabraSpatial = on) } },
                )
            }

            item(key = "div_display") { SectionDivider() }

            item(key = "sec_display") {
                SettingsCategoryHeader("Display")
            }

            item(key = "pref_orig_words") {
                SwitchPreferenceRow(
                    title = "Show original text",
                    summary = "Display source transcript under each translation",
                    checked = settings.showOriginalWords,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(showOriginalWords = on) } },
                    modifier = Modifier.testTag("orig_words_toggle"),
                )
            }

            item(key = "pref_large_text") {
                SwitchPreferenceRow(
                    title = "Large text",
                    summary = "Increase transcript and compass caption size",
                    checked = settings.largeText,
                    onCheckedChange = { on -> onUpdateSettings { it.copy(largeText = on) } },
                    modifier = Modifier.testTag("large_text_toggle"),
                )
            }

            item(key = "pref_theme") {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        text = "Theme",
                        style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                        ThemePreference.entries.forEachIndexed { idx, pref ->
                            SegmentedButton(
                                selected = settings.themePreference == pref,
                                onClick = { onUpdateSettings { it.copy(themePreference = pref) } },
                                shape = SegmentedButtonDefaults.itemShape(idx, ThemePreference.entries.size),
                                modifier = Modifier.testTag(
                                    if (pref == ThemePreference.LIGHT_SLATE) "light_screen_toggle" else "theme_${pref.id}"
                                ),
                            ) {
                                Text(
                                    text = when (pref) {
                                        ThemePreference.DARK_OBSIDIAN -> "Dark"
                                        ThemePreference.LIGHT_SLATE -> "Light"
                                        ThemePreference.SYSTEM -> "System"
                                    },
                                    maxLines = 1,
                                )
                            }
                        }
                    }
                }
            }

            item(key = "div_advanced") { SectionDivider() }

            item(key = "sec_advanced") {
                SettingsCategoryHeader("Models & Advanced")
            }

            item(key = "pref_packs_header") {
                ExpandablePreferenceRow(
                    title = "Offline model packs",
                    summary = "$installedPackCount of ${modelPacks.size} installed · SHA-256 verified · zero GMS",
                    expanded = packsExpanded,
                    onClick = { packsExpanded = !packsExpanded },
                )
            }

            if (packsExpanded) {
                item(key = "pref_packs_builtin") {
                    BuiltInModelsStrip(
                        builtInModels = modelDownloadPlan.builtInModels,
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
                    )
                }
                if (storageStatus.availableMb > 0 || storageStatus.modelsUsedMb > 0) {
                    item(key = "pref_packs_storage") {
                        Text(
                            text = "${formatStorageMb(storageStatus.modelsUsedMb)} used by models · ${formatStorageMb(storageStatus.availableMb)} free on device",
                            style = MaterialTheme.typography.labelMedium,
                            color = palette.dimInk,
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 2.dp),
                        )
                    }
                }
                item(key = "pref_packs_url") {
                    OutlinedTextField(
                        value = settings.modelPackBaseUrl,
                        onValueChange = { url -> onUpdateSettings { it.copy(modelPackBaseUrl = url) } },
                        label = { Text("Pack Server Base URL") },
                        textStyle = MaterialTheme.typography.bodyMedium,
                        singleLine = true,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 6.dp),
                    )
                }
                items(modelPacks, key = { "pack_${it.id}" }) { pack ->
                    ModelPackRow(
                        pack = pack,
                        isRequiredForSettings = pack.id in requiredPackIds,
                        isRecommendedForSettings = pack.id in recommendedPackIds,
                        onDownload = { onDownloadPack(pack.id) },
                        onCancel = { onCancelSingleModelDownload(pack.id) },
                        onImport = {
                            pendingImportPackId = pack.id
                            importDocLauncher.launch(arrayOf("*/*"))
                        },
                        onDelete = { onDeletePack(pack.id) },
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
                    )
                }
            }

            item(key = "pref_tuning_header") {
                ExpandablePreferenceRow(
                    title = "Advanced tuning",
                    summary = "EOU, beam width (${settings.mtBeamWidth}), speech rate (${"%.2f".format(settings.speechRate)}×), ASR, AEC",
                    expanded = tuningExpanded,
                    onClick = { tuningExpanded = !tuningExpanded },
                    modifier = Modifier.testTag("tuning_accordion"),
                )
            }

            if (tuningExpanded) {
                item(key = "pref_tuning_body") {
                    Column(modifier = Modifier.fillMaxWidth()) {
                        PreferenceRow(
                            title = "Offline ASR model",
                            summary = settings.offlineAsrModel.label,
                            onClick = { activeDialog = SettingsPickerDialog.OFFLINE_ASR },
                        )
                        PreferenceRow(
                            title = "EOU eagerness",
                            summary = settings.eouEagerness.label,
                            onClick = { activeDialog = SettingsPickerDialog.EOU_EAGERNESS },
                        )
                        PreferenceRow(
                            title = "Barge-in sensitivity",
                            summary = settings.bargeInSensitivity.label,
                            onClick = { activeDialog = SettingsPickerDialog.BARGE_IN },
                        )
                        PreferenceRow(
                            title = "Online transport",
                            summary = settings.onlineTransport.label,
                            onClick = { activeDialog = SettingsPickerDialog.ONLINE_TRANSPORT },
                        )
                        SliderPreferenceRow(
                            label = "Silence timeout",
                            valueLabel = "${settings.silenceTimeoutMs} ms",
                            value = settings.silenceTimeoutMs.toFloat(),
                            range = 350f..1200f,
                            onChange = { v -> onUpdateSettings { it.copy(silenceTimeoutMs = v.roundToInt()) } },
                        )
                        SliderPreferenceRow(
                            label = "Hard-cap timeout",
                            valueLabel = "${settings.hardCapTimeoutMs} ms",
                            value = settings.hardCapTimeoutMs.toFloat(),
                            range = 800f..2500f,
                            onChange = { v -> onUpdateSettings { it.copy(hardCapTimeoutMs = v.roundToInt()) } },
                        )
                        SliderPreferenceRow(
                            label = "MT beam width",
                            valueLabel = "Beam ${settings.mtBeamWidth}",
                            value = settings.mtBeamWidth.toFloat(),
                            range = 1f..4f,
                            steps = 2,
                            onChange = { v -> onUpdateSettings { it.copy(mtBeamWidth = v.roundToInt()) } },
                        )
                        SliderPreferenceRow(
                            label = "Speech rate",
                            valueLabel = "%.2f×".format(settings.speechRate),
                            value = settings.speechRate,
                            range = 0.85f..1.35f,
                            onChange = { v ->
                                onUpdateSettings { it.copy(speechRate = (v * 20).roundToInt() / 20f) }
                            },
                        )
                        SwitchPreferenceRow(
                            title = "Post-VAD speech-only AGC",
                            summary = "Boost quiet far-field speech without silence hallucinations",
                            checked = settings.postVadAgcEnabled,
                            onCheckedChange = { on -> onUpdateSettings { it.copy(postVadAgcEnabled = on) } },
                        )
                        SwitchPreferenceRow(
                            title = "Hardware echo canceler",
                            summary = "Suppress earbud or speaker bleed",
                            checked = settings.hardwareAecEnabled,
                            onCheckedChange = { on -> onUpdateSettings { it.copy(hardwareAecEnabled = on) } },
                        )
                        SwitchPreferenceRow(
                            title = "Thermal guard",
                            summary = "Throttle on-device threads when the phone warms up",
                            checked = settings.thermalGuardEnabled,
                            onCheckedChange = { on -> onUpdateSettings { it.copy(thermalGuardEnabled = on) } },
                        )
                        OutlinedTextField(
                            value = settings.apiKey,
                            onValueChange = { k -> onUpdateSettings { it.copy(apiKey = k) } },
                            label = { Text("Server API key (optional)") },
                            textStyle = MaterialTheme.typography.bodyMedium,
                            singleLine = true,
                            visualTransformation = if (apiKeyVisible) VisualTransformation.None else PasswordVisualTransformation(),
                            trailingIcon = {
                                IconButton(onClick = { apiKeyVisible = !apiKeyVisible }) {
                                    Icon(
                                        imageVector = if (apiKeyVisible) Icons.Rounded.VisibilityOff else Icons.Rounded.Visibility,
                                        contentDescription = if (apiKeyVisible) "Hide API key" else "Show API key",
                                    )
                                }
                            },
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 16.dp, vertical = 8.dp),
                        )
                        PreferenceRow(
                            title = "Reset 12 o’clock north",
                            summary = "Align compass north to current phone direction",
                            onClick = onSetTwelveOClock,
                        )
                    }
                }
            }

            item(key = "pref_diag_header") {
                ExpandablePreferenceRow(
                    title = "Pipeline loopback tests",
                    summary = "Native ISA: ${hostCapabilities.isa}",
                    expanded = diagnosticsExpanded,
                    onClick = { diagnosticsExpanded = !diagnosticsExpanded },
                )
            }

            if (diagnosticsExpanded) {
                item(key = "pref_diag_body") {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            OutlinedButton(
                                onClick = { onRunFleursLoopback("de>en") },
                                enabled = !loopbackResult.running,
                                modifier = Modifier
                                    .weight(1f)
                                    .height(44.dp)
                                    .testTag("loopback_de_en_btn"),
                            ) {
                                Icon(Icons.Rounded.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("DE → EN")
                            }
                            OutlinedButton(
                                onClick = { onRunFleursLoopback("es>en") },
                                enabled = !loopbackResult.running,
                                modifier = Modifier
                                    .weight(1f)
                                    .height(44.dp)
                                    .testTag("loopback_es_en_btn"),
                            ) {
                                Icon(Icons.Rounded.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("ES → EN")
                            }
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            OutlinedButton(
                                onClick = { onRunFleursLoopback("es>de") },
                                enabled = !loopbackResult.running,
                                modifier = Modifier
                                    .weight(1f)
                                    .height(44.dp)
                                    .testTag("loopback_es_de_btn"),
                            ) {
                                Icon(Icons.Rounded.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("ES → DE")
                            }
                            OutlinedButton(
                                onClick = { onRunFleursLoopback("fr>en") },
                                enabled = !loopbackResult.running,
                                modifier = Modifier
                                    .weight(1f)
                                    .height(44.dp)
                                    .testTag("loopback_fr_en_btn"),
                            ) {
                                Icon(Icons.Rounded.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(modifier = Modifier.width(4.dp))
                                Text("FR → EN")
                            }
                        }
                        if (loopbackResult.running) {
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        } else if (loopbackResult.translatedText.isNotBlank() || loopbackResult.error != null) {
                            Text(
                                text = loopbackResult.error
                                    ?: "${loopbackResult.translatedText} (${loopbackResult.ttfaMs} ms)",
                                style = MaterialTheme.typography.bodySmall,
                                color = if (loopbackResult.error != null) palette.bargeIn else palette.speaking,
                            )
                        }
                    }
                }
            }

            item(key = "pref_send_feedback") {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 54.dp)
                        .clickable { showFeedbackDialog = true }
                        .padding(horizontal = 16.dp, vertical = 12.dp)
                        .testTag("settings_feedback_btn"),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Feedback,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.size(20.dp),
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = if (feedbackCount > 0) "Send feedback ($feedbackCount queued)" else "Send feedback",
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                        Text(
                            text = "Report wrong language, missing text, or audio issues for auto-improvement",
                            style = MaterialTheme.typography.bodySmall,
                            color = palette.dimInk,
                        )
                    }
                }
            }

            item(key = "pref_clear_all") {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 54.dp)
                        .clickable(onClick = onClearConversation)
                        .padding(horizontal = 16.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.DeleteOutline,
                        contentDescription = null,
                        tint = palette.bargeIn,
                        modifier = Modifier.size(20.dp),
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Clear conversation & speakers",
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                            color = palette.bargeIn,
                        )
                        Text(
                            text = "Remove history, speaker names, and voice profiles",
                            style = MaterialTheme.typography.bodySmall,
                            color = palette.dimInk,
                        )
                    }
                }
            }
        }

        val showFloatingPrompt = isScrolledPastReadiness &&
            !modelDownloadQueue.active &&
            modelDownloadPlan.requiredMissing.isNotEmpty() &&
            modelDownloadPlan.triggerReason.isNotBlank() &&
            modelDownloadPlan.triggerReason != initialTriggerReason &&
            modelDownloadPlan.triggerReason != dismissedTriggerReason

        androidx.compose.animation.AnimatedVisibility(
            visible = showFloatingPrompt,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(horizontal = 12.dp, vertical = 10.dp),
        ) {
            SettingsFloatingModelPrompt(
                plan = modelDownloadPlan,
                onDownloadAll = { onDownloadMissingModels(false) },
                onDismiss = { dismissedTriggerReason = modelDownloadPlan.triggerReason },
            )
        }
        }
    }

    if (showFeedbackDialog) {
        FeedbackReportDialog(
            attachedTurn = null,
            onDismiss = { showFeedbackDialog = false },
            onSubmit = { cat, note ->
                onSubmitFeedback(cat, note)
                showFeedbackDialog = false
            },
        )
    }

    when (activeDialog) {
        SettingsPickerDialog.TARGET_LANG -> {
            SingleChoiceListDialog(
                title = "My language",
                options = LanguageOption.SUPPORTED.map { "${it.displayName} (${it.nativeName})" },
                selectedIndex = LanguageOption.SUPPORTED.indexOfFirst { it.code == settings.targetLang }.coerceAtLeast(0),
                onSelect = { idx ->
                    val chosen = LanguageOption.SUPPORTED[idx]
                    onUpdateSettings { cur ->
                        val nextSrc = if (cur.sourceLang == chosen.code) "auto" else cur.sourceLang
                        val nextHeard = cur.heardLanguages.filter { it != chosen.code }
                        cur.copy(targetLang = chosen.code, sourceLang = nextSrc, heardLanguages = nextHeard)
                    }
                    activeDialog = null
                },
                onDismiss = { activeDialog = null },
            )
        }

        SettingsPickerDialog.INPUT_LANG -> {
            val candidates = listOf(LanguageOption.AUTO) + LanguageOption.SUPPORTED.filter { it.code != settings.targetLang }
            SingleChoiceListDialog(
                title = "Input language",
                options = candidates.map { opt ->
                    if (opt.code == "auto") "Auto-detect (all languages)" else "${opt.displayName} (${opt.nativeName})"
                },
                selectedIndex = candidates.indexOfFirst { it.code == settings.sourceLang }.coerceAtLeast(0),
                onSelect = { idx ->
                    val chosen = candidates[idx]
                    onUpdateSettings { cur ->
                        cur.copy(
                            sourceLang = chosen.code,
                            heardLanguages = if (chosen.code == "auto") emptyList() else listOf(chosen.code),
                        )
                    }
                    activeDialog = null
                },
                onDismiss = { activeDialog = null },
            )
        }

        SettingsPickerDialog.SPATIAL_POLICY -> {
            SingleChoiceListDialog(
                title = "Overlap mixing",
                options = SpatialMixPolicy.entries.map { it.label },
                selectedIndex = SpatialMixPolicy.entries.indexOf(settings.spatialMixPolicy),
                onSelect = { idx ->
                    onUpdateSettings { it.copy(spatialMixPolicy = SpatialMixPolicy.entries[idx]) }
                    activeDialog = null
                },
                onDismiss = { activeDialog = null },
            )
        }

        SettingsPickerDialog.BT_POLICY -> {
            SingleChoiceListDialog(
                title = "Bluetooth routing",
                options = BluetoothPolicyOption.entries.map { it.label },
                selectedIndex = BluetoothPolicyOption.entries.indexOf(settings.bluetoothPolicy),
                onSelect = { idx ->
                    onUpdateSettings { it.copy(bluetoothPolicy = BluetoothPolicyOption.entries[idx]) }
                    activeDialog = null
                },
                onDismiss = { activeDialog = null },
            )
        }

        SettingsPickerDialog.OFFLINE_ASR -> {
            SingleChoiceListDialog(
                title = "Offline ASR model",
                options = OfflineAsrModel.entries.map { "${it.label} (${it.ramMb} MB)" },
                selectedIndex = OfflineAsrModel.entries.indexOf(settings.offlineAsrModel),
                onSelect = { idx ->
                    onUpdateSettings { it.copy(offlineAsrModel = OfflineAsrModel.entries[idx]) }
                    activeDialog = null
                },
                onDismiss = { activeDialog = null },
            )
        }

        SettingsPickerDialog.EOU_EAGERNESS -> {
            SingleChoiceListDialog(
                title = "EOU eagerness",
                options = EouEagerness.entries.map { it.label },
                selectedIndex = EouEagerness.entries.indexOf(settings.eouEagerness),
                onSelect = { idx ->
                    onUpdateSettings { it.copy(eouEagerness = EouEagerness.entries[idx]) }
                    activeDialog = null
                },
                onDismiss = { activeDialog = null },
            )
        }

        SettingsPickerDialog.BARGE_IN -> {
            SingleChoiceListDialog(
                title = "Barge-in sensitivity",
                options = BargeInSensitivity.entries.map { it.label },
                selectedIndex = BargeInSensitivity.entries.indexOf(settings.bargeInSensitivity),
                onSelect = { idx ->
                    onUpdateSettings { it.copy(bargeInSensitivity = BargeInSensitivity.entries[idx]) }
                    activeDialog = null
                },
                onDismiss = { activeDialog = null },
            )
        }

        SettingsPickerDialog.ONLINE_TRANSPORT -> {
            SingleChoiceListDialog(
                title = "Online transport",
                options = OnlineTransport.entries.map { it.label },
                selectedIndex = OnlineTransport.entries.indexOf(settings.onlineTransport),
                onSelect = { idx ->
                    onUpdateSettings { it.copy(onlineTransport = OnlineTransport.entries[idx]) }
                    activeDialog = null
                },
                onDismiss = { activeDialog = null },
            )
        }

        null -> Unit
    }
}

@Composable
private fun SettingsCategoryHeader(text: String) {
    val palette = LocalAcousticPalette.current
    Text(
        text = text,
        style = MaterialTheme.typography.labelMedium.copy(
            fontWeight = FontWeight.SemiBold,
            fontSize = 13.sp,
        ),
        color = palette.listening,
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 16.dp, end = 16.dp, top = 16.dp, bottom = 4.dp),
    )
}

@Composable
private fun SectionDivider() {
    val palette = LocalAcousticPalette.current
    HorizontalDivider(
        thickness = 1.dp,
        color = palette.hairline,
        modifier = Modifier.padding(top = 6.dp),
    )
}

@Composable
private fun PreferenceRow(
    title: String,
    summary: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    Column(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp)
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.Center,
    ) {
        Text(
            text = title,
            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
            color = MaterialTheme.colorScheme.onSurface,
        )
        Text(
            text = summary,
            style = MaterialTheme.typography.bodySmall,
            color = palette.dimInk,
        )
    }
}

@Composable
private fun ExpandablePreferenceRow(
    title: String,
    summary: String,
    expanded: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    Row(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp)
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                color = MaterialTheme.colorScheme.onSurface,
            )
            Text(
                text = summary,
                style = MaterialTheme.typography.bodySmall,
                color = palette.dimInk,
            )
        }
        Icon(
            imageVector = if (expanded) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
            contentDescription = null,
            tint = palette.dimInk,
        )
    }
}

@Composable
private fun SwitchPreferenceRow(
    title: String,
    summary: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    enabled: Boolean = true,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    Row(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp)
            .clickable(enabled = enabled) { onCheckedChange(!checked) }
            .padding(horizontal = 16.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                color = if (enabled) MaterialTheme.colorScheme.onSurface else palette.dimInk,
            )
            Text(
                text = summary,
                style = MaterialTheme.typography.bodySmall,
                color = palette.dimInk,
            )
        }
        Switch(
            checked = checked,
            enabled = enabled,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = MaterialTheme.colorScheme.background,
                checkedTrackColor = palette.speaking,
                checkedBorderColor = palette.speaking,
                uncheckedThumbColor = palette.dimInk,
                uncheckedTrackColor = palette.raisedControl,
                uncheckedBorderColor = palette.ringLine,
            ),
        )
    }
}

@Composable
private fun SliderPreferenceRow(
    label: String,
    valueLabel: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    steps: Int = 0,
    onChange: (Float) -> Unit,
) {
    val palette = LocalAcousticPalette.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 4.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                color = MaterialTheme.colorScheme.onSurface,
            )
            Text(
                text = valueLabel,
                style = MaterialTheme.typography.labelMedium,
                color = palette.dimInk,
            )
        }
        val safeValue = if (value.isFinite()) value.coerceIn(range.start, range.endInclusive) else range.start
        Slider(
            value = safeValue,
            onValueChange = onChange,
            valueRange = range,
            steps = steps,
        )
    }
}

@Composable
private fun SingleChoiceListDialog(
    title: String,
    options: List<String>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit,
    onDismiss: () -> Unit,
) {
    val palette = LocalAcousticPalette.current
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = palette.radarCard,
        title = {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium,
                color = MaterialTheme.colorScheme.onSurface,
            )
        },
        text = {
            LazyColumn(modifier = Modifier.heightIn(max = 360.dp)) {
                items(options.indices.toList()) { idx ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 48.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .clickable { onSelect(idx) }
                            .padding(horizontal = 4.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        RadioButton(
                            selected = idx == selectedIndex,
                            onClick = null,
                        )
                        Text(
                            text = options[idx],
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel")
            }
        },
    )
}

@Composable
private fun ModelPackRow(
    pack: ModelPackDescriptor,
    isRequiredForSettings: Boolean,
    isRecommendedForSettings: Boolean,
    onDownload: () -> Unit,
    onCancel: () -> Unit,
    onImport: () -> Unit,
    onDelete: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(palette.radarCard)
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Column(modifier = Modifier.weight(1f).padding(end = 8.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = pack.title,
                    style = MaterialTheme.typography.titleSmall,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                Text(
                    text = pack.subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = palette.dimInk,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier.padding(top = 2.dp),
                ) {
                    ModelStatusChip(
                        pack = pack,
                        isRequiredForSettings = isRequiredForSettings,
                        isRecommendedForSettings = isRecommendedForSettings,
                    )
                    Text(
                        text = buildString {
                            append(formatStorageMb(pack.diskMb))
                            append(" · ")
                            append("${pack.ramMb} MB RAM")
                            if (pack.fileCount > 1) append(" · ${pack.fileCount} files")
                        },
                        style = MaterialTheme.typography.labelSmall,
                        color = palette.dimInk,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
            when (pack.state) {
                ModelPackState.INSTALLED -> Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(
                        imageVector = Icons.Rounded.CheckCircle,
                        contentDescription = "Installed",
                        tint = palette.speaking,
                        modifier = Modifier.size(20.dp),
                    )
                    if (!pack.isBuiltIn) {
                        IconButton(onClick = onDelete, modifier = Modifier.size(44.dp)) {
                            Icon(Icons.Rounded.DeleteOutline, contentDescription = "Delete pack")
                        }
                    }
                }
                ModelPackState.QUEUED, ModelPackState.DOWNLOADING -> Row(verticalAlignment = Alignment.CenterVertically) {
                    CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp)
                    IconButton(onClick = onCancel, modifier = Modifier.size(40.dp)) {
                        Icon(Icons.Rounded.Close, contentDescription = "Cancel download", modifier = Modifier.size(18.dp))
                    }
                }
                ModelPackState.VERIFYING, ModelPackState.EXTRACTING -> {
                    CircularProgressIndicator(modifier = Modifier.size(22.dp), strokeWidth = 2.dp)
                }
                ModelPackState.FAILED, ModelPackState.CHECKSUM_MISMATCH -> Row {
                    IconButton(onClick = onImport, modifier = Modifier.size(44.dp)) {
                        Icon(Icons.Rounded.FolderOpen, contentDescription = "Import from file")
                    }
                    IconButton(onClick = onDownload, modifier = Modifier.size(44.dp)) {
                        Icon(Icons.Rounded.Refresh, contentDescription = "Retry download", tint = palette.bargeIn)
                    }
                }
                else -> Row {
                    IconButton(onClick = onImport, modifier = Modifier.size(44.dp)) {
                        Icon(Icons.Rounded.FolderOpen, contentDescription = "Import from file")
                    }
                    IconButton(onClick = onDownload, modifier = Modifier.size(44.dp)) {
                        Icon(Icons.Rounded.Download, contentDescription = "Download pack")
                    }
                }
            }
        }
        if (pack.state == ModelPackState.DOWNLOADING || pack.state == ModelPackState.VERIFYING || pack.state == ModelPackState.EXTRACTING) {
            LinearProgressIndicator(
                progress = { pack.progress.let { if (it.isFinite()) it.coerceIn(0f, 1f) else 0f } },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(5.dp)
                    .clip(RoundedCornerShape(3.dp)),
                color = palette.listening,
                trackColor = palette.raisedControl,
            )
            if (pack.totalBytes > 0L) {
                Text(
                    text = "${formatByteCount(pack.downloadedBytes)} / ${formatByteCount(pack.totalBytes)}",
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.dimInk,
                )
            }
        }
        val err = pack.errorMessage
        if (!err.isNullOrBlank() && (pack.state == ModelPackState.FAILED || pack.state == ModelPackState.CHECKSUM_MISMATCH)) {
            Text(
                text = err,
                style = MaterialTheme.typography.bodySmall,
                color = palette.bargeIn,
            )
        }
    }
}
