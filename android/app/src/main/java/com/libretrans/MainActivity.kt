package com.libretrans

import android.Manifest
import android.app.PictureInPictureParams
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.os.Build
import android.os.Bundle
import android.util.Rational
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.SnackbarResult
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.libretrans.domain.ThemePreference
import com.libretrans.ui.LibreTransViewModel
import com.libretrans.ui.screens.LiveInterpreterScreen
import com.libretrans.ui.screens.SettingsScreen
import com.libretrans.ui.theme.LibreTransTheme
import kotlinx.coroutines.flow.collectLatest

class MainActivity : ComponentActivity() {
    private val viewModel: LibreTransViewModel by viewModels()
    private val isInPipState = mutableStateOf(false)
    private val hasMicPermissionState = mutableStateOf(false)

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) {
        hasMicPermissionState.value = checkMicPermission()
    }

    @OptIn(ExperimentalComposeUiApi::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        hasMicPermissionState.value = checkMicPermission()

        setContent {
            val settings by viewModel.settings.collectAsStateWithLifecycle()
            val settingsLoaded by viewModel.settingsLoaded.collectAsStateWithLifecycle()
            val offlinePairs by viewModel.availableOfflinePairsFlow.collectAsStateWithLifecycle()
            val acousticState by viewModel.acousticState.collectAsStateWithLifecycle()
            val isListening by viewModel.isListening.collectAsStateWithLifecycle()
            val turns by viewModel.turns.collectAsStateWithLifecycle()
            val speakers by viewModel.speakers.collectAsStateWithLifecycle()
            val mergePrompts by viewModel.mergePrompts.collectAsStateWithLifecycle()
            val playingPreviewSpeakerId by viewModel.playingPreviewSpeakerId.collectAsStateWithLifecycle()
            val voiceComparePreview by viewModel.voiceComparePreview.collectAsStateWithLifecycle()
            val jabraStatus by viewModel.jabraStatus.collectAsStateWithLifecycle()
            val focusedSpeakerId by viewModel.focusedSpeakerId.collectAsStateWithLifecycle()
            val liveUnstable by viewModel.liveUnstableAsr.collectAsStateWithLifecycle()
            val telemetry by viewModel.telemetry.collectAsStateWithLifecycle()
            val routeStatus by viewModel.routeStatus.collectAsStateWithLifecycle()
            val health by viewModel.connectionHealth.collectAsStateWithLifecycle()
            val loopback by viewModel.loopbackResult.collectAsStateWithLifecycle()
            val packs by viewModel.modelPacks.collectAsStateWithLifecycle()
            val modelDownloadPlan by viewModel.modelDownloadPlan.collectAsStateWithLifecycle()
            val modelDownloadQueue by viewModel.modelDownloadQueue.collectAsStateWithLifecycle()
            val storageStatus by viewModel.storageStatus.collectAsStateWithLifecycle()
            val offlineSwitchPromptPlan by viewModel.offlineSwitchPromptPlan.collectAsStateWithLifecycle()
            val modelWarmupState by viewModel.modelWarmupState.collectAsStateWithLifecycle()
            val recordedSessions by viewModel.recordedSessions.collectAsStateWithLifecycle()
            val sessionReplayProgress by viewModel.sessionReplayProgress.collectAsStateWithLifecycle()
            val feedbackCount by viewModel.feedbackCount.collectAsStateWithLifecycle()
            val isInPip by isInPipState
            val hasMic by hasMicPermissionState

            var showSettings by rememberSaveable { mutableStateOf(false) }
            var resumeListeningAfterSettings by rememberSaveable { mutableStateOf(false) }
            var hasAutoStarted by rememberSaveable { mutableStateOf(false) }
            val snackbarHostState = remember { SnackbarHostState() }

            LaunchedEffect(Unit) {
                if (!hasMic) {
                    requestRequiredPermissions()
                }
            }

            LaunchedEffect(hasMic, showSettings, settingsLoaded) {
                if (settingsLoaded && hasMic && !hasAutoStarted && !showSettings) {
                    hasAutoStarted = true
                    if (!isListening) {
                        viewModel.startListening()
                    }
                }
            }

            LaunchedEffect(isListening) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    runCatching {
                        setPictureInPictureParams(
                            PictureInPictureParams.Builder()
                                .setAspectRatio(Rational(16, 9))
                                .setAutoEnterEnabled(isListening)
                                .build(),
                        )
                    }
                }
            }

            LaunchedEffect(Unit) {
                viewModel.snackbarEvents.collectLatest { notice ->
                    snackbarHostState.currentSnackbarData?.dismiss()
                    val result = snackbarHostState.showSnackbar(
                        message = notice.message,
                        actionLabel = notice.actionLabel,
                        duration = if (notice.actionLabel != null) SnackbarDuration.Long else SnackbarDuration.Short,
                    )
                    if (result == SnackbarResult.ActionPerformed) {
                        notice.onAction?.invoke()
                    }
                }
            }

            val isDark = when (settings.themePreference) {
                ThemePreference.DARK_OBSIDIAN -> true
                ThemePreference.LIGHT_SLATE -> false
                ThemePreference.SYSTEM -> isSystemInDarkTheme()
            }

            LaunchedEffect(isDark) {
                val transparent = android.graphics.Color.TRANSPARENT
                val barStyle = if (isDark) {
                    SystemBarStyle.dark(transparent)
                } else {
                    SystemBarStyle.light(transparent, transparent)
                }
                enableEdgeToEdge(
                    statusBarStyle = barStyle,
                    navigationBarStyle = barStyle,
                )
            }

            LibreTransTheme(preference = settings.themePreference) {
                Scaffold(
                    modifier = Modifier.semantics { testTagsAsResourceId = true },
                    snackbarHost = {
                        SnackbarHost(
                            hostState = snackbarHostState,
                            modifier = Modifier.navigationBarsPadding(),
                        )
                    },
                    contentWindowInsets = WindowInsets(0, 0, 0, 0),
                ) { _ ->
                    Box(modifier = Modifier.fillMaxSize()) {
                        if (showSettings && !isInPip) {
                            SettingsScreen(
                                settings = settings,
                                availableOfflinePairs = offlinePairs,
                                connectionHealth = health,
                                loopbackResult = loopback,
                                modelPacks = packs,
                                hostCapabilities = viewModel.hostCapabilities,
                                hasMotionSensor = viewModel.hasMotionSensor,
                                jabraStatus = jabraStatus,
                                onBack = {
                                    showSettings = false
                                    if (resumeListeningAfterSettings && hasMic) {
                                        viewModel.startListening()
                                    }
                                    resumeListeningAfterSettings = false
                                },
                                onSwitchMode = viewModel::switchModeInstant,
                                onApplyPreset = viewModel::applyPreset,
                                onUpdateSettings = viewModel::updateSettings,
                                onTestConnection = viewModel::testServerConnection,
                                onRunFleursLoopback = viewModel::runFleursLoopback,
                                onDownloadPack = viewModel::downloadModelPack,
                                onImportPackFromDownloads = viewModel::importModelPack,
                                onDeletePack = viewModel::deleteModelPack,
                                onSetTwelveOClock = viewModel::setTwelveOClock,
                                onRefreshJabra = viewModel::refreshJabraStatus,
                                onSetJabraSpatialMode = viewModel::setJabraSpatialMode,
                                onClearConversation = viewModel::clearConversation,
                                feedbackCount = feedbackCount,
                                onSubmitFeedback = { cat, note -> viewModel.submitFeedback(cat, note, null) },
                                modelDownloadPlan = modelDownloadPlan,
                                modelDownloadQueue = modelDownloadQueue,
                                modelWarmupState = modelWarmupState,
                                onWarmUpModels = viewModel::warmUpModels,
                                storageStatus = storageStatus,
                                onDownloadMissingModels = viewModel::downloadMissingModels,
                                onDownloadPacks = viewModel::downloadModelPacks,
                                onCancelModelDownloads = viewModel::cancelModelDownloads,
                                onCancelSingleModelDownload = viewModel::cancelSingleModelDownload,
                                onRetryFailedModelDownloads = viewModel::retryFailedModelDownloads,
                                recordedSessions = recordedSessions,
                                sessionReplayProgress = sessionReplayProgress,
                                onReplaySavedSession = { sessionId ->
                                    showSettings = false
                                    resumeListeningAfterSettings = false
                                    viewModel.replaySavedSession(sessionId)
                                },
                                onCancelSessionReplay = viewModel::cancelSessionReplay,
                                onExportSavedSession = viewModel::exportSavedSessionToFile,
                                onDeleteSavedSession = viewModel::deleteSavedSession,
                                onDeleteAllSavedSessions = viewModel::deleteAllSavedSessions,
                            )
                        } else {
                            LiveInterpreterScreen(
                                settings = settings,
                                acousticState = acousticState,
                                isListening = isListening,
                                isInPipMode = isInPip,
                                turns = turns,
                                speakers = speakers,
                                mergePrompts = mergePrompts,
                                playingPreviewSpeakerId = playingPreviewSpeakerId,
                                voiceComparePreview = voiceComparePreview,
                                headingDegFlow = viewModel.headingDeg,
                                focusedSpeakerId = focusedSpeakerId,
                                liveUnstableAsr = liveUnstable,
                                telemetry = telemetry,
                                routeStatus = routeStatus,
                                jabraStatus = jabraStatus,
                                rmsLevelFlow = viewModel.rmsLevel,
                                offlineSwitchPromptPlan = offlineSwitchPromptPlan,
                                modelDownloadQueue = modelDownloadQueue,
                                modelWarmupState = modelWarmupState,
                                storageStatus = storageStatus,
                                onDownloadMissingModels = viewModel::downloadMissingModels,
                                onCancelModelDownloads = viewModel::cancelModelDownloads,
                                onRetryFailedModelDownloads = viewModel::retryFailedModelDownloads,
                                onDismissOfflineSwitchPrompt = viewModel::dismissOfflineSwitchPrompt,
                                hasMicPermission = hasMic,
                                onRequestPermissions = ::requestRequiredPermissions,
                                onToggleListening = viewModel::toggleListening,
                                onSwitchMode = viewModel::switchModeInstant,
                                onClearConversation = viewModel::clearConversation,
                                onReplayTurnFromWord = viewModel::replayTurnFromWord,
                                onRenameSpeaker = viewModel::renameSpeaker,
                                onForgetSpeaker = viewModel::forgetSpeaker,
                                onPlaySpeakerVoiceSample = viewModel::playSpeakerVoiceSample,
                                onCompareMergeVoices = viewModel::playMergeVoiceComparison,
                                onStopReplayPreview = viewModel::stopReplayPreview,
                                onMergeSpeakersManual = viewModel::mergeSpeakersManual,
                                onReassignTurnToSpeaker = viewModel::reassignTurnToSpeaker,
                                onSplitTurnToNewSpeaker = viewModel::splitTurnToNewSpeaker,
                                onResolveMergePrompt = viewModel::resolveMergePrompt,
                                onSkipMergePrompt = viewModel::skipMergePrompt,
                                onClearAllMergePrompts = viewModel::clearAllMergePrompts,
                                onDismissMergePromptsForSession = viewModel::dismissMergePromptsForSession,
                                sessionReplayProgress = sessionReplayProgress,
                                onCancelSessionReplay = viewModel::cancelSessionReplay,
                                onToggleFocusSpeaker = viewModel::toggleFocusSpeaker,
                                onSetTwelveOClock = viewModel::setTwelveOClock,
                                onSubmitFeedback = viewModel::submitFeedback,
                                onOpenSettings = {
                                    resumeListeningAfterSettings = isListening
                                    if (isListening) {
                                        viewModel.stopListening()
                                    }
                                    showSettings = true
                                },
                            )
                        }
                    }
                }
            }
        }
    }

    override fun onStart() {
        super.onStart()
        viewModel.onForegroundChanged(true)
    }

    override fun onResume() {
        super.onResume()
        hasMicPermissionState.value = checkMicPermission()
    }

    override fun onUserLeaveHint() {
        super.onUserLeaveHint()
        if (Build.VERSION.SDK_INT in Build.VERSION_CODES.O until Build.VERSION_CODES.S &&
            viewModel.isListening.value
        ) {
            runCatching {
                enterPictureInPictureMode(
                    PictureInPictureParams.Builder()
                        .setAspectRatio(Rational(16, 9))
                        .build(),
                )
            }
        }
    }

    override fun onStop() {
        viewModel.onForegroundChanged(false)
        super.onStop()
    }

    override fun onPictureInPictureModeChanged(
        isInPictureInPictureMode: Boolean,
        newConfig: Configuration,
    ) {
        super.onPictureInPictureModeChanged(isInPictureInPictureMode, newConfig)
        isInPipState.value = isInPictureInPictureMode
    }

    private fun checkMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED

    private fun requestRequiredPermissions() {
        val perms = mutableListOf(Manifest.permission.RECORD_AUDIO)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            perms.add(Manifest.permission.BLUETOOTH_CONNECT)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            perms.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        permissionLauncher.launch(perms.toTypedArray())
    }
}
