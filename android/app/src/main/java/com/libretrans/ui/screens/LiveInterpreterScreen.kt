package com.libretrans.ui.screens

import android.provider.Settings
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.CallMerge
import androidx.compose.material.icons.automirrored.rounded.CallSplit
import androidx.compose.material.icons.automirrored.rounded.VolumeOff
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.CenterFocusStrong
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.Feedback
import androidx.compose.material.icons.rounded.GraphicEq
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.MicOff
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PersonRemove
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Schedule
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.flowWithLifecycle
import com.libretrans.data.FeedbackCategory
import com.libretrans.domain.AcousticState
import com.libretrans.domain.BluetoothRouteStatus
import com.libretrans.domain.ClockDirection
import com.libretrans.domain.ConversationTurn
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.JabraHeadsetStatus
import com.libretrans.domain.LanguageOption
import com.libretrans.domain.ModelDownloadPlan
import com.libretrans.domain.ModelDownloadQueueState
import com.libretrans.domain.ModelWarmupState
import com.libretrans.domain.PipelineTelemetry
import com.libretrans.domain.RuntimeMode
import com.libretrans.domain.SessionReplayProgress
import com.libretrans.domain.SpeakerMergePrompt
import com.libretrans.domain.SpeakerProfile
import com.libretrans.domain.StorageStatus
import com.libretrans.domain.TurnStage
import com.libretrans.domain.VoiceComparePreviewState
import com.libretrans.ui.components.AudioLockedTranslationText
import com.libretrans.ui.components.BigClockRadar
import com.libretrans.ui.components.LiveOfflineModelsBanner
import com.libretrans.ui.components.ModelWarmupStrip
import com.libretrans.ui.components.UnstableSourceText
import com.libretrans.ui.theme.LocalAcousticPalette
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sin

private val ZERO_LIVE_FLOAT_FLOW: StateFlow<Float> = MutableStateFlow(0f)
private val REDUCED_PLAYING_BAR_FRACS = floatArrayOf(0.55f, 0.95f, 0.7f)

private fun formatTurnTimestamp(timestampMs: Long): String {
    if (timestampMs <= 0L) return ""
    val fmt = SimpleDateFormat("HH:mm", Locale.getDefault())
    return fmt.format(Date(timestampMs))
}

private fun Modifier.reverseLazyVerticalScrollbar(
    state: LazyListState,
    thumbColor: Color,
    trackColor: Color,
): Modifier = composed {
    val canScroll by remember(state) {
        derivedStateOf { state.canScrollForward || state.canScrollBackward }
    }
    val targetAlpha = when {
        !canScroll -> 0f
        state.isScrollInProgress -> 0.9f
        else -> 0.36f
    }
    val alpha by animateFloatAsState(
        targetValue = targetAlpha,
        animationSpec = tween(durationMillis = if (state.isScrollInProgress) 100 else 450),
        label = "scrollbarAlpha",
    )

    drawWithContent {
        drawContent()
        if (alpha <= 0.01f) return@drawWithContent
        val info = state.layoutInfo
        val totalItems = info.totalItemsCount
        val visibleItems = info.visibleItemsInfo
        if (totalItems <= 0 || visibleItems.isEmpty()) return@drawWithContent

        val barWidth = 3.dp.toPx()
        val endPad = 3.dp.toPx()
        val vPad = 6.dp.toPx()
        val trackHeight = (size.height - vPad * 2f).coerceAtLeast(1f)
        val x = size.width - barWidth - endPad

        val visibleCount = visibleItems.size.toFloat()
        val avgItemSize = visibleItems.map { it.size }.average().toFloat().coerceAtLeast(1f)
        val fractionalIndex = state.firstVisibleItemIndex.toFloat() +
            (state.firstVisibleItemScrollOffset.toFloat() / avgItemSize).coerceIn(0f, 1f)
        val maxScrollItems = (totalItems.toFloat() - visibleCount).coerceAtLeast(0.5f)
        // reverseLayout = true: index 0 is at the bottom (newest), higher indices scroll upward toward oldest.
        val distanceFromBottomFrac = (fractionalIndex / maxScrollItems).coerceIn(0f, 1f)
        val thumbFraction = (visibleCount / totalItems.toFloat()).coerceIn(0.10f, 0.85f)
        val thumbHeight = (trackHeight * thumbFraction).coerceAtLeast(24.dp.toPx()).coerceAtMost(trackHeight)
        val travel = (trackHeight - thumbHeight).coerceAtLeast(0f)
        val thumbTop = vPad + travel * (1f - distanceFromBottomFrac)

        drawRoundRect(
            color = trackColor.copy(alpha = alpha * 0.35f),
            topLeft = Offset(x, vPad),
            size = Size(barWidth, trackHeight),
            cornerRadius = CornerRadius(barWidth / 2f, barWidth / 2f),
        )
        drawRoundRect(
            color = thumbColor.copy(alpha = alpha),
            topLeft = Offset(x, thumbTop),
            size = Size(barWidth, thumbHeight),
            cornerRadius = CornerRadius(barWidth / 2f, barWidth / 2f),
        )
    }
}

@Composable
fun LiveInterpreterScreen(
    settings: InterpreterSettings,
    acousticState: AcousticState,
    isListening: Boolean,
    isInPipMode: Boolean,
    turns: List<ConversationTurn>,
    speakers: Map<Int, SpeakerProfile>,
    mergePrompts: List<SpeakerMergePrompt>,
    headingDegFlow: StateFlow<Float>,
    focusedSpeakerId: Int?,
    liveUnstableAsr: String,
    routeStatus: BluetoothRouteStatus,
    hasMicPermission: Boolean,
    onRequestPermissions: () -> Unit,
    onToggleListening: () -> Unit,
    onSwitchMode: (RuntimeMode) -> Unit,
    onClearConversation: () -> Unit,
    onReplayTurnFromWord: (String, Int) -> Unit,
    onRenameSpeaker: (Int, String) -> Unit,
    onForgetSpeaker: (Int) -> Unit = {},
    onPlaySpeakerVoiceSample: (Int) -> Unit = {},
    onCompareMergeVoices: (Int, Int) -> Unit = { _, _ -> },
    onStopReplayPreview: () -> Unit = {},
    onMergeSpeakersManual: (Int, Int) -> Unit = { _, _ -> },
    onReassignTurnToSpeaker: (String, Int) -> Unit = { _, _ -> },
    onSplitTurnToNewSpeaker: (String) -> Unit = {},
    onResolveMergePrompt: (Int, Int, Boolean) -> Unit,
    onSkipMergePrompt: (Int, Int) -> Unit = { _, _ -> },
    onClearAllMergePrompts: () -> Unit = {},
    onDismissMergePromptsForSession: () -> Unit = {},
    sessionReplayProgress: SessionReplayProgress = SessionReplayProgress(),
    onCancelSessionReplay: () -> Unit = {},
    onToggleFocusSpeaker: (Int) -> Unit,
    onSetTwelveOClock: () -> Unit,
    onSubmitFeedback: (FeedbackCategory, String, String?) -> Unit = { _, _, _ -> },
    onOpenSettings: () -> Unit,
    modifier: Modifier = Modifier,
    playingPreviewSpeakerId: Int? = null,
    voiceComparePreview: VoiceComparePreviewState? = null,
    telemetry: PipelineTelemetry = PipelineTelemetry(),
    jabraStatus: JabraHeadsetStatus = JabraHeadsetStatus(),
    rmsLevelFlow: StateFlow<Float> = ZERO_LIVE_FLOAT_FLOW,
    offlineSwitchPromptPlan: ModelDownloadPlan? = null,
    modelDownloadQueue: ModelDownloadQueueState = ModelDownloadQueueState(),
    modelWarmupState: ModelWarmupState = ModelWarmupState(),
    storageStatus: StorageStatus = StorageStatus(),
    onDownloadMissingModels: (Boolean) -> Unit = {},
    onCancelModelDownloads: () -> Unit = {},
    onRetryFailedModelDownloads: () -> Unit = {},
    onDismissOfflineSwitchPrompt: () -> Unit = {},
) {
    val spotlightTurn = remember(turns, speakers) {
        turns.lastOrNull { !it.isPasserBy && it.speakerId in speakers && it.translatedText.isNotBlank() && it.stage == TurnStage.PLAYING }
            ?: turns.lastOrNull { !it.isPasserBy && it.speakerId in speakers && it.translatedText.isNotBlank() }
    }

    if (isInPipMode) {
        FloatingCaptionsPipView(
            acousticState = acousticState,
            isListening = isListening,
            latestTurn = spotlightTurn ?: turns.lastOrNull(),
            speakers = speakers,
            highlightEnabled = settings.audioLockedWordHighlight,
            modifier = modifier,
        )
        return
    }

    val palette = LocalAcousticPalette.current
    val listState = rememberLazyListState()
    val coroutineScope = rememberCoroutineScope()
    var renamingSpeakerId by remember { mutableStateOf<Int?>(null) }
    var editingTurnId by remember { mutableStateOf<String?>(null) }
    var feedbackTurnId by remember { mutableStateOf<String?>(null) }
    var showFeedbackDialog by remember { mutableStateOf(false) }

    val reversedTurns = remember(turns) { turns.asReversed() }
    val showLanguageTag = settings.sourceLang == "auto" || settings.heardLanguages.size != 1
    val focusedSpeaker = focusedSpeakerId?.let { speakers[it] }

    val isScrolledUp by remember(listState) {
        derivedStateOf {
            listState.firstVisibleItemIndex > 0 || listState.firstVisibleItemScrollOffset > 80
        }
    }
    var pinnedToNewest by remember { mutableStateOf(true) }
    var programmaticScroll by remember { mutableStateOf(false) }
    LaunchedEffect(listState) {
        snapshotFlow {
            Triple(
                listState.isScrollInProgress,
                listState.firstVisibleItemIndex,
                listState.firstVisibleItemScrollOffset,
            )
        }.collect { (inProgress, firstIdx, firstOffset) ->
            if (firstIdx == 0 && firstOffset <= 40) {
                pinnedToNewest = true
            } else if (inProgress && !programmaticScroll && (firstIdx > 0 || firstOffset > 80)) {
                pinnedToNewest = false
            }
        }
    }
    LaunchedEffect(renamingSpeakerId, speakers) {
        val id = renamingSpeakerId
        if (id != null && speakers[id] == null) {
            renamingSpeakerId = null
            editingTurnId = null
            onStopReplayPreview()
        }
    }
    val latestTurnId = turns.lastOrNull()?.id
    val latestTurnTextLen = turns.lastOrNull()?.translatedText?.length ?: 0
    val hasLiveDraft = liveUnstableAsr.isNotBlank()
    LaunchedEffect(latestTurnId, latestTurnTextLen, hasLiveDraft, mergePrompts.size) {
        if (pinnedToNewest && (turns.isNotEmpty() || hasLiveDraft || mergePrompts.isNotEmpty())) {
            listState.scrollToItem(0)
        }
    }
    val hasHistory = turns.isNotEmpty() || mergePrompts.isNotEmpty()

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background)
            .statusBarsPadding()
            .navigationBarsPadding(),
    ) {
        LiveTopBar(
            runtimeMode = settings.runtimeMode,
            fallbackTriggered = telemetry.fallbackTriggered,
            isListening = isListening,
            acousticState = acousticState,
            rmsLevelFlow = rmsLevelFlow,
            onSwitchMode = onSwitchMode,
            onOpenSettings = onOpenSettings,
            onToggleListening = {
                if (!hasMicPermission) {
                    onRequestPermissions()
                } else {
                    onToggleListening()
                }
            },
        )

        if (focusedSpeaker != null) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp)
                    .padding(bottom = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                val spkColor = palette.colorForSpeaker(focusedSpeaker.id)
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(14.dp))
                        .background(spkColor.copy(alpha = 0.16f))
                        .border(1.dp, spkColor.copy(alpha = 0.45f), RoundedCornerShape(14.dp))
                        .clickable { onToggleFocusSpeaker(focusedSpeaker.id) }
                        .padding(horizontal = 10.dp, vertical = 4.dp)
                        .semantics { contentDescription = "Focusing ${focusedSpeaker.displayName()}. Tap to balance all voices." }
                        .testTag("live_focus_chip"),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    Box(modifier = Modifier.size(6.dp).clip(CircleShape).background(spkColor))
                    Text(
                        text = "Focus · ${focusedSpeaker.displayName()}",
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                        color = spkColor,
                        maxLines = 1,
                    )
                    Icon(imageVector = Icons.Rounded.Close, contentDescription = null, tint = spkColor, modifier = Modifier.size(13.dp))
                }
            }
        }

        HorizontalDivider(thickness = 1.dp, color = palette.hairline)

        AnimatedVisibility(visible = routeStatus.scoDowngradeDetected) {
            ScoWarningBanner(
                onOpenSettings = onOpenSettings,
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
            )
        }

        AnimatedVisibility(visible = !hasMicPermission) {
            PermissionInlineBanner(
                onRequestPermissions = onRequestPermissions,
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
            )
        }

        AnimatedVisibility(visible = sessionReplayProgress.active) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp, vertical = 6.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(palette.radarCard)
                    .border(1.dp, palette.listening.copy(alpha = 0.45f), RoundedCornerShape(12.dp))
                    .padding(horizontal = 12.dp, vertical = 8.dp)
                    .testTag("session_replay_banner"),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(
                    imageVector = Icons.Rounded.PlayArrow,
                    contentDescription = null,
                    tint = palette.listening,
                    modifier = Modifier.size(16.dp),
                )
                Text(
                    text = sessionReplayProgress.statusLabel.ifBlank {
                        "Replaying session (${sessionReplayProgress.currentTurn}/${sessionReplayProgress.totalTurns})…"
                    },
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                    modifier = Modifier.weight(1f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = "Stop",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = palette.bargeIn,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(onClick = onCancelSessionReplay)
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                        .testTag("stop_session_replay_btn"),
                )
            }
        }

        AnimatedVisibility(visible = modelWarmupState.visible && modelWarmupState.stages.isNotEmpty()) {
            ModelWarmupStrip(
                state = modelWarmupState,
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp),
            )
        }

        AnimatedVisibility(visible = offlineSwitchPromptPlan != null) {
            offlineSwitchPromptPlan?.let { missingPlan ->
                LiveOfflineModelsBanner(
                    plan = missingPlan,
                    queue = modelDownloadQueue,
                    storageStatus = storageStatus,
                    onDownloadAll = { onDownloadMissingModels(false) },
                    onCancelDownloads = onCancelModelDownloads,
                    onRetryFailed = onRetryFailedModelDownloads,
                    onSwitchToServer = { onSwitchMode(RuntimeMode.ONLINE_SPEACHES) },
                    onOpenSettings = onOpenSettings,
                    onDismiss = onDismissOfflineSwitchPrompt,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp),
                )
            }
        }

        BoxWithConstraints(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
        ) {
            val isLandscapeSplit = maxHeight < 480.dp && maxWidth >= 560.dp
            val logSection: @Composable (Modifier) -> Unit = { sectionMod ->
                Box(modifier = sectionMod) {
                    if (hasHistory || liveUnstableAsr.isNotBlank()) {
                        LazyColumn(
                            state = listState,
                            reverseLayout = true,
                            contentPadding = PaddingValues(
                                start = 16.dp,
                                end = 16.dp,
                                top = if (hasHistory) 42.dp else 6.dp,
                                bottom = 10.dp,
                            ),
                            modifier = Modifier
                                .fillMaxSize()
                                .reverseLazyVerticalScrollbar(
                                    state = listState,
                                    thumbColor = palette.dimInk,
                                    trackColor = palette.hairline,
                                )
                                .testTag("conversation_log"),
                        ) {
                            if (liveUnstableAsr.isNotBlank()) {
                                item(key = "live_draft") {
                                    Column(
                                        modifier = Modifier
                                            .animateItem(
                                                fadeInSpec = tween(160),
                                                placementSpec = spring(stiffness = Spring.StiffnessMediumLow),
                                            )
                                            .padding(vertical = 4.dp),
                                    ) {
                                        UnstableSourceText(
                                            committed = "",
                                            unstable = liveUnstableAsr,
                                            style = MaterialTheme.typography.bodySmall,
                                            color = palette.dimInk,
                                        )
                                        TurnStageIndicator(stage = TurnStage.LISTENING)
                                    }
                                }
                            }

                            val activePrompt = mergePrompts.lastOrNull()
                            if (activePrompt != null) {
                                item(key = "merge_active_${activePrompt.candidateSpeakerId}_${activePrompt.existingSpeakerId}") {
                                    val candSpk = speakers[activePrompt.candidateSpeakerId]
                                    val existSpk = speakers[activePrompt.existingSpeakerId]
                                    val candQuote = candSpk?.lastQuote?.takeIf { it.isNotBlank() }
                                        ?: turns.lastOrNull { !it.isPasserBy && it.speakerId == activePrompt.candidateSpeakerId }
                                            ?.let { it.translatedText.ifBlank { it.sourceCommitted } }
                                            .orEmpty()
                                    val existQuote = existSpk?.lastQuote?.takeIf { it.isNotBlank() }
                                        ?: turns.lastOrNull { !it.isPasserBy && it.speakerId == activePrompt.existingSpeakerId }
                                            ?.let { it.translatedText.ifBlank { it.sourceCommitted } }
                                            .orEmpty()
                                    val headingNow by headingDegFlow.collectAsStateWithLifecycle()
                                    SpeakerMatchCard(
                                        prompt = activePrompt,
                                        pendingCount = mergePrompts.size,
                                        candidateName = candSpk?.displayName() ?: "Speaker ${activePrompt.candidateSpeakerId + 1}",
                                        candidateColor = palette.colorForSpeaker(activePrompt.candidateSpeakerId),
                                        candidateDirection = ClockDirection.formatClockHours(candSpk?.azimuthDeg, candSpk?.altAzimuthDeg, headingNow),
                                        candidateQuote = candQuote,
                                        candidateHasSample = candSpk?.hasVoiceSample == true,
                                        candidateIsPlaying = playingPreviewSpeakerId == activePrompt.candidateSpeakerId,
                                        candidateWordExcerpt = candSpk?.sampleWordExcerpt.orEmpty(),
                                        existingName = existSpk?.displayName() ?: "Speaker ${activePrompt.existingSpeakerId + 1}",
                                        existingColor = palette.colorForSpeaker(activePrompt.existingSpeakerId),
                                        existingDirection = ClockDirection.formatClockHours(existSpk?.azimuthDeg, existSpk?.altAzimuthDeg, headingNow),
                                        existingQuote = existQuote,
                                        existingHasSample = existSpk?.hasVoiceSample == true,
                                        existingIsPlaying = playingPreviewSpeakerId == activePrompt.existingSpeakerId,
                                        existingWordExcerpt = existSpk?.sampleWordExcerpt.orEmpty(),
                                        activeCompareState = voiceComparePreview?.takeIf {
                                            it.matchesPair(activePrompt.candidateSpeakerId, activePrompt.existingSpeakerId)
                                        },
                                        onPlayCandidate = { onPlaySpeakerVoiceSample(activePrompt.candidateSpeakerId) },
                                        onPlayExisting = { onPlaySpeakerVoiceSample(activePrompt.existingSpeakerId) },
                                        onCompareBoth = {
                                            onCompareMergeVoices(activePrompt.candidateSpeakerId, activePrompt.existingSpeakerId)
                                        },
                                        onSamePerson = {
                                            onResolveMergePrompt(activePrompt.candidateSpeakerId, activePrompt.existingSpeakerId, true)
                                        },
                                        onDifferent = {
                                            onResolveMergePrompt(activePrompt.candidateSpeakerId, activePrompt.existingSpeakerId, false)
                                        },
                                        onSkip = {
                                            onSkipMergePrompt(activePrompt.candidateSpeakerId, activePrompt.existingSpeakerId)
                                        },
                                        onClearAll = onClearAllMergePrompts,
                                        onMuteForSession = onDismissMergePromptsForSession,
                                        modifier = Modifier.animateItem(
                                            fadeInSpec = tween(160),
                                            placementSpec = spring(stiffness = Spring.StiffnessMediumLow),
                                        ),
                                    )
                                }
                            }

                            itemsIndexed(reversedTurns, key = { _, it -> it.id }) { idx, turn ->
                                val speaker = speakers[turn.speakerId]
                                Column(
                                    modifier = Modifier.animateItem(
                                        fadeInSpec = tween(160),
                                        placementSpec = spring(stiffness = Spring.StiffnessMediumLow),
                                    ),
                                ) {
                                    if (idx > 0) {
                                        HorizontalDivider(
                                            thickness = 0.5.dp,
                                            color = palette.hairline.copy(alpha = 0.85f),
                                        )
                                    }
                                    RadarLogEntry(
                                        turn = turn,
                                        speakerDisplayName = if (turn.isPasserBy) {
                                            "Passer-by"
                                        } else {
                                            speaker?.displayName()
                                                ?: turn.speakerLabel.ifBlank { "Speaker ${turn.speakerId + 1}" }
                                        },
                                        headingDegFlow = headingDegFlow,
                                        showOriginalWords = settings.showOriginalWords,
                                        showLanguageName = showLanguageTag,
                                        largeText = settings.largeText,
                                        highlightEnabled = settings.audioLockedWordHighlight && settings.readAloud,
                                        onTapSpeakerName = {
                                            if (!turn.isPasserBy && turn.speakerId >= 0) {
                                                renamingSpeakerId = turn.speakerId
                                                editingTurnId = turn.id
                                            }
                                        },
                                        onTapWord = { wordIndex ->
                                            onReplayTurnFromWord(turn.id, wordIndex)
                                        },
                                    )
                                }
                            }
                        }
                    }

                    androidx.compose.animation.AnimatedVisibility(
                        visible = hasHistory,
                        enter = fadeIn(tween(150)),
                        exit = fadeOut(tween(150)),
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(top = 6.dp, end = 12.dp),
                    ) {
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerHigh.copy(alpha = 0.92f),
                            tonalElevation = 2.dp,
                            modifier = Modifier
                                .border(1.dp, palette.hairline, RoundedCornerShape(16.dp))
                                .clip(RoundedCornerShape(16.dp))
                                .clickable(onClick = onClearConversation)
                                .testTag("clear_history_btn"),
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 11.dp, vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.DeleteOutline,
                                    contentDescription = null,
                                    tint = palette.dimInk,
                                    modifier = Modifier.size(14.dp),
                                )
                                Text(
                                    text = "Clear",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                    color = palette.dimInk,
                                )
                            }
                        }
                    }

                    androidx.compose.animation.AnimatedVisibility(
                        visible = isScrolledUp && hasHistory,
                        enter = fadeIn(tween(150)) + slideInVertically(tween(150)) { it / 2 },
                        exit = fadeOut(tween(150)) + slideOutVertically(tween(150)) { it / 2 },
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .padding(bottom = 8.dp),
                    ) {
                        Surface(
                            shape = RoundedCornerShape(20.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.96f),
                            tonalElevation = 4.dp,
                            shadowElevation = 3.dp,
                            modifier = Modifier
                                .border(1.dp, palette.ringLine, RoundedCornerShape(20.dp))
                                .clip(RoundedCornerShape(20.dp))
                                .clickable {
                                    pinnedToNewest = true
                                    coroutineScope.launch {
                                        programmaticScroll = true
                                        try {
                                            listState.animateScrollToItem(0)
                                        } finally {
                                            programmaticScroll = false
                                        }
                                    }
                                }
                                .testTag("go_to_newest_btn"),
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.KeyboardArrowDown,
                                    contentDescription = null,
                                    tint = MaterialTheme.colorScheme.onSurface,
                                    modifier = Modifier.size(16.dp),
                                )
                                Text(
                                    text = "Go to newest",
                                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = MaterialTheme.colorScheme.onSurface,
                                )
                            }
                        }
                    }
                }
            }
            val radarSection: @Composable (Modifier) -> Unit = { radarMod ->
                BigClockRadar(
                    speakers = speakers,
                    spotlightTurn = spotlightTurn,
                    headingDegFlow = headingDegFlow,
                    isListening = isListening,
                    largeText = settings.largeText,
                    highlightEnabled = settings.audioLockedWordHighlight && settings.readAloud,
                    focusedSpeakerId = focusedSpeakerId,
                    onTapSpeaker = { spkId ->
                        renamingSpeakerId = spkId
                        editingTurnId = null
                    },
                    onLongPressSpeaker = onToggleFocusSpeaker,
                    onSetTwelveOClock = onSetTwelveOClock,
                    acousticState = acousticState,
                    rmsLevelFlow = rmsLevelFlow,
                    onTapSpotlight = { turnId ->
                        val offset = (if (liveUnstableAsr.isNotBlank()) 1 else 0) + (if (mergePrompts.isNotEmpty()) 1 else 0)
                        val idx = reversedTurns.indexOfFirst { it.id == turnId }
                        if (idx >= 0) {
                            coroutineScope.launch {
                                programmaticScroll = true
                                try {
                                    listState.animateScrollToItem(offset + idx)
                                } finally {
                                    programmaticScroll = false
                                }
                            }
                        }
                    },
                    modifier = radarMod,
                )
            }
            if (isLandscapeSplit) {
                Row(modifier = Modifier.fillMaxSize()) {
                    logSection(Modifier.weight(1f).fillMaxHeight())
                    radarSection(Modifier.weight(0.95f).fillMaxHeight())
                }
            } else {
                Column(modifier = Modifier.fillMaxSize()) {
                    logSection(Modifier.weight(1f).fillMaxWidth())
                    radarSection(Modifier.fillMaxWidth())
                }
            }
        }
    }

    val editingId = renamingSpeakerId
    if (editingId != null && speakers[editingId] != null) {
        val editingSpk = speakers[editingId]
        val currentName = editingSpk?.customName ?: ""
        val displayTitle = editingSpk?.displayName() ?: "Speaker ${editingId + 1}"
        val badgeText = editingSpk?.badgeText() ?: (editingId + 1).toString()
        val otherSpeakers = remember(speakers, editingId) {
            speakers.values.filter { it.id != editingId }.sortedByDescending { it.lastHeardMs }
        }
        val headingNow by headingDegFlow.collectAsStateWithLifecycle()
        val activeTurnId = editingTurnId?.takeIf { tid -> turns.any { it.id == tid } }
        SpeakerRenameDialog(
            editingSpeakerId = editingId,
            title = displayTitle,
            initialName = currentName,
            speakerColor = palette.colorForSpeaker(editingId),
            badgeText = badgeText,
            isFocused = focusedSpeakerId == editingId,
            hasVoiceSample = editingSpk?.hasVoiceSample == true,
            isVoicePreviewPlaying = playingPreviewSpeakerId == editingId,
            editingWordExcerpt = editingSpk?.sampleWordExcerpt.orEmpty(),
            voiceComparePreview = voiceComparePreview,
            otherSpeakers = otherSpeakers,
            headingDeg = headingNow,
            activeTurnId = activeTurnId,
            onPlayVoiceSample = { onPlaySpeakerVoiceSample(editingId) },
            onCompareWithSpeaker = { targetId -> onCompareMergeVoices(editingId, targetId) },
            onMergeInto = { targetId ->
                onMergeSpeakersManual(editingId, targetId)
                renamingSpeakerId = null
                editingTurnId = null
            },
            onReassignTurn = { targetId ->
                if (activeTurnId != null) {
                    onReassignTurnToSpeaker(activeTurnId, targetId)
                }
                renamingSpeakerId = null
                editingTurnId = null
            },
            onSplitTurn = {
                if (activeTurnId != null) {
                    onSplitTurnToNewSpeaker(activeTurnId)
                }
                renamingSpeakerId = null
                editingTurnId = null
            },
            onToggleFocus = { onToggleFocusSpeaker(editingId) },
            onReportIssue = {
                feedbackTurnId = activeTurnId
                renamingSpeakerId = null
                editingTurnId = null
                showFeedbackDialog = true
            },
            onForget = {
                onForgetSpeaker(editingId)
                renamingSpeakerId = null
                editingTurnId = null
            },
            onDismiss = {
                onStopReplayPreview()
                renamingSpeakerId = null
                editingTurnId = null
            },
            onSave = { newName ->
                onStopReplayPreview()
                onRenameSpeaker(editingId, newName)
                renamingSpeakerId = null
                editingTurnId = null
            },
        )
    }

    if (showFeedbackDialog) {
        val attachedTurn = feedbackTurnId?.let { tid -> turns.firstOrNull { it.id == tid } }
        FeedbackReportDialog(
            attachedTurn = attachedTurn,
            onDismiss = {
                showFeedbackDialog = false
                feedbackTurnId = null
            },
            onSubmit = { cat, note ->
                onSubmitFeedback(cat, note, feedbackTurnId)
                showFeedbackDialog = false
                feedbackTurnId = null
            },
        )
    }
}

@Composable
private fun rememberReducedMotion(): Boolean {
    val context = LocalContext.current
    return remember(context) {
        runCatching {
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f
        }.getOrDefault(false)
    }
}

@Composable
private fun LiveMicPulseDot(
    isListening: Boolean,
    dotColor: Color,
    rmsLevelFlow: StateFlow<Float>,
    modifier: Modifier = Modifier,
) {
    val reducedMotion = rememberReducedMotion()
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val animatedColor by animateColorAsState(
        targetValue = dotColor,
        animationSpec = tween(200),
        label = "micDotColor",
    )
    val energyAnim = remember { Animatable(0f) }
    LaunchedEffect(isListening, reducedMotion, rmsLevelFlow, lifecycle) {
        if (!isListening || reducedMotion) {
            energyAnim.snapTo(0f)
            return@LaunchedEffect
        }
        rmsLevelFlow.flowWithLifecycle(lifecycle, Lifecycle.State.STARTED).collectLatest { rms ->
            val safeRms = if (rms.isFinite()) rms.coerceIn(0f, 1f) else 0f
            val target = (safeRms * 7f).coerceIn(0f, 1f)
            energyAnim.animateTo(target, animationSpec = tween(80))
        }
    }
    Canvas(modifier = modifier.size(12.dp)) {
        val energy = energyAnim.value.let { if (it.isFinite()) it.coerceIn(0f, 1f) else 0f }
        val c = Offset(size.width / 2f, size.height / 2f)
        if (isListening) {
            drawCircle(
                color = animatedColor.copy(alpha = (0.22f + energy * 0.30f).coerceIn(0f, 1f)),
                radius = 3.2.dp.toPx() + energy * 2.8.dp.toPx(),
                center = c,
            )
            drawCircle(color = animatedColor, radius = 2.8.dp.toPx(), center = c)
        } else {
            drawCircle(
                color = animatedColor,
                radius = 2.8.dp.toPx(),
                center = c,
                style = Stroke(width = 1.4.dp.toPx()),
            )
        }
    }
}

@Composable
private fun LiveTopBar(
    runtimeMode: RuntimeMode,
    fallbackTriggered: Boolean,
    isListening: Boolean,
    acousticState: AcousticState,
    rmsLevelFlow: StateFlow<Float>,
    onSwitchMode: (RuntimeMode) -> Unit,
    onOpenSettings: () -> Unit,
    onToggleListening: () -> Unit,
) {
    val palette = LocalAcousticPalette.current
    val isOffline = runtimeMode == RuntimeMode.OFFLINE_SME2
    val activeDotColor = when {
        !isListening -> palette.idle
        fallbackTriggered -> palette.translating
        isOffline -> palette.speaking
        else -> palette.colorForState(acousticState)
    }

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 10.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        val pillShape = RoundedCornerShape(22.dp)
        Row(
            modifier = Modifier
                .weight(1f)
                .heightIn(min = 42.dp)
                .clip(pillShape)
                .background(palette.raisedControl)
                .border(1.dp, palette.hairline, pillShape)
                .padding(3.dp)
                .testTag("mode_toggle"),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            ModeSegment(
                label = "On-Device",
                selected = isOffline,
                isListening = isListening,
                dotColor = activeDotColor,
                rmsLevelFlow = rmsLevelFlow,
                onClick = { onSwitchMode(RuntimeMode.OFFLINE_SME2) },
                modifier = Modifier
                    .weight(1.22f)
                    .testTag("toggle_on_device"),
            )
            ModeSegment(
                label = "Server",
                selected = !isOffline,
                isListening = isListening,
                dotColor = activeDotColor,
                rmsLevelFlow = rmsLevelFlow,
                onClick = { onSwitchMode(RuntimeMode.ONLINE_SPEACHES) },
                modifier = Modifier
                    .weight(0.95f)
                    .testTag("toggle_server"),
            )
        }

        IconButton(
            onClick = onOpenSettings,
            modifier = Modifier
                .size(44.dp)
                .clip(CircleShape)
                .background(palette.raisedControl)
                .testTag("settings_btn"),
        ) {
            Icon(
                imageVector = Icons.Rounded.Settings,
                contentDescription = "Settings",
                tint = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.size(20.dp),
            )
        }

        val btnShape = RoundedCornerShape(22.dp)
        val btnBg = if (isListening) palette.raisedControl else MaterialTheme.colorScheme.onSurface
        val btnInk = if (isListening) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.background
        Row(
            modifier = Modifier
                .heightIn(min = 44.dp)
                .clip(btnShape)
                .background(btnBg)
                .then(if (isListening) Modifier.border(1.dp, palette.ringLine, btnShape) else Modifier)
                .clickable(onClick = onToggleListening)
                .semantics {
                    contentDescription = if (isListening) "Pause live translation" else "Start live translation"
                }
                .padding(horizontal = 12.dp, vertical = 10.dp)
                .testTag("orb_btn"),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Icon(
                imageVector = if (isListening) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                contentDescription = null,
                tint = btnInk,
                modifier = Modifier.size(18.dp),
            )
            Text(
                text = if (isListening) "Pause" else "Play",
                style = MaterialTheme.typography.labelLarge.copy(fontSize = 14.sp),
                color = btnInk,
                maxLines = 1,
            )
        }
    }
}

@Composable
private fun ModeSegment(
    label: String,
    selected: Boolean,
    isListening: Boolean,
    dotColor: Color,
    rmsLevelFlow: StateFlow<Float>,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val segBg by animateColorAsState(
        targetValue = if (selected) MaterialTheme.colorScheme.surfaceContainerHighest else Color.Transparent,
        animationSpec = tween(160),
        label = "modeSegBg",
    )
    val segInk = if (selected) MaterialTheme.colorScheme.onSurface else palette.dimInk
    Row(
        modifier = modifier
            .heightIn(min = 38.dp)
            .clip(RoundedCornerShape(19.dp))
            .background(segBg)
            .then(
                if (selected) Modifier.border(1.dp, palette.ringLine.copy(alpha = 0.7f), RoundedCornerShape(19.dp))
                else Modifier
            )
            .clickable(onClick = onClick)
            .padding(horizontal = 6.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        if (selected) {
            LiveMicPulseDot(
                isListening = isListening,
                dotColor = dotColor,
                rmsLevelFlow = rmsLevelFlow,
            )
            Spacer(modifier = Modifier.width(4.dp))
        }
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium.copy(
                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                fontSize = 12.5.sp,
            ),
            color = segInk,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
private fun TurnStageIndicator(
    stage: TurnStage,
    modifier: Modifier = Modifier,
) {
    if (stage == TurnStage.DONE || stage.label.isEmpty()) return
    val palette = LocalAcousticPalette.current
    val reducedMotion = rememberReducedMotion()
    val tint = when (stage) {
        TurnStage.LISTENING -> palette.listening
        TurnStage.TRANSLATING -> palette.translating
        TurnStage.WAITING_TURN -> palette.translating
        TurnStage.PLAYING -> palette.speaking
        TurnStage.DONE -> palette.dimInk
    }
    val phaseState: State<Float> = if (reducedMotion || stage == TurnStage.WAITING_TURN) {
        remember { mutableFloatStateOf(0.5f) }
    } else {
        val infinite = rememberInfiniteTransition(label = "stagePhase_${stage.name}")
        infinite.animateFloat(
            initialValue = 0f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 1100, easing = LinearEasing),
                repeatMode = RepeatMode.Restart,
            ),
            label = "stagePhaseVal",
        )
    }

    AnimatedContent(
        targetState = stage,
        transitionSpec = {
            if (reducedMotion) EnterTransition.None togetherWith ExitTransition.None
            else fadeIn(tween(140)) togetherWith fadeOut(tween(100))
        },
        modifier = modifier.testTag("turn_stage_badge"),
        label = "turnStageCrossfade",
    ) { activeStage ->
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
            modifier = Modifier.padding(top = 2.dp),
        ) {
            when (activeStage) {
                TurnStage.LISTENING -> {
                    Canvas(modifier = Modifier.size(9.dp)) {
                        val phase = phaseState.value
                        val pulse = if (reducedMotion) 0.6f else (0.5f + 0.5f * sin(phase * 2.0 * PI)).toFloat()
                        drawCircle(color = tint.copy(alpha = 0.25f + pulse * 0.25f), radius = 4.dp.toPx())
                        drawCircle(color = tint, radius = 2.2.dp.toPx())
                    }
                }
                TurnStage.TRANSLATING -> {
                    Canvas(modifier = Modifier.size(width = 14.dp, height = 7.dp)) {
                        val phase = phaseState.value
                        for (i in 0 until 3) {
                            val offset = (phase * 3f - i + 3f) % 3f
                            val a = if (reducedMotion) 0.7f else (0.3f + 0.7f * (1f - (offset / 1.5f).coerceIn(0f, 1f)))
                            drawCircle(
                                color = tint.copy(alpha = a),
                                radius = 1.6.dp.toPx(),
                                center = Offset(2.dp.toPx() + i * 5.dp.toPx(), size.height / 2f),
                            )
                        }
                    }
                }
                TurnStage.WAITING_TURN -> {
                    Icon(imageVector = Icons.Rounded.Schedule, contentDescription = null, tint = tint, modifier = Modifier.size(12.dp))
                }
                TurnStage.PLAYING -> {
                    Canvas(modifier = Modifier.size(width = 13.dp, height = 10.dp)) {
                        val phase = phaseState.value
                        val barW = 2.2.dp.toPx()
                        val gap = 2.2.dp.toPx()
                        for (i in 0 until 3) {
                            val hFrac = if (reducedMotion) {
                                REDUCED_PLAYING_BAR_FRACS[i]
                            } else {
                                (0.35f + 0.65f * abs(sin((phase * 2.0 + i * 0.65) * PI))).toFloat()
                            }
                            val barH = size.height * hFrac
                            drawLine(
                                color = tint,
                                start = Offset(barW / 2f + i * (barW + gap), size.height),
                                end = Offset(barW / 2f + i * (barW + gap), size.height - barH),
                                strokeWidth = barW,
                                cap = StrokeCap.Round,
                            )
                        }
                    }
                }
                TurnStage.DONE -> Unit
            }
            Text(text = activeStage.label, style = MaterialTheme.typography.labelSmall, color = tint)
        }
    }
}

@Composable
private fun TurnDirectionLabel(
    turn: ConversationTurn,
    headingDegFlow: StateFlow<Float>,
    langSuffix: String,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val directionLabel = if (turn.isPasserBy) {
        "not read aloud"
    } else if (turn.stage != TurnStage.DONE && turn.hasDirection) {
        val headingState = headingDegFlow.collectAsStateWithLifecycle()
        val liveLabel by remember(turn.azimuthDeg, turn.altAzimuthDeg, headingState) {
            derivedStateOf {
                ClockDirection.formatClockHours(
                    azimuthDeg = turn.azimuthDeg,
                    altAzimuthDeg = turn.altAzimuthDeg,
                    headingDeg = headingState.value,
                )
            }
        }
        liveLabel
    } else {
        ClockDirection.formatClockHours(
            azimuthDeg = if (turn.hasDirection) turn.azimuthDeg else null,
            altAzimuthDeg = if (turn.hasDirection) turn.altAzimuthDeg else null,
            headingDeg = turn.capturedHeadingDeg,
        )
    }
    Text(
        text = " · $directionLabel$langSuffix",
        style = MaterialTheme.typography.labelMedium,
        color = palette.dimInk,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
        modifier = modifier,
    )
}

@Composable
private fun RadarLogEntry(
    turn: ConversationTurn,
    speakerDisplayName: String,
    headingDegFlow: StateFlow<Float>,
    showOriginalWords: Boolean,
    showLanguageName: Boolean,
    largeText: Boolean,
    highlightEnabled: Boolean,
    onTapSpeakerName: () -> Unit,
    onTapWord: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val spkColor = if (turn.isPasserBy) palette.dimInk else palette.colorForSpeaker(turn.speakerId)
    val langSuffix = if (turn.sourceLang != "auto" && turn.sourceLang.isNotBlank()) {
        val srcCode = LanguageOption.byCode(turn.sourceLang).shortCode
        val tgtCode = LanguageOption.byCode(turn.targetLang).shortCode
        if (srcCode == tgtCode) " · $srcCode" else " · $srcCode→$tgtCode"
    } else if (showLanguageName) {
        " · →${LanguageOption.byCode(turn.targetLang).shortCode}"
    } else {
        ""
    }
    val timeText = remember(turn.timestampMs) { formatTurnTimestamp(turn.timestampMs) }
    val translationReady = turn.translatedText.isNotBlank()

    Column(
        modifier = modifier
            .fillMaxWidth()
            .then(if (turn.isPasserBy) Modifier.padding(start = 8.dp) else Modifier)
            .padding(vertical = 6.dp),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth(),
        ) {
            if (turn.isPasserBy) {
                Icon(
                    imageVector = Icons.AutoMirrored.Rounded.VolumeOff,
                    contentDescription = null,
                    tint = palette.dimInk,
                    modifier = Modifier.size(13.dp),
                )
                Spacer(modifier = Modifier.width(5.dp))
                Text(
                    text = "Passer-by",
                    style = MaterialTheme.typography.labelLarge.copy(fontSize = 13.sp, fontWeight = FontWeight.SemiBold),
                    color = palette.dimInk,
                )
            } else {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .clickable(onClick = onTapSpeakerName)
                        .padding(vertical = 2.dp, horizontal = 2.dp)
                        .testTag("log_speaker_${turn.speakerId}"),
                ) {
                    Box(modifier = Modifier.size(7.dp).clip(CircleShape).background(spkColor))
                    Text(
                        text = speakerDisplayName,
                        style = MaterialTheme.typography.labelLarge.copy(fontSize = 13.sp, fontWeight = FontWeight.SemiBold),
                        color = spkColor,
                        maxLines = 1,
                    )
                }
            }
            TurnDirectionLabel(
                turn = turn,
                headingDegFlow = headingDegFlow,
                langSuffix = langSuffix,
                modifier = Modifier.weight(1f),
            )
            if (timeText.isNotEmpty()) {
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = timeText,
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.dimInk.copy(alpha = 0.72f),
                    maxLines = 1,
                )
            }
        }

        if (translationReady) {
            Spacer(modifier = Modifier.height(2.dp))
            AudioLockedTranslationText(
                translatedText = turn.translatedText,
                wordSpans = turn.wordSpans,
                activeWordIndex = turn.activeWordIndex,
                spokenWordCount = turn.spokenWordCount,
                highlightEnabled = highlightEnabled && !turn.isPasserBy,
                speakerColor = spkColor,
                isPlayingOrWaiting = !turn.isPasserBy &&
                    (turn.stage == TurnStage.PLAYING || turn.stage == TurnStage.WAITING_TURN),
                style = MaterialTheme.typography.bodyLarge.copy(
                    fontFamily = FontFamily.Serif,
                    fontSize = when {
                        turn.isPasserBy -> if (largeText) 18.sp else 15.sp
                        largeText -> 21.sp
                        else -> 16.5.sp
                    },
                    lineHeight = when {
                        turn.isPasserBy -> if (largeText) 23.sp else 20.sp
                        largeText -> 27.sp
                        else -> 22.sp
                    },
                ),
                onWordTap = onTapWord,
            )
        }

        if (showOriginalWords || !translationReady) {
            if (turn.sourceCommitted.isNotBlank() || turn.sourceUnstable.isNotBlank()) {
                Spacer(modifier = Modifier.height(1.dp))
                UnstableSourceText(
                    committed = turn.sourceCommitted,
                    unstable = turn.sourceUnstable,
                    style = MaterialTheme.typography.bodySmall.copy(
                        fontSize = if (largeText) 15.sp else 13.sp,
                        lineHeight = if (largeText) 20.sp else 17.sp,
                    ),
                    color = palette.dimInk,
                )
            }
        }

        if (turn.stage != TurnStage.DONE && turn.stage.label.isNotEmpty()) {
            TurnStageIndicator(stage = turn.stage)
        }

        if (turn.bargeInTruncatedAtMs != null) {
            Text(
                text = "Stopped early",
                style = MaterialTheme.typography.labelSmall,
                color = palette.bargeIn,
            )
        }
    }
}

@Composable
private fun VoiceCompareTile(
    name: String,
    color: Color,
    direction: String,
    quote: String,
    hasSample: Boolean,
    isPlaying: Boolean,
    testTagPrefix: String,
    onPlay: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val tileShape = RoundedCornerShape(10.dp)
    Column(
        modifier = modifier
            .clip(tileShape)
            .background(MaterialTheme.colorScheme.surfaceContainerLow)
            .border(
                width = 1.dp,
                color = if (isPlaying) color.copy(alpha = 0.75f) else palette.hairline,
                shape = tileShape,
            )
            .padding(10.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            Box(modifier = Modifier.size(8.dp).clip(CircleShape).background(color))
            Text(
                text = name,
                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                color = color,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
        }
        Text(
            text = direction,
            style = MaterialTheme.typography.labelSmall,
            color = palette.dimInk,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Text(
            text = quote.ifBlank { "Recent voice clip" },
            style = MaterialTheme.typography.bodySmall.copy(
                fontStyle = if (quote.isBlank()) FontStyle.Italic else FontStyle.Normal,
                lineHeight = 16.sp,
            ),
            color = if (quote.isBlank()) palette.dimInk else MaterialTheme.colorScheme.onSurface.copy(alpha = 0.88f),
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.heightIn(min = 32.dp),
        )
        val pillShape = RoundedCornerShape(16.dp)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 38.dp)
                .clip(pillShape)
                .background(if (isPlaying) color.copy(alpha = 0.20f) else palette.raisedControl)
                .border(
                    width = 1.dp,
                    color = if (isPlaying) color.copy(alpha = 0.65f) else palette.hairline,
                    shape = pillShape,
                )
                .clickable(enabled = hasSample, onClick = onPlay)
                .padding(horizontal = 10.dp, vertical = 6.dp)
                .testTag("${testTagPrefix}_hear_btn"),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center,
        ) {
            Icon(
                imageVector = if (isPlaying) Icons.Rounded.Stop else Icons.AutoMirrored.Rounded.VolumeUp,
                contentDescription = null,
                tint = when {
                    isPlaying -> color
                    hasSample -> MaterialTheme.colorScheme.onSurface
                    else -> palette.dimInk.copy(alpha = 0.5f)
                },
                modifier = Modifier.size(15.dp),
            )
            Spacer(modifier = Modifier.width(5.dp))
            Text(
                text = if (isPlaying) "Playing" else if (hasSample) "Hear voice" else "No clip",
                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Medium),
                color = when {
                    isPlaying -> color
                    hasSample -> MaterialTheme.colorScheme.onSurface
                    else -> palette.dimInk.copy(alpha = 0.5f)
                },
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun SpeakerMatchCard(
    prompt: SpeakerMergePrompt,
    pendingCount: Int,
    candidateName: String,
    candidateColor: Color,
    candidateDirection: String,
    candidateQuote: String,
    candidateHasSample: Boolean,
    candidateIsPlaying: Boolean,
    candidateWordExcerpt: String = "",
    existingName: String,
    existingColor: Color,
    existingDirection: String,
    existingQuote: String,
    existingHasSample: Boolean,
    existingIsPlaying: Boolean,
    existingWordExcerpt: String = "",
    activeCompareState: VoiceComparePreviewState? = null,
    onPlayCandidate: () -> Unit,
    onPlayExisting: () -> Unit,
    onCompareBoth: () -> Unit = {},
    onSamePerson: () -> Unit,
    onDifferent: () -> Unit,
    onSkip: () -> Unit,
    onClearAll: () -> Unit,
    onMuteForSession: () -> Unit = {},
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val cardShape = RoundedCornerShape(16.dp)
    val confPct = remember(prompt.confidence, prompt.similarity) {
        val raw = if (prompt.confidence > 0.01f) prompt.confidence else (0.50f + (prompt.similarity * 0.6f)).coerceIn(0.52f, 0.94f)
        (raw * 100f).roundToInt().coerceIn(50, 96)
    }

    Column(
        modifier = modifier
            .fillMaxWidth()
            .padding(vertical = 6.dp)
            .clip(cardShape)
            .background(palette.radarCard)
            .border(1.dp, palette.ringLine, cardShape)
            .padding(12.dp)
            .testTag("speaker_merge_prompt"),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Icon(
                imageVector = Icons.Rounded.GraphicEq,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurface,
                modifier = Modifier.size(16.dp),
            )
            Text(
                text = "Same voice?",
                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
            )
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(10.dp))
                    .background(palette.raisedControl)
                    .padding(horizontal = 7.dp, vertical = 2.dp),
            ) {
                Text(
                    text = "$confPct% match",
                    style = MaterialTheme.typography.labelSmall.copy(
                        fontWeight = FontWeight.SemiBold,
                        fontFeatureSettings = "tnum",
                    ),
                    color = palette.dimInk,
                    maxLines = 1,
                )
            }
            Spacer(modifier = Modifier.weight(1f))
            if (pendingCount > 1) {
                Text(
                    text = "1 of $pendingCount",
                    style = MaterialTheme.typography.labelSmall.copy(fontFeatureSettings = "tnum"),
                    color = palette.dimInk,
                    maxLines = 1,
                )
                Text(
                    text = "Clear all",
                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = palette.dimInk,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(onClick = onClearAll)
                        .padding(horizontal = 6.dp, vertical = 4.dp)
                        .testTag("merge_clear_all_btn"),
                )
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            VoiceCompareTile(
                name = candidateName,
                color = candidateColor,
                direction = candidateDirection,
                quote = candidateQuote,
                hasSample = candidateHasSample,
                isPlaying = candidateIsPlaying,
                testTagPrefix = "merge_candidate",
                onPlay = onPlayCandidate,
                modifier = Modifier.weight(1f),
            )
            VoiceCompareTile(
                name = existingName,
                color = existingColor,
                direction = existingDirection,
                quote = existingQuote,
                hasSample = existingHasSample,
                isPlaying = existingIsPlaying,
                testTagPrefix = "merge_existing",
                onPlay = onPlayExisting,
                modifier = Modifier.weight(1f),
            )
        }

        val canCompareBoth = candidateHasSample || existingHasSample
        val hasBothSamples = candidateHasSample && existingHasSample
        val isComparing = activeCompareState != null
        val compareMatchesForward = activeCompareState?.speakerAId == prompt.candidateSpeakerId
        val compareWordA = if (activeCompareState != null) {
            (if (compareMatchesForward) activeCompareState.wordExcerptA else activeCompareState.wordExcerptB)
                .ifBlank { candidateWordExcerpt }
        } else {
            candidateWordExcerpt
        }
        val compareWordB = if (activeCompareState != null) {
            (if (compareMatchesForward) activeCompareState.wordExcerptB else activeCompareState.wordExcerptA)
                .ifBlank { existingWordExcerpt }
        } else {
            existingWordExcerpt
        }
        val activeCompareSpeakerId = when (activeCompareState?.activePhase) {
            0 -> activeCompareState.speakerAId
            1 -> activeCompareState.speakerBId
            else -> null
        }
        val activeCompareColor = when (activeCompareSpeakerId) {
            prompt.candidateSpeakerId -> candidateColor
            prompt.existingSpeakerId -> existingColor
            else -> MaterialTheme.colorScheme.onSurface
        }
        val compareHeadline = when {
            activeCompareSpeakerId == prompt.candidateSpeakerId ->
                if (compareWordA.isNotBlank()) "1s · $candidateName: “$compareWordA”" else "Playing 1s · $candidateName"
            activeCompareSpeakerId == prompt.existingSpeakerId ->
                if (compareWordB.isNotBlank()) "1s · $existingName: “$compareWordB”" else "Playing 1s · $existingName"
            activeCompareState?.activePhase == -1 -> "Comparing $candidateName → $existingName…"
            hasBothSamples -> "Compare 1s + 1s"
            canCompareBoth -> "Hear 1s voice clip"
            else -> "No voice clips yet"
        }
        val compareSubline = if (!isComparing && (compareWordA.isNotBlank() || compareWordB.isNotBlank())) {
            val partA = compareWordA.ifBlank { candidateName }
            val partB = compareWordB.ifBlank { existingName }
            "“$partA”  →  “$partB”"
        } else {
            ""
        }
        val compareShape = RoundedCornerShape(12.dp)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 44.dp)
                .clip(compareShape)
                .background(if (isComparing) activeCompareColor.copy(alpha = 0.16f) else palette.raisedControl)
                .border(
                    width = 1.dp,
                    color = if (isComparing) activeCompareColor else palette.ringLine,
                    shape = compareShape,
                )
                .clickable(enabled = canCompareBoth, onClick = onCompareBoth)
                .padding(horizontal = 12.dp, vertical = 8.dp)
                .testTag("merge_compare_both_btn"),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Icon(
                imageVector = if (isComparing) Icons.Rounded.Stop else Icons.Rounded.PlayArrow,
                contentDescription = "Compare 1 second of both voices",
                tint = if (isComparing) activeCompareColor else if (canCompareBoth) MaterialTheme.colorScheme.onSurface else palette.dimInk,
                modifier = Modifier.size(18.dp),
            )
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(1.dp)) {
                Text(
                    text = compareHeadline,
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = if (isComparing) activeCompareColor else if (canCompareBoth) MaterialTheme.colorScheme.onSurface else palette.dimInk,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                if (compareSubline.isNotBlank()) {
                    Text(
                        text = compareSubline,
                        style = MaterialTheme.typography.labelSmall,
                        color = palette.dimInk,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        }

        FlowRow(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Button(
                onClick = onSamePerson,
                shape = RoundedCornerShape(22.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.onSurface,
                    contentColor = MaterialTheme.colorScheme.background,
                ),
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 10.dp),
                modifier = Modifier
                    .heightIn(min = 44.dp)
                    .testTag("merge_same_btn"),
            ) {
                Text(
                    text = "Merge into $existingName",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Box(
                modifier = Modifier
                    .heightIn(min = 44.dp)
                    .clip(RoundedCornerShape(22.dp))
                    .background(palette.raisedControl)
                    .border(1.dp, palette.ringLine, RoundedCornerShape(22.dp))
                    .clickable(onClick = onDifferent)
                    .padding(horizontal = 14.dp, vertical = 10.dp)
                    .testTag("merge_different_btn"),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "Keep separate",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Medium),
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                )
            }
            Box(
                modifier = Modifier
                    .heightIn(min = 44.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .clickable(onClick = onSkip)
                    .padding(horizontal = 10.dp, vertical = 10.dp)
                    .testTag("merge_skip_btn"),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "Later",
                    style = MaterialTheme.typography.labelMedium,
                    color = palette.dimInk,
                    maxLines = 1,
                )
            }
            Box(
                modifier = Modifier
                    .heightIn(min = 44.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .clickable(onClick = onMuteForSession)
                    .padding(horizontal = 10.dp, vertical = 10.dp)
                    .testTag("merge_mute_session_btn"),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "Hide for session",
                    style = MaterialTheme.typography.labelMedium,
                    color = palette.dimInk,
                    maxLines = 1,
                )
            }
        }
    }
}

@Composable
private fun SpeakerRenameDialog(
    editingSpeakerId: Int,
    title: String,
    initialName: String,
    speakerColor: Color,
    badgeText: String,
    isFocused: Boolean,
    hasVoiceSample: Boolean,
    isVoicePreviewPlaying: Boolean,
    editingWordExcerpt: String,
    voiceComparePreview: VoiceComparePreviewState?,
    otherSpeakers: List<SpeakerProfile>,
    headingDeg: Float,
    activeTurnId: String?,
    onPlayVoiceSample: () -> Unit,
    onCompareWithSpeaker: (Int) -> Unit,
    onMergeInto: (Int) -> Unit,
    onReassignTurn: (Int) -> Unit,
    onSplitTurn: () -> Unit,
    onToggleFocus: () -> Unit,
    onReportIssue: () -> Unit = {},
    onForget: () -> Unit,
    onDismiss: () -> Unit,
    onSave: (String) -> Unit,
) {
    val palette = LocalAcousticPalette.current
    var text by remember(editingSpeakerId, initialName) { mutableStateOf(initialName) }
    var showMergePicker by remember(editingSpeakerId) { mutableStateOf(false) }
    var showTurnReassignPicker by remember(editingSpeakerId) { mutableStateOf(false) }
    val scrollState = rememberScrollState()

    @OptIn(ExperimentalComposeUiApi::class)
    Dialog(onDismissRequest = onDismiss) {
        Surface(
            shape = RoundedCornerShape(20.dp),
            color = palette.radarCard,
            modifier = Modifier
                .fillMaxWidth()
                .semantics { testTagsAsResourceId = true },
        ) {
            Column(
                modifier = Modifier
                    .verticalScroll(scrollState)
                    .padding(20.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Box(
                        modifier = Modifier
                            .size(32.dp)
                            .clip(CircleShape)
                            .background(speakerColor),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = badgeText,
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.background,
                        )
                    }
                    Text(
                        text = title,
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f),
                    )
                    if (hasVoiceSample) {
                        Row(
                            modifier = Modifier
                                .heightIn(min = 36.dp)
                                .clip(RoundedCornerShape(18.dp))
                                .background(if (isVoicePreviewPlaying) speakerColor.copy(alpha = 0.20f) else palette.raisedControl)
                                .border(
                                    1.dp,
                                    if (isVoicePreviewPlaying) speakerColor.copy(alpha = 0.65f) else palette.hairline,
                                    RoundedCornerShape(18.dp),
                                )
                                .clickable(onClick = onPlayVoiceSample)
                                .padding(horizontal = 10.dp, vertical = 6.dp)
                                .testTag("dialog_hear_voice_btn"),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            Icon(
                                imageVector = if (isVoicePreviewPlaying) Icons.Rounded.Stop else Icons.AutoMirrored.Rounded.VolumeUp,
                                contentDescription = null,
                                tint = if (isVoicePreviewPlaying) speakerColor else MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.size(15.dp),
                            )
                            Text(
                                text = if (isVoicePreviewPlaying) "Stop" else "Hear",
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                color = if (isVoicePreviewPlaying) speakerColor else MaterialTheme.colorScheme.onSurface,
                            )
                        }
                    }
                }
                OutlinedTextField(
                    value = text,
                    onValueChange = { if (it.length <= 14) text = it },
                    placeholder = { Text("Name (up to 14 letters)") },
                    textStyle = MaterialTheme.typography.bodyMedium.copy(fontSize = 16.sp),
                    shape = RoundedCornerShape(10.dp),
                    singleLine = true,
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("rename_input"),
                )
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 48.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(if (isFocused) speakerColor.copy(alpha = 0.14f) else palette.raisedControl)
                        .then(
                            if (isFocused) Modifier.border(1.dp, speakerColor.copy(alpha = 0.45f), RoundedCornerShape(10.dp))
                            else Modifier
                        )
                        .clickable(onClick = onToggleFocus)
                        .padding(horizontal = 14.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.CenterFocusStrong,
                        contentDescription = null,
                        tint = if (isFocused) speakerColor else MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.size(18.dp),
                    )
                    Text(
                        text = if (isFocused) "Focusing this voice · tap to balance all" else "Focus this voice (quiets others)",
                        style = MaterialTheme.typography.bodySmall,
                        color = if (isFocused) speakerColor else MaterialTheme.colorScheme.onSurface,
                    )
                }

                if (otherSpeakers.isNotEmpty()) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(palette.raisedControl),
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp)
                                .clickable { showMergePicker = !showMergePicker }
                                .padding(horizontal = 14.dp, vertical = 12.dp)
                                .testTag("merge_manual_expand_btn"),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Rounded.CallMerge,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.size(18.dp),
                            )
                            Text(
                                text = "Merge with another voice",
                                style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Medium),
                                color = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.weight(1f),
                            )
                            Icon(
                                imageVector = if (showMergePicker) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                                contentDescription = null,
                                tint = palette.dimInk,
                                modifier = Modifier.size(18.dp),
                            )
                        }
                        AnimatedVisibility(visible = showMergePicker) {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(start = 12.dp, end = 12.dp, bottom = 10.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                otherSpeakers.forEach { other ->
                                    val oColor = palette.colorForSpeaker(other.id)
                                    val dir = ClockDirection.formatClockHours(other.azimuthDeg, other.altAzimuthDeg, headingDeg)
                                    val pairCompare = voiceComparePreview?.takeIf { it.matchesPair(editingSpeakerId, other.id) }
                                    val isComparingPair = pairCompare != null
                                    val canComparePair = hasVoiceSample || other.hasVoiceSample
                                    val pairHasBoth = hasVoiceSample && other.hasVoiceSample
                                    val pairForward = pairCompare?.speakerAId == editingSpeakerId
                                    val pairActiveSpkId = when (pairCompare?.activePhase) {
                                        0 -> pairCompare.speakerAId
                                        1 -> pairCompare.speakerBId
                                        else -> null
                                    }
                                    val activeColor = when (pairActiveSpkId) {
                                        editingSpeakerId -> speakerColor
                                        other.id -> oColor
                                        else -> MaterialTheme.colorScheme.onSurface
                                    }
                                    val liveSubtext = when {
                                        pairCompare != null && pairActiveSpkId == editingSpeakerId -> {
                                            val w = (if (pairForward) pairCompare.wordExcerptA else pairCompare.wordExcerptB)
                                                .ifBlank { editingWordExcerpt }
                                            if (w.isNotBlank()) "1s · $title: “$w”" else "Playing 1s · $title"
                                        }
                                        pairCompare != null && pairActiveSpkId == other.id -> {
                                            val w = (if (pairForward) pairCompare.wordExcerptB else pairCompare.wordExcerptA)
                                                .ifBlank { other.sampleWordExcerpt }
                                            if (w.isNotBlank()) "1s · ${other.displayName()}: “$w”" else "Playing 1s · ${other.displayName()}"
                                        }
                                        pairCompare?.activePhase == -1 -> "1s · $title → ${other.displayName()}…"
                                        else -> {
                                            val wA = editingWordExcerpt
                                            val wB = other.sampleWordExcerpt
                                            if (wA.isNotBlank() && wB.isNotBlank()) {
                                                "“$wA” → “$wB”"
                                            } else {
                                                other.lastQuote.ifBlank { dir }
                                            }
                                        }
                                    }
                                    Column(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .clip(RoundedCornerShape(10.dp))
                                            .background(palette.radarCard)
                                            .border(
                                                1.dp,
                                                if (isComparingPair) activeColor else palette.hairline,
                                                RoundedCornerShape(10.dp),
                                            )
                                            .padding(horizontal = 12.dp, vertical = 10.dp),
                                        verticalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        ) {
                                            Box(modifier = Modifier.size(9.dp).clip(CircleShape).background(oColor))
                                            Text(
                                                text = other.displayName(),
                                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                                                color = oColor,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis,
                                                modifier = Modifier.weight(1f),
                                            )
                                            Text(
                                                text = dir,
                                                style = MaterialTheme.typography.labelSmall,
                                                color = palette.dimInk,
                                                maxLines = 1,
                                            )
                                        }
                                        Text(
                                            text = liveSubtext,
                                            style = MaterialTheme.typography.bodySmall,
                                            color = if (isComparingPair) activeColor else palette.dimInk,
                                            maxLines = 2,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            verticalAlignment = Alignment.CenterVertically,
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        ) {
                                            Row(
                                                modifier = Modifier
                                                    .weight(1f)
                                                    .heightIn(min = 38.dp)
                                                    .clip(RoundedCornerShape(19.dp))
                                                    .background(if (isComparingPair) activeColor.copy(alpha = 0.16f) else palette.raisedControl)
                                                    .border(
                                                        1.dp,
                                                        if (isComparingPair) activeColor else palette.ringLine,
                                                        RoundedCornerShape(19.dp),
                                                    )
                                                    .clickable(enabled = canComparePair) { onCompareWithSpeaker(other.id) }
                                                    .padding(horizontal = 10.dp, vertical = 7.dp)
                                                    .testTag("merge_compare_${other.id}"),
                                                verticalAlignment = Alignment.CenterVertically,
                                                horizontalArrangement = Arrangement.Center,
                                            ) {
                                                Icon(
                                                    imageVector = if (isComparingPair) Icons.Rounded.Stop else Icons.Rounded.PlayArrow,
                                                    contentDescription = "Compare 1 second of both voices",
                                                    tint = if (isComparingPair) activeColor else if (canComparePair) MaterialTheme.colorScheme.onSurface else palette.dimInk,
                                                    modifier = Modifier.size(16.dp),
                                                )
                                                Spacer(modifier = Modifier.width(4.dp))
                                                Text(
                                                    text = when {
                                                        isComparingPair -> "Stop"
                                                        pairHasBoth -> "Hear 1s+1s"
                                                        canComparePair -> "Hear 1s"
                                                        else -> "No clip"
                                                    },
                                                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                                    color = if (isComparingPair) activeColor else if (canComparePair) MaterialTheme.colorScheme.onSurface else palette.dimInk,
                                                    maxLines = 1,
                                                    overflow = TextOverflow.Ellipsis,
                                                )
                                            }
                                            Box(
                                                modifier = Modifier
                                                    .heightIn(min = 38.dp)
                                                    .clip(RoundedCornerShape(19.dp))
                                                    .background(MaterialTheme.colorScheme.onSurface)
                                                    .clickable { onMergeInto(other.id) }
                                                    .padding(horizontal = 14.dp, vertical = 7.dp)
                                                    .testTag("merge_into_${other.id}"),
                                                contentAlignment = Alignment.Center,
                                            ) {
                                                Text(
                                                    text = "Merge",
                                                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                                    color = MaterialTheme.colorScheme.background,
                                                    maxLines = 1,
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (activeTurnId != null) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(palette.raisedControl),
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp)
                                .clickable { showTurnReassignPicker = !showTurnReassignPicker }
                                .padding(horizontal = 14.dp, vertical = 12.dp)
                                .testTag("reassign_turn_expand_btn"),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Rounded.CallSplit,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.size(18.dp),
                            )
                            Text(
                                text = "Reassign only this line",
                                style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Medium),
                                color = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.weight(1f),
                            )
                            Icon(
                                imageVector = if (showTurnReassignPicker) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                                contentDescription = null,
                                tint = palette.dimInk,
                                modifier = Modifier.size(18.dp),
                            )
                        }
                        AnimatedVisibility(visible = showTurnReassignPicker) {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(start = 12.dp, end = 12.dp, bottom = 10.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                otherSpeakers.forEach { other ->
                                    val oColor = palette.colorForSpeaker(other.id)
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .heightIn(min = 42.dp)
                                            .clip(RoundedCornerShape(8.dp))
                                            .background(palette.radarCard)
                                            .clickable { onReassignTurn(other.id) }
                                            .padding(horizontal = 10.dp, vertical = 8.dp)
                                            .testTag("reassign_line_to_${other.id}"),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        Box(modifier = Modifier.size(8.dp).clip(CircleShape).background(oColor))
                                        Text(
                                            text = "Move line to ${other.displayName()}",
                                            style = MaterialTheme.typography.labelMedium,
                                            color = MaterialTheme.colorScheme.onSurface,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                    }
                                }
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .heightIn(min = 42.dp)
                                        .clip(RoundedCornerShape(8.dp))
                                        .background(palette.radarCard)
                                        .border(1.dp, palette.ringLine, RoundedCornerShape(8.dp))
                                        .clickable(onClick = onSplitTurn)
                                        .padding(horizontal = 10.dp, vertical = 8.dp)
                                        .testTag("split_turn_btn"),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    Icon(
                                        imageVector = Icons.AutoMirrored.Rounded.CallSplit,
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.onSurface,
                                        modifier = Modifier.size(15.dp),
                                    )
                                    Text(
                                        text = "Split into a new speaker",
                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                        color = MaterialTheme.colorScheme.onSurface,
                                    )
                                }
                            }
                        }
                    }
                }

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 48.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(palette.raisedControl)
                        .clickable(onClick = onReportIssue)
                        .padding(horizontal = 14.dp, vertical = 12.dp)
                        .testTag("dialog_report_feedback_btn"),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Feedback,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.size(18.dp),
                    )
                    Text(
                        text = if (activeTurnId != null) "Report issue with this line" else "Send feedback",
                        style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Medium),
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                }

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 48.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(palette.bargeIn.copy(alpha = 0.10f))
                        .border(1.dp, palette.bargeIn.copy(alpha = 0.30f), RoundedCornerShape(10.dp))
                        .clickable(onClick = onForget)
                        .padding(horizontal = 14.dp, vertical = 12.dp)
                        .testTag("forget_speaker_btn"),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.PersonRemove,
                        contentDescription = null,
                        tint = palette.bargeIn,
                        modifier = Modifier.size(18.dp),
                    )
                    Text(
                        text = "Forget this voice",
                        style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Medium),
                        color = palette.bargeIn,
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Box(
                        modifier = Modifier
                            .heightIn(min = 48.dp)
                            .clip(RoundedCornerShape(24.dp))
                            .background(palette.raisedControl)
                            .clickable(onClick = onDismiss)
                            .padding(horizontal = 16.dp, vertical = 12.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = "Cancel",
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                    }
                    Spacer(modifier = Modifier.width(8.dp))
                    Button(
                        onClick = { onSave(text) },
                        shape = RoundedCornerShape(24.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MaterialTheme.colorScheme.onSurface,
                            contentColor = MaterialTheme.colorScheme.background,
                        ),
                        modifier = Modifier
                            .heightIn(min = 48.dp)
                            .testTag("rename_save_btn"),
                    ) {
                        Text("Save", style = MaterialTheme.typography.labelLarge)
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalComposeUiApi::class, ExperimentalLayoutApi::class)
@Composable
fun FeedbackReportDialog(
    attachedTurn: ConversationTurn? = null,
    onDismiss: () -> Unit,
    onSubmit: (FeedbackCategory, String) -> Unit,
) {
    val palette = LocalAcousticPalette.current
    var selectedCategory by remember {
        mutableStateOf(
            if (attachedTurn != null) FeedbackCategory.BAD_TRANSLATION else FeedbackCategory.LOST_TEXT,
        )
    }
    var note by remember { mutableStateOf("") }

    Dialog(onDismissRequest = onDismiss) {
        Surface(
            shape = RoundedCornerShape(20.dp),
            color = palette.radarCard,
            modifier = Modifier
                .fillMaxWidth()
                .semantics { testTagsAsResourceId = true },
        ) {
            Column(
                modifier = Modifier
                    .verticalScroll(rememberScrollState())
                    .padding(20.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text(
                    text = if (attachedTurn != null) "Report issue with this line" else "Send feedback",
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                if (attachedTurn != null) {
                    val srcCode = LanguageOption.byCode(attachedTurn.sourceLang).shortCode
                    val tgtCode = LanguageOption.byCode(attachedTurn.targetLang).shortCode
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(palette.raisedControl)
                            .padding(10.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        Text(
                            text = "${attachedTurn.speakerLabel} · $srcCode → $tgtCode",
                            style = MaterialTheme.typography.labelSmall,
                            color = palette.dimInk,
                        )
                        if (attachedTurn.translatedText.isNotBlank()) {
                            Text(
                                text = attachedTurn.translatedText,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurface,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        if (attachedTurn.sourceCommitted.isNotBlank()) {
                            Text(
                                text = attachedTurn.sourceCommitted,
                                style = MaterialTheme.typography.labelSmall,
                                color = palette.dimInk,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                }
                FlowRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    FeedbackCategory.entries.forEach { cat ->
                        val active = selectedCategory == cat
                        Box(
                            modifier = Modifier
                                .heightIn(min = 38.dp)
                                .clip(RoundedCornerShape(19.dp))
                                .background(if (active) MaterialTheme.colorScheme.onSurface else palette.raisedControl)
                                .border(
                                    1.dp,
                                    if (active) MaterialTheme.colorScheme.onSurface else palette.hairline,
                                    RoundedCornerShape(19.dp),
                                )
                                .clickable { selectedCategory = cat }
                                .padding(horizontal = 12.dp, vertical = 8.dp)
                                .testTag("feedback_cat_${cat.wireValue}"),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = cat.label,
                                style = MaterialTheme.typography.labelMedium,
                                color = if (active) MaterialTheme.colorScheme.background else MaterialTheme.colorScheme.onSurface,
                            )
                        }
                    }
                }
                OutlinedTextField(
                    value = note,
                    onValueChange = { if (it.length <= 400) note = it },
                    placeholder = { Text("What went wrong? (optional)") },
                    textStyle = MaterialTheme.typography.bodyMedium,
                    shape = RoundedCornerShape(10.dp),
                    minLines = 2,
                    maxLines = 4,
                    modifier = Modifier
                        .fillMaxWidth()
                        .testTag("feedback_note_input"),
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.End,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Box(
                        modifier = Modifier
                            .heightIn(min = 44.dp)
                            .clip(RoundedCornerShape(22.dp))
                            .background(palette.raisedControl)
                            .clickable(onClick = onDismiss)
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text("Cancel", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurface)
                    }
                    Spacer(modifier = Modifier.width(8.dp))
                    Button(
                        onClick = { onSubmit(selectedCategory, note) },
                        shape = RoundedCornerShape(22.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MaterialTheme.colorScheme.onSurface,
                            contentColor = MaterialTheme.colorScheme.background,
                        ),
                        modifier = Modifier
                            .heightIn(min = 44.dp)
                            .testTag("feedback_submit_btn"),
                    ) {
                        Text("Save feedback", style = MaterialTheme.typography.labelLarge)
                    }
                }
            }
        }
    }
}

@Composable
private fun ScoWarningBanner(
    onOpenSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val shape = RoundedCornerShape(10.dp)
    Row(
        modifier = modifier
            .fillMaxWidth()
            .clip(shape)
            .background(palette.warningBg)
            .clickable(onClick = onOpenSettings)
            .padding(horizontal = 10.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Icon(
            imageVector = Icons.Rounded.WarningAmber,
            contentDescription = null,
            tint = palette.warningInk,
            modifier = Modifier.size(16.dp),
        )
        Text(
            text = "Earbuds switched to SCO call audio. Keeping phone mic + stereo earbuds active.",
            style = MaterialTheme.typography.labelMedium,
            color = palette.warningInk,
            modifier = Modifier.weight(1f),
        )
    }
}

@Composable
private fun PermissionInlineBanner(
    onRequestPermissions: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val shape = RoundedCornerShape(12.dp)
    Row(
        modifier = modifier
            .fillMaxWidth()
            .clip(shape)
            .background(palette.raisedControl)
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Icon(
            imageVector = Icons.Rounded.MicOff,
            contentDescription = null,
            tint = MaterialTheme.colorScheme.onSurface,
        )
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = "Microphone access needed",
                style = MaterialTheme.typography.titleSmall,
                color = MaterialTheme.colorScheme.onSurface,
            )
            Text(
                text = "Allow microphone access to translate live speech.",
                style = MaterialTheme.typography.bodySmall,
                color = palette.dimInk,
            )
        }
        FilledTonalButton(onClick = onRequestPermissions) {
            Text("Allow")
        }
    }
}

@Composable
private fun FloatingCaptionsPipView(
    acousticState: AcousticState,
    isListening: Boolean,
    latestTurn: ConversationTurn?,
    speakers: Map<Int, SpeakerProfile>,
    highlightEnabled: Boolean,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val speakerName = latestTurn?.let { turn ->
        if (turn.isPasserBy) "Passer-by"
        else speakers[turn.speakerId]?.displayName() ?: turn.speakerLabel.ifBlank { "Speaker ${turn.speakerId + 1}" }
    } ?: if (isListening) acousticState.label else "Paused"
    Surface(
        modifier = modifier.fillMaxSize(),
        color = MaterialTheme.colorScheme.background,
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(14.dp),
            verticalArrangement = Arrangement.Center,
        ) {
            Text(
                text = speakerName,
                style = MaterialTheme.typography.labelMedium,
                color = latestTurn?.let { palette.colorForSpeaker(it.speakerId) } ?: palette.dimInk,
            )
            Spacer(modifier = Modifier.height(6.dp))
            if (latestTurn != null && latestTurn.translatedText.isNotBlank()) {
                AudioLockedTranslationText(
                    translatedText = latestTurn.translatedText,
                    wordSpans = latestTurn.wordSpans,
                    activeWordIndex = latestTurn.activeWordIndex,
                    spokenWordCount = latestTurn.spokenWordCount,
                    highlightEnabled = highlightEnabled,
                    speakerColor = palette.colorForSpeaker(latestTurn.speakerId),
                    style = MaterialTheme.typography.bodyLarge.copy(fontFamily = FontFamily.Serif),
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis,
                )
            } else {
                Text(
                    text = if (isListening) "Listening…" else "Paused",
                    style = MaterialTheme.typography.bodyMedium,
                    color = palette.dimInk,
                )
            }
        }
    }
}
