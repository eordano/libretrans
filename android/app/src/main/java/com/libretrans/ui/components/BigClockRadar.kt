package com.libretrans.ui.components

import android.provider.Settings
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.EnterTransition
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.LineBreak
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.flowWithLifecycle
import com.libretrans.domain.AcousticState
import com.libretrans.domain.ClockDirection
import com.libretrans.domain.ConversationTurn
import com.libretrans.domain.SpeakerProfile
import com.libretrans.domain.TurnStage
import com.libretrans.nativecore.WordAudioSpan
import com.libretrans.ui.theme.LocalAcousticPalette
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

private val ZERO_RADAR_FLOAT_FLOW: StateFlow<Float> = MutableStateFlow(0f)

internal data class PlacedRadarSpot(
    val speaker: SpeakerProfile,
    val rawAngleDeg: Float,
    var displayAngleDeg: Float,
    val altAngleDeg: Float?,
)

internal fun computeRepelledRadarAngles(
    speakers: List<SpeakerProfile>,
    headingDeg: Float,
): List<PlacedRadarSpot> {
    val spots = speakers
        .mapNotNull { spk ->
            val az = spk.azimuthDeg?.takeIf { it.isFinite() } ?: return@mapNotNull null
            val rel = ClockDirection.normalizeAngleDeg(az - headingDeg)
            val altRel = spk.altAzimuthDeg?.takeIf { it.isFinite() }?.let { ClockDirection.normalizeAngleDeg(it - headingDeg) }
            PlacedRadarSpot(
                speaker = spk,
                rawAngleDeg = rel,
                displayAngleDeg = rel,
                altAngleDeg = altRel,
            )
        }
        .sortedBy { it.rawAngleDeg }

    if (spots.size > 1) {
        repeat(20) {
            for (i in spots.indices) {
                val cur = spots[i]
                val nxt = spots[(i + 1) % spots.size]
                val gap = ((nxt.displayAngleDeg - cur.displayAngleDeg) % 360f + 360f) % 360f
                if (gap < 18f) {
                    val push = (18f - gap) / 2f
                    cur.displayAngleDeg -= push
                    nxt.displayAngleDeg += push
                }
            }
        }
    }
    return spots
}

private data class SpotlightWindow(
    val displayText: String,
    val wordSpans: List<WordAudioSpan>,
    val activeWordIndex: Int,
    val spokenWordCount: Int,
    val wasTruncated: Boolean,
)

private fun buildSpotlightWindow(
    turn: ConversationTurn,
    largeText: Boolean,
): SpotlightWindow {
    val cleanFull = turn.translatedText.replace(Regex("\\s+"), " ").trim()
    val maxChars = if (largeText) 92 else 132
    val maxWords = if (largeText) 15 else 22

    if (turn.wordSpans.size > maxWords && turn.activeWordIndex >= 0 && turn.stage == TurnStage.PLAYING) {
        val windowStart = (turn.activeWordIndex - 4).coerceAtLeast(0)
            .coerceAtMost((turn.wordSpans.size - maxWords).coerceAtLeast(0))
        val windowEnd = (windowStart + maxWords).coerceAtMost(turn.wordSpans.size)
        val sliced = turn.wordSpans.subList(windowStart, windowEnd)
        val prefix = if (windowStart > 0) "… " else ""
        val suffix = if (windowEnd < turn.wordSpans.size) " …" else ""
        val adjustedSpans = sliced.mapIndexed { idx, span ->
            val word = when {
                idx == 0 && prefix.isNotEmpty() -> "$prefix${span.word}"
                idx == sliced.lastIndex && suffix.isNotEmpty() -> "${span.word}$suffix"
                else -> span.word
            }
            span.copy(word = word)
        }
        return SpotlightWindow(
            displayText = adjustedSpans.joinToString(" ") { it.word },
            wordSpans = adjustedSpans,
            activeWordIndex = turn.activeWordIndex - windowStart,
            spokenWordCount = (turn.spokenWordCount - windowStart).coerceAtLeast(0),
            wasTruncated = true,
        )
    }

    if (cleanFull.length <= maxChars) {
        return SpotlightWindow(
            displayText = cleanFull,
            wordSpans = turn.wordSpans,
            activeWordIndex = turn.activeWordIndex,
            spokenWordCount = turn.spokenWordCount,
            wasTruncated = false,
        )
    }

    val cutIdx = cleanFull.lastIndexOf(' ', startIndex = maxChars).let { if (it > 24) it else maxChars }
    val clipped = cleanFull.substring(0, cutIdx).trimEnd(',', ';', ':', '-', ' ') + "…"
    val keptWordCount = clipped.split(Regex("\\s+")).size
    val clippedSpans = if (turn.wordSpans.isNotEmpty()) {
        turn.wordSpans.take(keptWordCount).mapIndexed { i, s ->
            if (i == keptWordCount - 1) s.copy(word = s.word.trimEnd(',', ';', ':', '-') + "…") else s
        }
    } else {
        emptyList()
    }
    return SpotlightWindow(
        displayText = clipped,
        wordSpans = clippedSpans,
        activeWordIndex = if (turn.activeWordIndex < clippedSpans.size) turn.activeWordIndex else -1,
        spokenWordCount = turn.spokenWordCount.coerceAtMost(clippedSpans.size),
        wasTruncated = true,
    )
}

@Composable
private fun RadarAmbientBreathCanvas(
    isListening: Boolean,
    acousticState: AcousticState,
    rmsLevelFlow: StateFlow<Float>,
    centerX: Float,
    centerY: Float,
    outerRadius: Float,
    reducedMotion: Boolean,
) {
    if (!isListening) return
    val palette = LocalAcousticPalette.current
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val stateColorState = animateColorAsState(
        targetValue = palette.colorForState(acousticState),
        animationSpec = tween(220),
        label = "radarBreathColor",
    )
    val levelAnim = remember { Animatable(if (reducedMotion) 0.25f else 0f) }
    LaunchedEffect(reducedMotion, rmsLevelFlow, lifecycle) {
        if (reducedMotion) {
            levelAnim.snapTo(0.25f)
            return@LaunchedEffect
        }
        rmsLevelFlow.flowWithLifecycle(lifecycle, Lifecycle.State.STARTED).collectLatest { rms ->
            val safeRms = if (rms.isFinite()) rms.coerceIn(0f, 1f) else 0f
            val target = (safeRms * 6.5f).coerceIn(0f, 1f)
            levelAnim.animateTo(target, animationSpec = tween(90))
        }
    }
    Canvas(modifier = Modifier.fillMaxSize()) {
        val level = levelAnim.value.let { if (it.isFinite()) it.coerceIn(0f, 1f) else 0f }
        val stateColor = stateColorState.value
        val c = Offset(centerX, centerY)
        val alpha = (if (reducedMotion) 0.26f else (0.10f + level * 0.26f)).coerceIn(0f, 1f)
        val strokeW = if (reducedMotion) 1.8.dp.toPx() else (2.dp.toPx() + level * 4.dp.toPx())
        drawCircle(
            color = stateColor.copy(alpha = alpha),
            radius = outerRadius,
            center = c,
            style = Stroke(width = strokeW),
        )
    }
}

@Composable
private fun RadarSpeakerArcsCanvas(
    speakerList: List<SpeakerProfile>,
    headingDegFlow: StateFlow<Float>,
    nowMs: Long,
    centerX: Float,
    centerY: Float,
    arcRadius: Float,
    arcStroke: Float,
) {
    if (speakerList.none { it.azimuthDeg != null }) return
    val palette = LocalAcousticPalette.current
    val headingDeg by headingDegFlow.collectAsStateWithLifecycle()
    val placedSpots = remember(speakerList, headingDeg) {
        computeRepelledRadarAngles(speakerList, headingDeg)
    }
    Canvas(modifier = Modifier.fillMaxSize()) {
        val arcSize = Size(arcRadius * 2f, arcRadius * 2f)
        val topLeft = Offset(centerX - arcRadius, centerY - arcRadius)
        for (spot in placedSpots) {
            val spk = spot.speaker
            val color = palette.colorForSpeaker(spk.id)
            val quiet = spk.lastHeardMs > 0L && (nowMs - spk.lastHeardMs) > 5000L
            val alpha = when {
                quiet -> 0.15f
                spk.isTalking -> 0.60f
                else -> 0.35f
            }
            val sweep = (spk.uncertaintyDeg * 2f).coerceIn(16f, 120f)
            drawArc(
                color = color.copy(alpha = alpha),
                startAngle = spot.rawAngleDeg - 90f - spk.uncertaintyDeg,
                sweepAngle = sweep,
                useCenter = false,
                topLeft = topLeft,
                size = arcSize,
                style = Stroke(width = arcStroke, cap = StrokeCap.Butt),
            )
            val alt = spot.altAngleDeg
            if (alt != null) {
                drawArc(
                    color = color.copy(alpha = alpha),
                    startAngle = alt - 90f - spk.uncertaintyDeg,
                    sweepAngle = sweep,
                    useCenter = false,
                    topLeft = topLeft,
                    size = arcSize,
                    style = Stroke(width = arcStroke, cap = StrokeCap.Butt),
                )
            }
        }
    }
}

@Composable
private fun RadarPlacedSpeakerPills(
    speakerList: List<SpeakerProfile>,
    headingDegFlow: StateFlow<Float>,
    nowMs: Long,
    badgeRadius: Float,
    focusedSpeakerId: Int?,
    bgColor: Color,
    inkColor: Color,
    onTapSpeaker: (Int) -> Unit,
    onLongPressSpeaker: (Int) -> Unit,
) {
    if (speakerList.none { it.azimuthDeg != null }) return
    val palette = LocalAcousticPalette.current
    val headingDeg by headingDegFlow.collectAsStateWithLifecycle()
    val placedSpots = remember(speakerList, headingDeg) {
        computeRepelledRadarAngles(speakerList, headingDeg)
    }
    for (spot in placedSpots) {
        val spk = spot.speaker
        key(spk.id) {
            var unwrappedAngle by remember { mutableFloatStateOf(spot.displayAngleDeg) }
            val shortestDelta = (((spot.displayAngleDeg - unwrappedAngle) % 360f) + 540f) % 360f - 180f
            val targetUnwrapped = unwrappedAngle + shortestDelta
            if (targetUnwrapped.isFinite() && targetUnwrapped != unwrappedAngle) {
                unwrappedAngle = targetUnwrapped
            }
            val animatedAngleState = animateFloatAsState(
                targetValue = unwrappedAngle,
                animationSpec = tween(durationMillis = 120),
                label = "speakerAngle_${spk.id}",
            )
            val quiet = spk.lastHeardMs > 0L && (nowMs - spk.lastHeardMs) > 5000L
            val dashed = quiet || spot.altAngleDeg != null
            val hours = ClockDirection.formatClockHours(spk.azimuthDeg, spk.altAzimuthDeg, headingDeg)
            val desc = "Rename ${spk.displayName()}, ${if (quiet) "was " else ""}$hours"

            SpeakerRadarPill(
                label = spk.badgeText(),
                color = palette.colorForSpeaker(spk.id),
                cardColor = palette.radarCard,
                bgColor = bgColor,
                inkColor = inkColor,
                dashed = dashed,
                voicePlaying = spk.isVoicePlaying,
                isFocused = focusedSpeakerId == spk.id,
                contentDesc = desc,
                onClick = { onTapSpeaker(spk.id) },
                onLongClick = { onLongPressSpeaker(spk.id) },
                modifier = Modifier
                    .offset {
                        val angle = animatedAngleState.value
                        if (!angle.isFinite() || !badgeRadius.isFinite()) {
                            IntOffset.Zero
                        } else {
                            val rad = angle * PI / 180.0
                            val dx = badgeRadius * sin(rad)
                            val dy = -badgeRadius * cos(rad)
                            if (dx.isFinite() && dy.isFinite()) {
                                IntOffset(x = dx.roundToInt(), y = dy.roundToInt())
                            } else {
                                IntOffset.Zero
                            }
                        }
                    }
                    .testTag("radar_speaker_${spk.id}"),
            )
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
fun BigClockRadar(
    speakers: Map<Int, SpeakerProfile>,
    spotlightTurn: ConversationTurn?,
    headingDegFlow: StateFlow<Float> = ZERO_RADAR_FLOAT_FLOW,
    isListening: Boolean,
    largeText: Boolean,
    highlightEnabled: Boolean,
    focusedSpeakerId: Int?,
    onTapSpeaker: (Int) -> Unit,
    onLongPressSpeaker: (Int) -> Unit,
    onSetTwelveOClock: () -> Unit,
    modifier: Modifier = Modifier,
    acousticState: AcousticState = AcousticState.IDLE,
    rmsLevelFlow: StateFlow<Float> = ZERO_RADAR_FLOAT_FLOW,
    onTapSpotlight: (String) -> Unit = {},
) {
    val palette = LocalAcousticPalette.current
    val context = LocalContext.current
    val reducedMotion = remember(context) {
        runCatching {
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f
        }.getOrDefault(false)
    }
    val bgColor = MaterialTheme.colorScheme.background
    val inkColor = MaterialTheme.colorScheme.onSurface
    var nowMs by remember { mutableLongStateOf(System.currentTimeMillis()) }

    LaunchedEffect(speakers) {
        val initialNow = System.currentTimeMillis()
        nowMs = initialNow
        if (speakers.isEmpty()) return@LaunchedEffect
        while (true) {
            val cur = System.currentTimeMillis()
            nowMs = cur
            var nextExpiryMs = Long.MAX_VALUE
            for (spk in speakers.values) {
                if (spk.lastHeardMs > 0L) {
                    val remaining = (spk.lastHeardMs + 5000L) - cur
                    if (remaining > 0L && remaining < nextExpiryMs) {
                        nextExpiryMs = remaining
                    }
                }
            }
            if (nextExpiryMs == Long.MAX_VALUE) break
            delay(nextExpiryMs + 16L)
        }
    }

    val speakerList = remember(speakers) { speakers.values.sortedBy { it.id } }
    val unplacedSpeakers = remember(speakerList) {
        speakerList.filter { it.azimuthDeg == null }
    }

    BoxWithConstraints(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = 236.dp, max = 308.dp)
            .aspectRatio(390f / 320f, matchHeightConstraintsFirst = false)
            .background(palette.radarCard)
            .testTag("big_clock_radar"),
        contentAlignment = Alignment.Center,
    ) {
        val density = LocalDensity.current
        val widthPx = with(density) { maxWidth.toPx() }
        val heightPx = with(density) { maxHeight.toPx() }
        val scale = minOf(widthPx / 390f, heightPx / 348f)
        val centerX = widthPx * 0.5f
        val centerY = heightPx * 0.5f
        val outerRadius = 150f * scale
        val arcRadius = 139f * scale
        val arcStroke = 22f * scale
        val tickInner = 140f * scale
        val tickOuter = 150f * scale
        val badgeRadius = 150f * scale

        RadarAmbientBreathCanvas(
            isListening = isListening,
            acousticState = acousticState,
            rmsLevelFlow = rmsLevelFlow,
            centerX = centerX,
            centerY = centerY,
            outerRadius = outerRadius,
            reducedMotion = reducedMotion,
        )

        Canvas(modifier = Modifier.fillMaxSize()) {
            val c = Offset(centerX, centerY)

            drawCircle(
                color = palette.ringLine,
                radius = outerRadius,
                center = c,
                style = Stroke(width = 1.2.dp.toPx()),
            )

            for (h in 0 until 12) {
                val rad = (h * 30.0 - 90.0) * PI / 180.0
                val p1 = Offset(
                    x = centerX + (tickInner * cos(rad)).toFloat(),
                    y = centerY + (tickInner * sin(rad)).toFloat(),
                )
                val p2 = Offset(
                    x = centerX + (tickOuter * cos(rad)).toFloat(),
                    y = centerY + (tickOuter * sin(rad)).toFloat(),
                )
                drawLine(
                    color = palette.dimInk,
                    start = p1,
                    end = p2,
                    strokeWidth = 1.6.dp.toPx(),
                    cap = StrokeCap.Butt,
                )
            }
        }

        RadarSpeakerArcsCanvas(
            speakerList = speakerList,
            headingDegFlow = headingDegFlow,
            nowMs = nowMs,
            centerX = centerX,
            centerY = centerY,
            arcRadius = arcRadius,
            arcStroke = arcStroke,
        )

        val labelOffsetPx = if (scale.isFinite()) (122f * scale).roundToInt() else 0
        Box(
            modifier = Modifier
                .offset { IntOffset(0, -labelOffsetPx) }
                .size(48.dp)
                .clip(CircleShape)
                .clickable(onClick = onSetTwelveOClock)
                .semantics { contentDescription = "Set 12 o'clock" }
                .testTag("radar_set_twelve"),
            contentAlignment = Alignment.Center,
        ) {
            Text(
                text = "12",
                style = MaterialTheme.typography.labelMedium,
                color = palette.dimInk,
            )
        }
        Text(
            text = "3",
            style = MaterialTheme.typography.labelMedium,
            color = palette.dimInk,
            modifier = Modifier.offset { IntOffset(labelOffsetPx, 0) },
        )
        Text(
            text = "6",
            style = MaterialTheme.typography.labelMedium,
            color = palette.dimInk,
            modifier = Modifier.offset { IntOffset(0, labelOffsetPx) },
        )
        Text(
            text = "9",
            style = MaterialTheme.typography.labelMedium,
            color = palette.dimInk,
            modifier = Modifier.offset { IntOffset(-labelOffsetPx, 0) },
        )

        Box(
            modifier = Modifier
                .fillMaxWidth(0.56f)
                .fillMaxHeight(0.56f)
                .clip(CircleShape)
                .then(
                    if (spotlightTurn != null) {
                        Modifier.clickable { onTapSpotlight(spotlightTurn.id) }
                    } else {
                        Modifier
                    }
                )
                .padding(horizontal = 16.dp, vertical = 10.dp)
                .semantics {
                    if (spotlightTurn != null) {
                        contentDescription = "Current translation. Tap to view full turn in conversation log."
                    }
                }
                .testTag("radar_center_spotlight"),
            contentAlignment = Alignment.Center,
        ) {
            AnimatedContent(
                targetState = spotlightTurn,
                contentKey = { it?.id },
                transitionSpec = {
                    if (reducedMotion) {
                        EnterTransition.None togetherWith ExitTransition.None
                    } else {
                        fadeIn(tween(180)) togetherWith fadeOut(tween(120))
                    }
                },
                label = "radarSpotlightCrossfade",
            ) { activeTurn ->
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center,
                ) {
                    if (activeTurn != null && activeTurn.translatedText.isNotBlank()) {
                        val spkColor = palette.colorForSpeaker(activeTurn.speakerId)
                        val spkName = speakers[activeTurn.speakerId]?.displayName()
                            ?: activeTurn.speakerLabel.ifBlank { "Speaker ${activeTurn.speakerId + 1}" }
                        val window = remember(
                            activeTurn.id,
                            activeTurn.translatedText,
                            activeTurn.wordSpans,
                            activeTurn.activeWordIndex,
                            activeTurn.spokenWordCount,
                            activeTurn.stage,
                            largeText,
                        ) {
                            buildSpotlightWindow(activeTurn, largeText)
                        }
                        val len = window.displayText.length
                        val (fontSize, lineHeight, maxLines) = when {
                            len <= 44 -> Triple(
                                if (largeText) 24.sp else 20.sp,
                                if (largeText) 30.sp else 26.sp,
                                3,
                            )
                            len <= 95 -> Triple(
                                if (largeText) 20.sp else 17.sp,
                                if (largeText) 25.sp else 22.sp,
                                3,
                            )
                            else -> Triple(
                                if (largeText) 17.sp else 15.sp,
                                if (largeText) 21.sp else 19.sp,
                                4,
                            )
                        }
                        Text(
                            text = spkName,
                            style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                            color = spkColor,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            textAlign = TextAlign.Center,
                        )
                        Spacer(modifier = Modifier.height(4.dp))
                        AudioLockedTranslationText(
                            translatedText = window.displayText,
                            wordSpans = window.wordSpans,
                            activeWordIndex = window.activeWordIndex,
                            spokenWordCount = window.spokenWordCount,
                            highlightEnabled = highlightEnabled,
                            speakerColor = spkColor,
                            isPlayingOrWaiting = activeTurn.stage == TurnStage.PLAYING ||
                                activeTurn.stage == TurnStage.WAITING_TURN,
                            style = MaterialTheme.typography.headlineSmall.copy(
                                fontFamily = FontFamily.Serif,
                                fontSize = fontSize,
                                lineHeight = lineHeight,
                                lineBreak = LineBreak.Heading,
                            ),
                            textAlign = TextAlign.Center,
                            maxLines = maxLines,
                            overflow = TextOverflow.Ellipsis,
                        )
                        if (window.wasTruncated) {
                            Spacer(modifier = Modifier.height(4.dp))
                            Text(
                                text = "Tap to read full",
                                style = MaterialTheme.typography.labelSmall,
                                color = palette.dimInk,
                            )
                        }
                    }
                }
            }
        }

        RadarPlacedSpeakerPills(
            speakerList = speakerList,
            headingDegFlow = headingDegFlow,
            nowMs = nowMs,
            badgeRadius = badgeRadius,
            focusedSpeakerId = focusedSpeakerId,
            bgColor = bgColor,
            inkColor = inkColor,
            onTapSpeaker = onTapSpeaker,
            onLongPressSpeaker = onLongPressSpeaker,
        )

        unplacedSpeakers.forEachIndexed { idx, spk ->
            val rawCornerX = -0.40f * widthPx + idx * with(density) { 46.dp.toPx() }
            val rawCornerY = 0.37f * heightPx
            val cornerX = if (rawCornerX.isFinite()) rawCornerX.roundToInt() else 0
            val cornerY = if (rawCornerY.isFinite()) rawCornerY.roundToInt() else 0
            val desc = "Rename ${spk.displayName()}, no direction"
            SpeakerRadarPill(
                label = spk.badgeText(),
                color = palette.colorForSpeaker(spk.id),
                cardColor = palette.radarCard,
                bgColor = bgColor,
                inkColor = inkColor,
                dashed = true,
                voicePlaying = spk.isVoicePlaying,
                isFocused = focusedSpeakerId == spk.id,
                contentDesc = desc,
                onClick = { onTapSpeaker(spk.id) },
                onLongClick = { onLongPressSpeaker(spk.id) },
                modifier = Modifier
                    .offset { IntOffset(cornerX, cornerY) }
                    .testTag("radar_speaker_${spk.id}"),
            )
        }

        RadarCompassResetButton(
            headingDegFlow = headingDegFlow,
            onSetTwelveOClock = onSetTwelveOClock,
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(top = 8.dp, end = 10.dp),
        )
    }
}

@Composable
private fun RadarCompassResetButton(
    headingDegFlow: StateFlow<Float>,
    onSetTwelveOClock: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val headingDeg by headingDegFlow.collectAsStateWithLifecycle()
    val safeHeading = if (headingDeg.isFinite()) headingDeg else 0f
    val showCompass = abs(safeHeading) >= 5f
    val needleAngle by animateFloatAsState(
        targetValue = -safeHeading,
        animationSpec = tween(durationMillis = 120),
        label = "compassNeedleAngle",
    )
    val surfaceBg = MaterialTheme.colorScheme.surfaceContainerHigh
    val southColor = palette.dimInk.copy(alpha = 0.78f)
    val northRed = Color(0xFFE53935)

    AnimatedVisibility(
        visible = showCompass,
        enter = fadeIn(tween(150)) + scaleIn(initialScale = 0.85f, animationSpec = tween(150)),
        exit = fadeOut(tween(150)) + scaleOut(targetScale = 0.85f, animationSpec = tween(150)),
        modifier = modifier,
    ) {
        Box(
            modifier = Modifier
                .size(48.dp)
                .clip(CircleShape)
                .clickable(onClick = onSetTwelveOClock)
                .semantics { contentDescription = "Reset 12 o'clock compass north" }
                .testTag("radar_compass_reset"),
            contentAlignment = Alignment.Center,
        ) {
            Box(
                modifier = Modifier
                    .size(40.dp)
                    .clip(CircleShape)
                    .background(surfaceBg)
                    .border(1.dp, palette.ringLine, CircleShape),
                contentAlignment = Alignment.Center,
            ) {
                Canvas(modifier = Modifier.size(28.dp)) {
                    val cx = size.width / 2f
                    val cy = size.height / 2f
                    val tipR = size.minDimension * 0.44f
                    val halfW = size.minDimension * 0.16f
                    val pivotR = size.minDimension * 0.08f
                    val rot = if (needleAngle.isFinite()) needleAngle else 0f

                    rotate(degrees = rot, pivot = Offset(cx, cy)) {
                        val northPath = Path().apply {
                            moveTo(cx, cy - tipR)
                            lineTo(cx + halfW, cy)
                            lineTo(cx - halfW, cy)
                            close()
                        }
                        val southPath = Path().apply {
                            moveTo(cx, cy + tipR)
                            lineTo(cx + halfW, cy)
                            lineTo(cx - halfW, cy)
                            close()
                        }
                        drawPath(path = northPath, color = northRed)
                        drawPath(path = southPath, color = southColor)
                        drawCircle(color = surfaceBg, radius = pivotR, center = Offset(cx, cy))
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun SpeakerRadarPill(
    label: String,
    color: Color,
    cardColor: Color,
    bgColor: Color,
    inkColor: Color,
    dashed: Boolean,
    voicePlaying: Boolean,
    isFocused: Boolean,
    contentDesc: String,
    onClick: () -> Unit,
    onLongClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val density = LocalDensity.current
    val dashEffect = remember(density) {
        with(density) { PathEffect.dashPathEffect(floatArrayOf(5.dp.toPx(), 4.dp.toPx()), 0f) }
    }
    Box(
        modifier = modifier
            .size(48.dp)
            .clip(CircleShape)
            .combinedClickable(
                onClick = onClick,
                onLongClick = onLongClick,
            )
            .semantics { contentDescription = contentDesc },
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.size(48.dp)) {
            val pillRadius = 20.dp.toPx()
            val c = Offset(size.width / 2f, size.height / 2f)

            if (voicePlaying || isFocused) {
                drawCircle(
                    color = cardColor,
                    radius = pillRadius + 3.dp.toPx(),
                    center = c,
                )
                drawCircle(
                    color = if (voicePlaying) inkColor else color,
                    radius = pillRadius + 4.dp.toPx(),
                    center = c,
                    style = Stroke(width = 2.4.dp.toPx()),
                )
            }

            drawCircle(
                color = if (dashed) cardColor else color,
                radius = pillRadius,
                center = c,
            )

            drawCircle(
                color = color,
                radius = pillRadius,
                center = c,
                style = Stroke(
                    width = 2.dp.toPx(),
                    pathEffect = if (dashed) dashEffect else null,
                ),
            )
        }
        Text(
            text = label,
            style = MaterialTheme.typography.labelLarge.copy(
                fontWeight = FontWeight.Bold,
                fontSize = 15.sp,
            ),
            color = if (dashed) color else bgColor,
            maxLines = 1,
        )
    }
}
