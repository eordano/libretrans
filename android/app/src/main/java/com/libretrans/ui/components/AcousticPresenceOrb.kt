package com.libretrans.ui.components

import android.provider.Settings
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.GraphicEq
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.RecordVoiceOver
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.libretrans.domain.AcousticState
import com.libretrans.ui.theme.LocalAcousticPalette
import kotlin.math.PI
import kotlin.math.sin

@Composable
fun AcousticPresenceOrb(
    state: AcousticState,
    isListening: Boolean,
    rmsLevel: Float,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val context = LocalContext.current
    val reducedMotion = remember(context) {
        runCatching {
            Settings.Global.getFloat(
                context.contentResolver,
                Settings.Global.ANIMATOR_DURATION_SCALE,
                1f,
            ) == 0f
        }.getOrDefault(false)
    }

    val targetColor = palette.colorForState(state)
    val stateColor by animateColorAsState(
        targetValue = targetColor,
        animationSpec = tween(220),
        label = "orbStateColor",
    )

    val smoothedRms by animateFloatAsState(
        targetValue = (rmsLevel * 6.5f).coerceIn(0f, 1f),
        animationSpec = tween(90),
        label = "smoothedRms",
    )

    val phase = if (reducedMotion || state == AcousticState.IDLE) {
        0f
    } else {
        val infinite = rememberInfiniteTransition(label = "acousticOrbPhase")
        val p by infinite.animateFloat(
            initialValue = 0f,
            targetValue = 1f,
            animationSpec = infiniteRepeatable(
                animation = tween(durationMillis = 2200, easing = LinearEasing),
                repeatMode = RepeatMode.Restart,
            ),
            label = "phaseValue",
        )
        p
    }

    val desc = if (isListening) "Pause live translation (${state.label})" else "Start live translation"

    Box(
        modifier = modifier
            .size(104.dp)
            .semantics { contentDescription = desc },
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.size(104.dp)) {
            val center = Offset(size.width / 2f, size.height / 2f)
            val baseRadius = 38.dp.toPx()

            when (state) {
                AcousticState.IDLE -> {
                    drawCircle(
                        color = stateColor.copy(alpha = 0.22f),
                        radius = baseRadius + 5.dp.toPx(),
                        center = center,
                        style = Stroke(width = 1.5.dp.toPx()),
                    )
                }

                AcousticState.LISTENING, AcousticState.REPLY_ALOUD -> {
                    val pulse = if (reducedMotion) 0.3f else (0.5f + 0.5f * sin(phase * 2.0 * PI)).toFloat()
                    val outerR = baseRadius + (8.dp.toPx() + smoothedRms * 12.dp.toPx() + pulse * 3.dp.toPx())
                    drawCircle(
                        color = stateColor.copy(alpha = 0.14f + smoothedRms * 0.16f),
                        radius = outerR,
                        center = center,
                    )
                    drawCircle(
                        color = stateColor.copy(alpha = 0.45f + smoothedRms * 0.35f),
                        radius = baseRadius + 4.dp.toPx() + smoothedRms * 5.dp.toPx(),
                        center = center,
                        style = Stroke(width = 2.dp.toPx()),
                    )
                }

                AcousticState.TRANSLATING -> {
                    val sweepStart = phase * 360f
                    val arcR = baseRadius + 7.dp.toPx()
                    drawCircle(
                        color = stateColor.copy(alpha = 0.16f),
                        radius = arcR,
                        center = center,
                        style = Stroke(width = 2.dp.toPx()),
                    )
                    drawArc(
                        color = stateColor,
                        startAngle = sweepStart,
                        sweepAngle = 110f,
                        useCenter = false,
                        topLeft = Offset(center.x - arcR, center.y - arcR),
                        size = Size(arcR * 2f, arcR * 2f),
                        style = Stroke(width = 3.dp.toPx(), cap = StrokeCap.Round),
                    )
                }

                AcousticState.SPEAKING -> {
                    val wave1 = if (reducedMotion) 0.5f else (0.5f + 0.5f * sin(phase * 4.0 * PI)).toFloat()
                    drawCircle(
                        color = stateColor.copy(alpha = 0.18f),
                        radius = baseRadius + 10.dp.toPx() + wave1 * 4.dp.toPx(),
                        center = center,
                    )
                    drawCircle(
                        color = stateColor.copy(alpha = 0.72f),
                        radius = baseRadius + 5.dp.toPx(),
                        center = center,
                        style = Stroke(width = 2.5.dp.toPx()),
                    )
                }

                AcousticState.BARGE_IN -> {
                    drawCircle(
                        color = stateColor.copy(alpha = 0.28f),
                        radius = baseRadius + 12.dp.toPx(),
                        center = center,
                    )
                    drawCircle(
                        color = stateColor,
                        radius = baseRadius + 6.dp.toPx(),
                        center = center,
                        style = Stroke(width = 3.dp.toPx()),
                    )
                }
            }
        }

        val coreContainerColor = if (isListening) {
            stateColor
        } else {
            MaterialTheme.colorScheme.surfaceContainerHighest
        }
        val iconTint = if (isListening) {
            Color(0xFF050B11)
        } else {
            MaterialTheme.colorScheme.onSurface
        }

        Box(
            modifier = Modifier
                .size(72.dp)
                .clip(CircleShape)
                .background(coreContainerColor)
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = ripple(bounded = true),
                    role = Role.Button,
                    onClick = onClick,
                ),
            contentAlignment = Alignment.Center,
        ) {
            val icon = when {
                !isListening -> Icons.Rounded.Mic
                state == AcousticState.SPEAKING -> Icons.Rounded.GraphicEq
                state == AcousticState.REPLY_ALOUD -> Icons.Rounded.RecordVoiceOver
                else -> Icons.Rounded.Pause
            }
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = iconTint,
                modifier = Modifier.size(30.dp),
            )
        }
    }
}
