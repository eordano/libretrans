package com.libretrans.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.libretrans.domain.PipelineTelemetry
import com.libretrans.ui.theme.LocalAcousticPalette

@Composable
fun CollapsibleTelemetryStrip(
    telemetry: PipelineTelemetry,
    modifier: Modifier = Modifier,
) {
    var expanded by rememberSaveable { mutableStateOf(false) }
    val palette = LocalAcousticPalette.current
    val shape = RoundedCornerShape(14.dp)

    Column(
        modifier = modifier
            .testTag("telemetry_strip")
            .fillMaxWidth()
            .clip(shape)
            .background(MaterialTheme.colorScheme.surfaceContainerLow)
            .border(1.dp, palette.hairline, shape)
            .clickable { expanded = !expanded }
            .padding(horizontal = 12.dp, vertical = 8.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            val ttfaLabel = if (telemetry.ttfaMs > 0) "${telemetry.ttfaMs} ms" else "—"
            val eouLabel = if (telemetry.eouScore > 0f) "%.2f".format(telemetry.eouScore) else "—"
            val fallbackTag = if (telemetry.fallbackTriggered) " · Fallback" else ""
            Text(
                text = "TTFA $ttfaLabel · EOU $eouLabel · Ep ${telemetry.epoch} · ${telemetry.thermal.label}$fallbackTag",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Icon(
                imageVector = if (expanded) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                contentDescription = if (expanded) "Collapse telemetry" else "Expand telemetry",
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        AnimatedVisibility(visible = expanded) {
            Column(modifier = Modifier.padding(top = 8.dp)) {
                val sum = (telemetry.vadMs + telemetry.sttMs + telemetry.eouMs + telemetry.mtMs + telemetry.ttsMs)
                    .coerceAtLeast(1L)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp)
                        .clip(RoundedCornerShape(3.dp)),
                    horizontalArrangement = Arrangement.spacedBy(2.dp),
                ) {
                    StageBarSegment(
                        weight = (telemetry.vadMs + telemetry.eouMs).coerceAtLeast(1L).toFloat() / sum,
                        color = palette.idle,
                    )
                    StageBarSegment(
                        weight = telemetry.sttMs.coerceAtLeast(1L).toFloat() / sum,
                        color = palette.listening,
                    )
                    StageBarSegment(
                        weight = telemetry.mtMs.coerceAtLeast(1L).toFloat() / sum,
                        color = palette.translating,
                    )
                    StageBarSegment(
                        weight = telemetry.ttsMs.coerceAtLeast(1L).toFloat() / sum,
                        color = palette.speaking,
                    )
                }
                Spacer(modifier = Modifier.height(6.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = "VAD ${telemetry.vadMs} · STT ${telemetry.sttMs} · MT ${telemetry.mtMs} · TTS ${telemetry.ttsMs} ms",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Text(
                        text = "${telemetry.ramMb} MB",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = "${telemetry.isaLabel} · ${telemetry.kernelLabel}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.85f),
                )
            }
        }
    }
}

@Composable
private fun androidx.compose.foundation.layout.RowScope.StageBarSegment(
    weight: Float,
    color: androidx.compose.ui.graphics.Color,
) {
    Box(
        modifier = Modifier
            .weight(weight.coerceAtLeast(0.05f))
            .height(6.dp)
            .background(color),
    )
}
