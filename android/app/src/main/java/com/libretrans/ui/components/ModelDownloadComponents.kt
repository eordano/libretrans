package com.libretrans.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.CloudDone
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Storage
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.libretrans.domain.BuiltInModelDescriptor
import com.libretrans.domain.LanguageOption
import com.libretrans.domain.ModelDownloadPlan
import com.libretrans.domain.ModelDownloadQueueState
import com.libretrans.domain.ModelPackDescriptor
import com.libretrans.domain.ModelPackState
import com.libretrans.domain.ModelWarmupStageStatus
import com.libretrans.domain.ModelWarmupState
import com.libretrans.domain.RuntimeMode
import com.libretrans.domain.StorageStatus
import com.libretrans.engine.ModelPackManager
import com.libretrans.engine.ModelRequirementsResolver
import com.libretrans.ui.theme.LocalAcousticPalette
import kotlin.math.roundToInt

fun formatStorageMb(mb: Int): String {
    val safe = mb.coerceAtLeast(0)
    return if (safe >= 1024) {
        "%.1f GB".format(safe / 1024f)
    } else {
        "$safe MB"
    }
}

fun formatByteCount(bytes: Long): String {
    val safe = bytes.coerceAtLeast(0L)
    val mb = safe / (1024f * 1024f)
    return when {
        mb >= 1024f -> "%.1f GB".format(mb / 1024f)
        mb >= 1f -> "${mb.roundToInt()} MB"
        safe >= 1024L -> "${(safe / 1024L).coerceAtLeast(1L)} KB"
        else -> "0 MB"
    }
}

@Composable
fun ModelReadinessCard(
    plan: ModelDownloadPlan,
    queue: ModelDownloadQueueState,
    storageStatus: StorageStatus,
    onDownloadMissing: (includeRecommended: Boolean) -> Unit,
    onDownloadRecommendedOnly: () -> Unit,
    onCancelDownloads: () -> Unit,
    onRetryFailed: () -> Unit,
    onOpenPacks: () -> Unit,
    onWarmUpModels: () -> Unit = {},
    isWarmingUp: Boolean = false,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    var includeRecommended by rememberSaveable { mutableStateOf(false) }

    // Active download state always takes precedence so user sees live progress clearly.
    if (queue.active) {
        val activeNum = (queue.completedCount + 1).coerceAtMost(queue.totalCount.coerceAtLeast(1))
        val activePct = (queue.activePackProgress * 100f).roundToInt().coerceIn(0, 100)
        val overallPct = queue.overallProgress.let { if (it.isFinite()) it.coerceIn(0f, 1f) else 0f }
        val cardShape = RoundedCornerShape(14.dp)

        Column(
            modifier = modifier
                .fillMaxWidth()
                .clip(cardShape)
                .background(palette.radarCard)
                .border(1.dp, palette.listening.copy(alpha = 0.45f), cardShape)
                .padding(14.dp)
                .testTag("model_readiness_card"),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.weight(1f),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Download,
                        contentDescription = null,
                        tint = palette.listening,
                        modifier = Modifier.size(18.dp),
                    )
                    Text(
                        text = "Downloading $activeNum/${queue.totalCount} · ${queue.activePackTitle} ($activePct%)",
                        style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
            LinearProgressIndicator(
                progress = { overallPct },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(RoundedCornerShape(3.dp)),
                color = palette.listening,
                trackColor = palette.raisedControl,
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = "${formatByteCount(queue.downloadedBytes)} / ${formatByteCount(queue.totalBytesEstimate)}",
                    style = MaterialTheme.typography.labelMedium,
                    color = palette.dimInk,
                )
                OutlinedButton(
                    onClick = onCancelDownloads,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 4.dp),
                    modifier = Modifier
                        .heightIn(min = 36.dp)
                        .testTag("cancel_model_downloads_btn"),
                ) {
                    Text("Cancel", style = MaterialTheme.typography.labelMedium)
                }
            }
        }
        return
    }

    // Calm, compact single-line status when all required offline models are ready.
    if (plan.isOfflineReady) {
        val cardShape = RoundedCornerShape(14.dp)
        Column(
            modifier = modifier
                .fillMaxWidth()
                .clip(cardShape)
                .background(palette.radarCard)
                .border(1.dp, palette.hairline, cardShape)
                .padding(horizontal = 14.dp, vertical = 10.dp)
                .testTag("model_readiness_card"),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(
                    imageVector = Icons.Rounded.CheckCircle,
                    contentDescription = null,
                    tint = palette.speaking,
                    modifier = Modifier.size(18.dp),
                )
                Text(
                    text = if (plan.installedPairCount > 0) {
                        "Model health check OK · ${plan.installedPairCount} ${if (plan.installedPairCount == 1) "pair" else "pairs"} ready"
                    } else {
                        "Model health check OK · all ready"
                    },
                    style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                    color = MaterialTheme.colorScheme.onSurface,
                    modifier = Modifier.weight(1f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = if (isWarmingUp) "Warming…" else "Warm up",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = if (isWarmingUp) palette.dimInk else palette.speaking,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(enabled = !isWarmingUp, onClick = onWarmUpModels)
                        .padding(horizontal = 8.dp, vertical = 4.dp)
                        .testTag("warmup_models_btn"),
                )
                Text(
                    text = "Manage",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = palette.listening,
                    modifier = Modifier
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(onClick = onOpenPacks)
                        .padding(horizontal = 8.dp, vertical = 4.dp),
                )
            }
            if (plan.recommendedMissing.isNotEmpty()) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = "${plan.recommendedMissing.size} optional ${if (plan.recommendedMissing.size == 1) "enhancement" else "enhancements"} (${formatStorageMb(plan.totalRecommendedMb)})",
                        style = MaterialTheme.typography.bodySmall,
                        color = palette.dimInk,
                        modifier = Modifier.weight(1f),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = "Add",
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                        color = palette.listening,
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .clickable(onClick = onDownloadRecommendedOnly)
                            .padding(horizontal = 8.dp, vertical = 4.dp),
                    )
                }
            }
        }
        return
    }

    // Missing required models or unsupported offline pair card.
    val selectedMb = plan.totalRequiredMb + if (includeRecommended) plan.totalRecommendedMb else 0
    val hasKnownStorage = storageStatus.availableMb > 0
    val neededWithBufferMb = selectedMb + ModelPackManager.DISK_SAFETY_BUFFER_MB
    val storageTight = plan.requiredMissing.isNotEmpty() && hasKnownStorage && storageStatus.availableMb < neededWithBufferMb
    val cardShape = RoundedCornerShape(14.dp)

    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(cardShape)
            .background(palette.radarCard)
            .border(1.dp, palette.translating.copy(alpha = 0.45f), cardShape)
            .padding(14.dp)
            .testTag("model_readiness_card"),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.Top,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Icon(
                imageVector = if (plan.requiredMissing.isNotEmpty()) Icons.Rounded.Download else Icons.Rounded.WarningAmber,
                contentDescription = null,
                tint = palette.translating,
                modifier = Modifier
                    .padding(top = 2.dp)
                    .size(18.dp),
            )
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = if (plan.requiredMissing.isNotEmpty()) {
                        val n = plan.requiredMissing.size
                        "$n ${if (n == 1) "pack" else "packs"} needed (${formatStorageMb(plan.totalRequiredMb)}) for your current settings"
                    } else {
                        "Online Server mode required for selected language"
                    },
                    style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.onSurface,
                )
                if (plan.triggerReason.isNotBlank()) {
                    Text(
                        text = plan.triggerReason,
                        style = MaterialTheme.typography.labelMedium,
                        color = palette.translating,
                    )
                }
            }
        }

        if (plan.unsupportedPairs.isNotEmpty()) {
            val pairList = plan.unsupportedPairs.joinToString(", ") {
                ModelRequirementsResolver.formatPairLabel(it)
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(palette.warningBg)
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
                    text = "$pairList has no offline .pte pack yet — use Server mode for this pair.",
                    style = MaterialTheme.typography.bodySmall,
                    color = palette.warningInk,
                )
            }
        }

        if (plan.unsupportedTtsLang != null) {
            val langName = LanguageOption.byCode(plan.unsupportedTtsLang).displayName
            Text(
                text = "Offline voice output for $langName is not yet available (text translation only).",
                style = MaterialTheme.typography.bodySmall,
                color = palette.dimInk,
            )
        }

        if (plan.requiredMissing.isNotEmpty()) {
            val missingHuman = plan.requiredMissing
                .map { humanCapabilityLabel(it) }
                .distinct()
                .joinToString(" · ")
            Text(
                text = missingHuman,
                style = MaterialTheme.typography.bodySmall,
                color = palette.dimInk,
            )
        }

        if (plan.recommendedMissing.isNotEmpty() && plan.requiredMissing.isNotEmpty()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(MaterialTheme.colorScheme.surfaceContainerLow)
                    .clickable { includeRecommended = !includeRecommended }
                    .padding(horizontal = 6.dp, vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Checkbox(
                    checked = includeRecommended,
                    onCheckedChange = { includeRecommended = it },
                )
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Also include ${plan.recommendedMissing.size} recommended (${formatStorageMb(plan.totalRecommendedMb)})",
                        style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Medium),
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Text(
                        text = plan.recommendedMissing.map { humanCapabilityLabel(it) }.distinct().joinToString(" · "),
                        style = MaterialTheme.typography.labelSmall,
                        color = palette.dimInk,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }
        }

        if (plan.requiredMissing.isNotEmpty() && hasKnownStorage) {
            StorageMeterRow(
                availableMb = storageStatus.availableMb,
                requiredMb = selectedMb,
                storageTight = storageTight,
            )
        }

        val errMsg = queue.lastError
        if (!errMsg.isNullOrBlank()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(palette.bargeIn.copy(alpha = 0.12f))
                    .padding(horizontal = 10.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(
                    imageVector = Icons.Rounded.ErrorOutline,
                    contentDescription = null,
                    tint = palette.bargeIn,
                    modifier = Modifier.size(16.dp),
                )
                Text(
                    text = errMsg,
                    style = MaterialTheme.typography.bodySmall,
                    color = palette.bargeIn,
                    modifier = Modifier.weight(1f),
                )
                if (queue.failedPackErrors.isNotEmpty()) {
                    Text(
                        text = "Retry",
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                        color = palette.bargeIn,
                        modifier = Modifier
                            .clip(RoundedCornerShape(6.dp))
                            .clickable(onClick = onRetryFailed)
                            .padding(horizontal = 6.dp, vertical = 2.dp),
                    )
                }
            }
        }

        if (plan.requiredMissing.isNotEmpty()) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Button(
                    onClick = { onDownloadMissing(includeRecommended) },
                    enabled = !storageTight,
                    contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp),
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 44.dp)
                        .testTag("download_all_needed_btn"),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Download,
                        contentDescription = null,
                        modifier = Modifier.size(17.dp),
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = "Download All Needed (${formatStorageMb(selectedMb)})",
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                TextButton(
                    onClick = onOpenPacks,
                    modifier = Modifier.heightIn(min = 44.dp),
                ) {
                    Text("Manage")
                }
            }
        }
    }
}

@Composable
private fun StorageMeterRow(
    availableMb: Int,
    requiredMb: Int,
    storageTight: Boolean,
) {
    val palette = LocalAcousticPalette.current
    val neededWithBuffer = requiredMb + ModelPackManager.DISK_SAFETY_BUFFER_MB
    val frac = if (availableMb > 0) {
        (requiredMb.toFloat() / availableMb.toFloat()).coerceIn(0.04f, 1f)
    } else {
        1f
    }
    val tint = if (storageTight) palette.bargeIn else palette.dimInk

    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                Icon(
                    imageVector = Icons.Rounded.Storage,
                    contentDescription = null,
                    tint = tint,
                    modifier = Modifier.size(14.dp),
                )
                Text(
                    text = "${formatStorageMb(availableMb)} free",
                    style = MaterialTheme.typography.labelSmall,
                    color = tint,
                )
            }
            Text(
                text = if (storageTight) {
                    "Need ${formatStorageMb(neededWithBuffer - availableMb)} more free"
                } else {
                    "Uses ${formatStorageMb(requiredMb)}"
                },
                style = MaterialTheme.typography.labelSmall,
                color = tint,
            )
        }
        LinearProgressIndicator(
            progress = { frac },
            modifier = Modifier
                .fillMaxWidth()
                .height(4.dp)
                .clip(RoundedCornerShape(2.dp)),
            color = if (storageTight) palette.bargeIn else palette.speaking.copy(alpha = 0.75f),
            trackColor = palette.raisedControl,
        )
    }
}

@Composable
fun BuiltInModelsStrip(
    builtInModels: List<BuiltInModelDescriptor>,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val cardShape = RoundedCornerShape(12.dp)
    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(cardShape)
            .background(palette.radarCard)
            .border(1.dp, palette.hairline, cardShape)
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Icon(
                imageVector = Icons.Rounded.CloudDone,
                contentDescription = null,
                tint = palette.speaking,
                modifier = Modifier.size(16.dp),
            )
            Text(
                text = "Built-in capabilities · Ready",
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurface,
            )
        }
        for (model in builtInModels) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = builtInHumanName(model.id, model.title),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                Text(
                    text = model.title,
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.dimInk,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

private fun builtInHumanName(id: String, fallback: String): String = when (id) {
    "builtin_silero_vad" -> "Voice Activity Detection"
    "builtin_redimnet2_b3" -> "Voice Signature Detection"
    "builtin_fasttext_lid" -> "Language Detection"
    "builtin_neutts_assets" -> "Voice Phonemizer & Stock Voices"
    else -> fallback
}

@Composable
fun SettingsFloatingModelPrompt(
    plan: ModelDownloadPlan,
    onDownloadAll: () -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val shape = RoundedCornerShape(16.dp)
    Surface(
        shape = shape,
        color = MaterialTheme.colorScheme.surfaceContainerHighest,
        tonalElevation = 6.dp,
        shadowElevation = 6.dp,
        modifier = modifier
            .fillMaxWidth()
            .border(1.dp, palette.translating.copy(alpha = 0.55f), shape)
            .testTag("settings_floating_model_prompt"),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = plan.triggerReason.ifBlank { "Offline models needed" },
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Text(
                    text = "${plan.requiredMissing.size} ${if (plan.requiredMissing.size == 1) "pack" else "packs"} (${formatStorageMb(plan.totalRequiredMb)}) needed for On-Device",
                    style = MaterialTheme.typography.bodySmall,
                    color = palette.dimInk,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            FilledTonalButton(
                onClick = onDownloadAll,
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                modifier = Modifier.heightIn(min = 38.dp),
            ) {
                Text("Download")
            }
            IconButton(onClick = onDismiss, modifier = Modifier.size(36.dp)) {
                Icon(
                    imageVector = Icons.Rounded.Close,
                    contentDescription = "Dismiss",
                    tint = palette.dimInk,
                    modifier = Modifier.size(18.dp),
                )
            }
        }
    }
}

@Composable
fun LiveOfflineModelsBanner(
    plan: ModelDownloadPlan,
    queue: ModelDownloadQueueState,
    storageStatus: StorageStatus,
    onDownloadAll: () -> Unit,
    onCancelDownloads: () -> Unit,
    onRetryFailed: () -> Unit,
    onSwitchToServer: () -> Unit,
    onOpenSettings: () -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val shape = RoundedCornerShape(16.dp)
    val borderTint = if (queue.active) palette.listening.copy(alpha = 0.55f) else palette.translating.copy(alpha = 0.55f)

    Surface(
        shape = shape,
        color = palette.radarCard,
        tonalElevation = 4.dp,
        shadowElevation = 4.dp,
        modifier = modifier
            .fillMaxWidth()
            .border(1.dp, borderTint, shape)
            .testTag("live_offline_models_banner"),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(
                    imageVector = if (queue.active) Icons.Rounded.Download else Icons.Rounded.WarningAmber,
                    contentDescription = null,
                    tint = if (queue.active) palette.listening else palette.translating,
                    modifier = Modifier.size(18.dp),
                )
                Text(
                    text = when {
                        queue.active -> {
                            val activeNum = (queue.completedCount + 1).coerceAtMost(queue.totalCount.coerceAtLeast(1))
                            val pct = (queue.activePackProgress * 100f).roundToInt().coerceIn(0, 100)
                            "Downloading $activeNum/${queue.totalCount} · ${queue.activePackTitle} ($pct%)"
                        }
                        plan.requiredMissing.isNotEmpty() ->
                            "On-device models needed (${formatStorageMb(plan.totalRequiredMb)})"
                        else ->
                            "Language pair requires Server mode"
                    },
                    style = MaterialTheme.typography.titleSmall,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                IconButton(
                    onClick = onDismiss,
                    modifier = Modifier.size(32.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Close,
                        contentDescription = "Dismiss",
                        tint = palette.dimInk,
                        modifier = Modifier.size(16.dp),
                    )
                }
            }

            if (queue.active) {
                LinearProgressIndicator(
                    progress = { queue.overallProgress.let { if (it.isFinite()) it.coerceIn(0f, 1f) else 0f } },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp)
                        .clip(RoundedCornerShape(3.dp)),
                    color = palette.listening,
                    trackColor = palette.raisedControl,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = "${formatByteCount(queue.downloadedBytes)} / ${formatByteCount(queue.totalBytesEstimate)}",
                        style = MaterialTheme.typography.labelMedium,
                        color = palette.dimInk,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        TextButton(onClick = onSwitchToServer) {
                            Text("Use Server")
                        }
                        OutlinedButton(
                            onClick = onCancelDownloads,
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                            modifier = Modifier.heightIn(min = 36.dp),
                        ) {
                            Text("Cancel")
                        }
                    }
                }
            } else {
                val summary = buildString {
                    if (plan.requiredMissing.isNotEmpty()) {
                        append(plan.requiredMissing.map { humanCapabilityLabel(it) }.distinct().joinToString(" · "))
                    }
                    if (plan.unsupportedPairs.isNotEmpty()) {
                        if (isNotEmpty()) append(" · ")
                        val pairs = plan.unsupportedPairs.joinToString(", ") {
                            ModelRequirementsResolver.formatPairLabel(it)
                        }
                        append("$pairs requires Server mode")
                    }
                }
                if (summary.isNotBlank()) {
                    Text(
                        text = summary,
                        style = MaterialTheme.typography.bodySmall,
                        color = palette.dimInk,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                val errMsg = queue.lastError
                if (!errMsg.isNullOrBlank()) {
                    Text(
                        text = errMsg,
                        style = MaterialTheme.typography.bodySmall,
                        color = palette.bargeIn,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                val hasKnownStorage = storageStatus.availableMb > 0
                val storageTight = plan.requiredMissing.isNotEmpty() &&
                    hasKnownStorage &&
                    storageStatus.availableMb < plan.totalRequiredMb + ModelPackManager.DISK_SAFETY_BUFFER_MB
                if (storageTight) {
                    Text(
                        text = "Only ${formatStorageMb(storageStatus.availableMb)} free — need ${formatStorageMb(plan.totalRequiredMb + ModelPackManager.DISK_SAFETY_BUFFER_MB)}.",
                        style = MaterialTheme.typography.bodySmall,
                        color = palette.bargeIn,
                    )
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (plan.requiredMissing.isNotEmpty()) {
                        val isRetry = queue.failedPackErrors.isNotEmpty()
                        Button(
                            onClick = if (isRetry) onRetryFailed else onDownloadAll,
                            enabled = !storageTight,
                            contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                            modifier = Modifier
                                .weight(1f)
                                .heightIn(min = 40.dp)
                                .testTag("live_download_needed_btn"),
                        ) {
                            Icon(
                                imageVector = if (isRetry) Icons.Rounded.Refresh else Icons.Rounded.Download,
                                contentDescription = null,
                                modifier = Modifier.size(16.dp),
                            )
                            Spacer(modifier = Modifier.width(6.dp))
                            Text(
                                text = if (isRetry) "Retry Download" else "Download (${formatStorageMb(plan.totalRequiredMb)})",
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                    OutlinedButton(
                        onClick = onSwitchToServer,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                        modifier = Modifier
                            .then(if (plan.requiredMissing.isEmpty()) Modifier.weight(1f) else Modifier)
                            .heightIn(min = 40.dp)
                            .testTag("live_switch_server_btn"),
                    ) {
                        Text("Switch to Server", maxLines = 1)
                    }
                    IconButton(
                        onClick = onOpenSettings,
                        modifier = Modifier.size(38.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.FolderOpen,
                            contentDescription = "Manage models in Settings",
                            tint = palette.dimInk,
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun ModelStatusChip(
    pack: ModelPackDescriptor,
    isRequiredForSettings: Boolean,
    isRecommendedForSettings: Boolean,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val (label, tint) = when {
        pack.isBuiltIn -> "Built-in" to palette.speaking
        pack.state == ModelPackState.INSTALLED -> "Ready" to palette.speaking
        pack.state == ModelPackState.QUEUED -> "Queued" to palette.listening
        pack.state == ModelPackState.DOWNLOADING -> {
            val pct = (pack.progress * 100f).roundToInt().coerceIn(0, 99)
            "Downloading $pct%" to palette.listening
        }
        pack.state == ModelPackState.VERIFYING -> "Verifying" to palette.listening
        pack.state == ModelPackState.EXTRACTING -> "Extracting" to palette.listening
        pack.state == ModelPackState.FAILED || pack.state == ModelPackState.CHECKSUM_MISMATCH -> "Retry" to palette.bargeIn
        isRequiredForSettings -> "Needed" to palette.translating
        isRecommendedForSettings -> "Recommended" to palette.listening
        else -> "Optional" to palette.dimInk
    }
    PackPill(label = label, tint = tint, modifier = modifier)
}

@Composable
private fun PackPill(
    label: String,
    tint: Color,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(tint.copy(alpha = 0.14f))
            .padding(horizontal = 8.dp, vertical = 3.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        Box(
            modifier = Modifier
                .size(5.dp)
                .clip(CircleShape)
                .background(tint),
        )
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall.copy(
                fontWeight = FontWeight.SemiBold,
                fontSize = 11.5.sp,
            ),
            color = tint,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

private fun humanCapabilityLabel(pack: ModelPackDescriptor): String = when (pack.id) {
    ModelRequirementsResolver.PACK_PARAKEET_TDT_V3,
    ModelRequirementsResolver.PACK_COHERE_NANO -> "Speech Recognition"
    ModelRequirementsResolver.PACK_ZIPFORMER_FR -> "Speech Recognition (FR)"
    ModelRequirementsResolver.PACK_ZIPFORMER_EN -> "Speech Recognition (EN)"
    ModelRequirementsResolver.PACK_ZIPFORMER_DE -> "Speech Recognition (DE)"
    ModelRequirementsResolver.PACK_ZIPFORMER_ES -> "Speech Recognition (ES)"
    ModelRequirementsResolver.PACK_MARIAN_FR_EN -> "Translation (FR → EN)"
    ModelRequirementsResolver.PACK_MARIAN_DE_EN -> "Translation (DE → EN)"
    ModelRequirementsResolver.PACK_MARIAN_ES_EN -> "Translation (ES → EN)"
    ModelRequirementsResolver.PACK_MARIAN_ES_DE -> "Translation (ES → DE)"
    ModelRequirementsResolver.PACK_MARIAN_EN_ES -> "Translation (EN → ES)"
    ModelRequirementsResolver.PACK_MT_UNIVERSAL_HYMT,
    ModelRequirementsResolver.PACK_MT_UNIVERSAL_GEMMA -> "Universal Multilingual Translation"
    ModelRequirementsResolver.PACK_NEUTTS_BACKBONE,
    ModelRequirementsResolver.PACK_NEUTTS_DECODER,
    ModelRequirementsResolver.PACK_PIPER_EN,
    ModelRequirementsResolver.PACK_PIPER_DE,
    ModelRequirementsResolver.PACK_PIPER_ES,
    ModelRequirementsResolver.PACK_PIPER_FR -> "Voice Generation"
    ModelRequirementsResolver.PACK_NEUTTS_VOICE_ENCODER -> "Voice Cloning"
    ModelRequirementsResolver.PACK_SORTFORMER_V21 -> "Speaker Separation"
    ModelRequirementsResolver.PACK_TIGER_SMALL,
    ModelRequirementsResolver.PACK_WESEP_TSE -> "Overlap Voice Separation"
    else -> pack.title
}

@Composable
fun ModelWarmupStrip(
    state: ModelWarmupState,
    showModelDetails: Boolean = false,
    modifier: Modifier = Modifier,
) {
    if (!state.visible || state.stages.isEmpty()) return
    val palette = LocalAcousticPalette.current
    val shape = RoundedCornerShape(12.dp)
    val isFinished = !state.active && state.finishedRecently
    val accent = if (isFinished) palette.speaking else palette.listening
    val activeLabel = state.activeStage?.label
    val headerText = if (isFinished) {
        val secs = state.totalElapsedMs / 1000f
        when {
            state.totalElapsedMs == 0L -> "Ready · already warmed up"
            secs >= 0.1f -> "Ready (%.1fs)".format(secs)
            else -> "Ready"
        }
    } else if (activeLabel != null) {
        "Warming up · $activeLabel (${state.completedCount}/${state.totalCount})"
    } else {
        val modeTag = if (state.mode == RuntimeMode.OFFLINE_SME2) "on-device pipeline" else "server connection"
        "Warming up $modeTag (${state.completedCount}/${state.totalCount})…"
    }

    Column(
        modifier = modifier
            .fillMaxWidth()
            .clip(shape)
            .background(palette.radarCard)
            .border(1.dp, accent.copy(alpha = 0.38f), shape)
            .padding(horizontal = 12.dp, vertical = 9.dp)
            .testTag("model_warmup_strip"),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (isFinished) {
                Icon(
                    imageVector = Icons.Rounded.CheckCircle,
                    contentDescription = null,
                    tint = palette.speaking,
                    modifier = Modifier.size(16.dp),
                )
            } else {
                CircularProgressIndicator(
                    modifier = Modifier.size(15.dp),
                    strokeWidth = 2.dp,
                    color = palette.listening,
                )
            }
            Text(
                text = headerText,
                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f),
            )
            if (!isFinished) {
                val pct = (state.progress * 100f).roundToInt().coerceIn(0, 100)
                Text(
                    text = "$pct%",
                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = palette.listening,
                )
            } else {
                Icon(
                    imageVector = Icons.Rounded.Memory,
                    contentDescription = null,
                    tint = palette.dimInk,
                    modifier = Modifier.size(14.dp),
                )
            }
        }

        LinearProgressIndicator(
            progress = { if (isFinished) 1f else state.progress.coerceIn(0.06f, 1f) },
            modifier = Modifier
                .fillMaxWidth()
                .height(4.dp)
                .clip(RoundedCornerShape(2.dp)),
            color = accent,
            trackColor = palette.raisedControl,
        )

        if (showModelDetails) {
            Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                for (stage in state.stages) {
                    val rowTint = when (stage.status) {
                        ModelWarmupStageStatus.READY -> palette.speaking
                        ModelWarmupStageStatus.LOADING -> palette.listening
                        ModelWarmupStageStatus.FAILED -> palette.bargeIn
                        ModelWarmupStageStatus.PENDING, ModelWarmupStageStatus.SKIPPED -> palette.dimInk
                    }
                    val rightText = buildString {
                        if (stage.modelDetail.isNotBlank()) append(stage.modelDetail)
                        when {
                            stage.status == ModelWarmupStageStatus.READY && stage.elapsedMs > 0L -> {
                                if (isNotEmpty()) append(" · ")
                                append("${stage.elapsedMs} ms")
                            }
                            stage.status == ModelWarmupStageStatus.READY -> {
                                if (isNotEmpty()) append(" · ")
                                append("ready")
                            }
                            stage.status == ModelWarmupStageStatus.LOADING -> {
                                if (isNotEmpty()) append(" · ")
                                append("loading…")
                            }
                            stage.status == ModelWarmupStageStatus.FAILED -> {
                                if (isNotEmpty()) append(" · ")
                                append("unavailable")
                            }
                            else -> Unit
                        }
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.weight(1f),
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(6.dp)
                                    .clip(CircleShape)
                                    .background(rowTint),
                            )
                            Text(
                                text = stage.label,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurface,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        if (rightText.isNotBlank()) {
                            Text(
                                text = rightText,
                                style = MaterialTheme.typography.labelSmall,
                                color = rowTint,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                }
            }
        } else if (!isFinished) {
            val remaining = state.stages
                .filter { it.status == ModelWarmupStageStatus.LOADING || it.status == ModelWarmupStageStatus.PENDING }
                .joinToString(" · ") { it.label }
            if (remaining.isNotBlank()) {
                Text(
                    text = remaining,
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.dimInk,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}
