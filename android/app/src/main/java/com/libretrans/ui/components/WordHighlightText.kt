package com.libretrans.ui.components

import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import com.libretrans.nativecore.WordAudioSpan
import com.libretrans.ui.theme.LocalAcousticPalette

private fun findWordIndexForOffset(ranges: List<IntRange>, charOffset: Int): Int {
    if (ranges.isEmpty()) return 0
    for (i in ranges.indices) {
        val r = ranges[i]
        if (charOffset in r) return i
        if (charOffset < r.first) return i
    }
    return ranges.lastIndex
}

private fun computePlainWordRanges(text: String): List<IntRange> {
    val ranges = ArrayList<IntRange>()
    var i = 0
    while (i < text.length) {
        while (i < text.length && text[i].isWhitespace()) i++
        if (i >= text.length) break
        val start = i
        while (i < text.length && !text[i].isWhitespace()) i++
        ranges.add(start until i)
    }
    return ranges
}

@Composable
fun AudioLockedTranslationText(
    translatedText: String,
    wordSpans: List<WordAudioSpan>,
    activeWordIndex: Int,
    spokenWordCount: Int,
    highlightEnabled: Boolean,
    speakerColor: Color = LocalAcousticPalette.current.listening,
    isPlayingOrWaiting: Boolean = false,
    style: TextStyle = MaterialTheme.typography.bodyLarge,
    textAlign: TextAlign = TextAlign.Start,
    maxLines: Int = Int.MAX_VALUE,
    overflow: TextOverflow = TextOverflow.Clip,
    onWordTap: ((Int) -> Unit)? = null,
    modifier: Modifier = Modifier,
) {
    val palette = LocalAcousticPalette.current
    val onSurface = MaterialTheme.colorScheme.onSurface
    val haptic = LocalHapticFeedback.current
    var layoutResult by remember { mutableStateOf<TextLayoutResult?>(null) }

    val currentOnWordTap by rememberUpdatedState(onWordTap)

    if (!highlightEnabled || wordSpans.isEmpty()) {
        val plainRanges = remember(translatedText, onWordTap != null) {
            if (onWordTap != null) computePlainWordRanges(translatedText) else emptyList()
        }
        val tapMod = if (onWordTap != null) {
            Modifier.pointerInput(plainRanges) {
                detectTapGestures { pos ->
                    val lr = layoutResult ?: return@detectTapGestures
                    val charOffset = runCatching { lr.getOffsetForPosition(pos) }.getOrNull() ?: return@detectTapGestures
                    val idx = findWordIndexForOffset(plainRanges, charOffset)
                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    currentOnWordTap?.invoke(idx)
                }
            }
        } else {
            Modifier
        }
        Text(
            text = translatedText,
            style = style,
            color = if (isPlayingOrWaiting && activeWordIndex < 0 && spokenWordCount <= 0) palette.upcomingWordInk else onSurface,
            textAlign = textAlign,
            maxLines = maxLines,
            overflow = overflow,
            onTextLayout = { layoutResult = it },
            modifier = modifier.then(tapMod),
        )
        return
    }

    val (annotated, activeStart, activeEnd, wordRanges) = remember(
        translatedText,
        wordSpans,
        activeWordIndex,
        spokenWordCount,
        isPlayingOrWaiting,
        onSurface,
        palette.upcomingWordInk,
    ) {
        var startIdx = -1
        var endIdx = -1
        val ranges = ArrayList<IntRange>(wordSpans.size + 8)
        val onSurfaceStyle = SpanStyle(color = onSurface)
        val upcomingStyle = SpanStyle(color = palette.upcomingWordInk)
        val plainTokens = translatedText.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        val built = buildAnnotatedString {
            wordSpans.forEachIndexed { idx, span ->
                if (idx > 0) append(" ")
                val start = length
                val wordStyle = when {
                    idx == activeWordIndex -> onSurfaceStyle
                    spokenWordCount > 0 && idx < spokenWordCount -> onSurfaceStyle
                    isPlayingOrWaiting && activeWordIndex >= 0 && idx < activeWordIndex -> onSurfaceStyle
                    isPlayingOrWaiting && (activeWordIndex < 0 || idx > activeWordIndex) -> upcomingStyle
                    else -> onSurfaceStyle
                }
                withStyle(wordStyle) {
                    append(span.word)
                }
                ranges.add(start until length)
                if (idx == activeWordIndex) {
                    startIdx = start
                    endIdx = length
                }
            }
            if (plainTokens.size > wordSpans.size) {
                val trailingStyle = if (isPlayingOrWaiting) upcomingStyle else onSurfaceStyle
                for (i in wordSpans.size until plainTokens.size) {
                    if (length > 0) append(" ")
                    val start = length
                    withStyle(trailingStyle) {
                        append(plainTokens[i])
                    }
                    ranges.add(start until length)
                }
            }
        }
        BuiltTranslation(built, startIdx, endIdx, ranges)
    }

    val tapMod = if (onWordTap != null) {
        Modifier.pointerInput(wordRanges) {
            detectTapGestures { pos ->
                val lr = layoutResult ?: return@detectTapGestures
                val charOffset = runCatching { lr.getOffsetForPosition(pos) }.getOrNull() ?: return@detectTapGestures
                val idx = findWordIndexForOffset(wordRanges, charOffset)
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                currentOnWordTap?.invoke(idx)
            }
        }
    } else {
        Modifier
    }

    Text(
        text = annotated,
        style = style,
        textAlign = textAlign,
        maxLines = maxLines,
        overflow = overflow,
        onTextLayout = { layoutResult = it },
        modifier = modifier
            .then(tapMod)
            .drawBehind {
                val lr = layoutResult ?: return@drawBehind
                val layoutLen = lr.layoutInput.text.length
                if (lr.lineCount <= 0 || layoutLen <= 0) return@drawBehind
                if (activeStart < 0 || activeEnd <= activeStart || activeEnd > layoutLen) return@drawBehind
                val clampedStart = activeStart.coerceIn(0, layoutLen - 1)
                val clampedEnd = activeEnd.coerceIn(clampedStart + 1, layoutLen)
                val strokePx = 3.dp.toPx()
                val offsetY = 2.dp.toPx()
                val maxLine = lr.lineCount - 1
                val startLine = runCatching { lr.getLineForOffset(clampedStart) }
                    .getOrNull()?.coerceIn(0, maxLine) ?: return@drawBehind
                val endLine = runCatching { lr.getLineForOffset((clampedEnd - 1).coerceAtLeast(clampedStart)) }
                    .getOrNull()?.coerceIn(startLine, maxLine) ?: return@drawBehind
                for (line in startLine..endLine) {
                    val segStart = (if (line == startLine) clampedStart else runCatching { lr.getLineStart(line) }.getOrNull() ?: continue)
                        .coerceIn(0, layoutLen)
                    val segEnd = (if (line == endLine) clampedEnd else runCatching { lr.getLineEnd(line, visibleEnd = true) }.getOrNull() ?: continue)
                        .coerceIn(0, layoutLen)
                    if (segEnd <= segStart) continue
                    val left = runCatching { lr.getHorizontalPosition(segStart, usePrimaryDirection = true) }.getOrNull() ?: continue
                    val right = runCatching { lr.getHorizontalPosition(segEnd, usePrimaryDirection = true) }.getOrNull() ?: continue
                    val lineBottom = runCatching { lr.getLineBottom(line) }.getOrNull() ?: continue
                    if (!left.isFinite() || !right.isFinite() || !lineBottom.isFinite()) continue
                    val y = (lineBottom + offsetY).coerceAtMost(size.height - strokePx * 0.5f)
                    drawLine(
                        color = speakerColor,
                        start = Offset(minOf(left, right), y),
                        end = Offset(maxOf(left, right), y),
                        strokeWidth = strokePx,
                        cap = StrokeCap.Round,
                    )
                }
            },
    )
}

private data class BuiltTranslation(
    val annotated: androidx.compose.ui.text.AnnotatedString,
    val activeStart: Int,
    val activeEnd: Int,
    val wordRanges: List<IntRange>,
)

@Composable
fun UnstableSourceText(
    committed: String,
    unstable: String,
    style: TextStyle = MaterialTheme.typography.bodyMedium,
    color: Color = LocalAcousticPalette.current.dimInk,
    modifier: Modifier = Modifier,
) {
    var layoutResult by remember { mutableStateOf<TextLayoutResult?>(null) }
    val density = LocalDensity.current
    val dashEffect = remember(density) {
        with(density) { PathEffect.dashPathEffect(floatArrayOf(4.dp.toPx(), 4.dp.toPx()), 0f) }
    }
    val (fullText, unstableStart, unstableEnd) = remember(committed, unstable) {
        val committedTrim = committed.trim()
        val unstableTrim = unstable.trim()
        val combined = buildString {
            if (committedTrim.isNotEmpty()) append(committedTrim)
            if (unstableTrim.isNotEmpty()) {
                if (isNotEmpty()) append(" ")
                append(unstableTrim)
            }
        }
        val uStart = if (unstableTrim.isEmpty()) -1 else combined.length - unstableTrim.length
        Triple(combined, uStart, combined.length)
    }
    if (fullText.isEmpty()) return

    Text(
        text = fullText,
        style = style,
        color = color,
        onTextLayout = { layoutResult = it },
        modifier = modifier.drawBehind {
            val lr = layoutResult ?: return@drawBehind
            val layoutLen = lr.layoutInput.text.length
            if (lr.lineCount <= 0 || layoutLen <= 0) return@drawBehind
            if (unstableStart < 0 || unstableEnd <= unstableStart || unstableEnd > layoutLen) return@drawBehind
            val clampedStart = unstableStart.coerceIn(0, layoutLen - 1)
            val clampedEnd = unstableEnd.coerceIn(clampedStart + 1, layoutLen)
            val strokePx = 1.5.dp.toPx()
            val maxLine = lr.lineCount - 1
            val startLine = runCatching { lr.getLineForOffset(clampedStart) }
                .getOrNull()?.coerceIn(0, maxLine) ?: return@drawBehind
            val endLine = runCatching { lr.getLineForOffset((clampedEnd - 1).coerceAtLeast(clampedStart)) }
                .getOrNull()?.coerceIn(startLine, maxLine) ?: return@drawBehind
            for (line in startLine..endLine) {
                val segStart = (if (line == startLine) clampedStart else runCatching { lr.getLineStart(line) }.getOrNull() ?: continue)
                    .coerceIn(0, layoutLen)
                val segEnd = (if (line == endLine) clampedEnd else runCatching { lr.getLineEnd(line, visibleEnd = true) }.getOrNull() ?: continue)
                    .coerceIn(0, layoutLen)
                if (segEnd <= segStart) continue
                val left = runCatching { lr.getHorizontalPosition(segStart, usePrimaryDirection = true) }.getOrNull() ?: continue
                val right = runCatching { lr.getHorizontalPosition(segEnd, usePrimaryDirection = true) }.getOrNull() ?: continue
                val lineBottom = runCatching { lr.getLineBottom(line) }.getOrNull() ?: continue
                if (!left.isFinite() || !right.isFinite() || !lineBottom.isFinite()) continue
                val y = (lineBottom - 1.dp.toPx()).coerceAtMost(size.height)
                drawLine(
                    color = color,
                    start = Offset(minOf(left, right), y),
                    end = Offset(maxOf(left, right), y),
                    strokeWidth = strokePx,
                    pathEffect = dashEffect,
                )
            }
        },
    )
}
