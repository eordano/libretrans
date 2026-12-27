package com.libretrans.audio

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class VoiceWordSnippet(
    val pcm16k: FloatArray,
    val startSample: Int,
    val endSample: Int,
    val focusWord: String,
    val wordExcerpt: String,
) {
    val durationMs: Long
        get() = (pcm16k.size * 1000L) / 16_000L
}

object VoiceSnippetExtractor {
    private const val SAMPLE_RATE = 16_000
    const val ONE_SECOND_SAMPLES = SAMPLE_RATE
    private const val MIN_SNIPPET_SAMPLES = 4_000
    private const val FRAME_SAMPLES = 320
    private const val HOP_SAMPLES = 800
    private const val FADE_SAMPLES = 240
    private const val TARGET_RMS = 0.13f

    private val WORD_SPLIT_REGEX = Regex("\\s+")
    private val EDGE_PUNCT_REGEX = Regex("^[\\p{P}\\s]+|[\\p{P}\\s]+$")

    fun extractOneSecondWordSnippet(
        pcm16k: FloatArray,
        spokenText: String,
        windowSamples: Int = ONE_SECOND_SAMPLES,
    ): VoiceWordSnippet {
        if (pcm16k.isEmpty()) {
            return VoiceWordSnippet(FloatArray(0), 0, 0, "", "")
        }
        val targetLen = windowSamples.coerceIn(MIN_SNIPPET_SAMPLES, max(MIN_SNIPPET_SAMPLES, pcm16k.size))
        val (speechStart, speechEnd) = detectActiveSpeechSpan(pcm16k)
        val activeLen = (speechEnd - speechStart).coerceAtLeast(1)

        val winStart: Int
        val winEnd: Int
        if (activeLen <= targetLen) {
            val pad = ((targetLen - activeLen) / 2).coerceAtLeast(0)
            winStart = (speechStart - pad).coerceIn(0, (pcm16k.size - targetLen).coerceAtLeast(0))
            winEnd = (winStart + targetLen).coerceAtMost(pcm16k.size)
        } else {
            var bestStart = speechStart
            var bestScore = -1.0
            val maxStart = (speechEnd - targetLen).coerceAtLeast(speechStart)
            var s = speechStart
            while (s <= maxStart) {
                val rms = windowRms(pcm16k, s, s + targetLen)
                val relCenter = ((s + targetLen * 0.5) - speechStart) / activeLen.toDouble()
                val centerBias = 1.0 - 0.12 * kotlin.math.abs(relCenter - 0.45)
                val score = rms * centerBias
                if (score > bestScore) {
                    bestScore = score
                    bestStart = s
                }
                s += HOP_SAMPLES
            }
            winStart = bestStart.coerceIn(0, (pcm16k.size - targetLen).coerceAtLeast(0))
            winEnd = (winStart + targetLen).coerceAtMost(pcm16k.size)
        }

        val rawSlice = pcm16k.copyOfRange(winStart, winEnd)
        val normalized = normalizeAndFade(rawSlice)
        val (focusWord, excerpt) = alignWordsForWindow(
            spokenText = spokenText,
            speechStart = speechStart,
            speechEnd = speechEnd,
            winStart = winStart,
            winEnd = winEnd,
        )
        return VoiceWordSnippet(
            pcm16k = normalized,
            startSample = winStart,
            endSample = winEnd,
            focusWord = focusWord,
            wordExcerpt = excerpt,
        )
    }

    internal fun detectActiveSpeechSpan(pcm16k: FloatArray): Pair<Int, Int> {
        if (pcm16k.size <= FRAME_SAMPLES) return 0 to pcm16k.size
        val numFrames = pcm16k.size / FRAME_SAMPLES
        val frameRms = FloatArray(numFrames)
        var peakRms = 0f
        for (f in 0 until numFrames) {
            val r = windowRms(pcm16k, f * FRAME_SAMPLES, (f + 1) * FRAME_SAMPLES).toFloat()
            frameRms[f] = r
            if (r > peakRms) peakRms = r
        }
        if (peakRms < 1e-4f) return 0 to pcm16k.size
        val threshold = max(0.008f, peakRms * 0.20f)
        var first = 0
        while (first < numFrames && frameRms[first] < threshold) first++
        var last = numFrames - 1
        while (last > first && frameRms[last] < threshold) last--
        if (first >= numFrames) return 0 to pcm16k.size
        val start = (first * FRAME_SAMPLES - FRAME_SAMPLES).coerceAtLeast(0)
        val end = ((last + 2) * FRAME_SAMPLES).coerceAtMost(pcm16k.size)
        return if (end - start >= MIN_SNIPPET_SAMPLES) start to end else 0 to pcm16k.size
    }

    internal fun alignWordsForWindow(
        spokenText: String,
        speechStart: Int,
        speechEnd: Int,
        winStart: Int,
        winEnd: Int,
    ): Pair<String, String> {
        val tokens = spokenText.trim()
            .split(WORD_SPLIT_REGEX)
            .map { it.trim() }
            .filter { it.isNotEmpty() }
        if (tokens.isEmpty()) return "" to ""
        if (tokens.size == 1) {
            val clean = tokens[0].replace(EDGE_PUNCT_REGEX, "").ifBlank { tokens[0] }
            return clean to clean
        }

        val activeSpan = (speechEnd - speechStart).coerceAtLeast(1).toDouble()
        val relStart = ((winStart - speechStart).toDouble() / activeSpan).coerceIn(0.0, 1.0)
        val relEnd = ((winEnd - speechStart).toDouble() / activeSpan).coerceIn(relStart, 1.0)
        val relMid = (relStart + relEnd) * 0.5

        val weights = DoubleArray(tokens.size) { i ->
            val clean = tokens[i].replace(EDGE_PUNCT_REGEX, "")
            (clean.length.coerceAtLeast(2) + 1).toDouble()
        }
        val totalWeight = weights.sum().coerceAtLeast(1.0)

        val starts = DoubleArray(tokens.size)
        val ends = DoubleArray(tokens.size)
        var acc = 0.0
        for (i in tokens.indices) {
            starts[i] = acc / totalWeight
            acc += weights[i]
            ends[i] = acc / totalWeight
        }

        var focusIdx = 0
        var bestDist = Double.MAX_VALUE
        for (i in tokens.indices) {
            val mid = (starts[i] + ends[i]) * 0.5
            val dist = kotlin.math.abs(mid - relMid)
            if (dist < bestDist) {
                bestDist = dist
                focusIdx = i
            }
        }

        val overlapping = tokens.indices.filter { i ->
            val ov = min(ends[i], relEnd) - max(starts[i], relStart)
            ov > (ends[i] - starts[i]) * 0.35
        }
        val chosenIndices = when {
            overlapping.isEmpty() -> listOf(focusIdx)
            overlapping.size <= 3 -> overlapping
            else -> {
                val centerPos = overlapping.indexOf(focusIdx).let { if (it >= 0) it else overlapping.size / 2 }
                val lo = (centerPos - 1).coerceIn(0, (overlapping.size - 3).coerceAtLeast(0))
                val hi = (lo + 3).coerceAtMost(overlapping.size)
                overlapping.subList(lo, hi)
            }
        }

        val focusClean = tokens[focusIdx].replace(EDGE_PUNCT_REGEX, "").ifBlank { tokens[focusIdx] }
        val excerptRaw = chosenIndices.joinToString(" ") { tokens[it] }.trim()
        val hasLeadingEllipsis = chosenIndices.first() > 0
        val hasTrailingEllipsis = chosenIndices.last() < tokens.lastIndex
        val excerpt = buildString {
            if (hasLeadingEllipsis) append("…")
            append(excerptRaw)
            if (hasTrailingEllipsis) append("…")
        }
        return focusClean to excerpt
    }

    private fun windowRms(samples: FloatArray, start: Int, end: Int): Double {
        val hi = end.coerceAtMost(samples.size)
        val lo = start.coerceAtLeast(0)
        val count = hi - lo
        if (count <= 0) return 0.0
        var sumSq = 0.0
        for (i in lo until hi) {
            val raw = samples[i]
            val v = if (raw.isFinite()) raw.toDouble() else 0.0
            sumSq += v * v
        }
        return sqrt(sumSq / count.toDouble())
    }

    private fun normalizeAndFade(slice: FloatArray): FloatArray {
        if (slice.isEmpty()) return FloatArray(0)
        val rms = windowRms(slice, 0, slice.size).toFloat()
        val gain = if (rms.isFinite() && rms > 1e-4f) (TARGET_RMS / rms).coerceIn(0.4f, 6.0f) else 1.0f
        val out = FloatArray(slice.size) { i ->
            val raw = slice[i]
            val clean = if (raw.isFinite()) raw else 0f
            (clean * gain).coerceIn(-0.95f, 0.95f)
        }
        val fadeLen = min(FADE_SAMPLES, out.size / 4)
        for (i in 0 until fadeLen) {
            val w = (0.5 * (1.0 - cos(PI * i / fadeLen.toDouble()))).toFloat()
            out[i] *= w
            out[out.size - 1 - i] *= w
        }
        return out
    }
}
