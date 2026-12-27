package com.libretrans.audio

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

data class DecodedWav(
    val sampleRate: Int,
    val samples: FloatArray,
)

object WavCodec {
    private fun floatSampleToPcm16(s: Float): Short {
        val safe = if (s.isFinite()) s.coerceIn(-1f, 1f) else 0f
        return (safe * 32767f).roundToInt().coerceIn(-32768, 32767).toShort()
    }

    fun encodePcm16Wav(samples: FloatArray, sampleRate: Int = 16_000): ByteArray {
        val dataBytes = samples.size * 2
        val out = ByteArray(44 + dataBytes)
        val buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        buf.put('R'.code.toByte()).put('I'.code.toByte()).put('F'.code.toByte()).put('F'.code.toByte())
        buf.putInt(36 + dataBytes)
        buf.put('W'.code.toByte()).put('A'.code.toByte()).put('V'.code.toByte()).put('E'.code.toByte())
        buf.put('f'.code.toByte()).put('m'.code.toByte()).put('t'.code.toByte()).put(' '.code.toByte())
        buf.putInt(16)
        buf.putShort(1)
        buf.putShort(1)
        buf.putInt(sampleRate)
        buf.putInt(sampleRate * 2)
        buf.putShort(2)
        buf.putShort(16)
        buf.put('d'.code.toByte()).put('a'.code.toByte()).put('t'.code.toByte()).put('a'.code.toByte())
        buf.putInt(dataBytes)
        for (s in samples) {
            buf.putShort(floatSampleToPcm16(s))
        }
        return out
    }

    fun encodeStereoPcm16Wav(interleavedStereo: FloatArray, sampleRate: Int = 48_000): ByteArray {
        val dataBytes = interleavedStereo.size * 2
        val out = ByteArray(44 + dataBytes)
        val buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        buf.put('R'.code.toByte()).put('I'.code.toByte()).put('F'.code.toByte()).put('F'.code.toByte())
        buf.putInt(36 + dataBytes)
        buf.put('W'.code.toByte()).put('A'.code.toByte()).put('V'.code.toByte()).put('E'.code.toByte())
        buf.put('f'.code.toByte()).put('m'.code.toByte()).put('t'.code.toByte()).put(' '.code.toByte())
        buf.putInt(16)
        buf.putShort(1)
        buf.putShort(2)
        buf.putInt(sampleRate)
        buf.putInt(sampleRate * 4)
        buf.putShort(4)
        buf.putShort(16)
        buf.put('d'.code.toByte()).put('a'.code.toByte()).put('t'.code.toByte()).put('a'.code.toByte())
        buf.putInt(dataBytes)
        for (s in interleavedStereo) {
            buf.putShort(floatSampleToPcm16(s))
        }
        return out
    }

    fun pcm16LeBytesToFloat(bytes: ByteArray, length: Int = bytes.size): FloatArray {
        val count = length.coerceIn(0, bytes.size) / 2
        val out = FloatArray(count)
        val bb = ByteBuffer.wrap(bytes, 0, count * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until count) {
            out[i] = bb.short / 32768f
        }
        return out
    }

    fun floatToPcm16LeBytes(samples: FloatArray): ByteArray {
        val out = ByteArray(samples.size * 2)
        val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) {
            bb.putShort(floatSampleToPcm16(s))
        }
        return out
    }

    fun decodeWav(bytes: ByteArray): DecodedWav {
        if (bytes.size < 44) return DecodedWav(16_000, FloatArray(0))
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        var sampleRate = 16_000
        var channels = 1
        var bitsPerSample = 16
        var offset = 12
        var dataOffset = -1
        var dataSize = 0

        while (offset + 8 <= bytes.size) {
            val chunkId = String(bytes, offset, 4, Charsets.US_ASCII)
            val chunkSize = bb.getInt(offset + 4)
            if (chunkSize < 0) break
            val bodyStart = offset + 8
            if (chunkId == "fmt " && bodyStart + 16 <= bytes.size) {
                channels = bb.getShort(bodyStart + 2).toInt().coerceAtLeast(1)
                sampleRate = bb.getInt(bodyStart + 4).coerceAtLeast(8000)
                bitsPerSample = bb.getShort(bodyStart + 14).toInt().coerceAtLeast(8)
            } else if (chunkId == "data") {
                dataOffset = bodyStart
                dataSize = chunkSize.coerceAtMost(bytes.size - bodyStart).coerceAtLeast(0)
                break
            }
            val step = 8L + chunkSize.toLong() + (chunkSize and 1).toLong()
            if (step <= 0L || offset + step > bytes.size.toLong()) break
            offset += step.toInt()
        }

        if (dataOffset < 0 || bitsPerSample != 16 || dataSize <= 0) {
            return DecodedWav(sampleRate, FloatArray(0))
        }
        val frameCount = dataSize / (2 * channels)
        val out = FloatArray(frameCount)
        var idx = dataOffset
        for (f in 0 until frameCount) {
            var acc = 0f
            for (c in 0 until channels) {
                acc += bb.getShort(idx) / 32768f
                idx += 2
            }
            out[f] = acc / channels
        }
        return DecodedWav(sampleRate, out)
    }

    fun resampleLinear(input: FloatArray, fromRate: Int, toRate: Int): FloatArray {
        if (input.isEmpty() || fromRate <= 0 || toRate <= 0) return FloatArray(0)
        if (fromRate == toRate) {
            var hasNonFinite = false
            for (s in input) {
                if (!s.isFinite()) {
                    hasNonFinite = true
                    break
                }
            }
            if (!hasNonFinite) return input
            return FloatArray(input.size) { i ->
                val v = input[i]
                if (v.isFinite()) v else 0f
            }
        }
        val outLen = ((input.size.toLong() * toRate) / fromRate).toInt().coerceAtLeast(1)
        val out = FloatArray(outLen)
        val ratio = fromRate.toDouble() / toRate.toDouble()
        for (i in 0 until outLen) {
            val srcPos = i * ratio
            val i0 = srcPos.toInt().coerceIn(0, input.lastIndex)
            val i1 = (i0 + 1).coerceIn(0, input.lastIndex)
            val frac = (srcPos - i0).toFloat()
            val s0 = input[i0].let { if (it.isFinite()) it else 0f }
            val s1 = input[i1].let { if (it.isFinite()) it else 0f }
            out[i] = s0 * (1f - frac) + s1 * frac
        }
        return out
    }
}
