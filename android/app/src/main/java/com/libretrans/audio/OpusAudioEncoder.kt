package com.libretrans.audio

import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaFormat
import android.os.Build
import android.util.Log
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

data class EncodedUploadAudio(
    val bytes: ByteArray,
    val contentType: String,
    val extension: String,
    val isOpus: Boolean,
)

object OpusAudioEncoder {
    private const val TAG = "OpusAudioEncoder"
    private const val MIME_OPUS = "audio/opus"
    private const val MIME_OGG = "audio/ogg"
    private const val MIME_WAV = "audio/wav"

    const val DEFAULT_SPEECH_BITRATE_BPS = 24_000
    const val HIGH_FIDELITY_SPEECH_BITRATE_BPS = 32_000
    private const val DEFAULT_PRE_SKIP_48K = 312
    private const val OGG_SERIAL = 0x4C54524E
    private const val MAX_PACKETS_PER_PAGE = 50
    private const val MAX_SEGMENTS_PER_PAGE = 255
    private const val DEQUEUE_TIMEOUT_US = 10_000L

    private val SUPPORTED_OPUS_RATES = intArrayOf(8_000, 12_000, 16_000, 24_000, 48_000)

    private val encoderPermanentlyUnavailable = AtomicBoolean(false)

    private val OGG_CRC_TABLE = IntArray(256) { i ->
        var r = i shl 24
        for (b in 0 until 8) {
            r = if ((r and Int.MIN_VALUE) != 0) {
                (r shl 1) xor 0x04C11DB7
            } else {
                r shl 1
            }
        }
        r
    }

    fun encodeForUpload(
        pcm: FloatArray,
        sampleRate: Int = 16_000,
        bitrateBps: Int = DEFAULT_SPEECH_BITRATE_BPS,
    ): EncodedUploadAudio {
        if (pcm.isEmpty()) {
            return EncodedUploadAudio(
                bytes = WavCodec.encodePcm16Wav(pcm, sampleRate),
                contentType = MIME_WAV,
                extension = "wav",
                isOpus = false,
            )
        }
        val opusBytes = encodeOggOpusOrNull(pcm, sampleRate, bitrateBps)
        if (opusBytes != null && opusBytes.size >= 48) {
            return EncodedUploadAudio(
                bytes = opusBytes,
                contentType = MIME_OGG,
                extension = "ogg",
                isOpus = true,
            )
        }
        return EncodedUploadAudio(
            bytes = WavCodec.encodePcm16Wav(pcm, sampleRate),
            contentType = MIME_WAV,
            extension = "wav",
            isOpus = false,
        )
    }

    fun encodeOggOpusOrNull(
        pcm: FloatArray,
        sampleRate: Int = 16_000,
        bitrateBps: Int = DEFAULT_SPEECH_BITRATE_BPS,
    ): ByteArray? {
        if (pcm.isEmpty()) return null
        if (encoderPermanentlyUnavailable.get()) return null
        val sdkInt = runCatching { Build.VERSION.SDK_INT }.getOrDefault(0)
        if (sdkInt < Build.VERSION_CODES.Q) {
            encoderPermanentlyUnavailable.set(true)
            return null
        }

        val (encPcm, encRate) = if (SUPPORTED_OPUS_RATES.contains(sampleRate)) {
            pcm to sampleRate
        } else {
            WavCodec.resampleLinear(pcm, sampleRate, 16_000) to 16_000
        }

        val lookaheadPad = ((DEFAULT_PRE_SKIP_48K.toLong() * encRate + 47_999L) / 48_000L).toInt().coerceAtLeast(1)
        val padded = FloatArray(encPcm.size + lookaheadPad)
        encPcm.copyInto(padded, 0, 0, encPcm.size)
        val pcmBytes = WavCodec.floatToPcm16LeBytes(padded)

        var codec: MediaCodec? = null
        return try {
            codec = MediaCodec.createEncoderByType(MIME_OPUS)
            val format = MediaFormat.createAudioFormat(MIME_OPUS, encRate, 1).apply {
                setInteger(MediaFormat.KEY_BIT_RATE, bitrateBps.coerceIn(12_000, 96_000))
                setInteger(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16_384)
                setInteger(MediaFormat.KEY_COMPLEXITY, 5)
            }
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()

            val packets = ArrayList<ByteArray>(maxOf(16, encPcm.size / (encRate / 50)))
            var preSkip48k = DEFAULT_PRE_SKIP_48K
            val info = MediaCodec.BufferInfo()

            var byteOffset = 0
            var framesFed = 0L
            var inputDone = false
            var outputDone = false
            val clipDurationMs = (encPcm.size * 1000L) / encRate.coerceAtLeast(1)
            val deadlineNs = System.nanoTime() + maxOf(3_000L, clipDurationMs * 2L) * 1_000_000L

            while (!outputDone && System.nanoTime() < deadlineNs) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(DEQUEUE_TIMEOUT_US)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)
                        if (inBuf == null) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            inBuf.clear()
                            val remaining = pcmBytes.size - byteOffset
                            if (remaining <= 0) {
                                val eosPtsUs = (framesFed * 1_000_000L) / encRate
                                codec.queueInputBuffer(
                                    inIdx,
                                    0,
                                    0,
                                    eosPtsUs,
                                    MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                                )
                                inputDone = true
                            } else {
                                val maxChunk = inBuf.capacity() and 1.inv()
                                val toWrite = minOf(remaining, maxChunk)
                                inBuf.put(pcmBytes, byteOffset, toWrite)
                                val ptsUs = (framesFed * 1_000_000L) / encRate
                                codec.queueInputBuffer(inIdx, 0, toWrite, ptsUs, 0)
                                byteOffset += toWrite
                                framesFed += (toWrite / 2).toLong()
                            }
                        }
                    }
                }

                var drained = true
                while (drained && !outputDone) {
                    val outIdx = codec.dequeueOutputBuffer(info, if (inputDone) DEQUEUE_TIMEOUT_US else 0L)
                    when {
                        outIdx >= 0 -> {
                            val outBuf = codec.getOutputBuffer(outIdx)
                            if (outBuf != null && info.size > 0) {
                                outBuf.position(info.offset)
                                outBuf.limit(info.offset + info.size)
                                val packet = ByteArray(info.size)
                                outBuf.get(packet)
                                if ((info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                                    extractPreSkipFromCsd(packet)?.let { preSkip48k = it }
                                } else {
                                    packets.add(packet)
                                }
                            }
                            codec.releaseOutputBuffer(outIdx, false)
                            if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                outputDone = true
                            }
                        }
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            val outFmt = codec.outputFormat
                            outFmt.getByteBuffer("csd-0")?.let { csdBuf ->
                                val dup = csdBuf.duplicate()
                                val csdBytes = ByteArray(dup.remaining())
                                dup.get(csdBytes)
                                extractPreSkipFromCsd(csdBytes)?.let { preSkip48k = it }
                            }
                        }
                        else -> drained = false
                    }
                }
            }

            if (!outputDone || packets.isEmpty()) {
                Log.w(TAG, "Opus encode incomplete (outputDone=$outputDone, packets=${packets.size}); falling back to WAV")
                null
            } else {
                val origSamples48k = (encPcm.size.toLong() * 48_000L) / encRate.toLong()
                muxOggOpus(
                    packets = packets,
                    inputSampleRate = encRate,
                    channels = 1,
                    preSkip48k = preSkip48k,
                    totalInputSamples48k = origSamples48k,
                )
            }
        } catch (e: IllegalArgumentException) {
            encoderPermanentlyUnavailable.set(true)
            Log.w(TAG, "Opus encoder unavailable on device; falling back to WAV: ${e.message}")
            null
        } catch (e: Throwable) {
            if (e is LinkageError || e is UnsupportedOperationException) {
                encoderPermanentlyUnavailable.set(true)
            }
            runCatching { Log.w(TAG, "Opus encode failed; falling back to WAV: ${e.message}") }
            null
        } finally {
            if (codec != null) {
                runCatching { codec.stop() }
                runCatching { codec.release() }
            }
        }
    }

    internal fun extractPreSkipFromCsd(csd: ByteArray): Int? {
        val magic = "OpusHead".toByteArray(Charsets.US_ASCII)
        if (csd.size < 19) return null
        val limit = csd.size - 19
        for (i in 0..limit) {
            var matched = true
            for (j in magic.indices) {
                if (csd[i + j] != magic[j]) {
                    matched = false
                    break
                }
            }
            if (matched) {
                val lo = csd[i + 10].toInt() and 0xFF
                val hi = csd[i + 11].toInt() and 0xFF
                val preSkip = lo or (hi shl 8)
                return preSkip.coerceIn(0, 48_000)
            }
        }
        return null
    }

    internal fun opusPacketSamples48k(packet: ByteArray): Int {
        if (packet.isEmpty()) return 960
        val toc = packet[0].toInt() and 0xFF
        val config = toc ushr 3
        val frameSamples = when {
            config < 12 -> when (config and 3) {
                0 -> 480
                1 -> 960
                2 -> 1_920
                else -> 2_880
            }
            config < 16 -> if ((config and 1) == 0) 480 else 960
            else -> when (config and 3) {
                0 -> 120
                1 -> 240
                2 -> 480
                else -> 960
            }
        }
        val frameCount = when (toc and 3) {
            0 -> 1
            1, 2 -> 2
            else -> if (packet.size >= 2) (packet[1].toInt() and 0x3F).coerceAtLeast(1) else 1
        }
        return frameSamples * frameCount
    }

    internal fun muxOggOpus(
        packets: List<ByteArray>,
        inputSampleRate: Int = 16_000,
        channels: Int = 1,
        preSkip48k: Int = DEFAULT_PRE_SKIP_48K,
        totalInputSamples48k: Long? = null,
    ): ByteArray {
        val out = ByteArrayOutputStream(maxOf(256, packets.sumOf { it.size } + 256))
        var seqNo = 0

        val opusHead = ByteArray(19).also { h ->
            val bb = ByteBuffer.wrap(h).order(ByteOrder.LITTLE_ENDIAN)
            bb.put("OpusHead".toByteArray(Charsets.US_ASCII))
            bb.put(1.toByte())
            bb.put(channels.coerceIn(1, 2).toByte())
            bb.putShort(preSkip48k.coerceIn(0, 65_535).toShort())
            bb.putInt(inputSampleRate)
            bb.putShort(0)
            bb.put(0.toByte())
        }
        writeOggPage(
            out = out,
            headerType = 0x02,
            granulePos = 0L,
            seqNo = seqNo++,
            packets = listOf(opusHead),
        )

        val vendor = "libretrans".toByteArray(Charsets.UTF_8)
        val opusTags = ByteArray(8 + 4 + vendor.size + 4).also { t ->
            val bb = ByteBuffer.wrap(t).order(ByteOrder.LITTLE_ENDIAN)
            bb.put("OpusTags".toByteArray(Charsets.US_ASCII))
            bb.putInt(vendor.size)
            bb.put(vendor)
            bb.putInt(0)
        }
        writeOggPage(
            out = out,
            headerType = 0x00,
            granulePos = 0L,
            seqNo = seqNo++,
            packets = listOf(opusTags),
        )

        var granulePos = 0L
        val pagePackets = ArrayList<ByteArray>(MAX_PACKETS_PER_PAGE)
        var pageSegments = 0

        fun flushAudioPage(isEos: Boolean) {
            if (pagePackets.isEmpty()) return
            val finalGranule = if (isEos && totalInputSamples48k != null && totalInputSamples48k > 0L) {
                minOf(granulePos, preSkip48k.toLong() + totalInputSamples48k)
            } else {
                granulePos
            }
            writeOggPage(
                out = out,
                headerType = if (isEos) 0x04 else 0x00,
                granulePos = finalGranule,
                seqNo = seqNo++,
                packets = pagePackets,
            )
            pagePackets.clear()
            pageSegments = 0
        }

        for (i in packets.indices) {
            val pkt = packets[i]
            val segsNeeded = (pkt.size / 255) + 1
            if (pagePackets.isNotEmpty() &&
                (pagePackets.size >= MAX_PACKETS_PER_PAGE || pageSegments + segsNeeded > MAX_SEGMENTS_PER_PAGE)
            ) {
                flushAudioPage(isEos = false)
            }
            if (segsNeeded > MAX_SEGMENTS_PER_PAGE) {
                writeOversizedSinglePacket(
                    out = out,
                    packet = pkt,
                    startSeqNo = seqNo,
                    granulePos = granulePos + opusPacketSamples48k(pkt).toLong(),
                    isEos = (i == packets.lastIndex),
                ).also { pagesWritten -> seqNo += pagesWritten }
                granulePos += opusPacketSamples48k(pkt).toLong()
                continue
            }
            pagePackets.add(pkt)
            pageSegments += segsNeeded
            granulePos += opusPacketSamples48k(pkt).toLong()
        }
        flushAudioPage(isEos = true)
        return out.toByteArray()
    }

    private fun writeOversizedSinglePacket(
        out: ByteArrayOutputStream,
        packet: ByteArray,
        startSeqNo: Int,
        granulePos: Long,
        isEos: Boolean,
    ): Int {
        val maxPagePayload = MAX_SEGMENTS_PER_PAGE * 255
        var offset = 0
        var pages = 0
        while (offset < packet.size || pages == 0) {
            val remaining = packet.size - offset
            val isLast = remaining < maxPagePayload
            val chunkLen = if (isLast) remaining else maxPagePayload
            val segs = if (isLast) (chunkLen / 255) + 1 else MAX_SEGMENTS_PER_PAGE
            val headerType = (if (pages > 0) 0x01 else 0x00) or (if (isLast && isEos) 0x04 else 0x00)
            val pageGranule = if (isLast) granulePos else -1L
            val page = ByteArray(27 + segs + chunkLen)
            val bb = ByteBuffer.wrap(page).order(ByteOrder.LITTLE_ENDIAN)
            bb.put('O'.code.toByte()).put('g'.code.toByte()).put('g'.code.toByte()).put('S'.code.toByte())
            bb.put(0.toByte())
            bb.put(headerType.toByte())
            bb.putLong(pageGranule)
            bb.putInt(OGG_SERIAL)
            bb.putInt(startSeqNo + pages)
            bb.putInt(0)
            bb.put(segs.toByte())
            var rem = chunkLen
            for (s in 0 until segs) {
                if (rem >= 255 && (!isLast || s < segs - 1)) {
                    bb.put(255.toByte())
                    rem -= 255
                } else {
                    bb.put(rem.toByte())
                    rem = 0
                }
            }
            packet.copyInto(page, 27 + segs, offset, offset + chunkLen)
            val crc = oggCrc32(page)
            page[22] = (crc and 0xFF).toByte()
            page[23] = ((crc ushr 8) and 0xFF).toByte()
            page[24] = ((crc ushr 16) and 0xFF).toByte()
            page[25] = ((crc ushr 24) and 0xFF).toByte()
            out.write(page)
            offset += chunkLen
            pages++
            if (isLast) break
        }
        return pages
    }

    private fun writeOggPage(
        out: ByteArrayOutputStream,
        headerType: Int,
        granulePos: Long,
        seqNo: Int,
        packets: List<ByteArray>,
    ) {
        var totalSegments = 0
        var totalPayload = 0
        for (pkt in packets) {
            totalSegments += (pkt.size / 255) + 1
            totalPayload += pkt.size
        }
        val page = ByteArray(27 + totalSegments + totalPayload)
        val bb = ByteBuffer.wrap(page).order(ByteOrder.LITTLE_ENDIAN)
        bb.put('O'.code.toByte()).put('g'.code.toByte()).put('g'.code.toByte()).put('S'.code.toByte())
        bb.put(0.toByte())
        bb.put(headerType.toByte())
        bb.putLong(granulePos)
        bb.putInt(OGG_SERIAL)
        bb.putInt(seqNo)
        bb.putInt(0)
        bb.put(totalSegments.toByte())
        for (pkt in packets) {
            var rem = pkt.size
            while (rem >= 255) {
                bb.put(255.toByte())
                rem -= 255
            }
            bb.put(rem.toByte())
        }
        var payloadOff = 27 + totalSegments
        for (pkt in packets) {
            pkt.copyInto(page, payloadOff)
            payloadOff += pkt.size
        }
        val crc = oggCrc32(page)
        page[22] = (crc and 0xFF).toByte()
        page[23] = ((crc ushr 8) and 0xFF).toByte()
        page[24] = ((crc ushr 16) and 0xFF).toByte()
        page[25] = ((crc ushr 24) and 0xFF).toByte()
        out.write(page)
    }

    internal fun oggCrc32(data: ByteArray): Int {
        var crc = 0
        for (b in data) {
            crc = (crc shl 8) xor OGG_CRC_TABLE[((crc ushr 24) xor (b.toInt() and 0xFF)) and 0xFF]
        }
        return crc
    }
}
