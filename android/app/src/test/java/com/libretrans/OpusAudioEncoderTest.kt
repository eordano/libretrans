package com.libretrans

import com.libretrans.audio.OpusAudioEncoder
import com.libretrans.audio.WavCodec
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.sin

class OpusAudioEncoderTest {

    @Test
    fun opusTocFrameSamplesMatchRfc6716() {
        assertEquals(480, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf((0 shl 3).toByte())))
        assertEquals(960, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf((1 shl 3).toByte())))
        assertEquals(1920, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf((2 shl 3).toByte())))
        assertEquals(2880, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf((3 shl 3).toByte())))
        assertEquals(960, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf((9 shl 3).toByte())))
        assertEquals(480, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf((12 shl 3).toByte())))
        assertEquals(960, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf((13 shl 3).toByte())))
        assertEquals(120, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf((16 shl 3).toByte())))
        assertEquals(240, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf((17 shl 3).toByte())))
        assertEquals(1920, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf(((9 shl 3) or 1).toByte())))
        assertEquals(2880, OpusAudioEncoder.opusPacketSamples48k(byteArrayOf(((9 shl 3) or 3).toByte(), 3.toByte())))
    }

    @Test
    fun extractPreSkipHandlesRawOpusHeadAndAndroidAopushdr() {
        val rawHead = ByteArray(19).apply {
            "OpusHead".toByteArray(Charsets.US_ASCII).copyInto(this, 0)
            this[8] = 1
            this[9] = 1
            this[10] = (312 and 0xFF).toByte()
            this[11] = ((312 ushr 8) and 0xFF).toByte()
        }
        assertEquals(312, OpusAudioEncoder.extractPreSkipFromCsd(rawHead))

        val androidCsd = ByteArray(16 + 19 + 16).apply {
            "AOPUSHDR".toByteArray(Charsets.US_ASCII).copyInto(this, 0)
            ByteBuffer.wrap(this, 8, 8).order(ByteOrder.LITTLE_ENDIAN).putLong(19L)
            rawHead.copyInto(this, 16)
            this[16 + 10] = (3840 and 0xFF).toByte()
            this[16 + 11] = ((3840 ushr 8) and 0xFF).toByte()
        }
        assertEquals(3840, OpusAudioEncoder.extractPreSkipFromCsd(androidCsd))
    }

    @Test
    fun muxOggOpusProducesValidOggHeadersLacingAndCrc() {
        val pkt255 = ByteArray(255) { i -> if (i == 0) (9 shl 3).toByte() else (i and 0x7F).toByte() }
        val pkt40 = ByteArray(40) { i -> if (i == 0) (9 shl 3).toByte() else 0x11 }
        val ogg = OpusAudioEncoder.muxOggOpus(
            packets = listOf(pkt255, pkt40),
            inputSampleRate = 16_000,
            channels = 1,
            preSkip48k = 312,
        )

        val pages = parseOggPages(ogg)
        assertEquals(3, pages.size)

        assertEquals(0x02, pages[0].headerType)
        assertEquals(0L, pages[0].granulePos)
        assertEquals(0, pages[0].seqNo)
        assertEquals("OpusHead", String(pages[0].payload, 0, 8, Charsets.US_ASCII))
        assertEquals(1, pages[0].payload[9].toInt())
        val preSkip = (pages[0].payload[10].toInt() and 0xFF) or ((pages[0].payload[11].toInt() and 0xFF) shl 8)
        assertEquals(312, preSkip)

        assertEquals(0x00, pages[1].headerType)
        assertEquals(0L, pages[1].granulePos)
        assertEquals(1, pages[1].seqNo)
        assertEquals("OpusTags", String(pages[1].payload, 0, 8, Charsets.US_ASCII))

        assertEquals(0x04, pages[2].headerType)
        assertEquals(1920L, pages[2].granulePos)
        assertEquals(2, pages[2].seqNo)
        assertEquals(listOf(255, 0, 40), pages[2].segments)
        assertArrayEquals(pkt255 + pkt40, pages[2].payload)
    }

    @Test
    fun encodeForUploadFallsBackCleanlyToWavOnJvm() {
        val tone = FloatArray(16_000) { i -> (0.2 * sin(2.0 * PI * 440.0 * i / 16_000.0)).toFloat() }
        val encoded = OpusAudioEncoder.encodeForUpload(tone, 16_000)
        assertFalse(encoded.isOpus)
        assertEquals("audio/wav", encoded.contentType)
        assertEquals("wav", encoded.extension)
        assertTrue(encoded.bytes.size > 32_000)
        assertEquals("RIFF", String(encoded.bytes, 0, 4, Charsets.US_ASCII))
    }

    @Test
    fun muxedOggOpusDecodesCleanlyOnLiveSpeachesPlus() {
        val client = OkHttpClient.Builder()
            .connectTimeout(3, TimeUnit.SECONDS)
            .readTimeout(20, TimeUnit.SECONDS)
            .build()
        val healthOk = runCatching {
            client.newCall(Request.Builder().url("http://127.0.0.1:1327/health").get().build()).execute().use {
                it.isSuccessful
            }
        }.getOrDefault(false)
        assumeTrue("Live speaches-plus at 127.0.0.1:1327 required", healthOk)

        val hasFfmpeg = runCatching {
            ProcessBuilder("ffmpeg", "-version").start().waitFor() == 0
        }.getOrDefault(false)
        assumeTrue("ffmpeg required to generate real libopus packets on JVM", hasFfmpeg)

        val speechReq = Request.Builder()
            .url("http://127.0.0.1:1327/v1/audio/speech")
            .post(
                JSONObject()
                    .put("model", "kokoro")
                    .put("voice", "af_heart")
                    .put("input", "Bandwidth saving Opus container verification passed.")
                    .put("response_format", "wav")
                    .toString()
                    .toRequestBody("application/json".toMediaType()),
            )
            .build()
        val wavBytes = client.newCall(speechReq).execute().use { resp ->
            assertTrue("TTS failed: HTTP ${resp.code}", resp.isSuccessful)
            resp.body!!.bytes()
        }
        val decoded = WavCodec.decodeWav(wavBytes)
        val pcm16k = WavCodec.resampleLinear(decoded.samples, decoded.sampleRate, 16_000)
        val wav16k = WavCodec.encodePcm16Wav(pcm16k, 16_000)

        val tmpDir = java.nio.file.Files.createTempDirectory("opus-mux-test").toFile()
        try {
            val inWav = File(tmpDir, "in.wav").apply { writeBytes(wav16k) }
            val refOgg = File(tmpDir, "ref.ogg")
            val rc = ProcessBuilder(
                "ffmpeg", "-y", "-v", "error",
                "-i", inWav.absolutePath,
                "-ar", "16000", "-ac", "1",
                "-c:a", "libopus", "-b:a", "24k", "-application", "voip",
                refOgg.absolutePath,
            ).start().waitFor()
            assertEquals("ffmpeg libopus encode failed", 0, rc)

            val (preSkip, rawPackets) = extractOpusPacketsFromOgg(refOgg.readBytes())
            assertTrue("Expected > 20 Opus packets, got ${rawPackets.size}", rawPackets.size > 20)

            val ourOgg = OpusAudioEncoder.muxOggOpus(
                packets = rawPackets,
                inputSampleRate = 16_000,
                channels = 1,
                preSkip48k = preSkip,
                totalInputSamples48k = pcm16k.size.toLong() * 3L,
            )
            assertTrue(
                "Expected >= 6x compression vs WAV (wav=${wav16k.size}, ogg=${ourOgg.size})",
                ourOgg.size * 6 < wav16k.size,
            )

            val mp = MultipartBody.Builder()
                .setType(MultipartBody.FORM)
                .addFormDataPart("file", "turn.ogg", ourOgg.toRequestBody("audio/ogg".toMediaType()))
                .addFormDataPart("model", "cohere-transcribe-2")
                .addFormDataPart("response_format", "json")
                .build()
            val asrReq = Request.Builder()
                .url("http://127.0.0.1:1327/v1/audio/transcriptions")
                .post(mp)
                .build()
            val transcript = client.newCall(asrReq).execute().use { resp ->
                assertTrue("ASR failed on our muxed Ogg/Opus: HTTP ${resp.code}", resp.isSuccessful)
                JSONObject(resp.body!!.string()).optString("text", "")
            }
            assertNotNull(transcript)
            assertTrue(
                "Expected transcript to contain 'Opus' and 'verification', got: $transcript",
                transcript.contains("opus", ignoreCase = true) &&
                    transcript.contains("verification", ignoreCase = true),
            )
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    private data class OggPage(
        val headerType: Int,
        val granulePos: Long,
        val seqNo: Int,
        val segments: List<Int>,
        val payload: ByteArray,
    )

    private fun parseOggPages(bytes: ByteArray): List<OggPage> {
        val pages = ArrayList<OggPage>()
        var off = 0
        while (off < bytes.size) {
            assertEquals("OggS", String(bytes, off, 4, Charsets.US_ASCII))
            val bb = ByteBuffer.wrap(bytes, off, bytes.size - off).slice().order(ByteOrder.LITTLE_ENDIAN)
            val headerType = bytes[off + 5].toInt() and 0xFF
            val granule = bb.getLong(6)
            val seqNo = bb.getInt(18)
            val storedCrc = bb.getInt(22)
            val segCount = bytes[off + 26].toInt() and 0xFF
            val segs = ArrayList<Int>(segCount)
            var payloadLen = 0
            for (i in 0 until segCount) {
                val s = bytes[off + 27 + i].toInt() and 0xFF
                segs.add(s)
                payloadLen += s
            }
            val pageLen = 27 + segCount + payloadLen
            val pageCopy = bytes.copyOfRange(off, off + pageLen)
            pageCopy[22] = 0; pageCopy[23] = 0; pageCopy[24] = 0; pageCopy[25] = 0
            assertEquals("Ogg CRC mismatch on page $seqNo", storedCrc, OpusAudioEncoder.oggCrc32(pageCopy))
            pages.add(
                OggPage(
                    headerType = headerType,
                    granulePos = granule,
                    seqNo = seqNo,
                    segments = segs,
                    payload = bytes.copyOfRange(off + 27 + segCount, off + pageLen),
                ),
            )
            off += pageLen
        }
        return pages
    }

    private fun extractOpusPacketsFromOgg(ogg: ByteArray): Pair<Int, List<ByteArray>> {
        val pages = parseOggPages(ogg)
        val packets = ArrayList<ByteArray>()
        var current = ByteArray(0)
        for (p in pages) {
            var pOff = 0
            for (seg in p.segments) {
                current += p.payload.copyOfRange(pOff, pOff + seg)
                pOff += seg
                if (seg < 255) {
                    packets.add(current)
                    current = ByteArray(0)
                }
            }
        }
        assertTrue(packets.size >= 3)
        val head = packets[0]
        val preSkip = (head[10].toInt() and 0xFF) or ((head[11].toInt() and 0xFF) shl 8)
        return preSkip to packets.drop(2)
    }
}
