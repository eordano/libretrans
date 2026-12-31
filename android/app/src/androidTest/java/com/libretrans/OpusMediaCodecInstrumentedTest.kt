package com.libretrans

import android.os.Build
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.libretrans.audio.OpusAudioEncoder
import com.libretrans.audio.WavCodec
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.sin

@RunWith(AndroidJUnit4::class)
class OpusMediaCodecInstrumentedTest {

    @Test
    fun androidMediaCodecEncodesOggOpusAtHighCompressionRatio() {
        assumeTrue("Requires Android 10+ (API 29+)", Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q)

        val pcm16k = FloatArray(16_000 * 3) { i ->
            val t = i / 16_000.0
            (0.25 * sin(2.0 * PI * 300.0 * t) + 0.15 * sin(2.0 * PI * 700.0 * t)).toFloat()
        }
        val wavBytes = WavCodec.encodePcm16Wav(pcm16k, 16_000)
        val encoded = OpusAudioEncoder.encodeForUpload(pcm16k, 16_000)

        assertTrue("Expected real Android MediaCodec Opus output", encoded.isOpus)
        assertEquals("audio/ogg", encoded.contentType)
        assertEquals("ogg", encoded.extension)
        assertEquals("OggS", String(encoded.bytes, 0, 4, Charsets.US_ASCII))
        assertTrue(
            "Expected >= 6x compression over 16k WAV (wav=${wavBytes.size}, ogg=${encoded.bytes.size})",
            encoded.bytes.size * 6 < wavBytes.size,
        )
    }

    @Test
    fun androidMediaCodecOggOpusRoundTripsThroughLiveSpeachesPlus() {
        assumeTrue("Requires Android 10+ (API 29+)", Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q)
        val client = OkHttpClient.Builder()
            .connectTimeout(3, TimeUnit.SECONDS)
            .readTimeout(20, TimeUnit.SECONDS)
            .build()
        val base = "http://10.0.2.2:1327"
        val reachable = runCatching {
            client.newCall(Request.Builder().url("$base/health").get().build()).execute().use { it.isSuccessful }
        }.getOrDefault(false)
        assumeTrue("Host speaches-plus at 10.0.2.2:1327 required", reachable)

        val ttsReq = Request.Builder()
            .url("$base/v1/audio/speech")
            .post(
                JSONObject()
                    .put("model", "kokoro")
                    .put("voice", "af_heart")
                    .put("input", "Android MediaCodec Opus upload saves ten times bandwidth.")
                    .put("response_format", "wav")
                    .toString()
                    .toRequestBody("application/json".toMediaType()),
            )
            .build()
        val wav = client.newCall(ttsReq).execute().use { resp ->
            assertTrue("TTS HTTP ${resp.code}", resp.isSuccessful)
            resp.body!!.bytes()
        }
        val decoded = WavCodec.decodeWav(wav)
        val pcm16k = WavCodec.resampleLinear(decoded.samples, decoded.sampleRate, 16_000)
        val wav16k = WavCodec.encodePcm16Wav(pcm16k, 16_000)

        val encoded = OpusAudioEncoder.encodeForUpload(pcm16k, 16_000)
        assertTrue("Expected Opus encoding on Android", encoded.isOpus)
        assertTrue(
            "Expected >= 6x compression (wav=${wav16k.size}, ogg=${encoded.bytes.size})",
            encoded.bytes.size * 6 < wav16k.size,
        )

        val mp = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("file", "turn.${encoded.extension}", encoded.bytes.toRequestBody(encoded.contentType.toMediaType()))
            .addFormDataPart("model", "cohere-transcribe-2")
            .addFormDataPart("response_format", "json")
            .build()
        val asrReq = Request.Builder().url("$base/v1/audio/transcriptions").post(mp).build()
        val text = client.newCall(asrReq).execute().use { resp ->
            assertTrue("ASR HTTP ${resp.code}", resp.isSuccessful)
            JSONObject(resp.body!!.string()).optString("text", "")
        }
        assertTrue(
            "Expected transcript mentioning Opus and bandwidth, got: $text",
            text.contains("opus", ignoreCase = true) && text.contains("bandwidth", ignoreCase = true),
        )
    }
}
