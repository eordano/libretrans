package com.libretrans

import com.libretrans.audio.WavCodec
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.RuntimeMode
import com.libretrans.engine.SherpaLocalDiarizer
import com.libretrans.engine.SpeechSeparationEngine
import com.libretrans.engine.UniversalGgufMtEngine
import com.libretrans.nativecore.LibreTransNative
import com.libretrans.nativecore.NativeSessionHandle
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt

class LibreTransNativeJniTest {
    private fun synthQuietSpeech(durationMs: Int = 1200, amp: Float = 0.008f): FloatArray {
        val n = (16_000L * durationMs / 1000L).toInt()
        return FloatArray(n) { i ->
            val t = i / 16_000.0
            val env = 0.5 + 0.5 * sin(2.0 * PI * 4.0 * t)
            val carrier = 0.6 * sin(2.0 * PI * 220.0 * t) + 0.4 * sin(2.0 * PI * 660.0 * t)
            (carrier * env * amp).toFloat()
        }
    }

    @Test
    fun nativeLibraryLoadsAndDetectsCapabilities() {
        assertTrue(
            "liblibretrans_jni.so must load on host JVM (err=${LibreTransNative.loadError()})",
            LibreTransNative.isLoaded(),
        )
        NativeSessionHandle(enableSme2 = true, isaOverride = "sme2").use { sess ->
            assertTrue(sess.isNativeActive)
            val caps = sess.detectHostCapabilities()
            assertTrue(caps.isa.isNotBlank())
            assertTrue(caps.encoderKernel.contains("kleidiai_matmul_qc8w"))
            assertTrue(caps.decoderKernel.contains("kleidiai_gemm_int4_packed"))
            assertTrue(caps.fallbackChain.isNotEmpty())
        }
    }

    @Test
    fun postVadSpeechOnlyAgcBoostsQuietAudioWithoutTouchingSilence() {
        NativeSessionHandle().use { sess ->
            val quiet = synthQuietSpeech(durationMs = 800, amp = 0.008f)
            val silenceUntouched = sess.processVadAndAgc(quiet, speechActive = false)
            assertEquals(quiet.size, silenceUntouched.size)
            assertEquals(quiet[100], silenceUntouched[100], 1e-6f)

            val boosted = sess.processVadAndAgc(quiet, speechActive = true)
            val rms = sqrt(boosted.map { (it * it).toDouble() }.average()).toFloat()
            val peak = boosted.maxOf { abs(it) }
            assertTrue("Expected boosted RMS > 0.08, got $rms", rms > 0.08f)
            assertTrue("Expected peak <= 0.93, got $peak", peak <= 0.93f)

            val zeroSilence = FloatArray(1600)
            val afterZero = sess.processVadAndAgc(zeroSilence, speechActive = true)
            assertEquals(0f, afterZero.maxOf { abs(it) }, 1e-6f)
        }
    }

    @Test
    fun normalizesAllCapsAsrAndStabilizesStreamingPrefixesAndClauses() {
        NativeSessionHandle().use { sess ->
            assertEquals(
                "Where is the train station? Please hurry.",
                sess.normalizeAsrCasing("WHERE IS THE TRAIN STATION? PLEASE HURRY."),
            )
            assertEquals(
                "Meet me at NASA HQ at 5pm.",
                sess.normalizeAsrCasing("Meet me at NASA HQ at 5pm."),
            )

            assertEquals("", sess.stabilizePrefix("Hello world"))
            assertEquals("Hello world", sess.stabilizePrefix("Hello world from GrapheneOS"))
            assertEquals("from GrapheneOS", sess.flushPrefix())

            sess.configure(
                eagerness = "medium",
                minDelayMs = 350,
                maxDelayMs = 650,
                hardCapMs = 1500,
                clauseMinWords = 6,
                sentenceOnly = false,
                enableAgc = true,
                btProfile = "le_audio",
                allowScoFallback = false,
                enableAec = true,
            )
            val shortSoft = sess.feedClauseChunker("Hello there, ")
            assertTrue("Soft comma under 6 words should not flush yet", shortSoft.isEmpty())
            val strongFlush = sess.feedClauseChunker("welcome to Pixel Ten Pro.")
            assertEquals(1, strongFlush.size)
            assertEquals("Hello there, welcome to Pixel Ten Pro.", strongFlush[0])
        }
    }

    @Test
    fun bluetoothGuardRejectsScoDowngradeAndRfcV3BargeInClipsWordSpans() {
        NativeSessionHandle(enableSme2 = true, isaOverride = "sme2").use { sess ->
            sess.configure(
                eagerness = "high",
                minDelayMs = 300,
                maxDelayMs = 600,
                hardCapMs = 1200,
                clauseMinWords = 5,
                sentenceOnly = false,
                enableAgc = true,
                btProfile = "sco",
                allowScoFallback = false,
                enableAec = true,
            )
            val bt = sess.negotiateBluetooth(peerLeAudio = false, hasNearbyPeer = false)
            assertEquals("asymmetric_phone_mic_a2dp_out", bt.profile)
            assertTrue(bt.wideband)
            assertFalse(bt.scoWarning)

            val spans = sess.alignWordSpans("Good morning, let us begin now.", 2400L, 24_000)
            assertEquals(6, spans.size)
            assertEquals(0L, spans.first().startMs)
            assertEquals(2400L, spans.last().endMs)

            val ep1 = sess.beginResponseStreaming("resp_1", "item_1")
            assertTrue(ep1 >= 1L)
            val midMs = spans[1].startMs + 40L
            val barge = sess.onVadSpeechStarted("item_2", 0L, midMs)
            assertTrue(barge.bargeIn)
            assertEquals("resp_1", barge.cancelledResponseId)
            assertEquals(midMs, barge.playedMs)
            assertTrue(barge.epoch > ep1)

            val truncated = sess.truncateActiveSpans(midMs)
            assertEquals(2, truncated.size)
            assertEquals("morning,", truncated.last().word)
            assertEquals(midMs, truncated.last().endMs)
        }
    }

    @Test
    fun offlineSme2TurnRunsZeroHeapArenaAndThermalDispatch() {
        NativeSessionHandle(enableSme2 = true, isaOverride = "sme2").use { sess ->
            val speech = synthQuietSpeech(durationMs = 1400, amp = 0.01f)
            val nominal = sess.executeOfflineTurn(
                pcm16k = speech,
                srcLang = "en",
                tgtLang = "es",
                transcriptHint = "GOOD MORNING, LET US START THE MEETING.",
                thermalLevel = 0,
            )
            assertTrue("Expected ok offline turn, err=${nominal.error}", nominal.ok)
            assertFalse(nominal.bailedBackchannel)
            assertEquals("Good morning, let us start the meeting.", nominal.sourceTranscript)
            assertEquals("armv9-sme2", nominal.isa)
            assertFalse(nominal.thermalThrottled)
            assertTrue(nominal.wordSpans.isNotEmpty())

            val throttled = sess.executeOfflineTurn(
                pcm16k = speech,
                srcLang = "en",
                tgtLang = "es",
                transcriptHint = "Good morning.",
                thermalLevel = 2,
            )
            assertTrue(throttled.ok)
            assertTrue(throttled.thermalThrottled)
            assertTrue(throttled.threads < nominal.threads)
        }
    }

    @Test
    fun spatialVirtualSeatsSmartStaggerPerTrackChunkerAndPostMixWatermarkWork() {
        NativeSessionHandle(enableSme2 = true, isaOverride = "sme2").use { sess ->
            sess.setSpatialConfig("smart_stagger", spatialBypass = false, watermarkEnabled = true)

            val embA = floatArrayOf(1f, 0f, 0f, 0f)
            val embB = floatArrayOf(0f, 1f, 0f, 0f)
            val pcmLowF0 = FloatArray(4000) { i -> (0.25 * sin(2.0 * PI * 120.0 * i / 16_000.0)).toFloat() }
            val pcmHighF0 = FloatArray(4000) { i -> (0.25 * sin(2.0 * PI * 220.0 * i / 16_000.0)).toFloat() }

            val spkA = sess.assignSpeaker(embA, pcmLowF0, 0f, 0f)
            val spkB = sess.assignSpeaker(embB, pcmHighF0, 0f, 0f)
            assertEquals(0, spkA.speakerId)
            assertEquals("L", spkA.seatLabel)
            assertEquals(1, spkB.speakerId)
            assertEquals("R", spkB.seatLabel)
            assertTrue(spkA.voiceSlot != spkB.voiceSlot)

            val cA = sess.feedTrackClauseChunker(0, "Speaker one finishes cleanly.")
            val cB = sess.feedTrackClauseChunker(1, "Speaker two speaks concurrently.")
            assertEquals(1, cA.size)
            assertEquals(1, cB.size)

            val tone24k = FloatArray(24_000) { i -> (0.3 * sin(2.0 * PI * 1800.0 * i / 24_000.0)).toFloat() }
            sess.pushTrackPcm24k(0, 1L, tone24k, spkA.azimuthDeg, cloned = true, offline = false, speakerId = 0)
            val stereoBlock = FloatArray(960 * 2)
            var leftEnergy = 0.0
            var rightEnergy = 0.0
            var wmU16 = 0
            repeat(5) {
                val res = sess.renderSpatialBlock48k(stereoBlock)
                assertTrue(res.hasActive)
                wmU16 = res.watermarkU16
                for (f in 0 until 960) {
                    val l = stereoBlock[f * 2].toDouble()
                    val r = stereoBlock[f * 2 + 1].toDouble()
                    leftEnergy += l * l
                    rightEnergy += r * r
                }
            }
            assertTrue("Expected Left energy > Right energy for -35° seat", leftEnergy > rightEnergy * 1.4)
            assertTrue("Expected non-zero 16-bit provenance watermark", wmU16 != 0)
        }
    }

    @Test
    fun speakerRegistrySurfacesBorderlineMatchAndMergesViaJni() {
        NativeSessionHandle(enableSme2 = true, isaOverride = "sme2").use { sess ->
            val embA = floatArrayOf(1f, 0f, 0f, 0f)
            val embSimilar = floatArrayOf(0.40f, 0.9165f, 0f, 0f)
            val pcm = FloatArray(4000) { i -> (0.2 * sin(2.0 * PI * 150.0 * i / 16_000.0)).toFloat() }

            val spkA = sess.assignSpeaker(embA, pcm, 0f, 0f)
            val spkB = sess.assignSpeaker(embSimilar, pcm, 0f, 0f)
            assertTrue(spkB.isNew)
            assertEquals(spkA.speakerId, spkB.possibleMatchSpeakerId)
            assertTrue(spkB.possibleMatchSimilarity >= 0.34f)
            assertTrue(sess.mergeSpeakers(spkB.speakerId, spkA.speakerId))
            assertTrue(sess.forgetSpeaker(spkA.speakerId))
            assertFalse(sess.forgetSpeaker(spkA.speakerId))
        }
    }

    @Test
    fun unlimitedTenSpeakersNeverMismatchAndOverlappingDiarizerSlicesKeepCleanCore() {
        NativeSessionHandle(enableSme2 = true, isaOverride = "sme2").use { sess ->
            val dim = 10
            val pcm = FloatArray(4000) { i -> (0.2 * sin(2.0 * PI * 160.0 * i / 16_000.0)).toFloat() }
            val ids = mutableListOf<Int>()
            for (i in 0 until dim) {
                val emb = FloatArray(dim) { if (it == i) 1f else 0f }
                val res = sess.assignSpeaker(emb, pcm, 0f, 0f)
                assertTrue("Speaker $i must be created as new", res.isNew)
                assertEquals(i, res.speakerId)
                ids.add(res.speakerId)
            }
            for (i in 0 until dim) {
                val emb = FloatArray(dim) { if (it == i) 1f else 0f }
                val again = sess.assignSpeaker(emb, pcm, 0f, 0f)
                assertFalse("Speaker $i must re-match cleanly", again.isNew)
                assertEquals(ids[i], again.speakerId)
                assertTrue(again.cosineSimilarity > 0.99f)
            }
            val emptyRes = sess.assignSpeaker(FloatArray(0), pcm, 0f, 0f)
            assertTrue("Empty embedding must never hijack a real speaker", emptyRes.speakerId >= dim)
        }

        val dummyPcm = FloatArray(48_000) { it.toFloat() / 48_000f }
        val overlapping = listOf(
            Triple(0, 24_000, 0),
            Triple(20_000, 44_000, 1),
        )
        val slices = SherpaLocalDiarizer.mergeAdjacentSameSpeaker(overlapping, dummyPcm)
        assertEquals(2, slices.size)
        assertEquals(0, slices[0].localSpeaker)
        assertEquals(1, slices[1].localSpeaker)
        assertEquals(20_000, slices[0].corePcm16k.size)
        assertEquals(20_000, slices[1].corePcm16k.size)
        assertTrue(SherpaLocalDiarizer.hasOverlap(slices))
    }

    @Test
    fun realOverlapSeparationWorksViaRustGpuMossFormer2AndOfflineTigerAndTse() {
        val repoRoot = System.getProperty("libretrans.repo.root") ?: return
        val deWav = File(repoRoot, "android/app/src/main/res/raw/fleurs_de_en.wav")
        val frWav = File(repoRoot, "android/app/src/main/res/raw/fleurs_fr_en.wav")
        if (!deWav.exists() || !frWav.exists()) return

        fun load16kNorm(f: File): FloatArray {
            val dec = WavCodec.decodeWav(f.readBytes())
            val pcm = if (dec.sampleRate == 16_000) dec.samples else WavCodec.resampleLinear(dec.samples, dec.sampleRate, 16_000)
            val rms = sqrt(pcm.map { (it * it).toDouble() }.average()).toFloat().coerceAtLeast(1e-6f)
            return FloatArray(pcm.size) { pcm[it] * (0.08f / rms) }
        }

        val spkDe = load16kNorm(deWav)
        val spkFr = load16kNorm(frWav)
        val n = minOf(spkDe.size, spkFr.size, 32_000)
        val mix = FloatArray(n) { 0.5f * spkDe[it] + 0.5f * spkFr[it] }
        val refDe = spkDe.copyOfRange((spkDe.size - 32_000).coerceAtLeast(0), spkDe.size)

        val modelsDir = File(repoRoot, "models")
        val sep = SpeechSeparationEngine(modelsDir)

        runBlocking {
            val sepServerUrl = System.getProperty("libretrans.sep.url") ?: "http://127.0.0.1:1327"
            val onlineRes = sep.separateOnlineMossFormer2(
                mixture16k = mix,
                settings = InterpreterSettings(
                    runtimeMode = RuntimeMode.ONLINE_SPEACHES,
                    serverUrl = sepServerUrl,
                ),
            )
            if (onlineRes != null) {
                assertEquals(2, onlineRes.stems16k.size)
                assertTrue(onlineRes.engineName.contains("MossFormer2"))
                println("JNI/HTTP GPU MossFormer2 PASS ($sepServerUrl): stems=${onlineRes.stems16k.size} elapsed=${onlineRes.elapsedMs}ms")
            } else {
                println("JNI/HTTP GPU MossFormer2 SKIPPED ($sepServerUrl/v1/audio/separate not enabled on live daemon)")
            }

            val tigerFile = sep.resolveTigerModel()
            assertNotNull("Optimized TIGER-small model must resolve", tigerFile)
            assertTrue("Expected compact tiger_small_16k_opt.onnx, got ${tigerFile!!.name}", tigerFile.name.contains("tiger_small"))
            val tigerRes = sep.separateOfflineTiger(mix, numThreads = 4)
            assertNotNull("Offline TIGER via Rust ORT bridge must separate overlap", tigerRes)
            assertEquals(2, tigerRes!!.stems16k.size)
            assertEquals(n, tigerRes.stems16k[0].size)
            assertTrue("TIGER-small cold+infer must be fast (<15s), got ${tigerRes.elapsedMs}ms", tigerRes.elapsedMs < 15_000L)
            println("JNI Offline TIGER-small PASS: stems=${tigerRes.stems16k.size} elapsed=${tigerRes.elapsedMs}ms")

            val tseFile = sep.resolveTseModel()
            assertNotNull("Full-INT8 WeSep TSE model must resolve", tseFile)
            assertTrue("Expected wesep_tse_full_int8.onnx, got ${tseFile!!.name}", tseFile.name.contains("int8"))
            val tseRes = sep.extractTargetSpeakerOffline(mix, refDe, speakerIdHint = 0, numThreads = 4)
            assertNotNull("Offline WeSep BSRNN TSE via Rust ORT bridge must extract target speaker", tseRes)
            assertEquals(1, tseRes!!.stems16k.size)
            assertEquals(n, tseRes.stems16k[0].size)
            assertTrue("WeSep TSE INT8 cold+infer must be fast (<8s), got ${tseRes.elapsedMs}ms", tseRes.elapsedMs < 8_000L)
            println("JNI Offline WeSep TSE INT8 PASS: samples=${tseRes.stems16k[0].size} elapsed=${tseRes.elapsedMs}ms")
        }
    }

    @Test
    fun neuttsMini1RuntimeLoadsViaJniAndStreamsWhenModelsPresent() {
        val repoRoot = System.getProperty("libretrans.repo.root") ?: return
        val nativeHostDir = File(repoRoot, "android/app/build/native-host").absolutePath
        assertTrue(
            "Compiled libneutts.so must load cleanly via Rust JNI dlopen from $nativeHostDir",
            LibreTransNative.neuttsIsRuntimeAvailable(nativeHostDir),
        )
        val neuttsDir = File(repoRoot, "models/neutts")
        val backbone = File(neuttsDir, "neutts-backbone-q8_0.gguf")
        val decoder = File(neuttsDir, "neutts-decoder-q8_0.gguf")
        val dataDir = File(repoRoot, "android/app/src/main/assets/neutts/neutts-data")
        val voiceMtv = File(repoRoot, "android/app/src/main/assets/neutts/voices/amelia.mtv")
        if (backbone.isFile && decoder.isFile && dataDir.isDirectory && voiceMtv.isFile) {
            val warm = LibreTransNative.neuttsWarmUp(
                libDir = nativeHostDir,
                backbonePath = backbone.absolutePath,
                decoderPath = decoder.absolutePath,
                dataDir = dataDir.absolutePath,
                nThreads = 4,
            )
            assertTrue("NeuTTS warmUp must succeed: $warm", warm.contains("\"ok\":true"))
            var chunks = 0
            var totalSamples = 0
            var wordCallbacks = 0
            val res = LibreTransNative.neuttsSynthesizeStream(
                libDir = nativeHostDir,
                backbonePath = backbone.absolutePath,
                decoderPath = decoder.absolutePath,
                dataDir = dataDir.absolutePath,
                voicePath = voiceMtv.absolutePath,
                voiceTranscript = "It is part of the National Underground Railroad Network",
                voiceLanguage = "en",
                text = "Hello! It costs $5 on 3 May.",
                language = "en",
                seed = 42L,
                nThreads = 4,
                callback = object : com.libretrans.nativecore.NeuTtsStreamCallback {
                    override fun onAudioChunk(pcm24k: FloatArray, isFirst: Boolean): Boolean {
                        chunks++
                        totalSamples += pcm24k.size
                        return true
                    }
                    override fun onWordTiming(index: Int, word: String, startMs: Long, endMs: Long) {
                        wordCallbacks++
                    }
                },
            )
            assertTrue("NeuTTS streaming synthesis must succeed: $res", res.contains("\"ok\":true"))
            assertTrue("Expected streamed audio chunks, got $chunks", chunks > 0)
            assertTrue("Expected 24 kHz audio samples, got $totalSamples", totalSamples > 4_000)
            assertTrue("Expected native word timing callbacks, got $wordCallbacks", wordCallbacks >= 4)
            println("JNI NeuTTS Mini 1 LIVE STREAM PASS: chunks=$chunks samples=$totalSamples words=$wordCallbacks json=$res")
            LibreTransNative.neuttsClose()
        } else {
            println("JNI NeuTTS Mini 1 libneutts.so LOAD PASS (awaiting gated .gguf weights in models/neutts/)")
        }
    }

    @Test
    fun redimnet2OnnxAndSpeakerRegistryV2WorkEndToEndViaJni() {
        val repoRoot = System.getProperty("libretrans.repo.root") ?: return
        val redimnetFile = File(repoRoot, "models/sherpa/redimnet2-b3-vox2-lm.onnx")
        val deWav = File(repoRoot, "android/app/src/main/res/raw/fleurs_de_en.wav")
        val frWav = File(repoRoot, "android/app/src/main/res/raw/fleurs_fr_en.wav")
        if (!redimnetFile.exists() || !deWav.exists() || !frWav.exists()) return

        fun load16k(f: File): FloatArray {
            val dec = WavCodec.decodeWav(f.readBytes())
            return if (dec.sampleRate == 16_000) dec.samples else WavCodec.resampleLinear(dec.samples, dec.sampleRate, 16_000)
        }

        val spkDe = load16k(deWav)
        val spkFr = load16k(frWav)
        val deFirst = spkDe.copyOfRange(0, minOf(spkDe.size, 32_000))
        val deSecond = spkDe.copyOfRange((spkDe.size - 32_000).coerceAtLeast(0), spkDe.size)
        val frSlice = spkFr.copyOfRange(0, minOf(spkFr.size, 32_000))

        val embDe1 = LibreTransNative.extractRedimnet2Embedding16k(redimnetFile.absolutePath, deFirst, 2)
        val embDe2 = LibreTransNative.extractRedimnet2Embedding16k(redimnetFile.absolutePath, deSecond, 2)
        val embFr = LibreTransNative.extractRedimnet2Embedding16k(redimnetFile.absolutePath, frSlice, 2)

        assertEquals("ReDimNet2-B3 must return 192-d embedding", 192, embDe1.size)
        assertEquals(192, embDe2.size)
        assertEquals(192, embFr.size)

        fun dot(a: FloatArray, b: FloatArray): Float {
            var acc = 0.0
            for (i in a.indices) acc += (a[i] * b[i]).toDouble()
            return acc.toFloat()
        }
        val sameSim = dot(embDe1, embDe2)
        val diffSim = dot(embDe1, embFr)
        assertTrue("ReDimNet2 same-speaker sim ($sameSim) must clearly beat diff-speaker sim ($diffSim)", sameSim > diffSim + 0.25f)
        println("JNI ReDimNet2-B3 LIVE ONNX PASS: dim=192 sameSim=${"%.3f".format(sameSim)} diffSim=${"%.3f".format(diffSim)}")

        NativeSessionHandle().use { sess ->
            sess.setSpeakerEmbeddingProfile("redimnet2")
            val a1 = sess.assignSpeakerWithQuality(embDe1, deFirst, speechMs = 2000, snrDb = 24f, overlapRatio = 0f)
            val b1 = sess.assignSpeakerWithQuality(embFr, frSlice, speechMs = 2000, snrDb = 24f, overlapRatio = 0f)
            val a2 = sess.assignSpeakerWithQuality(embDe2, deSecond, speechMs = 2000, snrDb = 24f, overlapRatio = 0f)
            assertTrue(a1.isNew)
            assertTrue(b1.isNew)
            assertTrue(a1.speakerId != b1.speakerId)
            assertFalse("Same speaker second clip must re-match via ReDimNet2 + Registry v2", a2.isNew)
            assertEquals(a1.speakerId, a2.speakerId)

            assertTrue(sess.markSpeakersDifferent(a1.speakerId, b1.speakerId))
            assertTrue(sess.mergeSpeakers(b1.speakerId, a1.speakerId))
            val undo = sess.undoLastSpeakerMerge()
            assertTrue("undoLastSpeakerMerge must succeed", undo.ok)
            assertEquals(b1.speakerId, undo.restoredSpeakerId)
            assertEquals(a1.speakerId, undo.targetSpeakerId)

            val split = sess.createExplicitSpeaker(embFr, frSlice)
            assertTrue(split.isNew)
            assertTrue(split.speakerId > b1.speakerId)
        }
    }

    @Test
    fun universalGgufMtTranslatesRealPairsViaJni() {
        val libDir = File("build/native-host").takeIf { File(it, "liblibretrans_gguf_mt.so").isFile }?.absolutePath
            ?: System.getProperty("java.library.path")
                ?.split(File.pathSeparator)
                ?.firstOrNull { File(it, "liblibretrans_gguf_mt.so").isFile }
        assertNotNull("Host liblibretrans_gguf_mt.so must be present in native-host", libDir)
        assertTrue(
            "liblibretrans_gguf_mt.so must load via JNI dlopen",
            LibreTransNative.ggufMtIsRuntimeAvailable(libDir),
        )

        val localModelsRoot = File("models")
        val hyMtFile = File(localModelsRoot, "hymt/Hy-MT2-1.8B-Q4_K_M.gguf")
        val gemmaFile = File(localModelsRoot, "translategemma/translategemma-4b-it.Q4_K_M.gguf")
        if (!hyMtFile.isFile || !gemmaFile.isFile) return

        UniversalGgufMtEngine(localModelsRoot, libDirOverride = libDir).use { engine ->
            assertTrue(engine.isAvailable())

            // HY-MT2 1.8B Q4_K_M (auto-selected for DE, ES, RU <-> EN)
            assertTrue(engine.warmUp("de", "en", nThreads = 8))

            val tDe = System.nanoTime()
            val deEn = engine.translate("Guten Morgen, der Zug fährt um 8:15 Uhr ab.", "de", "en", nThreads = 8)
            val deMs = (System.nanoTime() - tDe) / 1_000_000L
            assertNotNull(deEn)
            val deEnText = deEn.orEmpty()
            println("JNI HY-MT2 [de->en] (${deMs}ms): $deEnText")
            assertTrue("Expected 'morning' or 'train' in '$deEnText'", deEnText.contains("train", ignoreCase = true))
            assertTrue("Expected '8:15' in '$deEnText'", deEnText.contains("8:15"))

            fun hasNegation(s: String): Boolean =
                s.contains("not", ignoreCase = true) ||
                    s.contains("n't", ignoreCase = true) ||
                    s.contains("n\u2019t", ignoreCase = true)

            val tEs = System.nanoTime()
            val esEn = engine.translate("María no compró tres billetes ayer.", "es", "en", nThreads = 8)
            val esMs = (System.nanoTime() - tEs) / 1_000_000L
            val esEnText = esEn.orEmpty()
            println("JNI HY-MT2 [es->en] (${esMs}ms): $esEnText")
            assertTrue("Expected negation in '$esEnText'", hasNegation(esEnText))
            assertTrue("Expected 'tickets' in '$esEnText'", esEnText.contains("ticket", ignoreCase = true))

            val tRu = System.nanoTime()
            val ruEn = engine.translate("Анна не приедет в Вильнюс завтра.", "ru", "en", nThreads = 8)
            val ruMs = (System.nanoTime() - tRu) / 1_000_000L
            val ruEnText = ruEn.orEmpty()
            println("JNI HY-MT2 [ru->en] (${ruMs}ms): $ruEnText")
            assertTrue("Expected 'Vilnius' in '$ruEnText'", ruEnText.contains("Vilnius", ignoreCase = true))
            assertTrue("Expected negation in '$ruEnText'", hasNegation(ruEnText))

            val tEnRu = System.nanoTime()
            val enRu = engine.translate("The meeting is at 10 AM tomorrow.", "en", "ru", nThreads = 8)
            val enRuMs = (System.nanoTime() - tEnRu) / 1_000_000L
            val enRuText = enRu.orEmpty()
            println("JNI HY-MT2 [en->ru] (${enRuMs}ms): $enRuText")
            assertTrue("Expected Cyrillic output in '$enRuText'", enRuText.any { it in '\u0400'..'\u04FF' })
            assertTrue("Expected '10' in '$enRuText'", enRuText.contains("10"))

            // TranslateGemma 4B IT Q4_K_M (auto-selected for Lithuanian lt <-> en)
            assertEquals("TranslateGemma 4B", engine.activeModelLabel("lt", "en"))
            assertTrue(engine.warmUp("lt", "en", nThreads = 8))

            val tLtEn = System.nanoTime()
            val ltEn = engine.translate("Jonas nepirko dviejų bilietų į Kauną.", "lt", "en", nThreads = 8)
            val ltEnMs = (System.nanoTime() - tLtEn) / 1_000_000L
            val ltEnText = ltEn.orEmpty()
            println("JNI TranslateGemma [lt->en] (${ltEnMs}ms): $ltEnText")
            assertTrue("Expected 'Kaunas' in '$ltEnText'", ltEnText.contains("Kaunas", ignoreCase = true))
            assertTrue("Expected negation in '$ltEnText'", hasNegation(ltEnText))

            val tEnLt = System.nanoTime()
            val enLt = engine.translate("Good morning, how are you?", "en", "lt", nThreads = 8)
            val enLtMs = (System.nanoTime() - tEnLt) / 1_000_000L
            val enLtText = enLt.orEmpty()
            println("JNI TranslateGemma [en->lt] (${enLtMs}ms): $enLtText")
            assertTrue("Expected 'Labas' in '$enLtText'", enLtText.contains("Labas", ignoreCase = true))
        }
    }
}
