package com.libretrans

import com.libretrans.data.SessionRecorderRepository
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.LanguageOption
import com.libretrans.domain.ModelPackState
import com.libretrans.domain.ModelWarmupStage
import com.libretrans.domain.ModelWarmupStageStatus
import com.libretrans.domain.ModelWarmupState
import com.libretrans.domain.OfflineAsrModel
import com.libretrans.domain.OfflineTranslationMode
import com.libretrans.domain.RuntimeMode
import com.libretrans.domain.SpeedQualityPreset
import com.libretrans.engine.ModelPackManager
import com.libretrans.engine.ModelRequirementsResolver
import com.libretrans.engine.OfflineSme2Engine
import com.libretrans.engine.OnlineSpeachesEngine
import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.FileOutputStream
import java.net.InetSocketAddress
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class ModelRequirementsAndDownloadUxTest {

    private fun writeDummyFile(file: File, bytes: Int = 4096) {
        file.parentFile?.mkdirs()
        file.writeBytes(ByteArray(bytes) { ((it * 31) and 0xFF).toByte() })
    }

    private fun installParakeet(modelsDir: File, dirName: String = "parakeet-tdt-v3") {
        val dir = File(modelsDir, dirName)
        writeDummyFile(File(dir, "encoder.int8.onnx"), 4096)
        writeDummyFile(File(dir, "decoder.int8.onnx"), 2048)
        writeDummyFile(File(dir, "joiner.int8.onnx"), 2048)
        File(dir, "tokens.txt").writeText("<blk> 0\na 1\n")
    }

    private fun installCohere(modelsDir: File, dirName: String = "cohere-transcribe-2.0-nano") {
        val dir = File(modelsDir, dirName)
        writeDummyFile(File(dir, "encoder.int8.onnx"), 4096)
        writeDummyFile(File(dir, "decoder.int8.onnx"), 2048)
        File(dir, "tokens.txt").writeText("<blk> 0\na 1\n")
    }

    private fun installMarianPair(modelsDir: File, src: String, tgt: String, kvSuffix: String = "kv_int4") {
        writeDummyFile(File(modelsDir, "opus_mt_${src}_${tgt}_enc_${kvSuffix}.pte"), 4096)
        writeDummyFile(File(modelsDir, "opus_mt_${src}_${tgt}_dec_${kvSuffix}.pte"), 4096)
        File(modelsDir, "opus_mt_${src}_${tgt}_sp.json").writeText(
            """{"pad_token_id":0,"eos_token_id":1,"decoder_start_token_id":0,"enc_seq_len":64,"dec_seq_len":64,"vocab":[]}"""
        )
    }

    private fun installNeuTts(modelsDir: File, nested: Boolean = false, withEncoder: Boolean = true) {
        val base = if (nested) File(modelsDir, "neutts") else modelsDir
        writeDummyFile(File(base, "neutts-backbone-q8_0.gguf"), 4096)
        writeDummyFile(File(base, "neutts-decoder-q8_0.gguf"), 4096)
        if (withEncoder) {
            writeDummyFile(File(base, "neutts-voice-encoder-q8_0.gguf"), 4096)
        }
    }

    private fun installPiper(modelsDir: File, dirName: String = "piper-en") {
        val dir = File(modelsDir, dirName)
        writeDummyFile(File(dir, "en_US-amy-medium.onnx"), 4096)
        File(dir, "tokens.txt").writeText("_ 0\na 1\n")
        File(dir, "espeak-ng-data").mkdirs()
    }

    @Test
    fun resolverTracksExactRequirementsAcrossLanguageAsrAndFeatureToggles() {
        val freshCatalog = ModelPackManager.defaultCatalog()

        // 1. German -> English with Parakeet, Read Aloud ON, Voice Cloning ON, Overlap Sep ON
        val deEnSettings = InterpreterSettings(
            runtimeMode = RuntimeMode.OFFLINE_SME2,
            sourceLang = "de",
            targetLang = "en",
            offlineAsrModel = OfflineAsrModel.PARAKEET_TDT_V3,
            readAloud = true,
            voiceCloningEnabled = true,
            overlapSeparationEnabled = true,
        )
        val deEnPlan = ModelRequirementsResolver.resolve(
            settings = deEnSettings,
            packs = freshCatalog,
            triggerReason = ModelRequirementsResolver.describeTriggerReason(
                InterpreterSettings(sourceLang = "auto", targetLang = "en"),
                deEnSettings,
            ),
        )
        assertFalse(deEnPlan.isOfflineReady)
        assertEquals(
            setOf(
                ModelRequirementsResolver.PACK_PARAKEET_TDT_V3,
                ModelRequirementsResolver.PACK_MARIAN_DE_EN,
                ModelRequirementsResolver.PACK_NEUTTS_BACKBONE,
                ModelRequirementsResolver.PACK_NEUTTS_DECODER,
            ),
            deEnPlan.requiredMissing.map { it.id }.toSet(),
        )
        assertEquals(
            setOf(
                ModelRequirementsResolver.PACK_NEUTTS_VOICE_ENCODER,
                ModelRequirementsResolver.PACK_SORTFORMER_V21,
                ModelRequirementsResolver.PACK_TIGER_SMALL,
                ModelRequirementsResolver.PACK_WESEP_TSE,
            ),
            deEnPlan.recommendedMissing.map { it.id }.toSet(),
        )
        assertEquals(640 + 68 + 52 + 29, deEnPlan.totalRequiredMb)
        assertEquals(47 + 173 + 8 + 17, deEnPlan.totalRecommendedMb)
        assertEquals("Switched to On-Device mode", deEnPlan.triggerReason)
        assertEquals(4, deEnPlan.builtInModels.size)

        // 2. Disabling readAloud + overlapSeparation drops TTS/voice-cloning/separation requirements
        val textOnlySettings = deEnSettings.copy(
            readAloud = false,
            voiceCloningEnabled = false,
            overlapSeparationEnabled = false,
        )
        val textOnlyPlan = ModelRequirementsResolver.resolve(textOnlySettings, freshCatalog)
        assertEquals(
            setOf(
                ModelRequirementsResolver.PACK_PARAKEET_TDT_V3,
                ModelRequirementsResolver.PACK_MARIAN_DE_EN,
            ),
            textOnlyPlan.requiredMissing.map { it.id }.toSet(),
        )
        assertEquals(
            setOf(ModelRequirementsResolver.PACK_SORTFORMER_V21),
            textOnlyPlan.recommendedMissing.map { it.id }.toSet(),
        )

        // 3. Switching offline ASR to Cohere Transcribe 2.0 Nano
        val cohereSettings = textOnlySettings.copy(offlineAsrModel = OfflineAsrModel.COHERE_TRANSCRIBE_NANO)
        val coherePlan = ModelRequirementsResolver.resolve(
            cohereSettings,
            freshCatalog,
            ModelRequirementsResolver.describeTriggerReason(textOnlySettings, cohereSettings),
        )
        assertTrue(coherePlan.requiredMissing.any { it.id == ModelRequirementsResolver.PACK_COHERE_NANO })
        assertFalse(coherePlan.requiredMissing.any { it.id == ModelRequirementsResolver.PACK_PARAKEET_TDT_V3 })
        assertEquals("Switched to Cohere Transcribe 2.0 Nano", coherePlan.triggerReason)

        // 4. Switching offline ASR to Zipformer with heardLanguages = [fr, de]
        val zipSettings = textOnlySettings.copy(
            sourceLang = "auto",
            targetLang = "en",
            heardLanguages = listOf("fr", "de"),
            offlineAsrModel = OfflineAsrModel.ZIPFORMER_STREAMING,
        )
        val zipPlan = ModelRequirementsResolver.resolve(zipSettings, freshCatalog)
        assertEquals(
            setOf(
                ModelRequirementsResolver.PACK_ZIPFORMER_FR,
                ModelRequirementsResolver.PACK_ZIPFORMER_DE,
                ModelRequirementsResolver.PACK_MARIAN_FR_EN,
                ModelRequirementsResolver.PACK_MARIAN_DE_EN,
            ),
            zipPlan.requiredMissing.map { it.id }.toSet(),
        )
    }

    @Test
    fun resolverSurfacesUnsupportedOfflinePairsCleanlyWithoutCrashing() {
        val freshCatalog = ModelPackManager.defaultCatalog()

        val jaEn = InterpreterSettings(sourceLang = "ja", targetLang = "en", readAloud = false)
        val jaEnPlan = ModelRequirementsResolver.resolve(jaEn, freshCatalog)
        assertFalse(jaEnPlan.isOfflineReady)
        assertEquals(listOf("ja>en"), jaEnPlan.unsupportedPairs)
        assertEquals("Japanese → English", ModelRequirementsResolver.formatPairLabel("ja>en"))

        val autoJa = InterpreterSettings(sourceLang = "auto", targetLang = "ja", readAloud = true)
        val autoJaPlan = ModelRequirementsResolver.resolve(autoJa, freshCatalog)
        assertFalse(autoJaPlan.isOfflineReady)
        assertEquals(listOf("auto>ja"), autoJaPlan.unsupportedPairs)
        assertEquals("ja", autoJaPlan.unsupportedTtsLang)

        // Mixed heard languages: one supported (de>en), one unsupported (ko>en)
        val mixed = InterpreterSettings(
            sourceLang = "auto",
            targetLang = "en",
            heardLanguages = listOf("de", "ko"),
            readAloud = false,
        )
        val mixedPlan = ModelRequirementsResolver.resolve(mixed, freshCatalog)
        assertTrue(mixedPlan.requiredMissing.any { it.id == ModelRequirementsResolver.PACK_MARIAN_DE_EN })
        assertEquals(listOf("ko>en"), mixedPlan.unsupportedPairs)
    }

    @Test
    fun onDiskDetectionMatchesEveryRealEnginePathAndRejectsPartialInstalls() {
        val dir = Files.createTempDirectory("libretrans_detect_test").toFile()
        try {
            // Partial installs must NOT be reported as INSTALLED:
            // - Parakeet with only encoder (missing decoder, joiner, tokens.txt)
            writeDummyFile(File(dir, "parakeet-tdt-v3/encoder.int8.onnx"), 4096)
            // - MarianMT DE->EN with only encoder (missing decoder and _sp.json)
            writeDummyFile(File(dir, "opus_mt_de_en_enc_kv_int4.pte"), 4096)

            val mgr = ModelPackManager(dir)
            assertEquals(
                ModelPackState.NOT_INSTALLED,
                mgr.packs.value.first { it.id == ModelRequirementsResolver.PACK_PARAKEET_TDT_V3 }.state,
            )
            assertEquals(
                ModelPackState.NOT_INSTALLED,
                mgr.packs.value.first { it.id == ModelRequirementsResolver.PACK_MARIAN_DE_EN }.state,
            )

            // Now install complete real paths across all engine families (including nested neutts/ and alternate separation dirs)
            installParakeet(dir, "parakeet-tdt-v3")
            installCohere(dir, "cohere-transcribe-2.0-nano")
            installMarianPair(dir, "de", "en", "kv_int4")
            installMarianPair(dir, "es", "en", "kv_int4")
            installMarianPair(dir, "es", "de", "kv_int4")
            installMarianPair(dir, "fr", "en", "kv_int8")
            installMarianPair(dir, "en", "es", "kv_int4")
            installNeuTts(dir, nested = true, withEncoder = true)
            installPiper(dir, "piper-en")
            writeDummyFile(File(dir, "sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.int8.onnx"), 4096)
            writeDummyFile(File(dir, "separation/tiger-speech-small/tiger_small_16k_opt.onnx"), 4096)
            writeDummyFile(File(dir, "separation/wesep_tse_full_int8.onnx"), 4096)

            mgr.refreshInstalledStates()
            val byId = mgr.packs.value.associateBy { it.id }

            val mustBeInstalled = listOf(
                ModelRequirementsResolver.PACK_PARAKEET_TDT_V3,
                ModelRequirementsResolver.PACK_COHERE_NANO,
                ModelRequirementsResolver.PACK_MARIAN_DE_EN,
                ModelRequirementsResolver.PACK_MARIAN_ES_EN,
                ModelRequirementsResolver.PACK_MARIAN_ES_DE,
                ModelRequirementsResolver.PACK_MARIAN_FR_EN,
                ModelRequirementsResolver.PACK_MARIAN_EN_ES,
                ModelRequirementsResolver.PACK_NEUTTS_BACKBONE,
                ModelRequirementsResolver.PACK_NEUTTS_DECODER,
                ModelRequirementsResolver.PACK_NEUTTS_VOICE_ENCODER,
                ModelRequirementsResolver.PACK_PIPER_EN,
                ModelRequirementsResolver.PACK_SORTFORMER_V21,
                ModelRequirementsResolver.PACK_TIGER_SMALL,
                ModelRequirementsResolver.PACK_WESEP_TSE,
                "speaker_redimnet2_b3",
            )
            for (id in mustBeInstalled) {
                assertEquals("Expected $id to be INSTALLED", ModelPackState.INSTALLED, byId[id]?.state)
            }

            // Full settings on fully installed device -> calm Offline Ready with 5 pairs!
            val plan = ModelRequirementsResolver.resolve(
                InterpreterSettings(
                    runtimeMode = RuntimeMode.OFFLINE_SME2,
                    sourceLang = "auto",
                    targetLang = "en",
                    readAloud = true,
                    voiceCloningEnabled = true,
                    overlapSeparationEnabled = true,
                ),
                mgr.packs.value,
            )
            assertTrue("Fully installed device must be offline ready", plan.isOfflineReady)
            assertTrue("No required packs missing", plan.requiredMissing.isEmpty())
            assertTrue("No recommended packs missing", plan.recommendedMissing.isEmpty())
            assertEquals(5, plan.installedPairCount)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun piperVoiceSatisfiesOfflineTtsAndKeepsNeuttsOptionalForCloning() {
        val dir = Files.createTempDirectory("libretrans_piper_fallback_test").toFile()
        try {
            installParakeet(dir)
            installMarianPair(dir, "de", "en")
            installPiper(dir, "piper-en")
            val mgr = ModelPackManager(dir)

            val plan = ModelRequirementsResolver.resolve(
                InterpreterSettings(
                    sourceLang = "de",
                    targetLang = "en",
                    readAloud = true,
                    voiceCloningEnabled = true,
                    overlapSeparationEnabled = false,
                ),
                mgr.packs.value,
            )
            assertTrue("Piper EN satisfies offline TTS without blocking offline mode", plan.isOfflineReady)
            assertTrue(plan.requiredMissing.isEmpty())
            assertTrue(plan.recommendedMissing.any { it.id == ModelRequirementsResolver.PACK_NEUTTS_BACKBONE })
            assertTrue(plan.recommendedMissing.any { it.id == ModelRequirementsResolver.PACK_NEUTTS_VOICE_ENCODER })
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun diskSpaceGuardBlocksOversizedDownloadBeforeNetworkCall() = runTest {
        val dir = Files.createTempDirectory("libretrans_disk_guard_test").toFile()
        try {
            // Only 200 MB free — less than Parakeet (640 MB) + 300 MB safety buffer
            val mgr = ModelPackManager(
                modelsDir = dir,
                availableBytesProvider = { 200L * 1024L * 1024L },
            )
            val check = mgr.checkDiskSpaceForPacks(listOf(ModelRequirementsResolver.PACK_PARAKEET_TDT_V3))
            assertFalse(check.sufficient)
            assertEquals(640, check.requiredMb)
            assertEquals(300, check.bufferMb)
            assertEquals(200, check.availableMb)

            val batch = mgr.downloadPacks(
                listOf(ModelRequirementsResolver.PACK_PARAKEET_TDT_V3),
                "http://127.0.0.1:1/models",
            )
            assertNotNull(batch.insufficientSpace)
            assertFalse(batch.allSucceeded)
            assertEquals(940, mgr.queueState.value.insufficientStorageRequiredMb)
            assertEquals(200, mgr.queueState.value.insufficientStorageAvailableMb)
            assertNotNull(mgr.queueState.value.lastError)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun multiFileBatchDownloadSupportsRetryAndZipSlipSafeArchiveExtraction() = runBlocking {
        val dir = Files.createTempDirectory("libretrans_http_batch_test").toFile()
        val failTigerOnce = AtomicBoolean(true)
        val requestCounter = AtomicInteger(0)
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/models/") { exchange ->
            requestCounter.incrementAndGet()
            val path = exchange.requestURI.path
            if (path.contains("tiger_small_16k_opt.onnx") && failTigerOnce.compareAndSet(true, false)) {
                val msg = "temporary error".toByteArray()
                exchange.sendResponseHeaders(500, msg.size.toLong())
                exchange.responseBody.use { it.write(msg) }
                return@createContext
            }
            val payload = if (path.endsWith(".json")) {
                """{"pad_token_id":0,"eos_token_id":1,"decoder_start_token_id":0,"enc_seq_len":64,"dec_seq_len":64,"vocab":[]}"""
                    .toByteArray()
            } else {
                ByteArray(8192) { ((it * 13) and 0xFF).toByte() }
            }
            exchange.sendResponseHeaders(200, payload.size.toLong())
            exchange.responseBody.use { it.write(payload) }
        }
        server.start()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}/models"
            val mgr = ModelPackManager(
                modelsDir = dir,
                availableBytesProvider = { 4_000L * 1024L * 1024L },
            )

            // 1. Download multi-file MarianMT DE->EN (3 files) + TIGER (fails first time with HTTP 500)
            val firstRes = mgr.downloadPacks(
                listOf(ModelRequirementsResolver.PACK_MARIAN_DE_EN, ModelRequirementsResolver.PACK_TIGER_SMALL),
                baseUrl,
            )
            assertFalse(firstRes.allSucceeded)
            assertEquals(listOf(ModelRequirementsResolver.PACK_MARIAN_DE_EN), firstRes.succeededIds)
            assertTrue(firstRes.failedErrors.containsKey(ModelRequirementsResolver.PACK_TIGER_SMALL))
            assertEquals(
                ModelPackState.INSTALLED,
                mgr.packs.value.first { it.id == ModelRequirementsResolver.PACK_MARIAN_DE_EN }.state,
            )
            assertTrue(File(dir, "opus_mt_de_en_enc_kv_int4.pte").isFile)
            assertTrue(File(dir, "opus_mt_de_en_dec_kv_int4.pte").isFile)
            assertTrue(File(dir, "opus_mt_de_en_sp.json").isFile)
            assertEquals(
                ModelPackState.FAILED,
                mgr.packs.value.first { it.id == ModelRequirementsResolver.PACK_TIGER_SMALL }.state,
            )

            // 2. Retry failed packs -> only TIGER is re-downloaded and succeeds
            val beforeRetryCalls = requestCounter.get()
            val retryRes = mgr.retryFailedPacks(baseUrl)
            assertTrue("Retry should succeed", retryRes.allSucceeded)
            assertEquals(listOf(ModelRequirementsResolver.PACK_TIGER_SMALL), retryRes.succeededIds)
            assertEquals("Retry must only issue 1 HTTP request for failed pack", 1, requestCounter.get() - beforeRetryCalls)
            assertEquals(
                ModelPackState.INSTALLED,
                mgr.packs.value.first { it.id == ModelRequirementsResolver.PACK_TIGER_SMALL }.state,
            )
            assertNull(mgr.queueState.value.lastError)

            // 3. Zip archive extraction succeeds for valid archive and blocks zip-slip traversal
            val goodZip = File(dir, "good_pack.zip")
            ZipOutputStream(FileOutputStream(goodZip)).use { zos ->
                zos.putNextEntry(ZipEntry("nested/file.txt"))
                zos.write("hello-model".toByteArray())
                zos.closeEntry()
            }
            val extractDir = File(dir, "extracted_ok")
            ModelPackManager.extractArchiveSafely(goodZip, goodZip.name, extractDir)
            assertEquals("hello-model", File(extractDir, "nested/file.txt").readText())

            val badZip = File(dir, "evil.zip")
            ZipOutputStream(FileOutputStream(badZip)).use { zos ->
                zos.putNextEntry(ZipEntry("../escaped.txt"))
                zos.write("nope".toByteArray())
                zos.closeEntry()
            }
            val slipResult = runCatching {
                ModelPackManager.extractArchiveSafely(badZip, badZip.name, File(dir, "extracted_bad"))
            }
            assertTrue("Zip-slip traversal must be blocked", slipResult.isFailure)
            assertFalse(File(dir, "escaped.txt").exists())
        } finally {
            server.stop(0)
            dir.deleteRecursively()
        }
    }

    @Test
    fun batchDownloadCancellationStopsCleanlyAndLeavesNoPartFiles() = runBlocking {
        val dir = Files.createTempDirectory("libretrans_cancel_test").toFile()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/models/") { exchange ->
            exchange.sendResponseHeaders(200, 1024L * 1024L)
            runCatching {
                exchange.responseBody.use { out ->
                    val chunk = ByteArray(16 * 1024) { 0x11 }
                    repeat(64) {
                        out.write(chunk)
                        out.flush()
                        Thread.sleep(30)
                    }
                }
            }
        }
        server.start()
        try {
            val baseUrl = "http://127.0.0.1:${server.address.port}/models"
            val mgr = ModelPackManager(
                modelsDir = dir,
                availableBytesProvider = { 4_000L * 1024L * 1024L },
            )
            val job = async(Dispatchers.IO) {
                mgr.downloadPacks(
                    listOf(ModelRequirementsResolver.PACK_TIGER_SMALL, ModelRequirementsResolver.PACK_WESEP_TSE),
                    baseUrl,
                )
            }
            delay(120L)
            mgr.cancelAllDownloads()
            val res = runCatching { job.await() }.getOrNull()
            if (res != null) {
                assertTrue("Batch result should reflect cancellation", res.cancelled)
            }
            assertFalse(mgr.queueState.value.active)
            assertEquals(
                ModelPackState.NOT_INSTALLED,
                mgr.packs.value.first { it.id == ModelRequirementsResolver.PACK_TIGER_SMALL }.state,
            )
            assertEquals(
                ModelPackState.NOT_INSTALLED,
                mgr.packs.value.first { it.id == ModelRequirementsResolver.PACK_WESEP_TSE }.state,
            )
            val leftoverParts = dir.walkTopDown().filter { it.isFile && it.name.endsWith(".part") }.toList()
            assertTrue("Cancelled download must leave zero .part files, found $leftoverParts", leftoverParts.isEmpty())
        } finally {
            server.stop(0)
            dir.deleteRecursively()
        }
    }

    @Test
    fun presetsDriveSmartTurnThresholdsAndAccurateAutoDoesNotForceCohere() {
        val base = InterpreterSettings(sourceLang = "auto", targetLang = "en", readAloud = false)
        val fast = base.withPreset(SpeedQualityPreset.ULTRA_FAST)
        val balanced = base.withPreset(SpeedQualityPreset.BALANCED)
        val accurate = base.withPreset(SpeedQualityPreset.MAX_ACCURACY)

        assertTrue(fast.eouEagerness.smartTurnCheckFrame < balanced.eouEagerness.smartTurnCheckFrame)
        assertTrue(balanced.eouEagerness.smartTurnCheckFrame < accurate.eouEagerness.smartTurnCheckFrame)
        assertTrue(fast.eouEagerness.smartTurnThreshold < balanced.eouEagerness.smartTurnThreshold)
        assertTrue(balanced.eouEagerness.smartTurnThreshold < accurate.eouEagerness.smartTurnThreshold)

        // Accurate + auto-detect: Parakeet satisfies multilingual auto-detect, Cohere Nano is recommended (not required)
        val dir = Files.createTempDirectory("libretrans_accurate_auto_test").toFile()
        try {
            installParakeet(dir)
            installMarianPair(dir, "de", "en")
            val mgr = ModelPackManager(dir)
            val autoPlan = ModelRequirementsResolver.resolve(accurate, mgr.packs.value)
            assertTrue("Parakeet + Marian DE->EN must satisfy Accurate + auto-detect", autoPlan.isOfflineReady)
            assertTrue(autoPlan.recommendedMissing.any { it.id == ModelRequirementsResolver.PACK_COHERE_NANO })

            // Pinning sourceLang = "de" with Accurate requires Cohere Transcribe 2.0 Nano
            val pinnedPlan = ModelRequirementsResolver.resolve(accurate.copy(sourceLang = "de"), mgr.packs.value)
            assertFalse(pinnedPlan.isOfflineReady)
            assertTrue(pinnedPlan.requiredMissing.any { it.id == ModelRequirementsResolver.PACK_COHERE_NANO })
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun modelWarmupStateTracksStageProgressAndCompletionCleanly() {
        val idle = ModelWarmupState()
        assertFalse(idle.visible)
        assertEquals(0, idle.completedCount)
        assertEquals(1f, idle.progress, 0.001f)

        val loading = ModelWarmupState(
            active = true,
            mode = RuntimeMode.OFFLINE_SME2,
            stages = listOf(
                ModelWarmupStage("vad", "Voice Activity Detection", ModelWarmupStageStatus.READY, 42L, "Silero VAD v6"),
                ModelWarmupStage("speaker_id", "Voice Signature Detection", ModelWarmupStageStatus.READY, 180L, "ReDimNet2-B3"),
                ModelWarmupStage("asr", "Speech Recognition", ModelWarmupStageStatus.LOADING, 0L, "Parakeet TDT v3"),
                ModelWarmupStage("mt", "Translation", ModelWarmupStageStatus.PENDING, 0L, "MarianMT DE→EN"),
            ),
        )
        assertTrue(loading.visible)
        assertEquals(2, loading.completedCount)
        assertEquals(4, loading.totalCount)
        assertEquals("Speech Recognition", loading.activeStage?.label)
        assertEquals("Parakeet TDT v3", loading.activeStage?.modelDetail)
        assertEquals(0.5f, loading.progress, 0.001f)

        val done = loading.copy(
            active = false,
            finishedRecently = true,
            totalElapsedMs = 1_450L,
            stages = loading.stages.map { it.copy(status = ModelWarmupStageStatus.READY, elapsedMs = 200L) },
        )
        assertTrue(done.visible)
        assertEquals(4, done.completedCount)
        assertNull(done.activeStage)
        assertEquals(1f, done.progress, 0.001f)
    }

    @Test
    fun lithuanianAndRussianAreFirstClassAcrossOptionsAndPrompts() {
        val lt = LanguageOption.byCode("lt")
        val ru = LanguageOption.byCode("ru")
        assertEquals("lt", lt.code)
        assertEquals("Lithuanian", lt.displayName)
        assertEquals("LT", lt.shortCode)
        assertEquals("ru", ru.code)
        assertEquals("Russian", ru.displayName)
        assertEquals("RU", ru.shortCode)

        val ltMsgs = OnlineSpeachesEngine.buildTranslationMessages("en", "lt", "Good morning")
        assertTrue("Lithuanian target prompt should include few-shots", ltMsgs.length() >= 8)
        assertTrue(ltMsgs.getJSONObject(0).getString("content").contains("Lithuanian"))

        val ruMsgs = OnlineSpeachesEngine.buildTranslationMessages("lt", "ru", "Labas rytas")
        assertTrue("Russian target prompt should include few-shots", ruMsgs.length() >= 8)
        val ruSys = ruMsgs.getJSONObject(0).getString("content")
        assertTrue(ruSys.contains("Lithuanian") && ruSys.contains("Russian"))

        assertEquals(
            "ru",
            OfflineSme2Engine.detectSpokenLangFromTranscript(
                transcript = "Доброе утро, вы можете мне помочь?",
                candidates = listOf("en", "de", "lt", "ru"),
                tgtLang = "en",
            ),
        )
        assertEquals(
            "lt",
            OfflineSme2Engine.detectSpokenLangFromTranscript(
                transcript = "Labas rytas, ar galite man padėti?",
                candidates = listOf("en", "de", "lt", "ru"),
                tgtLang = "en",
            ),
        )
    }

    @Test
    fun sessionRecorderPersistsWavTurnsReloadsAndExportsZipEvalBundle() {
        val dir = Files.createTempDirectory("libretrans_sessions_test").toFile()
        try {
            val repo = SessionRecorderRepository(dir)
            val settings = InterpreterSettings(
                sourceLang = "auto",
                targetLang = "en",
                recordSessionsForReplay = true,
            )
            val pcm1 = FloatArray(16_000) { i -> (0.25 * kotlin.math.sin(2.0 * Math.PI * 300.0 * i / 16_000.0)).toFloat() }
            val pcm2 = FloatArray(8_000) { i -> (0.20 * kotlin.math.sin(2.0 * Math.PI * 440.0 * i / 16_000.0)).toFloat() }

            val sum1 = repo.recordTurn(
                pcm16k = pcm1,
                turnId = "t1",
                speakerId = 0,
                speakerLabel = "Speaker 1",
                sourceLang = "lt",
                targetLang = "en",
                sourceTranscript = "Labas rytas",
                translatedText = "Good morning",
                engineMode = "online",
                isReplyAloud = false,
                settings = settings,
                timestampMs = 1_700_000_000_000L,
            )
            assertNotNull(sum1)
            val sum2 = repo.recordTurn(
                pcm16k = pcm2,
                turnId = "t2",
                speakerId = 1,
                speakerLabel = "Speaker 2",
                sourceLang = "ru",
                targetLang = "en",
                sourceTranscript = "Доброе утро",
                translatedText = "Good morning",
                engineMode = "online",
                isReplyAloud = false,
                settings = settings,
                timestampMs = 1_700_000_003_000L,
            )
            assertNotNull(sum2)
            assertEquals(sum1?.sessionId, sum2?.sessionId)

            val listed = repo.listSessions()
            assertEquals(1, listed.size)
            assertEquals(2, listed[0].turnCount)
            assertEquals(1_500L, listed[0].totalAudioMs)
            assertTrue(listed[0].sizeBytes > 40_000L)

            val loaded = repo.loadSessionTurns(listed[0].sessionId)
            assertEquals(2, loaded.size)
            assertEquals("lt", loaded[0].first.sourceLang)
            assertEquals("ru", loaded[1].first.sourceLang)
            assertEquals(16_000, loaded[0].second.size)
            assertEquals(8_000, loaded[1].second.size)

            val zipFile = File(dir, "eval_export.zip")
            assertTrue(repo.exportSessionBundleToZip(listed[0].sessionId, zipFile))
            assertTrue(zipFile.isFile && zipFile.length() > 200L)
            val entryNames = java.util.zip.ZipFile(zipFile).use { zf ->
                zf.entries().asSequence().map { it.name }.toSet()
            }
            val sid = listed[0].sessionId
            assertTrue("Missing session.json in $entryNames", "$sid/session.json" in entryNames)
            assertTrue("Missing turn_001.wav in $entryNames", "$sid/turn_001.wav" in entryNames)
            assertTrue("Missing turn_002.wav in $entryNames", "$sid/turn_002.wav" in entryNames)

            assertTrue(repo.deleteSession(listed[0].sessionId))
            assertTrue(repo.listSessions().isEmpty())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun skipSameLanguageSpeechSuppressesTtsOnlyWhenDetectedMatchesTarget() {
        assertTrue(
            OnlineSpeachesEngine.shouldSkipSameLanguageTts(
                srcLang = "auto",
                sttReportedLang = "en",
                resolvedSrcLang = "en",
                tgtLang = "en",
                transcript = "This is already spoken in English.",
                skipSameLanguageSpeech = true,
            ),
        )
        assertFalse(
            OnlineSpeachesEngine.shouldSkipSameLanguageTts(
                srcLang = "auto",
                sttReportedLang = "en",
                resolvedSrcLang = "en",
                tgtLang = "en",
                transcript = "This is already spoken in English.",
                skipSameLanguageSpeech = false,
            ),
        )
        assertFalse(
            OnlineSpeachesEngine.shouldSkipSameLanguageTts(
                srcLang = "auto",
                sttReportedLang = "de",
                resolvedSrcLang = "de",
                tgtLang = "en",
                transcript = "Guten Tag, wie geht es dir?",
                skipSameLanguageSpeech = true,
            ),
        )
        assertTrue(
            OnlineSpeachesEngine.shouldSkipSameLanguageTts(
                srcLang = "auto",
                sttReportedLang = "",
                resolvedSrcLang = "ru",
                tgtLang = "ru",
                transcript = "Доброе утро, как дела?",
                skipSameLanguageSpeech = true,
            ),
        )
    }

    @Test
    fun universalMultilingualModeResolvesSinglePackAndFallbackCleanly() {
        val dir = Files.createTempDirectory("libretrans_universal_mt_test").toFile()
        try {
            installParakeet(dir)
            installNeuTts(dir)
            val mgr = ModelPackManager(dir)

            // 1. Universal mode with de->en requires HY-MT2 (NOT MarianMT .pte packs)
            val uniDeEn = InterpreterSettings(
                runtimeMode = RuntimeMode.OFFLINE_SME2,
                sourceLang = "de",
                targetLang = "en",
                offlineTranslationMode = OfflineTranslationMode.UNIVERSAL_MULTILINGUAL,
                readAloud = true,
            )
            val dePlan = ModelRequirementsResolver.resolve(uniDeEn, mgr.packs.value)
            assertFalse(dePlan.isOfflineReady)
            assertEquals(listOf(ModelRequirementsResolver.PACK_MT_UNIVERSAL_HYMT), dePlan.requiredMissing.map { it.id })
            assertTrue(dePlan.unsupportedPairs.isEmpty())

            // 2. Universal mode with lt->en prefers TranslateGemma 4B (Lithuanian)
            val uniLtEn = uniDeEn.copy(sourceLang = "lt", targetLang = "en")
            val ltPlan = ModelRequirementsResolver.resolve(uniLtEn, mgr.packs.value)
            assertFalse(ltPlan.isOfflineReady)
            assertEquals(listOf(ModelRequirementsResolver.PACK_MT_UNIVERSAL_GEMMA), ltPlan.requiredMissing.map { it.id })

            // 3. Unsupported Sherry 1.25bit GGUF must NOT be falsely detected as installed HY-MT
            writeDummyFile(File(dir, "hymt/Hy-MT1.5-1.8B-1.25bit.gguf"), 4096)
            mgr.refreshInstalledStates()
            assertEquals(
                ModelPackState.NOT_INSTALLED,
                mgr.packs.value.first { it.id == ModelRequirementsResolver.PACK_MT_UNIVERSAL_HYMT }.state,
            )

            // 4. Installing Hy-MT2 Q4_K_M satisfies Universal mode AND serves as Fast Per-Pair fallback for ja->en / ru->en
            writeDummyFile(File(dir, "mt-universal/Hy-MT2-1.8B-Q4_K_M.gguf"), 4096)
            mgr.refreshInstalledStates()
            assertEquals(
                ModelPackState.INSTALLED,
                mgr.packs.value.first { it.id == ModelRequirementsResolver.PACK_MT_UNIVERSAL_HYMT }.state,
            )
            val readyDePlan = ModelRequirementsResolver.resolve(uniDeEn, mgr.packs.value)
            assertTrue("HY-MT2 must satisfy Universal mode for DE->EN", readyDePlan.isOfflineReady)

            val fastFallbackJa = InterpreterSettings(
                runtimeMode = RuntimeMode.OFFLINE_SME2,
                sourceLang = "ja",
                targetLang = "en",
                offlineTranslationMode = OfflineTranslationMode.FAST_PER_PAIR,
                readAloud = true,
            )
            val fastFallbackPlan = ModelRequirementsResolver.resolve(fastFallbackJa, mgr.packs.value)
            assertTrue("Fast Per-Pair must fall back to installed Universal model for ja->en", fastFallbackPlan.isOfflineReady)
            assertTrue(fastFallbackPlan.unsupportedPairs.isEmpty())

            // 5. With only HY-MT2 installed, lt->en still recommends TranslateGemma without blocking
            val ltWithHyMt = ModelRequirementsResolver.resolve(uniLtEn, mgr.packs.value)
            assertTrue(ltWithHyMt.isOfflineReady)
            assertTrue(ltWithHyMt.recommendedMissing.any { it.id == ModelRequirementsResolver.PACK_MT_UNIVERSAL_GEMMA })

            // 6. Installing TranslateGemma 4B satisfies lt->en with zero missing MT packs
            writeDummyFile(File(dir, "mt-universal/translategemma-4b-it.Q4_K_M.gguf"), 4096)
            mgr.refreshInstalledStates()
            val ltReady = ModelRequirementsResolver.resolve(uniLtEn, mgr.packs.value)
            assertTrue(ltReady.isOfflineReady)
            assertFalse(ltReady.recommendedMissing.any { it.id == ModelRequirementsResolver.PACK_MT_UNIVERSAL_GEMMA })
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun allThirteenMarianPairsAndTwoHopPivotResolveCleanly() {
        assertEquals(13, ModelRequirementsResolver.MARIAN_MT_PAIRS.size)
        assertEquals("http://127.0.0.1:1327/models", InterpreterSettings().modelPackBaseUrl)

        val dir = Files.createTempDirectory("libretrans_13pairs_test").toFile()
        try {
            installParakeet(dir)
            installNeuTts(dir)
            val mgr = ModelPackManager(dir)

            // 2-hop EN pivot (lt -> ru) requires downloadable lt>en + en>ru with zero unsupportedPairs
            val ltRuSettings = InterpreterSettings(
                runtimeMode = RuntimeMode.OFFLINE_SME2,
                sourceLang = "lt",
                targetLang = "ru",
                offlineTranslationMode = OfflineTranslationMode.FAST_PER_PAIR,
                readAloud = false,
            )
            val beforePivot = ModelRequirementsResolver.resolve(ltRuSettings, mgr.packs.value)
            assertFalse(beforePivot.isOfflineReady)
            assertTrue(beforePivot.unsupportedPairs.isEmpty())
            assertEquals(
                setOf(ModelRequirementsResolver.PACK_MARIAN_LT_EN, ModelRequirementsResolver.PACK_MARIAN_EN_RU),
                beforePivot.requiredMissing.map { it.id }.toSet(),
            )

            // Installing all 8 newly added pairs is detected via single MARIAN_PAIR_BY_PACK_ID table
            for ((src, tgt) in listOf(
                "ru" to "en", "en" to "ru",
                "lt" to "en", "en" to "lt",
                "en" to "de", "en" to "fr",
                "it" to "en", "en" to "it",
            )) {
                installMarianPair(dir, src, tgt)
            }
            mgr.refreshInstalledStates()

            val afterPivot = ModelRequirementsResolver.resolve(ltRuSettings, mgr.packs.value)
            assertTrue("lt->en + en->ru must satisfy lt->ru via 2-hop pivot", afterPivot.isOfflineReady)
            assertTrue(afterPivot.requiredMissing.isEmpty())
            assertEquals(8, afterPivot.installedPairCount)
        } finally {
            dir.deleteRecursively()
        }
    }
}
