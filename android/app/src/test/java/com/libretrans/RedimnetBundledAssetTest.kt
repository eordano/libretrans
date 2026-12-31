package com.libretrans

import com.libretrans.audio.WavCodec
import com.libretrans.domain.ModelPackState
import com.libretrans.engine.ModelPackManager
import com.libretrans.engine.SherpaSpeakerEmbedding
import com.libretrans.nativecore.LibreTransNative
import com.libretrans.nativecore.NativeSessionHandle
import org.json.JSONArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File
import java.nio.file.Files
import kotlin.math.abs
import kotlin.math.sqrt

class RedimnetBundledAssetTest {
    private data class BenchClip(
        val id: String,
        val speakerId: String,
        val condition: String,
        val snrDb: Float,
        val durationS: Float,
        val wavFile: File,
    )

    private data class PairStats(
        val sameMean: Float,
        val sameMin: Float,
        val diffMean: Float,
        val diffMax: Float,
        val eer: Float,
        val eerThreshold: Float,
        val samePairs: Int,
        val diffPairs: Int,
    )

    private fun repoRoot(): File {
        val prop = System.getProperty("libretrans.repo.root")
        return if (!prop.isNullOrBlank()) File(prop) else File("..").canonicalFile
    }

    private fun bundledAssetFile(): File =
        File(repoRoot(), "android/app/src/main/assets/models/redimnet2-b3-vox2-lm.onnx")

    private fun sourceModelFile(): File =
        File(repoRoot(), "models/sherpa/redimnet2-b3-vox2-lm.onnx")

    private fun load16k(wav: File, maxSamples: Int = 64_000): FloatArray {
        val dec = WavCodec.decodeWav(wav.readBytes())
        val pcm = if (dec.sampleRate == 16_000) {
            dec.samples
        } else {
            WavCodec.resampleLinear(dec.samples, dec.sampleRate, 16_000)
        }
        return if (pcm.size > maxSamples) pcm.copyOfRange(0, maxSamples) else pcm
    }

    private fun cosine(a: FloatArray, b: FloatArray): Float {
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for (i in a.indices) {
            val va = a[i].toDouble()
            val vb = b[i].toDouble()
            dot += va * vb
            na += va * va
            nb += vb * vb
        }
        val denom = sqrt(na * nb)
        return if (denom <= 1e-12) 0f else (dot / denom).toFloat()
    }

    private fun computePairStats(
        items: List<Pair<String, FloatArray>>,
    ): PairStats {
        val same = ArrayList<Float>()
        val diff = ArrayList<Float>()
        for (i in items.indices) {
            for (j in i + 1 until items.size) {
                val sim = cosine(items[i].second, items[j].second)
                if (items[i].first == items[j].first) {
                    same.add(sim)
                } else {
                    diff.add(sim)
                }
            }
        }
        assertTrue("Need same-speaker pairs", same.isNotEmpty())
        assertTrue("Need diff-speaker pairs", diff.isNotEmpty())

        var bestDiff = Float.POSITIVE_INFINITY
        var bestEer = 1f
        var bestThr = 0.5f
        val candidates = (same + diff).distinct().sorted()
        for (thr in candidates) {
            val frr = same.count { it < thr }.toFloat() / same.size.toFloat()
            val far = diff.count { it >= thr }.toFloat() / diff.size.toFloat()
            val d = abs(frr - far)
            if (d < bestDiff) {
                bestDiff = d
                bestEer = 0.5f * (frr + far)
                bestThr = thr
            }
        }
        return PairStats(
            sameMean = same.average().toFloat(),
            sameMin = same.minOrNull() ?: 0f,
            diffMean = diff.average().toFloat(),
            diffMax = diff.maxOrNull() ?: 0f,
            eer = bestEer,
            eerThreshold = bestThr,
            samePairs = same.size,
            diffPairs = diff.size,
        )
    }

    private fun percentile(sortedMs: List<Double>, p: Double): Double {
        if (sortedMs.isEmpty()) return 0.0
        val idx = ((sortedMs.size - 1) * p).toInt().coerceIn(0, sortedMs.lastIndex)
        return sortedMs[idx]
    }

    @Test
    fun bundledAssetExistsMatchesSha256AndModelPackManagerMarksBundled() {
        val bundled = bundledAssetFile()
        val source = sourceModelFile()

        assertTrue("Bundled APK asset must exist at ${bundled.absolutePath}", bundled.isFile)
        assertTrue("Source model must exist at ${source.absolutePath}", source.isFile)

        val sizeBytes = bundled.length()
        assertTrue(
            "Bundled ReDimNet2-B3 ONNX must be ~18 MB (17..19 MB), got $sizeBytes bytes",
            sizeBytes in 17_000_000L..19_000_000L,
        )
        assertEquals("Bundled size must match source model size", source.length(), sizeBytes)

        val bundledSha = ModelPackManager.computeSha256Hex(bundled)
        val sourceSha = ModelPackManager.computeSha256Hex(source)
        assertEquals("Bundled ReDimNet2-B3 SHA-256 must match source model", sourceSha, bundledSha)
        println("Bundled ReDimNet2-B3 asset verified: size=$sizeBytes bytes sha256=$bundledSha")

        val tempDir = Files.createTempDirectory("libretrans_pack_bundled_test").toFile()
        try {
            val mgr = ModelPackManager(tempDir)
            val pack = mgr.packs.value.first { it.id == "speaker_redimnet2_b3" }
            assertTrue(
                "Expected bundled label in subtitle, got: ${pack.subtitle}",
                pack.subtitle.contains("(Bundled in APK · ~18 MB)"),
            )
            assertEquals(ModelPackState.INSTALLED, pack.state)
            assertEquals(1f, pack.progress, 1e-6f)
            assertEquals("asset://models/redimnet2-b3-vox2-lm.onnx", pack.localPath)

            // Extracting into modelsDir makes refreshInstalledStates() point to the extracted file on disk.
            val extractedFile = File(tempDir, pack.fileName)
            bundled.copyTo(extractedFile, overwrite = true)
            mgr.refreshInstalledStates()
            val afterExtract = mgr.packs.value.first { it.id == "speaker_redimnet2_b3" }
            assertEquals(ModelPackState.INSTALLED, afterExtract.state)
            assertEquals(extractedFile.absolutePath, afterExtract.localPath)

            // Deleting the cached extracted copy leaves the bundled APK asset available.
            mgr.deletePack("speaker_redimnet2_b3")
            val afterDelete = mgr.packs.value.first { it.id == "speaker_redimnet2_b3" }
            assertEquals(ModelPackState.INSTALLED, afterDelete.state)
            assertEquals("asset://models/redimnet2-b3-vox2-lm.onnx", afterDelete.localPath)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun atomicExtractionWorksAndCorruptModelFallsBackCleanly() {
        assertTrue(
            "liblibretrans_jni.so must load on host JVM (err=${LibreTransNative.loadError()})",
            LibreTransNative.isLoaded(),
        )
        val bundled = bundledAssetFile()
        assertTrue("Bundled asset must exist", bundled.isFile)

        val tempDir = Files.createTempDirectory("libretrans_redimnet_extract_test").toFile()
        try {
            SherpaSpeakerEmbedding(tempDir).use { embedder ->
                // 1. Truncated stream must fail cleanly and leave no .tmp or corrupt target file.
                val truncated = embedder.extractStreamAtomically { ByteArrayInputStream(ByteArray(1024)) }
                assertNull("Truncated stream must be rejected", truncated)
                assertFalse(File(tempDir, "redimnet2-b3-vox2-lm.onnx").exists())
                assertFalse(File(tempDir, "redimnet2-b3-vox2-lm.onnx.tmp").exists())

                // 2. Full bundled asset stream extracts atomically via .tmp + rename.
                val extracted = embedder.extractStreamAtomically { bundled.inputStream() }
                assertNotNull("Bundled asset extraction must succeed", extracted)
                assertEquals(File(tempDir, "redimnet2-b3-vox2-lm.onnx"), extracted)
                assertFalse("No leftover .tmp file allowed", File(tempDir, "redimnet2-b3-vox2-lm.onnx.tmp").exists())
                assertEquals(
                    ModelPackManager.computeSha256Hex(bundled),
                    ModelPackManager.computeSha256Hex(extracted!!),
                )

                assertTrue("SherpaSpeakerEmbedding must report available", embedder.isAvailable())
                assertEquals("redimnet2", embedder.activeProfileName())
                embedder.warmUp()
                assertEquals("redimnet2", embedder.activeProfileName())

                val probe = embedder.extractEmbedding16k(FloatArray(16_000) { i -> kotlin.math.sin(i * 0.05).toFloat() * 0.1f })
                assertEquals("ReDimNet2-B3 must output 192-d embedding", 192, probe.size)
                val l2 = sqrt(probe.sumOf { (it * it).toDouble() }).toFloat()
                assertEquals("Embedding must be L2-normalized", 1.0f, l2, 0.02f)
            }

            // 3. Corrupt model triggers safe fallback to campplus profile without crashing.
            val corruptDir = Files.createTempDirectory("libretrans_redimnet_corrupt_test").toFile()
            try {
                File(corruptDir, "redimnet2-b3-vox2-lm.onnx").writeBytes(ByteArray(1_200_000) { 0x5A })
                SherpaSpeakerEmbedding(corruptDir).use { corruptEmbedder ->
                    corruptEmbedder.warmUp()
                    assertEquals(
                        "Corrupt ReDimNet2 must fall back to campplus profile",
                        "campplus",
                        corruptEmbedder.activeProfileName(),
                    )
                    val out = corruptEmbedder.extractEmbedding16k(FloatArray(16_000) { 0.05f })
                    assertEquals("Without CAM++ file present, fallback returns empty cleanly", 0, out.size)
                }
            } finally {
                corruptDir.deleteRecursively()
            }
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun bundledRedimnet2AccuracyAndLatencyAcrossCleanShort09AndCafe10Db() {
        assertTrue(
            "liblibretrans_jni.so must load on host JVM (err=${LibreTransNative.loadError()})",
            LibreTransNative.isLoaded(),
        )
        val root = repoRoot()
        val bundled = bundledAssetFile()
        val manifestFile = File(root, "bench/multi_speaker/degraded_variants.json")
        assertTrue("Bundled ONNX must exist", bundled.isFile)
        assumeTrue("Optional multi-speaker benchmark manifest required at ${manifestFile.absolutePath}", manifestFile.isFile)

        val arr = JSONArray(manifestFile.readText())
        val allClips = ArrayList<BenchClip>(arr.length())
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            val wavPath = obj.getString("wav")
            val wavFile = File(wavPath).let { f ->
                if (f.isFile) f else File(root, wavPath.substringAfter("libretrans/"))
            }
            if (wavFile.isFile) {
                allClips.add(
                    BenchClip(
                        id = obj.getString("id"),
                        speakerId = obj.getString("speaker_id"),
                        condition = obj.getString("condition"),
                        snrDb = obj.getDouble("snr_db").toFloat(),
                        durationS = obj.getDouble("duration_s").toFloat(),
                        wavFile = wavFile,
                    )
                )
            }
        }

        // Select 6 distinct speakers (3 real AMI meeting + 3 LibriSpeech) with >= 4 clean and >= 3 short/cafe clips.
        val bySpkCond = allClips.groupBy { it.speakerId }.mapValues { (_, list) -> list.groupBy { it.condition } }
        val eligibleAmi = bySpkCond.keys.filter { it.startsWith("ami_") }.sorted().filter { spk ->
            val m = bySpkCond[spk]!!
            (m["clean"]?.size ?: 0) >= 4 && (m["short_0.9s"]?.size ?: 0) >= 3 && (m["cafe_10db"]?.size ?: 0) >= 3
        }.take(3)
        val eligibleLibri = bySpkCond.keys.filter { it.startsWith("libri_") }.sorted().filter { spk ->
            val m = bySpkCond[spk]!!
            (m["clean"]?.size ?: 0) >= 4 && (m["short_0.9s"]?.size ?: 0) >= 3 && (m["cafe_10db"]?.size ?: 0) >= 3
        }.take(3)
        val selectedSpeakers = eligibleAmi + eligibleLibri
        assertEquals("Expected 6 benchmark speakers (3 AMI + 3 LibriSpeech)", 6, selectedSpeakers.size)

        val tempDir = Files.createTempDirectory("libretrans_redimnet_bench_test").toFile()
        try {
            SherpaSpeakerEmbedding(tempDir).use { embedder ->
                val extracted = embedder.extractStreamAtomically { bundled.inputStream() }
                assertNotNull(extracted)
                embedder.warmUp()
                assertEquals("redimnet2", embedder.activeProfileName())

                val cleanEmbeddings = mutableListOf<Pair<String, FloatArray>>()
                val shortEmbeddings = mutableListOf<Pair<String, FloatArray>>()
                val cafeEmbeddings = mutableListOf<Pair<String, FloatArray>>()

                val cleanClipsBySpk = LinkedHashMap<String, List<Pair<BenchClip, FloatArray>>>()
                val shortClipsBySpk = LinkedHashMap<String, List<Pair<BenchClip, FloatArray>>>()
                val cafeClipsBySpk = LinkedHashMap<String, List<Pair<BenchClip, FloatArray>>>()

                val cleanLatMs = mutableListOf<Double>()
                val shortLatMs = mutableListOf<Double>()
                val cafeLatMs = mutableListOf<Double>()

                fun runCondition(
                    condition: String,
                    perSpkLimit: Int,
                    embOut: MutableList<Pair<String, FloatArray>>,
                    bySpkOut: MutableMap<String, List<Pair<BenchClip, FloatArray>>>,
                    latOut: MutableList<Double>,
                ) {
                    for (spk in selectedSpeakers) {
                        val clips = bySpkCond[spk]!![condition]!!.sortedByDescending { it.durationS }.take(perSpkLimit)
                        val spkList = mutableListOf<Pair<BenchClip, FloatArray>>()
                        for (clip in clips) {
                            val pcm = load16k(clip.wavFile)
                            val t0 = System.nanoTime()
                            val emb = embedder.extractEmbedding16k(pcm)
                            val dtMs = (System.nanoTime() - t0) / 1_000_000.0
                            assertEquals("Expected 192-d embedding for ${clip.id}", 192, emb.size)
                            latOut.add(dtMs)
                            embOut.add(spk to emb)
                            spkList.add(clip to emb)
                        }
                        bySpkOut[spk] = spkList
                    }
                }

                runCondition("clean", 4, cleanEmbeddings, cleanClipsBySpk, cleanLatMs)
                runCondition("short_0.9s", 3, shortEmbeddings, shortClipsBySpk, shortLatMs)
                runCondition("cafe_10db", 3, cafeEmbeddings, cafeClipsBySpk, cafeLatMs)

                fun computeCrossStats(
                    enroll: List<Pair<String, FloatArray>>,
                    probes: List<Pair<String, FloatArray>>,
                ): PairStats {
                    val same = ArrayList<Float>()
                    val diff = ArrayList<Float>()
                    for ((eSpk, eEmb) in enroll) {
                        for ((pSpk, pEmb) in probes) {
                            val sim = cosine(eEmb, pEmb)
                            if (eSpk == pSpk) same.add(sim) else diff.add(sim)
                        }
                    }
                    var bestDiff = Float.POSITIVE_INFINITY
                    var bestEer = 1f
                    var bestThr = 0.5f
                    for (thr in (same + diff).distinct().sorted()) {
                        val frr = same.count { it < thr }.toFloat() / same.size.toFloat()
                        val far = diff.count { it >= thr }.toFloat() / diff.size.toFloat()
                        val d = abs(frr - far)
                        if (d < bestDiff) {
                            bestDiff = d
                            bestEer = 0.5f * (frr + far)
                            bestThr = thr
                        }
                    }
                    return PairStats(
                        sameMean = same.average().toFloat(),
                        sameMin = same.minOrNull() ?: 0f,
                        diffMean = diff.average().toFloat(),
                        diffMax = diff.maxOrNull() ?: 0f,
                        eer = bestEer,
                        eerThreshold = bestThr,
                        samePairs = same.size,
                        diffPairs = diff.size,
                    )
                }

                val cleanStats = computePairStats(cleanEmbeddings)
                val shortStats = computePairStats(shortEmbeddings)
                val cafeStats = computePairStats(cafeEmbeddings)
                val enrollEmb = selectedSpeakers.map { spk -> spk to cleanClipsBySpk[spk]!![0].second }
                val enrollVsShort = computeCrossStats(enrollEmb, shortEmbeddings)
                val enrollVsCafe = computeCrossStats(enrollEmb, cafeEmbeddings)

                val allLat = (cleanLatMs + shortLatMs + cafeLatMs).sorted()
                println("=== Bundled ReDimNet2-B3 Multi-Speaker Evaluation (${selectedSpeakers.size} speakers: $selectedSpeakers) ===")
                println(
                    "CLEAN          (n=${cleanEmbeddings.size}): sameMean=${"%.3f".format(cleanStats.sameMean)} (min=${"%.3f".format(cleanStats.sameMin)}) " +
                        "diffMean=${"%.3f".format(cleanStats.diffMean)} (max=${"%.3f".format(cleanStats.diffMax)}) " +
                        "EER=${"%.2f%%".format(cleanStats.eer * 100f)} @thr=${"%.3f".format(cleanStats.eerThreshold)} " +
                        "latMedian=${"%.1f".format(percentile(cleanLatMs.sorted(), 0.5))}ms mean=${"%.1f".format(cleanLatMs.average())}ms",
                )
                println(
                    "SHORT 0.9s     (n=${shortEmbeddings.size}): sameMean=${"%.3f".format(shortStats.sameMean)} diffMean=${"%.3f".format(shortStats.diffMean)} " +
                        "EER=${"%.2f%%".format(shortStats.eer * 100f)} | enroll->short: sameMean=${"%.3f".format(enrollVsShort.sameMean)} " +
                        "diffMean=${"%.3f".format(enrollVsShort.diffMean)} EER=${"%.2f%%".format(enrollVsShort.eer * 100f)} " +
                        "latMedian=${"%.1f".format(percentile(shortLatMs.sorted(), 0.5))}ms",
                )
                println(
                    "CAFE 10dB      (n=${cafeEmbeddings.size}): sameMean=${"%.3f".format(cafeStats.sameMean)} diffMean=${"%.3f".format(cafeStats.diffMean)} " +
                        "EER=${"%.2f%%".format(cafeStats.eer * 100f)} | enroll->cafe: sameMean=${"%.3f".format(enrollVsCafe.sameMean)} " +
                        "diffMean=${"%.3f".format(enrollVsCafe.diffMean)} EER=${"%.2f%%".format(enrollVsCafe.eer * 100f)} " +
                        "latMedian=${"%.1f".format(percentile(cafeLatMs.sorted(), 0.5))}ms",
                )
                println(
                    "LATENCY ALL    (n=${allLat.size}): min=${"%.1f".format(allLat.first())}ms " +
                        "p50=${"%.1f".format(percentile(allLat, 0.50))}ms " +
                        "mean=${"%.1f".format(allLat.average())}ms " +
                        "p95=${"%.1f".format(percentile(allLat, 0.95))}ms " +
                        "max=${"%.1f".format(allLat.last())}ms",
                )

                // Clean assertions
                assertTrue(
                    "Clean same-speaker cosine must be > 0.45, got ${cleanStats.sameMean}",
                    cleanStats.sameMean > 0.45f,
                )
                assertTrue(
                    "Clean diff-speaker cosine must be < 0.25, got ${cleanStats.diffMean}",
                    cleanStats.diffMean < 0.25f,
                )
                assertTrue(
                    "Clean EER must be < 5%, got ${cleanStats.eer * 100f}%",
                    cleanStats.eer < 0.05f,
                )

                // Short 0.9s assertions (both within-condition and clean-enrolled vs 0.9s probe)
                assertTrue(
                    "Short 0.9s enroll->probe same cosine (${enrollVsShort.sameMean}) must clearly beat diff (${enrollVsShort.diffMean})",
                    enrollVsShort.sameMean > enrollVsShort.diffMean + 0.25f,
                )
                assertTrue(
                    "Short 0.9s diff-speaker cosine must be < 0.25, got ${shortStats.diffMean}",
                    shortStats.diffMean < 0.25f,
                )

                // Cafe 10 dB assertions (both within-condition and clean-enrolled vs cafe 10 dB probe)
                assertTrue(
                    "Cafe 10dB enroll->probe same cosine (${enrollVsCafe.sameMean}) must clearly beat diff (${enrollVsCafe.diffMean})",
                    enrollVsCafe.sameMean > enrollVsCafe.diffMean + 0.25f,
                )
                assertTrue(
                    "Cafe 10dB diff-speaker cosine must be < 0.25, got ${cafeStats.diffMean}",
                    cafeStats.diffMean < 0.25f,
                )

                // Verify SpeakerRegistry v2 ("redimnet2" profile) across clean, short 0.9s, and cafe 10 dB clips.
                NativeSessionHandle().use { sess ->
                    sess.setSpeakerEmbeddingProfile("redimnet2")
                    val enrolledIds = LinkedHashMap<String, Int>()
                    for (spk in selectedSpeakers) {
                        val (enrollClip, enrollEmb) = cleanClipsBySpk[spk]!![0]
                        val pcm = load16k(enrollClip.wavFile)
                        val res = sess.assignSpeakerWithQuality(
                            embedding = enrollEmb,
                            pcm16kForF0 = pcm,
                            speechMs = (enrollClip.durationS * 1000f).toInt().coerceAtLeast(1500),
                            snrDb = 35f,
                            overlapRatio = 0f,
                        )
                        assertTrue("First enrollment for $spk must create new speaker", res.isNew)
                        assertFalse("Each distinct speaker must get a unique ID", enrolledIds.values.contains(res.speakerId))
                        enrolledIds[spk] = res.speakerId
                    }

                    fun evalRegistryCondition(
                        label: String,
                        clipsBySpk: Map<String, List<Pair<BenchClip, FloatArray>>>,
                        startIdx: Int,
                        snrOverride: Float,
                    ): Pair<Int, Int> {
                        var correct = 0
                        var total = 0
                        var falseMerges = 0
                        for (spk in selectedSpeakers) {
                            val expectedId = enrolledIds[spk]!!
                            val list = clipsBySpk[spk]!!
                            for (idx in startIdx until list.size) {
                                val (clip, emb) = list[idx]
                                val pcm = load16k(clip.wavFile)
                                val res = sess.assignSpeakerWithQuality(
                                    embedding = emb,
                                    pcm16kForF0 = pcm,
                                    speechMs = (clip.durationS * 1000f).toInt().coerceAtLeast(900),
                                    snrDb = snrOverride,
                                    overlapRatio = 0f,
                                )
                                total++
                                if (res.speakerId == expectedId) {
                                    correct++
                                } else if (enrolledIds.values.contains(res.speakerId)) {
                                    falseMerges++
                                }
                            }
                        }
                        println("SpeakerRegistry v2 [$label]: matched=$correct/$total (${"%.1f%%".format(100.0 * correct / total)}) falseMerges=$falseMerges")
                        assertEquals("Zero cross-speaker false merges expected on $label", 0, falseMerges)
                        return correct to total
                    }

                    val (cleanOk, cleanTotal) = evalRegistryCondition("clean", cleanClipsBySpk, startIdx = 1, snrOverride = 35f)
                    val (shortOk, shortTotal) = evalRegistryCondition("short_0.9s", shortClipsBySpk, startIdx = 0, snrOverride = 35f)
                    val (cafeOk, cafeTotal) = evalRegistryCondition("cafe_10db", cafeClipsBySpk, startIdx = 0, snrOverride = 10f)

                    assertTrue(
                        "Clean registry accuracy must be >= 90%, got $cleanOk/$cleanTotal",
                        cleanOk.toFloat() / cleanTotal.toFloat() >= 0.90f,
                    )
                    assertTrue(
                        "Short 0.9s registry accuracy must be >= 75%, got $shortOk/$shortTotal",
                        shortOk.toFloat() / shortTotal.toFloat() >= 0.75f,
                    )
                    assertTrue(
                        "Cafe 10dB registry accuracy must be >= 65%, got $cafeOk/$cafeTotal",
                        cafeOk.toFloat() / cafeTotal.toFloat() >= 0.65f,
                    )
                }
            }
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
