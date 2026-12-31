package com.libretrans.engine

import com.libretrans.domain.BuiltInModelDescriptor
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.LanguageOption
import com.libretrans.domain.ModelDownloadPlan
import com.libretrans.domain.ModelPackDescriptor
import com.libretrans.domain.ModelPackState
import com.libretrans.domain.OfflineAsrModel
import com.libretrans.domain.OfflineTranslationMode
import com.libretrans.domain.RuntimeMode

object ModelRequirementsResolver {
    const val PACK_PARAKEET_TDT_V3 = "parakeet_tdt_v3"
    const val PACK_COHERE_NANO = "cohere_transcribe_nano"
    const val PACK_ZIPFORMER_FR = "zipformer_streaming_fr"
    const val PACK_ZIPFORMER_EN = "zipformer_streaming_en"
    const val PACK_ZIPFORMER_DE = "zipformer_streaming_de"
    const val PACK_ZIPFORMER_ES = "zipformer_streaming_es"

    const val PACK_MARIAN_FR_EN = "marian_fr_en_pte"
    const val PACK_MARIAN_EN_FR = "marian_en_fr_pte"
    const val PACK_MARIAN_DE_EN = "marian_de_en_pte"
    const val PACK_MARIAN_EN_DE = "marian_en_de_pte"
    const val PACK_MARIAN_ES_EN = "marian_es_en_pte"
    const val PACK_MARIAN_ES_DE = "marian_es_de_pte"
    const val PACK_MARIAN_EN_ES = "marian_en_es_pte"
    const val PACK_MARIAN_RU_EN = "marian_ru_en_pte"
    const val PACK_MARIAN_EN_RU = "marian_en_ru_pte"
    const val PACK_MARIAN_LT_EN = "marian_lt_en_pte"
    const val PACK_MARIAN_EN_LT = "marian_en_lt_pte"
    const val PACK_MARIAN_IT_EN = "marian_it_en_pte"
    const val PACK_MARIAN_EN_IT = "marian_en_it_pte"

    const val PACK_MT_UNIVERSAL_HYMT = "mt_universal_hymt_1_8b"
    const val PACK_MT_UNIVERSAL_GEMMA = "mt_universal_translategemma_4b"

    const val PACK_NEUTTS_BACKBONE = "neutts_mini_backbone"
    const val PACK_NEUTTS_DECODER = "neutts_mini_decoder"
    const val PACK_NEUTTS_VOICE_ENCODER = "neutts_mini_voice_encoder"

    const val PACK_PIPER_EN = "piper_vits_pack"
    const val PACK_PIPER_DE = "piper_vits_de"
    const val PACK_PIPER_ES = "piper_vits_es"
    const val PACK_PIPER_FR = "piper_vits_fr"
    const val PACK_PIPER_RU = "piper_vits_ru"
    const val PACK_PIPER_LT = "piper_vits_lt"

    const val PACK_SORTFORMER_V21 = "diar_sortformer_v21_int8"
    const val PACK_TIGER_SMALL = "sep_tiger_small"
    const val PACK_WESEP_TSE = "sep_wesep_tse_int8"

    data class MarianPairSpec(
        val packId: String,
        val src: String,
        val tgt: String,
        val diskMb: Int,
        val ramMb: Int = 120,
    ) {
        val pairKey: String get() = "$src>$tgt"
        val displayLabel: String get() = "${src.uppercase()} → ${tgt.uppercase()}"
    }

    val MARIAN_MT_PAIRS: List<MarianPairSpec> = listOf(
        MarianPairSpec(PACK_MARIAN_FR_EN, "fr", "en", diskMb = 68),
        MarianPairSpec(PACK_MARIAN_EN_FR, "en", "fr", diskMb = 67),
        MarianPairSpec(PACK_MARIAN_DE_EN, "de", "en", diskMb = 68),
        MarianPairSpec(PACK_MARIAN_EN_DE, "en", "de", diskMb = 67),
        MarianPairSpec(PACK_MARIAN_ES_EN, "es", "en", diskMb = 68),
        MarianPairSpec(PACK_MARIAN_EN_ES, "en", "es", diskMb = 68),
        MarianPairSpec(PACK_MARIAN_ES_DE, "es", "de", diskMb = 68),
        MarianPairSpec(PACK_MARIAN_RU_EN, "ru", "en", diskMb = 68),
        MarianPairSpec(PACK_MARIAN_EN_RU, "en", "ru", diskMb = 68),
        MarianPairSpec(PACK_MARIAN_LT_EN, "lt", "en", diskMb = 181, ramMb = 240),
        MarianPairSpec(PACK_MARIAN_EN_LT, "en", "lt", diskMb = 181, ramMb = 240),
        MarianPairSpec(PACK_MARIAN_IT_EN, "it", "en", diskMb = 68),
        MarianPairSpec(PACK_MARIAN_EN_IT, "en", "it", diskMb = 68),
    )

    val OFFLINE_MT_PACK_BY_PAIR: Map<String, String> =
        MARIAN_MT_PAIRS.associate { it.pairKey to it.packId }

    val MARIAN_PAIR_BY_PACK_ID: Map<String, MarianPairSpec> =
        MARIAN_MT_PAIRS.associateBy { it.packId }

    val ZIPFORMER_PACK_BY_LANG: Map<String, String> = mapOf(
        "fr" to PACK_ZIPFORMER_FR,
        "en" to PACK_ZIPFORMER_EN,
        "de" to PACK_ZIPFORMER_DE,
        "es" to PACK_ZIPFORMER_ES,
    )

    val PIPER_PACK_BY_LANG: Map<String, String> = mapOf(
        "en" to PACK_PIPER_EN,
        "de" to PACK_PIPER_DE,
        "es" to PACK_PIPER_ES,
        "fr" to PACK_PIPER_FR,
        "ru" to PACK_PIPER_RU,
        "lt" to PACK_PIPER_LT,
    )

    fun zipformerCandidateDirs(lang: String): List<String> = when (lang.lowercase()) {
        "fr" -> listOf("zipformer-fr", "sherpa-onnx-streaming-zipformer-fr-2023-04-14")
        "en" -> listOf("zipformer-en", "sherpa-onnx-streaming-zipformer-en-2023-06-26")
        else -> listOf("zipformer-${lang.lowercase()}")
    }

    fun piperCandidateDirs(lang: String, voiceSlot: Int = 0): List<String> = when {
        lang.equals("en", ignoreCase = true) && voiceSlot % 2 == 1 -> listOf(
            "piper-en-male",
            "vits-piper-en_US-ryan-medium",
            "piper-en",
            "vits-piper-en_US-amy-medium",
        )
        lang.equals("en", ignoreCase = true) -> listOf(
            "piper-en",
            "vits-piper-en_US-amy-medium",
            "piper-en-male",
            "vits-piper-en_US-ryan-medium",
        )
        lang.equals("de", ignoreCase = true) -> listOf("piper-de", "vits-piper-de_DE-thorsten-medium")
        lang.equals("es", ignoreCase = true) -> listOf("piper-es", "vits-piper-es_ES-davefx-medium")
        lang.equals("fr", ignoreCase = true) -> listOf("piper-fr", "vits-piper-fr_FR-siwis-medium")
        lang.equals("ru", ignoreCase = true) -> listOf("piper-ru", "vits-piper-ru_RU-irina-medium", "vits-piper-ru_RU-ruslan-medium")
        lang.equals("lt", ignoreCase = true) -> listOf("piper-lt", "vits-piper-lt_LT-gytis-medium")
        else -> listOf("piper-${lang.lowercase()}")
    }

    /**
     * NeuTTS Mini 1 supports 9 languages; Japanese additionally needs an external sys.dic
     * dictionary, so the 8 immediately ready languages with bundled G2P assets are listed here.
     */
    val NEUTTS_READY_LANGUAGES: Set<String> = setOf("en", "fr", "de", "es", "pt", "it", "ko", "zh")

    val BUILT_IN_MODELS: List<BuiltInModelDescriptor> = listOf(
        BuiltInModelDescriptor(
            id = "builtin_silero_vad",
            title = "Silero VAD v6",
            subtitle = "16 kHz speech gate & turn detector",
            sizeMb = 2,
        ),
        BuiltInModelDescriptor(
            id = "builtin_redimnet2_b3",
            title = "ReDimNet2-B3 Speaker ID",
            subtitle = "192-d multi-prototype speaker voiceprint",
            sizeMb = 18,
        ),
        BuiltInModelDescriptor(
            id = "builtin_fasttext_lid",
            title = "fastText LID (176 langs)",
            subtitle = "On-device neural language identification",
            sizeMb = 1,
        ),
        BuiltInModelDescriptor(
            id = "builtin_neutts_assets",
            title = "NeuTTS Phonemizer & Stock Voices",
            subtitle = "Multilingual G2P & 24 stock neural voices",
            sizeMb = 16,
        ),
    )

    fun resolve(
        settings: InterpreterSettings,
        packs: List<ModelPackDescriptor>,
        triggerReason: String = "",
    ): ModelDownloadPlan {
        val byId = packs.associateBy { it.id }
        val requiredMissing = LinkedHashMap<String, ModelPackDescriptor>()
        val recommendedMissing = LinkedHashMap<String, ModelPackDescriptor>()
        val installedForSettings = LinkedHashMap<String, ModelPackDescriptor>()
        val unsupportedPairs = LinkedHashSet<String>()

        fun registerRequired(packId: String) {
            val pack = byId[packId] ?: return
            if (pack.state == ModelPackState.INSTALLED) {
                installedForSettings[pack.id] = pack
            } else {
                requiredMissing[pack.id] = pack
                recommendedMissing.remove(pack.id)
            }
        }

        fun registerRecommended(packId: String) {
            val pack = byId[packId] ?: return
            if (pack.state == ModelPackState.INSTALLED) {
                installedForSettings[pack.id] = pack
            } else if (!requiredMissing.containsKey(pack.id)) {
                recommendedMissing[pack.id] = pack
            }
        }

        // 1. Offline ASR requirement based on active OfflineAsrModel.
        // In auto-language mode, OfflineSme2Engine uses Parakeet TDT v3 for multilingual detection
        // and only routes to Cohere Transcribe 2.0 Nano when a specific input language is pinned.
        val isAutoSource = settings.sourceLang.equals("auto", ignoreCase = true)
        when (settings.offlineAsrModel) {
            OfflineAsrModel.PARAKEET_TDT_V3 -> registerRequired(PACK_PARAKEET_TDT_V3)
            OfflineAsrModel.COHERE_TRANSCRIBE_NANO -> {
                if (isAutoSource) {
                    registerRequired(PACK_PARAKEET_TDT_V3)
                    registerRecommended(PACK_COHERE_NANO)
                } else {
                    registerRequired(PACK_COHERE_NANO)
                }
            }
            OfflineAsrModel.ZIPFORMER_STREAMING -> {
                val asrLangs = resolveZipformerLanguages(settings)
                var matchedAny = false
                for (lang in asrLangs) {
                    val zipId = ZIPFORMER_PACK_BY_LANG[lang]
                    if (zipId != null && byId.containsKey(zipId)) {
                        registerRequired(zipId)
                        matchedAny = true
                    }
                }
                if (!matchedAny) {
                    registerRequired(PACK_PARAKEET_TDT_V3)
                }
            }
        }

        // 2. Offline Translation (.pte MarianMT or Universal Multilingual GGUF).
        val tgt = settings.targetLang.lowercase()
        val src = settings.sourceLang.lowercase()
        val heard = settings.heardLanguages
            .map { it.lowercase().trim() }
            .filter { it.isNotEmpty() && it != "auto" && it != tgt }
            .distinct()

        val hasHyMt = byId[PACK_MT_UNIVERSAL_HYMT]?.state == ModelPackState.INSTALLED
        val hasGemma = byId[PACK_MT_UNIVERSAL_GEMMA]?.state == ModelPackState.INSTALLED
        val hasUniversal = hasHyMt || hasGemma
        val prefersGemma = UniversalGgufMtEngine.prefersTranslateGemma(src, tgt, heard)

        fun registerInstalledUniversal() {
            if (prefersGemma) {
                if (hasGemma) {
                    byId[PACK_MT_UNIVERSAL_GEMMA]?.let { installedForSettings[it.id] = it }
                } else if (hasHyMt) {
                    byId[PACK_MT_UNIVERSAL_HYMT]?.let { installedForSettings[it.id] = it }
                }
            } else {
                if (hasHyMt) {
                    byId[PACK_MT_UNIVERSAL_HYMT]?.let { installedForSettings[it.id] = it }
                } else if (hasGemma) {
                    byId[PACK_MT_UNIVERSAL_GEMMA]?.let { installedForSettings[it.id] = it }
                }
            }
        }

        fun resolveFastPerPair(pairSrc: String, pairTgt: String) {
            val pairKey = "$pairSrc>$pairTgt"
            val mtPackId = OFFLINE_MT_PACK_BY_PAIR[pairKey]
            if (mtPackId != null) {
                registerRequired(mtPackId)
                return
            }
            val pivotToEn = if (pairSrc != "en") OFFLINE_MT_PACK_BY_PAIR["$pairSrc>en"] else null
            val pivotFromEn = if (pairTgt != "en") OFFLINE_MT_PACK_BY_PAIR["en>$pairTgt"] else null
            if (pivotToEn != null && pivotFromEn != null) {
                val bothInstalled = byId[pivotToEn]?.state == ModelPackState.INSTALLED &&
                    byId[pivotFromEn]?.state == ModelPackState.INSTALLED
                if (bothInstalled) {
                    byId[pivotToEn]?.let { installedForSettings[it.id] = it }
                    byId[pivotFromEn]?.let { installedForSettings[it.id] = it }
                    return
                }
                if (hasUniversal) {
                    registerInstalledUniversal()
                    return
                }
                registerRequired(pivotToEn)
                registerRequired(pivotFromEn)
                return
            }
            if (hasUniversal) {
                registerInstalledUniversal()
            } else {
                unsupportedPairs.add(pairKey)
            }
        }

        if (settings.offlineTranslationMode == OfflineTranslationMode.UNIVERSAL_MULTILINGUAL) {
            when {
                hasGemma -> {
                    byId[PACK_MT_UNIVERSAL_GEMMA]?.let { installedForSettings[it.id] = it }
                }
                hasHyMt -> {
                    byId[PACK_MT_UNIVERSAL_HYMT]?.let { installedForSettings[it.id] = it }
                    if (prefersGemma) {
                        registerRecommended(PACK_MT_UNIVERSAL_GEMMA)
                    }
                }
                prefersGemma -> {
                    registerRequired(PACK_MT_UNIVERSAL_GEMMA)
                }
                else -> {
                    registerRequired(PACK_MT_UNIVERSAL_HYMT)
                }
            }
        } else {
            when {
                src != "auto" && src != tgt -> {
                    resolveFastPerPair(src, tgt)
                }
                src == "auto" && heard.isNotEmpty() -> {
                    for (lang in heard) {
                        resolveFastPerPair(lang, tgt)
                    }
                }
                src == "auto" -> {
                    val targetPairs = OFFLINE_MT_PACK_BY_PAIR.entries
                        .filter { it.key.endsWith(">$tgt") }
                    if (targetPairs.isEmpty()) {
                        if (hasUniversal) {
                            registerInstalledUniversal()
                        } else {
                            unsupportedPairs.add("auto>$tgt")
                        }
                    } else {
                        val installedTargets = targetPairs.filter { (_, packId) ->
                            byId[packId]?.state == ModelPackState.INSTALLED
                        }
                        if (installedTargets.isNotEmpty()) {
                            for ((_, packId) in installedTargets) {
                                byId[packId]?.let { installedForSettings[it.id] = it }
                            }
                        } else if (hasUniversal) {
                            registerInstalledUniversal()
                        } else {
                            for ((_, packId) in targetPairs) {
                                registerRequired(packId)
                            }
                        }
                    }
                }
            }
        }

        // 3. Offline TTS & Voice Cloning.
        var unsupportedTtsLang: String? = null
        if (settings.readAloud) {
            val neuTtsSupported = tgt in NEUTTS_READY_LANGUAGES
            val piperPackId = PIPER_PACK_BY_LANG[tgt]
            val installedPiper = piperPackId?.let { byId[it] }?.takeIf { it.state == ModelPackState.INSTALLED }
            val backboneInstalled = byId[PACK_NEUTTS_BACKBONE]?.state == ModelPackState.INSTALLED
            val decoderInstalled = byId[PACK_NEUTTS_DECODER]?.state == ModelPackState.INSTALLED
            val neuTtsInstalled = backboneInstalled && decoderInstalled

            if (neuTtsSupported) {
                when {
                    neuTtsInstalled -> {
                        byId[PACK_NEUTTS_BACKBONE]?.let { installedForSettings[it.id] = it }
                        byId[PACK_NEUTTS_DECODER]?.let { installedForSettings[it.id] = it }
                    }
                    installedPiper != null -> {
                        installedForSettings[installedPiper.id] = installedPiper
                        if (settings.voiceCloningEnabled) {
                            registerRecommended(PACK_NEUTTS_BACKBONE)
                            registerRecommended(PACK_NEUTTS_DECODER)
                        }
                    }
                    else -> {
                        registerRequired(PACK_NEUTTS_BACKBONE)
                        registerRequired(PACK_NEUTTS_DECODER)
                    }
                }
                if (settings.voiceCloningEnabled) {
                    registerRecommended(PACK_NEUTTS_VOICE_ENCODER)
                }
            } else if (piperPackId != null && byId.containsKey(piperPackId)) {
                registerRequired(piperPackId)
            } else {
                unsupportedTtsLang = tgt
            }
        }

        // 4. Offline Diarization & Overlap Separation enhancements.
        registerRecommended(PACK_SORTFORMER_V21)
        if (settings.overlapSeparationEnabled) {
            registerRecommended(PACK_TIGER_SMALL)
            registerRecommended(PACK_WESEP_TSE)
        }

        val installedPairCount = OFFLINE_MT_PACK_BY_PAIR.values.count { id ->
            byId[id]?.state == ModelPackState.INSTALLED
        }

        val reqList = requiredMissing.values.toList()
        val recList = recommendedMissing.values.toList()
        return ModelDownloadPlan(
            requiredMissing = reqList,
            recommendedMissing = recList,
            installedForSettings = installedForSettings.values.toList(),
            builtInModels = BUILT_IN_MODELS,
            totalRequiredMb = reqList.sumOf { it.diskMb },
            totalRecommendedMb = recList.sumOf { it.diskMb },
            unsupportedPairs = unsupportedPairs.toList(),
            unsupportedTtsLang = unsupportedTtsLang,
            installedPairCount = installedPairCount,
            triggerReason = triggerReason,
        )
    }

    private fun resolveZipformerLanguages(settings: InterpreterSettings): List<String> {
        val tgt = settings.targetLang.lowercase()
        val src = settings.sourceLang.lowercase()
        if (src != "auto" && src.isNotBlank()) return listOf(src)
        val heard = settings.heardLanguages
            .map { it.lowercase().trim() }
            .filter { it.isNotEmpty() && it != "auto" && it != tgt }
            .distinct()
        if (heard.isNotEmpty()) return heard
        return listOf(if (tgt == "fr") "en" else "fr")
    }

    fun formatPairLabel(pairKey: String): String {
        val parts = pairKey.split(">")
        if (parts.size != 2) return pairKey
        val src = if (parts[0] == "auto") "Auto" else LanguageOption.byCode(parts[0]).displayName
        val tgt = LanguageOption.byCode(parts[1]).displayName
        return "$src → $tgt"
    }

    fun describeTriggerReason(
        previous: InterpreterSettings?,
        next: InterpreterSettings,
    ): String {
        if (previous == null) return ""
        if (previous.runtimeMode != next.runtimeMode && next.runtimeMode == RuntimeMode.OFFLINE_SME2) {
            return "Switched to On-Device mode"
        }
        if (previous.offlineAsrModel != next.offlineAsrModel) {
            return "Switched to ${next.offlineAsrModel.label}"
        }
        if (previous.offlineTranslationMode != next.offlineTranslationMode) {
            return "Switched to ${next.offlineTranslationMode.label}"
        }
        if (previous.targetLang != next.targetLang || previous.sourceLang != next.sourceLang) {
            val tgtName = LanguageOption.byCode(next.targetLang).displayName
            return if (next.sourceLang == "auto") {
                "Changed my language to $tgtName"
            } else {
                val srcName = LanguageOption.byCode(next.sourceLang).displayName
                "Selected $srcName → $tgtName"
            }
        }
        if (previous.heardLanguages != next.heardLanguages) {
            val added = next.heardLanguages.filter { it !in previous.heardLanguages }
            val tgtName = LanguageOption.byCode(next.targetLang).displayName
            if (added.isNotEmpty()) {
                val addedNames = added.joinToString(", ") { LanguageOption.byCode(it).displayName }
                return "Added $addedNames → $tgtName"
            }
            return "Updated heard languages"
        }
        if (!previous.voiceCloningEnabled && next.voiceCloningEnabled) {
            return "Enabled Voice Cloning"
        }
        if (!previous.overlapSeparationEnabled && next.overlapSeparationEnabled) {
            return "Enabled Overlap Separation"
        }
        if (!previous.readAloud && next.readAloud) {
            return "Enabled Read Aloud"
        }
        return ""
    }
}
