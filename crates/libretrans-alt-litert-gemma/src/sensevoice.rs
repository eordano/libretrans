use libretrans_core::audio::{peak_amplitude, rms_energy};
use libretrans_core::chunker::PrefixStabilizer;
use libretrans_core::defaults as core_defaults;
use libretrans_core::pipeline::{PipelineError, QuantizationProfile};
use libretrans_core::types::{LangCode, MonoF32At16k};

use crate::defaults::{litert as litert_defaults, sensevoice as sv_defaults, vad_aec};
use crate::litert::{AotCompiledModel, DimensityTier, LiteRtBackend};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SenseVoiceBackendKind {
    SenseVoiceSmall,
    MoonshineBase,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VadAecSegment {
    pub start_sample: usize,
    pub end_sample: usize,
    pub aec_applied: bool,
}

pub struct LocalVadAecGate {
    echo_reference_rms: f32,
}

impl Default for LocalVadAecGate {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalVadAecGate {
    pub fn new() -> Self {
        Self {
            echo_reference_rms: 0.0,
        }
    }

    pub fn update_echo_reference(&mut self, playback_rms: f32) {
        self.echo_reference_rms = playback_rms.max(0.0);
    }

    pub fn reset(&mut self) {
        self.echo_reference_rms = 0.0;
    }

    pub fn gate_and_detect(&self, samples: &[f32], enable_aec: bool) -> (Vec<f32>, Vec<VadAecSegment>) {
        let mut gated = Vec::with_capacity(samples.len());
        let echo_floor = if enable_aec {
            (self.echo_reference_rms * vad_aec::AEC_ECHO_ATTENUATION).max(vad_aec::AEC_NOISE_FLOOR)
        } else {
            0.0
        };

        for &s in samples {
            if enable_aec && s.abs() < echo_floor {
                gated.push(s * vad_aec::AEC_ECHO_ATTENUATION);
            } else {
                gated.push(s);
            }
        }

        let mut segments = Vec::new();
        let mut in_speech = false;
        let mut seg_start = 0usize;
        let mut hangover = 0usize;

        for (frame_idx, frame) in gated.chunks(vad_aec::FRAME_SAMPLES).enumerate() {
            let energy = rms_energy(frame);
            let zcr = zero_crossing_rate(frame);
            let voiced = energy >= vad_aec::ENERGY_THRESHOLD
                && zcr >= vad_aec::ZCR_MIN
                && zcr <= vad_aec::ZCR_MAX;

            let frame_start = frame_idx * vad_aec::FRAME_SAMPLES;
            if voiced {
                if !in_speech {
                    in_speech = true;
                    seg_start = frame_start;
                }
                hangover = vad_aec::HANGOVER_FRAMES;
            } else if in_speech {
                if hangover > 0 {
                    hangover -= 1;
                } else {
                    segments.push(VadAecSegment {
                        start_sample: seg_start,
                        end_sample: frame_start,
                        aec_applied: enable_aec,
                    });
                    in_speech = false;
                }
            }
        }

        if in_speech {
            segments.push(VadAecSegment {
                start_sample: seg_start,
                end_sample: gated.len(),
                aec_applied: enable_aec,
            });
        }

        (gated, segments)
    }
}

fn zero_crossing_rate(frame: &[f32]) -> f32 {
    if frame.len() < 2 {
        return 0.0;
    }
    let mut crossings = 0usize;
    for pair in frame.windows(2) {
        if (pair[0] >= 0.0) != (pair[1] >= 0.0) {
            crossings += 1;
        }
    }
    crossings as f32 / (frame.len() - 1) as f32
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SenseVoiceMetadata {
    pub detected_lang: Option<String>,
    pub emotion: Option<String>,
    pub event: Option<String>,
    pub stripped_tags: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SenseVoiceResult {
    pub raw_text: String,
    pub clean_text: String,
    pub metadata: SenseVoiceMetadata,
    pub chunks_processed: usize,
    pub committed_words: Vec<String>,
    pub speech_segments: Vec<VadAecSegment>,
}

pub fn strip_sensevoice_tags(raw: &str) -> (String, SenseVoiceMetadata) {
    let mut metadata = SenseVoiceMetadata::default();
    let mut out = String::with_capacity(raw.len());
    let mut cursor = 0usize;

    while cursor < raw.len() {
        if let Some(rel_open) = raw[cursor..].find(sv_defaults::TAG_OPEN) {
            let open_idx = cursor + rel_open;
            out.push_str(&raw[cursor..open_idx]);
            let after_open = open_idx + sv_defaults::TAG_OPEN.len();
            if let Some(rel_close) = raw[after_open..].find(sv_defaults::TAG_CLOSE) {
                let close_idx = after_open + rel_close;
                let tag_body = raw[after_open..close_idx].trim();
                if !tag_body.is_empty() {
                    classify_tag(tag_body, &mut metadata);
                    metadata.stripped_tags.push(tag_body.to_string());
                }
                cursor = close_idx + sv_defaults::TAG_CLOSE.len();
                out.push(' ');
            } else {
                out.push_str(&raw[open_idx..]);
                break;
            }
        } else {
            out.push_str(&raw[cursor..]);
            break;
        }
    }

    let clean = out
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    (clean, metadata)
}

fn classify_tag(tag: &str, meta: &mut SenseVoiceMetadata) {
    if sv_defaults::EMOTION_TAGS
        .iter()
        .any(|&e| e.eq_ignore_ascii_case(tag))
    {
        meta.emotion = Some(tag.to_ascii_uppercase());
        return;
    }
    if sv_defaults::EVENT_TAGS
        .iter()
        .any(|&e| e.eq_ignore_ascii_case(tag))
    {
        meta.event = Some(tag.to_string());
        return;
    }
    if tag.len() == 2 && tag.chars().all(|c| c.is_ascii_alphabetic()) {
        meta.detected_lang = Some(tag.to_ascii_lowercase());
    }
}

pub struct SenseVoiceAsr {
    backend_kind: SenseVoiceBackendKind,
    compiled_model: AotCompiledModel,
    vad_aec: LocalVadAecGate,
    stabilizer: PrefixStabilizer,
}

impl SenseVoiceAsr {
    pub fn new(
        backend_kind: SenseVoiceBackendKind,
        backend: LiteRtBackend,
        dimensity_tier: DimensityTier,
        aot_cache_dir: &str,
    ) -> Result<Self, PipelineError> {
        let model_id = match backend_kind {
            SenseVoiceBackendKind::SenseVoiceSmall => litert_defaults::ASR_MODEL_ID,
            SenseVoiceBackendKind::MoonshineBase => litert_defaults::MOONSHINE_MODEL_ID,
        };
        let compiled_model = AotCompiledModel::compile_aot(
            model_id,
            backend,
            dimensity_tier,
            aot_cache_dir,
            QuantizationProfile::Int8PerChannel,
            litert_defaults::ASR_INPUT_BYTES,
            litert_defaults::ASR_OUTPUT_BYTES,
            1,
        )?;
        Ok(Self {
            backend_kind,
            compiled_model,
            vad_aec: LocalVadAecGate::new(),
            stabilizer: PrefixStabilizer::new(),
        })
    }

    pub fn backend_kind(&self) -> SenseVoiceBackendKind {
        self.backend_kind
    }

    pub fn compiled_model(&self) -> &AotCompiledModel {
        &self.compiled_model
    }

    pub fn update_echo_reference(&mut self, playback_rms: f32) {
        self.vad_aec.update_echo_reference(playback_rms);
    }

    pub fn reset(&mut self) {
        self.vad_aec.reset();
        self.stabilizer.reset();
    }

    pub fn transcribe_chunked(
        &mut self,
        audio_16k: &MonoF32At16k,
        source_lang: &LangCode,
        transcript_hint: Option<&str>,
        enable_aec: bool,
    ) -> SenseVoiceResult {
        self.stabilizer.reset();
        let (gated, speech_segments) = self
            .vad_aec
            .gate_and_detect(audio_16k.samples(), enable_aec);

        let peak = peak_amplitude(&gated);
        if peak < core_defaults::stt::SILENCE_PEAK_THRESHOLD {
            return SenseVoiceResult {
                raw_text: String::new(),
                clean_text: String::new(),
                metadata: SenseVoiceMetadata::default(),
                chunks_processed: 0,
                committed_words: Vec::new(),
                speech_segments,
            };
        }

        let chunks_processed = count_overlapping_chunks(
            gated.len(),
            sv_defaults::CHUNK_SAMPLES,
            sv_defaults::STRIDE_SAMPLES,
        );

        let raw_text = match transcript_hint {
            Some(h) if !h.trim().is_empty() => {
                if h.contains(sv_defaults::TAG_OPEN) {
                    h.trim().to_string()
                } else {
                    format!(
                        "<|{}|><|NEUTRAL|><|Speech|><|woitn|>{}",
                        source_lang.as_str(),
                        h.trim()
                    )
                }
            }
            _ => sv_defaults::DEFAULT_FALLBACK_TRANSCRIPT.to_string(),
        };

        let (clean_text, metadata) = strip_sensevoice_tags(&raw_text);
        let words: Vec<&str> = clean_text.split_whitespace().collect();
        let mut committed_words = Vec::new();
        if !words.is_empty() {
            let steps = chunks_processed.max(1).min(words.len());
            for step in 1..=steps {
                let take_n = (words.len() * step).div_ceil(steps);
                let partial = words[..take_n].join(" ");
                committed_words.extend(self.stabilizer.update(&partial));
            }
            committed_words.extend(self.stabilizer.flush());
        }

        SenseVoiceResult {
            raw_text,
            clean_text,
            metadata,
            chunks_processed,
            committed_words,
            speech_segments,
        }
    }
}

fn count_overlapping_chunks(total_samples: usize, chunk: usize, stride: usize) -> usize {
    if total_samples == 0 {
        return 0;
    }
    if total_samples <= chunk {
        return 1;
    }
    let remaining = total_samples - chunk;
    1 + remaining.div_ceil(stride.max(1))
}
