use libretrans_core::audio::{peak_amplitude, rms_energy};
use libretrans_core::chunker::PrefixStabilizer;
use libretrans_core::defaults as core_defaults;
use libretrans_core::types::{DurationMs, LangCode, MonoF32At16k};

use crate::defaults::{asr as asr_defaults, vad as vad_defaults};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechSpan {
    pub start_sample: usize,
    pub end_sample: usize,
}

#[derive(Clone, Debug)]
pub struct FrameVadGate {
    speech_threshold: f32,
    silence_threshold: f32,
    min_speech_ms: u64,
    trailing_silence_ms: u32,
    smoothed_prob: f32,
}

impl Default for FrameVadGate {
    fn default() -> Self {
        Self {
            speech_threshold: vad_defaults::SPEECH_THRESHOLD,
            silence_threshold: vad_defaults::SILENCE_THRESHOLD,
            min_speech_ms: vad_defaults::MIN_SPEECH_MS,
            trailing_silence_ms: vad_defaults::TRAILING_SILENCE_MS,
            smoothed_prob: 0.0,
        }
    }
}

impl FrameVadGate {
    pub fn new(
        speech_threshold: f32,
        silence_threshold: f32,
        min_speech_ms: u64,
        trailing_silence_ms: u32,
    ) -> Self {
        Self {
            speech_threshold,
            silence_threshold,
            min_speech_ms,
            trailing_silence_ms,
            smoothed_prob: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.smoothed_prob = 0.0;
    }

    pub fn score_frame(&mut self, frame: &[f32]) -> f32 {
        let energy = rms_energy(frame);
        let raw = (energy * vad_defaults::ENERGY_GAIN).min(1.0);
        let smoothed =
            vad_defaults::SMOOTH_ALPHA * raw + (1.0 - vad_defaults::SMOOTH_ALPHA) * self.smoothed_prob;
        self.smoothed_prob = smoothed.clamp(0.0, 1.0);
        self.smoothed_prob
    }

    pub fn detect_spans(&mut self, audio_16k: &[f32]) -> (Vec<SpeechSpan>, u32) {
        self.reset();
        let frame_len = vad_defaults::FRAME_SAMPLES_16K;
        let sample_rate = MonoF32At16k::SAMPLE_RATE as usize;
        let min_speech_samples = (self.min_speech_ms as usize) * sample_rate / 1000;
        let min_silence_samples = (self.trailing_silence_ms as usize) * sample_rate / 1000;

        let mut spans = Vec::new();
        let mut active = false;
        let mut start_sample = 0usize;
        let mut silence_start: Option<usize> = None;
        let mut last_speech_sample = 0usize;

        for (idx, frame) in audio_16k.chunks(frame_len).enumerate() {
            let pos = idx * frame_len;
            let p = self.score_frame(frame);
            if !active && p >= self.speech_threshold {
                active = true;
                start_sample = pos;
                silence_start = None;
                last_speech_sample = (pos + frame.len()).min(audio_16k.len());
            } else if active && p < self.silence_threshold {
                let s0 = *silence_start.get_or_insert(pos);
                if pos.saturating_sub(s0) >= min_silence_samples {
                    if s0.saturating_sub(start_sample) >= min_speech_samples {
                        spans.push(SpeechSpan {
                            start_sample,
                            end_sample: s0,
                        });
                    }
                    active = false;
                    silence_start = None;
                }
            } else if active && p >= self.speech_threshold {
                silence_start = None;
                last_speech_sample = (pos + frame.len()).min(audio_16k.len());
            }
        }

        if active {
            let end_sample = silence_start.unwrap_or(audio_16k.len());
            if end_sample.saturating_sub(start_sample) >= min_speech_samples {
                spans.push(SpeechSpan {
                    start_sample,
                    end_sample,
                });
            }
        }

        let trailing_samples = if last_speech_sample > 0 {
            audio_16k.len().saturating_sub(last_speech_sample)
        } else {
            audio_16k.len()
        };
        let trailing_silence_ms = ((trailing_samples as u64) * 1000 / sample_rate as u64) as u32;
        self.reset();
        (spans, trailing_silence_ms)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EndpointVerdict {
    pub endpoint_reached: bool,
    pub probability: f32,
    pub committed_delay_ms: DurationMs,
    pub trailing_silence_ms: u32,
    pub suppress_backchannel: bool,
}

#[derive(Clone, Debug)]
pub struct ZipformerAsrConfig {
    pub silence_peak_threshold: f32,
    pub wait_k_words: usize,
    pub trailing_silence_ms: u32,
    pub punct_silence_ms: u32,
    pub hard_cap_ms: u32,
    pub min_speech_for_response_ms: u64,
}

impl Default for ZipformerAsrConfig {
    fn default() -> Self {
        Self {
            silence_peak_threshold: core_defaults::stt::SILENCE_PEAK_THRESHOLD,
            wait_k_words: asr_defaults::WAIT_K_WORDS,
            trailing_silence_ms: asr_defaults::ENDPOINT_TRAILING_SILENCE_MS,
            punct_silence_ms: asr_defaults::ENDPOINT_PUNCT_SILENCE_MS,
            hard_cap_ms: asr_defaults::ENDPOINT_HARD_CAP_MS,
            min_speech_for_response_ms: asr_defaults::MIN_SPEECH_FOR_RESPONSE_MS,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StreamingAsrResult {
    pub transcript: String,
    pub stabilized_chunks: Vec<Vec<String>>,
    pub flushed_words: Vec<String>,
    pub chunk_count: usize,
    pub effective_chunk_window_ms: u32,
    pub speech_ms: u64,
    pub endpoint: EndpointVerdict,
}

pub struct ZipformerStreamingAsr {
    cfg: ZipformerAsrConfig,
    vad: FrameVadGate,
    stabilizer: PrefixStabilizer,
}

impl ZipformerStreamingAsr {
    pub fn new(cfg: ZipformerAsrConfig) -> Self {
        let vad = FrameVadGate::new(
            vad_defaults::SPEECH_THRESHOLD,
            vad_defaults::SILENCE_THRESHOLD,
            vad_defaults::MIN_SPEECH_MS,
            cfg.trailing_silence_ms,
        );
        Self {
            cfg,
            vad,
            stabilizer: PrefixStabilizer::new(),
        }
    }

    pub fn config(&self) -> &ZipformerAsrConfig {
        &self.cfg
    }

    pub fn reset(&mut self) {
        self.vad.reset();
        self.stabilizer.reset();
    }

    pub fn feed_hypothesis(&mut self, partial_hypothesis: &str) -> Vec<String> {
        self.stabilizer.update(partial_hypothesis)
    }

    pub fn flush_hypothesis(&mut self) -> Vec<String> {
        self.stabilizer.flush()
    }

    pub fn evaluate_endpoint(
        &self,
        transcript: &str,
        speech_ms: u64,
        total_audio_ms: u64,
        trailing_silence_ms: u32,
    ) -> EndpointVerdict {
        let trimmed = transcript.trim();
        if trimmed.is_empty() {
            return EndpointVerdict {
                endpoint_reached: false,
                probability: asr_defaults::PROB_NO_SPEECH,
                committed_delay_ms: DurationMs(trailing_silence_ms as u64),
                trailing_silence_ms,
                suppress_backchannel: true,
            };
        }

        let suppress_backchannel = is_backchannel(trimmed, speech_ms, self.cfg.min_speech_for_response_ms);
        let has_strong_punct = ends_with_strong_punctuation(trimmed);
        let ends_with_continuation = ends_with_continuation_word(trimmed);

        if total_audio_ms >= self.cfg.hard_cap_ms as u64 {
            return EndpointVerdict {
                endpoint_reached: true,
                probability: asr_defaults::PROB_HARD_CAP,
                committed_delay_ms: DurationMs(
                    trailing_silence_ms.min(self.cfg.hard_cap_ms) as u64,
                ),
                trailing_silence_ms,
                suppress_backchannel,
            };
        }

        if has_strong_punct {
            let delay = trailing_silence_ms
                .max(self.cfg.punct_silence_ms)
                .min(self.cfg.trailing_silence_ms);
            return EndpointVerdict {
                endpoint_reached: true,
                probability: asr_defaults::PROB_STRONG_PUNCT,
                committed_delay_ms: DurationMs(delay as u64),
                trailing_silence_ms,
                suppress_backchannel,
            };
        }

        if trailing_silence_ms >= self.cfg.trailing_silence_ms {
            let prob = if ends_with_continuation {
                asr_defaults::PROB_INCOMPLETE
            } else {
                asr_defaults::PROB_TRAILING_SILENCE
            };
            return EndpointVerdict {
                endpoint_reached: true,
                probability: prob,
                committed_delay_ms: DurationMs(trailing_silence_ms as u64),
                trailing_silence_ms,
                suppress_backchannel,
            };
        }

        let prob = if ends_with_continuation {
            asr_defaults::PROB_INCOMPLETE
        } else {
            asr_defaults::PROB_STABLE_TURN
        };
        EndpointVerdict {
            endpoint_reached: !ends_with_continuation,
            probability: prob,
            committed_delay_ms: DurationMs(self.cfg.trailing_silence_ms as u64),
            trailing_silence_ms,
            suppress_backchannel,
        }
    }

    pub fn recognize_streaming(
        &mut self,
        audio: &MonoF32At16k,
        source_lang: &LangCode,
        hint: Option<&str>,
        chunk_window_ms: u32,
    ) -> StreamingAsrResult {
        self.stabilizer.reset();
        let total_audio_ms = audio.duration_ms().raw();

        if peak_amplitude(audio.samples()) < self.cfg.silence_peak_threshold {
            let endpoint = EndpointVerdict {
                endpoint_reached: false,
                probability: asr_defaults::PROB_NO_SPEECH,
                committed_delay_ms: DurationMs(total_audio_ms),
                trailing_silence_ms: total_audio_ms as u32,
                suppress_backchannel: true,
            };
            return StreamingAsrResult {
                transcript: String::new(),
                stabilized_chunks: Vec::new(),
                flushed_words: Vec::new(),
                chunk_count: 0,
                effective_chunk_window_ms: chunk_window_ms,
                speech_ms: 0,
                endpoint,
            };
        }

        let (spans, trailing_silence_ms) = self.vad.detect_spans(audio.samples());
        let speech_samples: usize = if spans.is_empty() {
            audio.len()
        } else {
            spans
                .iter()
                .map(|s| s.end_sample.saturating_sub(s.start_sample))
                .sum()
        };
        let speech_ms = (speech_samples as u64) * 1000 / MonoF32At16k::SAMPLE_RATE as u64;

        let chunk_samples = ((MonoF32At16k::SAMPLE_RATE as usize) * (chunk_window_ms as usize)
            / 1000)
            .max(asr_defaults::MIN_CHUNK_SAMPLES);
        let chunk_count = audio.len().div_ceil(chunk_samples).max(1);

        let full_text = match hint {
            Some(h) if !h.trim().is_empty() => h.trim().to_string(),
            _ => format!(
                "[sherpa-zipformer:{} {}ms]",
                source_lang.as_str(),
                total_audio_ms
            ),
        };
        let all_words: Vec<&str> = full_text.split_whitespace().collect();

        let mut stabilized_chunks = Vec::with_capacity(chunk_count);
        let mut committed_all = Vec::new();
        for idx in 0..chunk_count {
            let target_len = if all_words.is_empty() {
                0
            } else {
                let scaled = ((idx + 1) * all_words.len()).div_ceil(chunk_count);
                scaled.min(all_words.len()).max(self.cfg.wait_k_words.min(all_words.len()))
            };
            let partial = all_words[..target_len].join(" ");
            let newly = self.stabilizer.update(&partial);
            if !newly.is_empty() {
                committed_all.extend(newly.iter().cloned());
            }
            stabilized_chunks.push(newly);
        }

        let flushed_words = self.stabilizer.flush();
        committed_all.extend(flushed_words.iter().cloned());
        let transcript = committed_all.join(" ");

        let endpoint =
            self.evaluate_endpoint(&transcript, speech_ms, total_audio_ms, trailing_silence_ms);

        StreamingAsrResult {
            transcript,
            stabilized_chunks,
            flushed_words,
            chunk_count,
            effective_chunk_window_ms: chunk_window_ms,
            speech_ms,
            endpoint,
        }
    }
}

fn ends_with_strong_punctuation(text: &str) -> bool {
    matches!(
        text.chars().last(),
        Some('.' | '!' | '?' | '。' | '！' | '？')
    )
}

fn ends_with_continuation_word(text: &str) -> bool {
    let last = text
        .split_whitespace()
        .last()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase();
    asr_defaults::CONTINUATION_WORDS.contains(&last.as_str())
}

fn is_backchannel(transcript: &str, speech_ms: u64, min_speech_ms: u64) -> bool {
    if speech_ms < min_speech_ms {
        return true;
    }
    let normalized = transcript
        .trim()
        .trim_matches(|c: char| !c.is_alphanumeric() && c != ' ' && c != '-')
        .to_ascii_lowercase();
    let words = normalized.split_whitespace().count();
    words <= asr_defaults::BACKCHANNEL_MAX_WORDS
        && speech_ms <= asr_defaults::BACKCHANNEL_MAX_AUDIO_MS
        && asr_defaults::BACKCHANNEL_PHRASES.contains(&normalized.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use libretrans_core::audio::synth_speech_like_16k;

    #[test]
    fn prefix_stabilizer_commits_only_agreed_prefix() {
        let mut asr = ZipformerStreamingAsr::new(ZipformerAsrConfig::default());
        assert!(asr.feed_hypothesis("good morning everyone").is_empty());
        assert_eq!(
            asr.feed_hypothesis("good morning friends how"),
            vec!["good".to_string(), "morning".to_string()]
        );
        assert_eq!(
            asr.feed_hypothesis("good morning friends how are you?"),
            vec!["friends".to_string(), "how".to_string()]
        );
        assert_eq!(
            asr.flush_hypothesis(),
            vec!["are".to_string(), "you?".to_string()]
        );
    }

    #[test]
    fn streaming_asr_chunks_audio_and_stabilizes_prefix() {
        let mut asr = ZipformerStreamingAsr::new(ZipformerAsrConfig::default());
        let audio = synth_speech_like_16k(1800, 0.5);
        let res = asr.recognize_streaming(
            &audio,
            &LangCode::new("en"),
            Some("We are meeting at the station tomorrow morning."),
            600,
        );
        assert_eq!(res.chunk_count, 3);
        assert_eq!(res.effective_chunk_window_ms, 600);
        assert_eq!(
            res.transcript,
            "We are meeting at the station tomorrow morning."
        );
        let stabilized_total: usize = res.stabilized_chunks.iter().map(Vec::len).sum();
        assert!(stabilized_total > 0);
        assert!(res.endpoint.endpoint_reached);
        assert!(!res.endpoint.suppress_backchannel);
        assert!(res.endpoint.probability >= 0.9);
    }

    #[test]
    fn silence_pre_gate_rejects_near_zero_audio() {
        let mut asr = ZipformerStreamingAsr::new(ZipformerAsrConfig::default());
        let silent = MonoF32At16k::new(vec![0.0005; 16_000]);
        let res = asr.recognize_streaming(
            &silent,
            &LangCode::new("en"),
            Some("should be gated"),
            800,
        );
        assert!(res.transcript.is_empty());
        assert!(res.endpoint.suppress_backchannel);
        assert_eq!(res.chunk_count, 0);
    }
}
