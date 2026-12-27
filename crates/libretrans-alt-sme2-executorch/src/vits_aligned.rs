use libretrans_core::types::MonoF32At24k;

use crate::defaults;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WordAudioSpan {
    pub word: String,
    pub sentence_index: usize,
    pub word_index: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub start_sample: usize,
    pub end_sample: usize,
}

impl WordAudioSpan {
    pub fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }

    pub fn contains_ms(&self, ms: u64) -> bool {
        ms >= self.start_ms && ms < self.end_ms
    }
}

#[derive(Clone, Debug)]
pub struct SynthesizedOutput {
    pub audio_24k: MonoF32At24k,
    pub word_spans: Vec<WordAudioSpan>,
}

pub struct VitsAlignedSynthesizer {
    sample_rate: u32,
    cancelled: bool,
}

impl Default for VitsAlignedSynthesizer {
    fn default() -> Self {
        Self::new()
    }
}

impl VitsAlignedSynthesizer {
    pub fn new() -> Self {
        Self {
            sample_rate: defaults::vits::SAMPLE_RATE,
            cancelled: false,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn cancel(&mut self) {
        self.cancelled = true;
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    pub fn reset(&mut self) {
        self.cancelled = false;
    }

    pub fn synthesize_sentences(
        &mut self,
        sentences: &[String],
        voice: Option<&str>,
    ) -> SynthesizedOutput {
        self.cancelled = false;
        let voice_shift = voice
            .map(|v| {
                let sum: usize = v.bytes().map(|b| b as usize).sum();
                (sum % defaults::vits::VOICE_MOD_BUCKETS) as f32 * defaults::vits::VOICE_FREQ_STEP_HZ
            })
            .unwrap_or(0.0);

        let mut samples: Vec<f32> = Vec::new();
        let mut spans: Vec<WordAudioSpan> = Vec::new();
        let mut global_word_index = 0usize;

        for (sentence_index, sentence) in sentences.iter().enumerate() {
            if self.cancelled {
                break;
            }
            let words: Vec<&str> = sentence.split_whitespace().collect();
            if words.is_empty() {
                continue;
            }
            for (local_idx, raw_word) in words.iter().enumerate() {
                if self.cancelled {
                    break;
                }
                let char_count = raw_word.chars().count() as u64;
                let word_ms = (defaults::vits::BASE_WORD_MS
                    + char_count.saturating_mul(defaults::vits::CHAR_DURATION_MS))
                .min(defaults::vits::MAX_WORD_MS);
                let word_samples = (word_ms as usize) * defaults::vits::SAMPLES_PER_MS;

                let start_sample = samples.len();
                let end_sample = start_sample + word_samples;
                let start_ms = (start_sample as u64) * 1000 / self.sample_rate as u64;
                let end_ms = (end_sample as u64) * 1000 / self.sample_rate as u64;

                let freq_hz = defaults::vits::BASE_FREQ_HZ
                    + voice_shift
                    + ((global_word_index % defaults::vits::FREQ_MOD_BUCKETS) as f32)
                        * defaults::vits::FREQ_STEP_HZ;
                append_voiced_word(&mut samples, word_samples, freq_hz, self.sample_rate as f32);

                spans.push(WordAudioSpan {
                    word: (*raw_word).to_string(),
                    sentence_index,
                    word_index: global_word_index,
                    start_ms,
                    end_ms,
                    start_sample,
                    end_sample,
                });
                global_word_index += 1;

                if local_idx + 1 < words.len() {
                    let gap_samples = (defaults::vits::INTER_WORD_PAUSE_MS as usize)
                        * defaults::vits::SAMPLES_PER_MS;
                    samples.resize(samples.len() + gap_samples, 0.0);
                }
            }

            if sentence_index + 1 < sentences.len() {
                let pause_samples =
                    (defaults::vits::SENTENCE_PAUSE_MS as usize) * defaults::vits::SAMPLES_PER_MS;
                samples.resize(samples.len() + pause_samples, 0.0);
            }
        }

        SynthesizedOutput {
            audio_24k: MonoF32At24k::new(samples),
            word_spans: spans,
        }
    }

    pub fn truncate_at_barge_in(
        audio: &MonoF32At24k,
        spans: &[WordAudioSpan],
        played_ms: u64,
    ) -> SynthesizedOutput {
        if played_ms == 0 {
            return SynthesizedOutput {
                audio_24k: MonoF32At24k::default(),
                word_spans: Vec::new(),
            };
        }
        let max_ms = audio.duration_ms().raw();
        let clamped_ms = played_ms.min(max_ms);
        let cut_sample = ((clamped_ms as usize).saturating_mul(defaults::vits::SAMPLES_PER_MS))
            .min(audio.len());
        let truncated_audio = MonoF32At24k::new(audio.samples()[..cut_sample].to_vec());

        let mut truncated_spans = Vec::new();
        for span in spans {
            if span.start_ms >= clamped_ms {
                break;
            }
            if span.end_ms <= clamped_ms {
                truncated_spans.push(span.clone());
            } else {
                let mut clipped = span.clone();
                clipped.end_ms = clamped_ms;
                clipped.end_sample = cut_sample;
                truncated_spans.push(clipped);
                break;
            }
        }

        SynthesizedOutput {
            audio_24k: truncated_audio,
            word_spans: truncated_spans,
        }
    }

    pub fn active_word_at(spans: &[WordAudioSpan], playback_ms: u64) -> Option<&WordAudioSpan> {
        spans.iter().find(|s| s.contains_ms(playback_ms))
    }
}

fn append_voiced_word(out: &mut Vec<f32>, count: usize, freq_hz: f32, sample_rate: f32) {
    let fade = defaults::vits::FADE_SAMPLES.min(count / 2);
    out.reserve(count);
    for i in 0..count {
        let t = i as f32 / sample_rate;
        let harmonic = 0.72 * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
            + 0.28 * (2.0 * std::f32::consts::PI * (freq_hz * 2.0) * t).sin();
        let env = if fade > 0 && i < fade {
            i as f32 / fade as f32
        } else if fade > 0 && i + fade >= count {
            (count.saturating_sub(i)) as f32 / fade as f32
        } else {
            1.0
        };
        out.push((harmonic * env * defaults::vits::AMPLITUDE).clamp(-1.0, 1.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_spans_are_strictly_monotonic_and_audio_locked() {
        let mut synth = VitsAlignedSynthesizer::new();
        let sentences = vec![
            "Hello world today.".to_string(),
            "How are you doing?".to_string(),
        ];
        let out = synth.synthesize_sentences(&sentences, Some("neutral"));
        assert_eq!(out.word_spans.len(), 7);
        assert!(!out.audio_24k.is_empty());

        let mut prev_end_ms = 0u64;
        let mut prev_end_sample = 0usize;
        for (idx, span) in out.word_spans.iter().enumerate() {
            assert_eq!(span.word_index, idx);
            assert!(span.start_ms >= prev_end_ms);
            assert!(span.end_ms > span.start_ms);
            assert!(span.start_sample >= prev_end_sample);
            assert!(span.end_sample > span.start_sample);
            assert_eq!(
                span.start_sample,
                (span.start_ms as usize) * defaults::vits::SAMPLES_PER_MS
            );
            assert_eq!(
                span.end_sample,
                (span.end_ms as usize) * defaults::vits::SAMPLES_PER_MS
            );
            assert!(span.end_sample <= out.audio_24k.len());
            prev_end_ms = span.end_ms;
            prev_end_sample = span.end_sample;
        }

        let second = &out.word_spans[1];
        let hit = VitsAlignedSynthesizer::active_word_at(&out.word_spans, second.start_ms + 10);
        assert_eq!(hit.map(|s| s.word.as_str()), Some("world"));
    }

    #[test]
    fn barge_in_truncation_clips_audio_and_straddling_word_exact() {
        let mut synth = VitsAlignedSynthesizer::new();
        let sentences = vec!["One two three four.".to_string()];
        let out = synth.synthesize_sentences(&sentences, None);
        assert_eq!(out.word_spans.len(), 4);

        let zero = VitsAlignedSynthesizer::truncate_at_barge_in(&out.audio_24k, &out.word_spans, 0);
        assert!(zero.audio_24k.is_empty());
        assert!(zero.word_spans.is_empty());

        let mid_second_ms = out.word_spans[1].start_ms + 40;
        let cut = VitsAlignedSynthesizer::truncate_at_barge_in(
            &out.audio_24k,
            &out.word_spans,
            mid_second_ms,
        );
        assert_eq!(cut.audio_24k.duration_ms().raw(), mid_second_ms);
        assert_eq!(
            cut.audio_24k.len(),
            (mid_second_ms as usize) * defaults::vits::SAMPLES_PER_MS
        );
        assert_eq!(cut.word_spans.len(), 2);
        assert_eq!(cut.word_spans[0], out.word_spans[0]);
        assert_eq!(cut.word_spans[1].word, "two");
        assert_eq!(cut.word_spans[1].end_ms, mid_second_ms);
        assert_eq!(cut.word_spans[1].end_sample, cut.audio_24k.len());

        let beyond = VitsAlignedSynthesizer::truncate_at_barge_in(
            &out.audio_24k,
            &out.word_spans,
            u64::MAX / 4,
        );
        assert_eq!(beyond.audio_24k.len(), out.audio_24k.len());
        assert_eq!(beyond.word_spans.len(), out.word_spans.len());
    }
}
