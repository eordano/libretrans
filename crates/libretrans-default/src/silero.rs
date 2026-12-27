use libretrans_core::audio::rms_energy;
use libretrans_core::defaults;

#[derive(Clone, Debug)]
pub struct SileroVadConfig {
    pub threshold: f32,
    pub neg_threshold: f32,
    pub prefix_padding_ms: u32,
    pub silence_duration_ms: u32,
    pub min_speech_ms: u64,
    pub model_path: String,
}

impl Default for SileroVadConfig {
    fn default() -> Self {
        let threshold = defaults::turn_detection::THRESHOLD;
        let neg_threshold = (threshold - defaults::vad::NEG_THRESHOLD_DELTA)
            .max(defaults::vad::NEG_THRESHOLD_FLOOR);
        Self {
            threshold,
            neg_threshold,
            prefix_padding_ms: defaults::turn_detection::PREFIX_PADDING_MS,
            silence_duration_ms: defaults::turn_detection::SILENCE_DURATION_MS,
            min_speech_ms: defaults::vad::MIN_SPEECH_MS,
            model_path: "silero_vad.onnx".to_string(),
        }
    }
}

pub struct SileroVad {
    cfg: SileroVadConfig,
    context: [f32; defaults::vad::CONTEXT_SAMPLES],
    state: [f32; 256],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechSpan {
    pub start_sample: usize,
    pub end_sample: usize,
}

impl SileroVad {
    pub fn new(cfg: SileroVadConfig) -> Self {
        Self {
            cfg,
            context: [0.0; defaults::vad::CONTEXT_SAMPLES],
            state: [0.0; 256],
        }
    }

    pub fn config(&self) -> &SileroVadConfig {
        &self.cfg
    }

    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.state.fill(0.0);
    }

    pub fn score_window(&mut self, window: &[f32]) -> f32 {
        let mut combined = [0.0_f32; defaults::vad::INPUT_SAMPLES];
        combined[..defaults::vad::CONTEXT_SAMPLES].copy_from_slice(&self.context);
        let copy_len = window.len().min(defaults::vad::WINDOW_SAMPLES);
        combined[defaults::vad::CONTEXT_SAMPLES..defaults::vad::CONTEXT_SAMPLES + copy_len]
            .copy_from_slice(&window[..copy_len]);
        if copy_len >= defaults::vad::CONTEXT_SAMPLES {
            self.context
                .copy_from_slice(&window[copy_len - defaults::vad::CONTEXT_SAMPLES..copy_len]);
        }
        let energy = rms_energy(&combined);
        let prev = self.state[0];
        let smoothed = 0.7 * (energy * 6.0).min(1.0) + 0.3 * prev;
        self.state[0] = smoothed;
        smoothed.clamp(0.0, 1.0)
    }

    pub fn detect_spans(&mut self, audio_16k: &[f32]) -> Vec<SpeechSpan> {
        self.reset();
        let win = defaults::vad::WINDOW_SAMPLES;
        let min_speech_samples =
            (self.cfg.min_speech_ms as usize) * defaults::vad::SAMPLE_RATE / 1000;
        let min_silence_samples =
            (self.cfg.silence_duration_ms as usize) * defaults::vad::SAMPLE_RATE / 1000;
        let mut spans = Vec::new();
        let mut triggered = false;
        let mut start_sample = 0usize;
        let mut silence_start: Option<usize> = None;

        for (i, chunk) in audio_16k.chunks(win).enumerate() {
            let pos = i * win;
            let p = self.score_window(chunk);
            if !triggered && p >= self.cfg.threshold {
                triggered = true;
                start_sample = pos;
                silence_start = None;
            } else if triggered && p < self.cfg.neg_threshold {
                let s0 = *silence_start.get_or_insert(pos);
                if pos.saturating_sub(s0) >= min_silence_samples {
                    if s0.saturating_sub(start_sample) >= min_speech_samples {
                        spans.push(SpeechSpan {
                            start_sample,
                            end_sample: s0,
                        });
                    }
                    triggered = false;
                    silence_start = None;
                }
            } else if triggered && p >= self.cfg.threshold {
                silence_start = None;
            }
        }

        if triggered && audio_16k.len().saturating_sub(start_sample) >= min_speech_samples {
            spans.push(SpeechSpan {
                start_sample,
                end_sample: audio_16k.len(),
            });
        }
        self.reset();
        spans
    }
}
