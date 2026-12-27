use libretrans_core::audio::{peak_amplitude, rms_energy};
use libretrans_core::types::{LangCode, MonoF32At16k};

use crate::defaults;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhisperBackend {
    Vulkan,
    Hexagon,
    CoreMl,
    Cpu,
}

impl WhisperBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vulkan => "vulkan",
            Self::Hexagon => "hexagon",
            Self::CoreMl => "coreml",
            Self::Cpu => "cpu",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vulkan" | "vk" => Some(Self::Vulkan),
            "hexagon" | "htp" | "qnn" => Some(Self::Hexagon),
            "coreml" | "ane" => Some(Self::CoreMl),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    pub fn speed_factor(self) -> f32 {
        match self {
            Self::Hexagon => defaults::whisper::BACKEND_SPEED_HEXAGON,
            Self::Vulkan => defaults::whisper::BACKEND_SPEED_VULKAN,
            Self::CoreMl => defaults::whisper::BACKEND_SPEED_COREML,
            Self::Cpu => defaults::whisper::BACKEND_SPEED_CPU,
        }
    }

    pub fn estimated_latency_ms(self) -> u32 {
        (defaults::whisper::BASE_STT_LATENCY_MS as f32 / self.speed_factor()).round() as u32
    }
}

#[derive(Clone, Debug)]
pub struct WhisperRunnerDescriptor {
    pub model_path: String,
    pub backend: WhisperBackend,
    pub threads: u32,
    pub use_flash_attn: bool,
    pub auto_detect_language: bool,
    pub silence_peak_threshold: f32,
    pub rms_gate_threshold: f32,
    pub no_speech_threshold: f32,
}

impl Default for WhisperRunnerDescriptor {
    fn default() -> Self {
        let backend = std::env::var(defaults::env::WHISPER_BACKEND)
            .ok()
            .and_then(|v| WhisperBackend::parse(&v))
            .unwrap_or(WhisperBackend::Hexagon);
        let model_path = std::env::var(defaults::env::WHISPER_MODEL)
            .unwrap_or_else(|_| defaults::whisper::DEFAULT_MODEL_PATH.to_string());
        Self {
            model_path,
            backend,
            threads: defaults::whisper::DEFAULT_THREADS,
            use_flash_attn: defaults::whisper::DEFAULT_USE_FLASH_ATTN,
            auto_detect_language: defaults::whisper::DEFAULT_AUTO_DETECT_LANG,
            silence_peak_threshold: defaults::whisper::SILENCE_PEAK_THRESHOLD,
            rms_gate_threshold: defaults::whisper::RMS_GATE_THRESHOLD,
            no_speech_threshold: defaults::whisper::NO_SPEECH_THRESHOLD,
        }
    }
}

impl WhisperRunnerDescriptor {
    pub fn cli_args(&self, source_lang: Option<&LangCode>) -> Vec<String> {
        let mut args = vec![
            "-m".to_string(),
            self.model_path.clone(),
            "-t".to_string(),
            self.threads.to_string(),
            "--no-speech-thold".to_string(),
            format!("{:.2}", self.no_speech_threshold),
        ];
        match source_lang {
            Some(lang) if !lang.as_str().is_empty() && lang.as_str() != "auto" => {
                args.push("-l".to_string());
                args.push(lang.as_str().to_string());
            }
            _ if self.auto_detect_language => {
                args.push("-l".to_string());
                args.push("auto".to_string());
            }
            _ => {}
        }
        if self.use_flash_attn {
            args.push("-fa".to_string());
        }
        match self.backend {
            WhisperBackend::Cpu => args.push("--no-gpu".to_string()),
            WhisperBackend::Vulkan => {
                args.push("--backend".to_string());
                args.push("vulkan".to_string());
            }
            WhisperBackend::Hexagon => {
                args.push("--backend".to_string());
                args.push("hexagon".to_string());
            }
            WhisperBackend::CoreMl => {
                args.push("--backend".to_string());
                args.push("coreml".to_string());
            }
        }
        args
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechSegment {
    pub start_sample: usize,
    pub end_sample: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub rms: f32,
}

#[derive(Clone, Debug)]
pub struct EnergyVadGate {
    pub threshold: f32,
    pub neg_threshold: f32,
    pub silence_peak_threshold: f32,
    pub rms_gate_threshold: f32,
    pub min_speech_ms: u64,
    pub min_silence_ms: u64,
}

impl Default for EnergyVadGate {
    fn default() -> Self {
        Self {
            threshold: defaults::whisper::VAD_THRESHOLD,
            neg_threshold: defaults::whisper::VAD_NEG_THRESHOLD,
            silence_peak_threshold: defaults::whisper::SILENCE_PEAK_THRESHOLD,
            rms_gate_threshold: defaults::whisper::RMS_GATE_THRESHOLD,
            min_speech_ms: defaults::whisper::VAD_MIN_SPEECH_MS,
            min_silence_ms: defaults::whisper::VAD_MIN_SILENCE_MS,
        }
    }
}

impl EnergyVadGate {
    pub fn passes_silence_pregate(&self, audio_16k: &[f32]) -> bool {
        if audio_16k.is_empty() {
            return false;
        }
        peak_amplitude(audio_16k) >= self.silence_peak_threshold
            && rms_energy(audio_16k) >= self.rms_gate_threshold
    }

    pub fn detect_speech_segments(&self, audio_16k: &[f32]) -> Vec<SpeechSegment> {
        if !self.passes_silence_pregate(audio_16k) {
            return Vec::new();
        }
        let win = defaults::whisper::VAD_WINDOW_SAMPLES;
        let sr = defaults::whisper::VAD_SAMPLE_RATE;
        let min_speech_samples = (self.min_speech_ms as usize) * sr / 1000;
        let min_silence_samples = (self.min_silence_ms as usize) * sr / 1000;

        let mut segments = Vec::new();
        let mut smoothed = 0.0_f32;
        let mut triggered = false;
        let mut start_sample = 0usize;
        let mut silence_start: Option<usize> = None;

        for (idx, chunk) in audio_16k.chunks(win).enumerate() {
            let pos = idx * win;
            let e = rms_energy(chunk);
            let instant = (e * defaults::whisper::VAD_ENERGY_SCALE).min(1.0);
            smoothed = defaults::whisper::VAD_SMOOTHING_ALPHA * instant
                + (1.0 - defaults::whisper::VAD_SMOOTHING_ALPHA) * smoothed;

            if !triggered && smoothed >= self.threshold {
                triggered = true;
                start_sample = pos;
                silence_start = None;
            } else if triggered && smoothed < self.neg_threshold {
                let s0 = *silence_start.get_or_insert(pos);
                if pos.saturating_sub(s0) >= min_silence_samples {
                    if s0.saturating_sub(start_sample) >= min_speech_samples {
                        segments.push(build_segment(audio_16k, start_sample, s0));
                    }
                    triggered = false;
                    silence_start = None;
                }
            } else if triggered && smoothed >= self.threshold {
                silence_start = None;
            }
        }

        if triggered && audio_16k.len().saturating_sub(start_sample) >= min_speech_samples {
            segments.push(build_segment(audio_16k, start_sample, audio_16k.len()));
        }

        if segments.is_empty() && audio_16k.len() >= min_speech_samples {
            segments.push(build_segment(audio_16k, 0, audio_16k.len()));
        }
        segments
    }
}

fn build_segment(audio_16k: &[f32], start_sample: usize, end_sample: usize) -> SpeechSegment {
    let clamped_end = end_sample.min(audio_16k.len());
    let clamped_start = start_sample.min(clamped_end);
    let sr = defaults::whisper::VAD_SAMPLE_RATE as u64;
    SpeechSegment {
        start_sample: clamped_start,
        end_sample: clamped_end,
        start_ms: (clamped_start as u64) * 1000 / sr,
        end_ms: (clamped_end as u64) * 1000 / sr,
        rms: rms_energy(&audio_16k[clamped_start..clamped_end]),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct WhisperSegment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub no_speech_prob: f32,
}

#[derive(Clone, Debug)]
pub struct WhisperTranscript {
    pub text: String,
    pub segments: Vec<WhisperSegment>,
    pub detected_lang: LangCode,
    pub language_confidence: f32,
    pub no_speech_prob: f32,
    pub gated_silence: bool,
}

pub struct WhisperCppStt {
    descriptor: WhisperRunnerDescriptor,
    vad: EnergyVadGate,
}

impl WhisperCppStt {
    pub fn new(descriptor: WhisperRunnerDescriptor) -> Self {
        let vad = EnergyVadGate {
            silence_peak_threshold: descriptor.silence_peak_threshold,
            rms_gate_threshold: descriptor.rms_gate_threshold,
            ..EnergyVadGate::default()
        };
        Self { descriptor, vad }
    }

    pub fn descriptor(&self) -> &WhisperRunnerDescriptor {
        &self.descriptor
    }

    pub fn vad(&self) -> &EnergyVadGate {
        &self.vad
    }

    pub fn transcribe(
        &self,
        audio: &MonoF32At16k,
        source_lang: &LangCode,
        hint: Option<&str>,
    ) -> WhisperTranscript {
        let speech_segments = self.vad.detect_speech_segments(audio.samples());
        if speech_segments.is_empty() {
            return WhisperTranscript {
                text: String::new(),
                segments: Vec::new(),
                detected_lang: normalize_fallback_lang(source_lang),
                language_confidence: 0.0,
                no_speech_prob: defaults::whisper::NO_SPEECH_PROB_SILENT,
                gated_silence: true,
            };
        }

        let (detected_lang, language_confidence) = detect_language(source_lang, hint);
        let assembled = assemble_segments(&speech_segments, &detected_lang, hint);
        let text = assembled
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        WhisperTranscript {
            text,
            segments: assembled,
            detected_lang,
            language_confidence,
            no_speech_prob: defaults::whisper::NO_SPEECH_PROB_SPEECH,
            gated_silence: false,
        }
    }
}

fn normalize_fallback_lang(source_lang: &LangCode) -> LangCode {
    let raw = source_lang.as_str();
    if raw.is_empty() || raw == "auto" {
        LangCode::new("en")
    } else {
        source_lang.clone()
    }
}

fn detect_language(source_lang: &LangCode, hint: Option<&str>) -> (LangCode, f32) {
    let explicit = source_lang.as_str();
    if !explicit.is_empty() && explicit != "auto" {
        return (source_lang.clone(), 0.98);
    }
    let Some(text) = hint.map(str::trim).filter(|t| !t.is_empty()) else {
        return (LangCode::new("en"), 0.70);
    };
    if text.chars().any(|c| matches!(c, '\u{3040}'..='\u{30FF}')) {
        return (LangCode::new("ja"), 0.95);
    }
    if text.chars().any(|c| matches!(c, '\u{AC00}'..='\u{D7AF}')) {
        return (LangCode::new("ko"), 0.95);
    }
    if text.chars().any(|c| matches!(c, '\u{4E00}'..='\u{9FFF}')) {
        return (LangCode::new("zh"), 0.94);
    }
    if text.chars().any(|c| matches!(c, '\u{0400}'..='\u{04FF}')) {
        return (LangCode::new("ru"), 0.93);
    }
    if text.chars().any(|c| matches!(c, '\u{0600}'..='\u{06FF}')) {
        return (LangCode::new("ar"), 0.93);
    }
    if text.chars().any(|c| matches!(c, '\u{0900}'..='\u{097F}')) {
        return (LangCode::new("hi"), 0.93);
    }
    if text.chars().any(|c| matches!(c, '¿' | '¡' | 'ñ' | 'Ñ')) {
        return (LangCode::new("es"), 0.90);
    }
    if text.chars().any(|c| matches!(c, 'ç' | 'œ' | 'é' | 'è' | 'ê')) {
        return (LangCode::new("fr"), 0.86);
    }
    (LangCode::new("en"), 0.85)
}

fn assemble_segments(
    speech_segments: &[SpeechSegment],
    detected_lang: &LangCode,
    hint: Option<&str>,
) -> Vec<WhisperSegment> {
    let start_ms = speech_segments.first().map(|s| s.start_ms).unwrap_or(0);
    let end_ms = speech_segments.last().map(|s| s.end_ms).unwrap_or(start_ms);

    match hint.map(str::trim).filter(|t| !t.is_empty()) {
        Some(text) => {
            let parts = split_sentences(text);
            let count = parts.len().max(1) as u64;
            let total_dur = end_ms.saturating_sub(start_ms);
            parts
                .into_iter()
                .enumerate()
                .map(|(i, part)| {
                    let s = start_ms + total_dur * (i as u64) / count;
                    let e = start_ms + total_dur * ((i as u64) + 1) / count;
                    WhisperSegment {
                        start_ms: s,
                        end_ms: e,
                        text: part,
                        no_speech_prob: defaults::whisper::NO_SPEECH_PROB_SPEECH,
                    }
                })
                .collect()
        }
        None => speech_segments
            .iter()
            .map(|seg| WhisperSegment {
                start_ms: seg.start_ms,
                end_ms: seg.end_ms,
                text: format!(
                    "[whisper.cpp:{} {}ms]",
                    detected_lang.as_str(),
                    seg.end_ms.saturating_sub(seg.start_ms)
                ),
                no_speech_prob: defaults::whisper::NO_SPEECH_PROB_SPEECH,
            })
            .collect(),
    }
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        current.push(ch);
        if matches!(ch, '.' | '!' | '?' | '。' | '！' | '？') {
            let trimmed = current.trim().to_string();
            if !trimmed.is_empty() {
                parts.push(trimmed);
            }
            current.clear();
        }
    }
    let tail = current.trim().to_string();
    if !tail.is_empty() {
        parts.push(tail);
    }
    if parts.is_empty() {
        parts.push(text.trim().to_string());
    }
    parts
}
