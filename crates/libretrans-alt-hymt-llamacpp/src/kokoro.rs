use std::sync::atomic::{AtomicBool, Ordering};

use libretrans_core::audio::synth_tone_24k;
use libretrans_core::types::{LangCode, MonoF32At24k};

use crate::defaults;

pub const MAX_PHONEME_LENGTH: usize = defaults::kokoro::MAX_PHONEME_LENGTH;

pub fn resolve_voice_lang(voice: &str) -> Option<&'static str> {
    let first = voice.trim().chars().next()?.to_ascii_lowercase();
    match first {
        'a' | 'b' => Some("en"),
        'e' => Some("es"),
        'f' => Some("fr"),
        'h' => Some("hi"),
        'i' => Some("it"),
        'j' => Some("ja"),
        'p' => Some("pt"),
        'z' => Some("zh"),
        _ => None,
    }
}

pub fn default_voice_for_lang(lang: &LangCode) -> &'static str {
    let base = lang
        .as_str()
        .split(['-', '_'])
        .next()
        .unwrap_or(lang.as_str());
    match base {
        "es" => defaults::kokoro::VOICE_ES,
        "fr" => defaults::kokoro::VOICE_FR,
        "hi" => defaults::kokoro::VOICE_HI,
        "it" => defaults::kokoro::VOICE_IT,
        "ja" => defaults::kokoro::VOICE_JA,
        "pt" => defaults::kokoro::VOICE_PT,
        "zh" => defaults::kokoro::VOICE_ZH,
        _ => defaults::kokoro::VOICE_EN,
    }
}

pub fn clean_phonemes(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.chars() {
        if ch.is_control() && ch != ' ' && ch != '\t' && ch != '\n' {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
            continue;
        }
        prev_space = false;
        let mapped = match ch {
            'r' => 'ɹ',
            'ʲ' => 'j',
            'x' => 'k',
            'ɬ' => 'l',
            other => other,
        };
        out.push(mapped);
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

pub fn text_to_phonemes(text: &str) -> String {
    clean_phonemes(&text.to_lowercase())
}

pub fn split_phoneme_chunks(phonemes: &str, max_len: usize) -> Vec<String> {
    let limit = max_len.max(1);
    let trimmed = phonemes.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() <= limit {
        return vec![trimmed.to_string()];
    }

    let chars: Vec<char> = trimmed.chars().collect();
    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < chars.len() {
        while start < chars.len() && chars[start].is_whitespace() {
            start += 1;
        }
        if start >= chars.len() {
            break;
        }
        let remaining = chars.len() - start;
        if remaining <= limit {
            let tail: String = chars[start..].iter().collect();
            let tail = tail.trim().to_string();
            if !tail.is_empty() {
                chunks.push(tail);
            }
            break;
        }

        let window_end = start + limit;
        let cut = find_best_split(&chars, start, window_end).unwrap_or(window_end);
        let piece: String = chars[start..cut].iter().collect();
        let piece = piece.trim().to_string();
        if !piece.is_empty() {
            chunks.push(piece);
        }
        start = cut;
    }

    chunks
}

fn find_best_split(chars: &[char], start: usize, window_end: usize) -> Option<usize> {
    for idx in (start + 1..=window_end).rev() {
        if matches!(chars[idx - 1], '.' | '!' | '?' | '。' | '！' | '？') {
            return Some(idx);
        }
    }
    for idx in (start + 1..=window_end).rev() {
        if matches!(chars[idx - 1], ',' | ';' | ':' | '，' | '；' | '—') {
            return Some(idx);
        }
    }
    for idx in (start + 1..=window_end).rev() {
        if chars[idx - 1].is_whitespace() {
            return Some(idx);
        }
    }
    None
}

#[derive(Clone, Debug)]
pub struct KokoroConfig {
    pub model_path: String,
    pub default_voice: String,
    pub speed: f32,
    pub max_phoneme_length: usize,
}

impl Default for KokoroConfig {
    fn default() -> Self {
        Self {
            model_path: defaults::kokoro::MODEL_PATH.to_string(),
            default_voice: defaults::kokoro::DEFAULT_VOICE.to_string(),
            speed: defaults::kokoro::DEFAULT_SPEED,
            max_phoneme_length: MAX_PHONEME_LENGTH,
        }
    }
}

#[derive(Clone, Debug)]
pub struct KokoroSynthResult {
    pub audio_24k: MonoF32At24k,
    pub voice_used: String,
    pub voice_lang: String,
    pub phoneme_chunks: Vec<String>,
    pub cancelled_mid_stream: bool,
}

pub struct KokoroTts {
    cfg: KokoroConfig,
    cancelled: AtomicBool,
}

impl KokoroTts {
    pub fn new(cfg: KokoroConfig) -> Self {
        Self {
            cfg,
            cancelled: AtomicBool::new(false),
        }
    }

    pub fn config(&self) -> &KokoroConfig {
        &self.cfg
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::Release);
    }

    pub fn synthesize_clauses(
        &self,
        clauses: &[String],
        voice: Option<&str>,
        target_lang: &LangCode,
    ) -> KokoroSynthResult {
        self.synthesize_clauses_with_hook(clauses, voice, target_lang, |_| {})
    }

    pub fn synthesize_clauses_with_hook<F>(
        &self,
        clauses: &[String],
        voice: Option<&str>,
        target_lang: &LangCode,
        mut on_chunk: F,
    ) -> KokoroSynthResult
    where
        F: FnMut(usize),
    {
        let voice_used = match voice {
            Some(v) if !v.trim().is_empty() => v.trim().to_string(),
            _ => {
                if resolve_voice_lang(&self.cfg.default_voice)
                    .map(|l| l == target_lang.as_str())
                    .unwrap_or(false)
                {
                    self.cfg.default_voice.clone()
                } else if target_lang.as_str().is_empty() {
                    self.cfg.default_voice.clone()
                } else {
                    default_voice_for_lang(target_lang).to_string()
                }
            }
        };
        let voice_lang = resolve_voice_lang(&voice_used)
            .unwrap_or("en")
            .to_string();

        let speed = self
            .cfg
            .speed
            .clamp(defaults::kokoro::MIN_SPEED, defaults::kokoro::MAX_SPEED);
        let base_freq = defaults::kokoro::BASE_FREQ_HZ
            + (voice_used.len() as f32 * defaults::kokoro::VOICE_FREQ_STEP_HZ)
                % defaults::kokoro::VOICE_FREQ_SPAN_HZ;

        let mut all_samples = Vec::new();
        let mut phoneme_chunks = Vec::new();
        let mut cancelled_mid_stream = false;
        let mut emitted_idx = 0usize;

        'outer: for clause in clauses {
            if self.is_cancelled() {
                cancelled_mid_stream = true;
                break 'outer;
            }
            let cleaned = text_to_phonemes(clause);
            let chunks = split_phoneme_chunks(&cleaned, self.cfg.max_phoneme_length);
            for chunk in chunks {
                if self.is_cancelled() {
                    cancelled_mid_stream = true;
                    break 'outer;
                }
                let phoneme_count = chunk.chars().count().max(1) as u32;
                let raw_ms = ((phoneme_count * defaults::kokoro::MS_PER_PHONEME) as f32 / speed)
                    .round() as u32;
                let dur_ms =
                    raw_ms.clamp(defaults::kokoro::MIN_CHUNK_MS, defaults::kokoro::MAX_CHUNK_MS);
                let freq =
                    base_freq + (emitted_idx as f32) * defaults::kokoro::CHUNK_FREQ_STEP_HZ;
                let tone = synth_tone_24k(freq, dur_ms, defaults::kokoro::SYNTH_AMPLITUDE);
                all_samples.extend_from_slice(tone.samples());
                phoneme_chunks.push(chunk);
                on_chunk(emitted_idx);
                emitted_idx += 1;
            }
        }

        KokoroSynthResult {
            audio_24k: MonoF32At24k::new(all_samples),
            voice_used,
            voice_lang,
            phoneme_chunks,
            cancelled_mid_stream,
        }
    }
}
