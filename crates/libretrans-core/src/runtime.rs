use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::defaults;
use crate::pipeline::{
    PipelineError, PipelineMetrics, StackKind, ThermalStatus, TranslationRequest, TurnOutput,
};
use crate::state::SessionState;
use crate::types::{DurationMs, ItemId, Millis, MonoF32At16k, MonoF32At24k, ResponseId};

static TURN_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn real_inference_enabled() -> bool {
    defaults::env_flag_enabled(defaults::env::LIBRETRANS_REAL_INFERENCE)
}

pub fn worker_dir() -> PathBuf {
    if let Ok(p) = std::env::var(defaults::env::LIBRETRANS_WORKER_DIR) {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from("workers")
}

pub fn work_dir() -> PathBuf {
    if let Ok(p) = std::env::var(defaults::env::LIBRETRANS_WORK_DIR) {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    std::env::temp_dir().join("libretrans-run")
}

pub fn write_wav_16k(path: &Path, audio: &MonoF32At16k) -> Result<(), PipelineError> {
    write_wav_pcm16(path, audio.samples(), MonoF32At16k::SAMPLE_RATE)
}

pub fn write_wav_24k(path: &Path, audio: &MonoF32At24k) -> Result<(), PipelineError> {
    write_wav_pcm16(path, audio.samples(), MonoF32At24k::SAMPLE_RATE)
}

pub fn write_wav_pcm16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), PipelineError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| PipelineError::RuntimeUnavailable(format!("mkdir {}: {e}", parent.display())))?;
    }
    let pcm_bytes = (samples.len() * 2) as u32;
    let chunk_size = 36u32.saturating_add(pcm_bytes);
    let byte_rate = sample_rate * 2;
    let mut buf = Vec::with_capacity(44 + pcm_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&chunk_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&pcm_bytes.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, &buf)
        .map_err(|e| PipelineError::RuntimeUnavailable(format!("write wav {}: {e}", path.display())))
}

pub fn read_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32), PipelineError> {
    let bytes = fs::read(path)
        .map_err(|e| PipelineError::RuntimeUnavailable(format!("read wav {}: {e}", path.display())))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(PipelineError::RuntimeUnavailable(format!(
            "invalid WAV header in {}",
            path.display()
        )));
    }
    let mut pos = 12usize;
    let mut audio_format = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 24_000u32;
    let mut bits_per_sample = 16u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(size).min(bytes.len());
        if id == b"fmt " && payload_end - payload_start >= 16 {
            let f = &bytes[payload_start..payload_end];
            audio_format = u16::from_le_bytes([f[0], f[1]]);
            channels = u16::from_le_bytes([f[2], f[3]]).max(1);
            sample_rate = u32::from_le_bytes([f[4], f[5], f[6], f[7]]).max(8_000);
            bits_per_sample = u16::from_le_bytes([f[14], f[15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[payload_start..payload_end]);
            break;
        }
        let step = size + (size & 1);
        pos = payload_start.saturating_add(step);
    }

    let raw = data_slice.ok_or_else(|| {
        PipelineError::RuntimeUnavailable(format!("WAV missing data chunk: {}", path.display()))
    })?;

    let ch = channels as usize;
    let mut mono = Vec::new();
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            mono.reserve(raw.len() / frame_bytes);
            for frame in raw.chunks_exact(frame_bytes) {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]) as f32 / 32_768.0;
                    sum += s;
                }
                mono.push((sum / ch as f32).clamp(-1.0, 1.0));
            }
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            mono.reserve(raw.len() / frame_bytes);
            for frame in raw.chunks_exact(frame_bytes) {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let b = &frame[c * 4..c * 4 + 4];
                    let s = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    sum += s;
                }
                mono.push((sum / ch as f32).clamp(-1.0, 1.0));
            }
        }
        _ => {
            return Err(PipelineError::RuntimeUnavailable(format!(
                "unsupported WAV format={audio_format} bits={bits_per_sample}"
            )));
        }
    }
    Ok((mono, sample_rate))
}

pub fn resample_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == dst_sr {
        return samples.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = samples.len() - 1;
    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let idx = (src_pos.floor() as usize).min(last);
        let frac = (src_pos - idx as f64) as f32;
        let next = (idx + 1).min(last);
        out.push(samples[idx] + (samples[next] - samples[idx]) * frac);
    }
    out
}

pub fn read_wav_as_16k(path: &Path) -> Result<MonoF32At16k, PipelineError> {
    let (samples, sr) = read_wav_mono_f32(path)?;
    Ok(MonoF32At16k::new(resample_linear(
        &samples,
        sr,
        MonoF32At16k::SAMPLE_RATE,
    )))
}

pub fn read_wav_as_24k(path: &Path) -> Result<MonoF32At24k, PipelineError> {
    let (samples, sr) = read_wav_mono_f32(path)?;
    Ok(MonoF32At24k::new(resample_linear(
        &samples,
        sr,
        MonoF32At24k::SAMPLE_RATE,
    )))
}

#[derive(Clone, Debug)]
pub struct RealTurnRequest<'a> {
    pub audio_16k: &'a MonoF32At16k,
    pub source_lang: &'a str,
    pub target_lang: &'a str,
    pub voice: Option<&'a str>,
    pub thermal: ThermalStatus,
    pub extra_kv: &'a [(&'a str, &'a str)],
}

#[derive(Clone, Debug)]
pub struct RealTurnResponse {
    pub source_transcript: String,
    pub translated_text: String,
    pub clauses: Vec<String>,
    pub audio_24k: MonoF32At24k,
    pub eou_probability: f32,
    pub committed_delay_ms: u64,
    pub metrics: PipelineMetrics,
    pub bailed_backchannel: bool,
}

pub struct RealWorkerClient {
    stack: StackKind,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
}

impl RealWorkerClient {
    pub fn new(stack: StackKind) -> Self {
        Self {
            stack,
            child: None,
            stdin: None,
            stdout: None,
        }
    }

    fn ensure_spawned(&mut self) -> Result<(), PipelineError> {
        if self.child.is_some() {
            return Ok(());
        }
        let runner = worker_dir().join("run_worker.sh");
        if !runner.exists() {
            return Err(PipelineError::RuntimeUnavailable(format!(
                "worker launcher missing: {}",
                runner.display()
            )));
        }
        let mut child = Command::new("bash")
            .arg(&runner)
            .arg(self.stack.id())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| {
                PipelineError::RuntimeUnavailable(format!(
                    "spawn worker {} failed: {e}",
                    self.stack.id()
                ))
            })?;
        let stdin = child.stdin.take().ok_or_else(|| {
            PipelineError::RuntimeUnavailable("worker stdin unavailable".to_string())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            PipelineError::RuntimeUnavailable("worker stdout unavailable".to_string())
        })?;
        self.child = Some(child);
        self.stdin = Some(stdin);
        self.stdout = Some(BufReader::new(stdout));
        Ok(())
    }

    pub fn run_turn(&mut self, req: &RealTurnRequest<'_>) -> Result<RealTurnResponse, PipelineError> {
        self.ensure_spawned()?;
        let seq = TURN_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = work_dir();
        let in_wav = dir.join(format!("{}_in_{seq}.wav", self.stack.id()));
        let out_wav = dir.join(format!("{}_out_{seq}.wav", self.stack.id()));
        write_wav_16k(&in_wav, req.audio_16k)?;

        let thermal_str = match req.thermal {
            ThermalStatus::Nominal => "nominal",
            ThermalStatus::Fair => "fair",
            ThermalStatus::Serious => "serious",
            ThermalStatus::Critical => "critical",
        };
        let mut line = String::with_capacity(256);
        line.push_str("{\"op\":\"turn\",\"audio_wav\":\"");
        line.push_str(&json_escape(&in_wav.to_string_lossy()));
        line.push_str("\",\"out_wav\":\"");
        line.push_str(&json_escape(&out_wav.to_string_lossy()));
        line.push_str("\",\"src\":\"");
        line.push_str(&json_escape(req.source_lang));
        line.push_str("\",\"tgt\":\"");
        line.push_str(&json_escape(req.target_lang));
        line.push_str("\",\"thermal\":\"");
        line.push_str(thermal_str);
        line.push('"');
        if let Some(v) = req.voice {
            line.push_str(",\"voice\":\"");
            line.push_str(&json_escape(v));
            line.push('"');
        }
        for &(k, v) in req.extra_kv {
            line.push_str(",\"");
            line.push_str(&json_escape(k));
            line.push_str("\":\"");
            line.push_str(&json_escape(v));
            line.push('"');
        }
        line.push_str("}\n");

        let reply = self.exchange(&line)?;
        if !json_get_bool(&reply, "ok").unwrap_or(false) {
            let err = json_get_string(&reply, "error")
                .unwrap_or_else(|| format!("worker {} returned error: {reply}", self.stack.id()));
            return Err(PipelineError::RuntimeUnavailable(err));
        }

        let bailed = json_get_bool(&reply, "bailed_backchannel").unwrap_or(false);
        let audio_24k = if bailed {
            MonoF32At24k::default()
        } else {
            let wav_path = json_get_string(&reply, "audio_wav")
                .map(PathBuf::from)
                .unwrap_or(out_wav);
            if wav_path.exists() {
                read_wav_as_24k(&wav_path)?
            } else {
                MonoF32At24k::default()
            }
        };

        let source_transcript = json_get_string(&reply, "source_transcript").unwrap_or_default();
        let translated_text = json_get_string(&reply, "translated_text").unwrap_or_default();
        let clauses = json_get_string_array(&reply, "clauses").unwrap_or_else(|| {
            if translated_text.is_empty() {
                Vec::new()
            } else {
                vec![translated_text.clone()]
            }
        });

        Ok(RealTurnResponse {
            source_transcript,
            translated_text,
            clauses,
            audio_24k,
            eou_probability: json_get_f64(&reply, "eou_prob").unwrap_or(0.9) as f32,
            committed_delay_ms: json_get_f64(&reply, "committed_delay_ms").unwrap_or(500.0) as u64,
            metrics: PipelineMetrics {
                vad_ms: json_get_f64(&reply, "vad_ms").unwrap_or(0.0) as u32,
                stt_ms: json_get_f64(&reply, "stt_ms").unwrap_or(0.0) as u32,
                eou_ms: json_get_f64(&reply, "eou_ms").unwrap_or(0.0) as u32,
                translation_ms: json_get_f64(&reply, "translation_ms").unwrap_or(0.0) as u32,
                tts_first_chunk_ms: json_get_f64(&reply, "tts_first_chunk_ms").unwrap_or(0.0) as u32,
                first_audio_ms: json_get_f64(&reply, "first_audio_ms").unwrap_or(0.0) as u32,
                total_ms: json_get_f64(&reply, "total_ms").unwrap_or(0.0) as u32,
                peak_ram_mb: json_get_f64(&reply, "peak_ram_mb").unwrap_or(0.0) as u32,
                thermal_throttled: json_get_bool(&reply, "thermal_throttled")
                    .unwrap_or(req.thermal >= ThermalStatus::Serious),
            },
            bailed_backchannel: bailed,
        })
    }

    pub fn enroll_voice(&mut self, name: &str, reference_16k: &MonoF32At16k) -> Result<(), PipelineError> {
        self.ensure_spawned()?;
        let seq = TURN_SEQ.fetch_add(1, Ordering::Relaxed);
        let ref_wav = work_dir().join(format!("{}_ref_{seq}.wav", self.stack.id()));
        write_wav_16k(&ref_wav, reference_16k)?;
        let line = format!(
            "{{\"op\":\"enroll\",\"name\":\"{}\",\"audio_wav\":\"{}\"}}\n",
            json_escape(name),
            json_escape(&ref_wav.to_string_lossy())
        );
        let reply = self.exchange(&line)?;
        if !json_get_bool(&reply, "ok").unwrap_or(false) {
            let err = json_get_string(&reply, "error").unwrap_or_else(|| reply.clone());
            return Err(PipelineError::RuntimeUnavailable(err));
        }
        Ok(())
    }

    pub fn notify_op(&mut self, op: &str) {
        if self.child.is_none() {
            return;
        }
        let line = format!("{{\"op\":\"{}\"}}\n", json_escape(op));
        let _ = self.exchange(&line);
    }

    fn exchange(&mut self, line: &str) -> Result<String, PipelineError> {
        let stdin = self.stdin.as_mut().ok_or_else(|| {
            PipelineError::RuntimeUnavailable("worker stdin closed".to_string())
        })?;
        stdin
            .write_all(line.as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| PipelineError::RuntimeUnavailable(format!("worker write failed: {e}")))?;

        let stdout = self.stdout.as_mut().ok_or_else(|| {
            PipelineError::RuntimeUnavailable("worker stdout closed".to_string())
        })?;
        let mut resp = String::new();
        let n = stdout
            .read_line(&mut resp)
            .map_err(|e| PipelineError::RuntimeUnavailable(format!("worker read failed: {e}")))?;
        if n == 0 {
            self.shutdown();
            return Err(PipelineError::RuntimeUnavailable(format!(
                "worker {} exited unexpectedly (EOF)",
                self.stack.id()
            )));
        }
        Ok(resp.trim().to_string())
    }

    pub fn shutdown(&mut self) {
        self.stdin.take();
        self.stdout.take();
        if let Some(mut c) = self.child.take() {
            let _ = c.wait();
        }
    }
}

impl Drop for RealWorkerClient {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub fn dispatch_real_turn(
    worker: &mut RealWorkerClient,
    stack: StackKind,
    state: &mut SessionState,
    turn_counter: &mut u64,
    req: &TranslationRequest,
    extra_kv: &[(&str, &str)],
) -> Result<TurnOutput, PipelineError> {
    let dur_ms = req.audio.duration_ms().raw();
    if dur_ms < defaults::vad::MIN_SPEECH_MS {
        return Err(PipelineError::AudioTooShort {
            ms: dur_ms,
            min_ms: defaults::vad::MIN_SPEECH_MS,
        });
    }
    *turn_counter += 1;
    let item_id = ItemId::new(format!("item_{}", *turn_counter));
    let resp_id = ResponseId::new(format!("resp_{}", *turn_counter));
    let _ = state.on_vad_speech_started(item_id.clone(), Millis::zero());
    let _ = state.on_vad_speech_stopped(item_id.clone(), Millis(dur_ms));
    let negotiated_bt = req
        .bt_policy
        .negotiate(req.peer_supports_le_audio, req.has_nearby_peer);

    let real_req = RealTurnRequest {
        audio_16k: &req.audio,
        source_lang: req.source_lang.as_str(),
        target_lang: req.target_lang.as_str(),
        voice: req.voice.as_deref(),
        thermal: req.thermal,
        extra_kv,
    };
    let resp = worker.run_turn(&real_req)?;

    if resp.bailed_backchannel {
        let _ = state.resp_retire();
    } else {
        let _ = state.resp_promote_or_create(resp_id, item_id);
        let played = state
            .resp_advance_streaming()
            .map_err(|_| PipelineError::BargeInInterrupted)?;
        played.store(resp.audio_24k.duration_ms().raw(), Ordering::Release);
        let _ = state.resp_retire();
    }

    Ok(TurnOutput {
        stack,
        source_transcript: resp.source_transcript,
        translated_text: resp.translated_text,
        emitted_clauses: resp.clauses,
        audio_24k: resp.audio_24k,
        eou_probability: resp.eou_probability,
        committed_delay_ms: DurationMs(resp.committed_delay_ms),
        negotiated_bt,
        metrics: resp.metrics,
        bailed_backchannel: resp.bailed_backchannel,
    })
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn find_key_value_start(json: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{key}\"");
    let bytes = json.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            if json[i..].starts_with(&needle) {
                let mut j = i + needle.len();
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b':' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    return Some(j);
                }
            }
            in_str = true;
        }
        i += 1;
    }
    None
}

fn parse_json_string_at(json: &str, start: usize) -> Option<(String, usize)> {
    let rest = json.get(start..)?;
    if !rest.starts_with('"') {
        return None;
    }
    let mut chars = rest[1..].char_indices();
    let mut out = String::new();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Some((out, start + 1 + idx + 1)),
            '\\' => {
                let (_, esc) = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            hex.push(chars.next()?.1);
                        }
                        if let Ok(code) = u32::from_str_radix(&hex, 16) {
                            if let Some(c) = char::from_u32(code) {
                                out.push(c);
                            }
                        }
                    }
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    None
}

pub fn json_get_string(json: &str, key: &str) -> Option<String> {
    let start = find_key_value_start(json, key)?;
    parse_json_string_at(json, start).map(|(s, _)| s)
}

pub fn json_get_bool(json: &str, key: &str) -> Option<bool> {
    let start = find_key_value_start(json, key)?;
    let rest = json.get(start..)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

pub fn json_get_f64(json: &str, key: &str) -> Option<f64> {
    let start = find_key_value_start(json, key)?;
    let rest = json.get(start..)?;
    let end = rest
        .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

pub fn json_get_string_array(json: &str, key: &str) -> Option<Vec<String>> {
    let start = find_key_value_start(json, key)?;
    let bytes = json.as_bytes();
    if bytes.get(start) != Some(&b'[') {
        return None;
    }
    let mut pos = start + 1;
    let mut items = Vec::new();
    while pos < bytes.len() {
        while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',') {
            pos += 1;
        }
        if bytes.get(pos) == Some(&b']') {
            return Some(items);
        }
        let (s, next_pos) = parse_json_string_at(json, pos)?;
        items.push(s);
        pos = next_pos;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::synth_tone_24k;

    #[test]
    fn wav_roundtrip_and_resample() {
        let dir = std::env::temp_dir().join("libretrans-wav-unit");
        let p = dir.join("tone24.wav");
        let orig = synth_tone_24k(440.0, 100, 0.5);
        write_wav_24k(&p, &orig).unwrap();
        let back = read_wav_as_24k(&p).unwrap();
        assert_eq!(back.len(), orig.len());
        let max_err = orig
            .samples()
            .iter()
            .zip(back.samples().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 0.001, "max_err={max_err}");
        let resampled = read_wav_as_16k(&p).unwrap();
        assert_eq!(resampled.duration_ms().raw(), 100);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_helpers_parse_fields_and_arrays() {
        let sample = r#"{"ok":true,"source_transcript":"Bonjour \"monde\"","translated_text":"Hello world","clauses":["Hello","world"],"eou_prob":0.92,"total_ms":415}"#;
        assert_eq!(json_get_bool(sample, "ok"), Some(true));
        assert_eq!(
            json_get_string(sample, "source_transcript").as_deref(),
            Some("Bonjour \"monde\"")
        );
        assert_eq!(
            json_get_string_array(sample, "clauses"),
            Some(vec!["Hello".to_string(), "world".to_string()])
        );
        assert!((json_get_f64(sample, "eou_prob").unwrap() - 0.92).abs() < 1e-6);
        assert_eq!(json_get_f64(sample, "total_ms"), Some(415.0));
    }
}
