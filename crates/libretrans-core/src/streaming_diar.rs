pub const MAX_LOCAL_SPK: usize = 10;
pub const DIAR_SAMPLE_RATE: u32 = 16_000;
const MAX_MEDIAN_WINDOW: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamingDiarPreset {
    SortformerV21Hop480,
    SortformerV21Hop960,
    LsEendDih3,
    ReverbPowerset,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamingDiarConfig {
    pub num_speakers: usize,
    pub frame_shift_samples: u64,
    pub theta_on: f32,
    pub theta_off: f32,
    pub ema_alpha: f32,
    pub median_window: usize,
    pub min_duration_on_ms: u32,
    pub min_duration_off_ms: u32,
    pub switch_margin: f32,
    pub overlap_threshold: f32,
    pub min_overlap_ms: u32,
}

impl StreamingDiarConfig {
    pub fn from_preset(preset: StreamingDiarPreset) -> Self {
        match preset {
            StreamingDiarPreset::SortformerV21Hop480 => Self {
                num_speakers: 4,
                frame_shift_samples: 1_280,
                theta_on: 0.688,
                theta_off: 0.478,
                ema_alpha: 0.75,
                median_window: 1,
                min_duration_on_ms: 160,
                min_duration_off_ms: 160,
                switch_margin: 0.198,
                overlap_threshold: 0.639,
                min_overlap_ms: 320,
            },
            StreamingDiarPreset::SortformerV21Hop960 => Self {
                num_speakers: 4,
                frame_shift_samples: 1_280,
                theta_on: 0.713,
                theta_off: 0.403,
                ema_alpha: 1.0,
                median_window: 1,
                min_duration_on_ms: 160,
                min_duration_off_ms: 160,
                switch_margin: 0.226,
                overlap_threshold: 0.597,
                min_overlap_ms: 320,
            },
            StreamingDiarPreset::LsEendDih3 => Self {
                num_speakers: 10,
                frame_shift_samples: 1_600,
                theta_on: 0.609,
                theta_off: 0.535,
                ema_alpha: 0.65,
                median_window: 1,
                min_duration_on_ms: 160,
                min_duration_off_ms: 160,
                switch_margin: 0.244,
                overlap_threshold: 0.599,
                min_overlap_ms: 240,
            },
            StreamingDiarPreset::ReverbPowerset => Self {
                num_speakers: 3,
                frame_shift_samples: 270,
                theta_on: 0.473,
                theta_off: 0.369,
                ema_alpha: 1.0,
                median_window: 1,
                min_duration_on_ms: 160,
                min_duration_off_ms: 80,
                switch_margin: 0.220,
                overlap_threshold: 0.423,
                min_overlap_ms: 240,
            },
        }
    }

    pub fn sanitized(mut self) -> Self {
        self.num_speakers = self.num_speakers.clamp(1, MAX_LOCAL_SPK);
        self.frame_shift_samples = self.frame_shift_samples.max(1);
        self.theta_on = if self.theta_on.is_finite() {
            self.theta_on.clamp(0.10, 0.98)
        } else {
            0.50
        };
        self.theta_off = if self.theta_off.is_finite() {
            self.theta_off.clamp(0.05, self.theta_on)
        } else {
            0.35_f32.min(self.theta_on)
        };
        self.ema_alpha = if self.ema_alpha.is_finite() {
            self.ema_alpha.clamp(0.05, 1.0)
        } else {
            0.35
        };
        self.median_window = self.median_window.clamp(1, MAX_MEDIAN_WINDOW);
        self.switch_margin = if self.switch_margin.is_finite() {
            self.switch_margin.clamp(0.0, 0.90)
        } else {
            0.15
        };
        self.overlap_threshold = if self.overlap_threshold.is_finite() {
            self.overlap_threshold.clamp(0.10, 0.98)
        } else {
            0.50
        };
        self
    }

    fn ms_to_frames(&self, ms: u32) -> u32 {
        let samples = (ms as u64).saturating_mul(DIAR_SAMPLE_RATE as u64) / 1_000;
        let shift = self.frame_shift_samples.max(1);
        let rounded = samples.saturating_add(shift / 2) / shift;
        rounded.clamp(1, u32::MAX as u64) as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeakerSwitchEvent {
    pub boundary_sample: u64,
    pub emit_sample: u64,
    pub prev_local_speaker: usize,
    pub next_local_speaker: usize,
    pub prev_turn_start_sample: u64,
    pub prev_turn_end_sample: u64,
    pub clean_core_start_sample: u64,
    pub clean_core_end_sample: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlapSpan {
    pub start_sample: u64,
    pub end_sample: u64,
    pub speaker_mask: u16,
    pub max_active_speakers: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameDiarUpdate {
    pub frame_index: u64,
    pub active_mask: u16,
    pub active_count: u8,
    pub dominant_speaker: Option<usize>,
    pub in_overlap: bool,
    pub emitted_switch: Option<SpeakerSwitchEvent>,
    pub closed_overlap: Option<OverlapSpan>,
}

#[derive(Clone, Debug)]
pub struct StreamingDiarizerState {
    config: StreamingDiarConfig,
    min_on_frames: u32,
    min_off_frames: u32,
    min_overlap_frames: u32,
    frame_index: u64,
    history: [[f32; MAX_LOCAL_SPK]; MAX_MEDIAN_WINDOW],
    smoothed: [f32; MAX_LOCAL_SPK],
    active: [bool; MAX_LOCAL_SPK],
    on_streak: [u32; MAX_LOCAL_SPK],
    off_streak: [u32; MAX_LOCAL_SPK],
    last_strong_frame: [Option<u64>; MAX_LOCAL_SPK],
    onset_frame: [Option<u64>; MAX_LOCAL_SPK],
    turn_start_frame: [Option<u64>; MAX_LOCAL_SPK],
    clean_cur_start: [Option<u64>; MAX_LOCAL_SPK],
    clean_best_start: [Option<u64>; MAX_LOCAL_SPK],
    clean_best_end: [Option<u64>; MAX_LOCAL_SPK],
    dominant_speaker: Option<usize>,
    last_switch_frame: Option<u64>,
    ov_start_frame: Option<u64>,
    ov_streak: u32,
    ov_mask_accum: u16,
    ov_max_speakers: u8,
}

impl StreamingDiarizerState {
    pub fn new(config: StreamingDiarConfig) -> Self {
        let cfg = config.sanitized();
        let min_on_frames = cfg.ms_to_frames(cfg.min_duration_on_ms);
        let min_off_frames = cfg.ms_to_frames(cfg.min_duration_off_ms);
        let min_overlap_frames = cfg.ms_to_frames(cfg.min_overlap_ms);
        Self {
            config: cfg,
            min_on_frames,
            min_off_frames,
            min_overlap_frames,
            frame_index: 0,
            history: [[0.0; MAX_LOCAL_SPK]; MAX_MEDIAN_WINDOW],
            smoothed: [0.0; MAX_LOCAL_SPK],
            active: [false; MAX_LOCAL_SPK],
            on_streak: [0; MAX_LOCAL_SPK],
            off_streak: [0; MAX_LOCAL_SPK],
            last_strong_frame: [None; MAX_LOCAL_SPK],
            onset_frame: [None; MAX_LOCAL_SPK],
            turn_start_frame: [None; MAX_LOCAL_SPK],
            clean_cur_start: [None; MAX_LOCAL_SPK],
            clean_best_start: [None; MAX_LOCAL_SPK],
            clean_best_end: [None; MAX_LOCAL_SPK],
            dominant_speaker: None,
            last_switch_frame: None,
            ov_start_frame: None,
            ov_streak: 0,
            ov_mask_accum: 0,
            ov_max_speakers: 0,
        }
    }

    pub fn from_preset(preset: StreamingDiarPreset) -> Self {
        Self::new(StreamingDiarConfig::from_preset(preset))
    }

    pub fn config(&self) -> StreamingDiarConfig {
        self.config
    }

    pub fn reset(&mut self) {
        self.frame_index = 0;
        self.history = [[0.0; MAX_LOCAL_SPK]; MAX_MEDIAN_WINDOW];
        self.smoothed = [0.0; MAX_LOCAL_SPK];
        self.active = [false; MAX_LOCAL_SPK];
        self.on_streak = [0; MAX_LOCAL_SPK];
        self.off_streak = [0; MAX_LOCAL_SPK];
        self.last_strong_frame = [None; MAX_LOCAL_SPK];
        self.onset_frame = [None; MAX_LOCAL_SPK];
        self.turn_start_frame = [None; MAX_LOCAL_SPK];
        self.clean_cur_start = [None; MAX_LOCAL_SPK];
        self.clean_best_start = [None; MAX_LOCAL_SPK];
        self.clean_best_end = [None; MAX_LOCAL_SPK];
        self.dominant_speaker = None;
        self.last_switch_frame = None;
        self.ov_start_frame = None;
        self.ov_streak = 0;
        self.ov_mask_accum = 0;
        self.ov_max_speakers = 0;
    }

    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    pub fn smoothed_posteriors(&self) -> &[f32] {
        &self.smoothed[..self.config.num_speakers]
    }

    pub fn dominant_speaker(&self) -> Option<usize> {
        self.dominant_speaker
    }

    pub fn active_speaker_count(&self) -> u8 {
        self.active[..self.config.num_speakers]
            .iter()
            .filter(|&&a| a)
            .count() as u8
    }

    pub fn active_overlap(&self) -> Option<OverlapSpan> {
        let start_f = self.ov_start_frame?;
        if self.ov_streak >= self.min_overlap_frames {
            Some(OverlapSpan {
                start_sample: start_f.saturating_mul(self.config.frame_shift_samples),
                end_sample: self
                    .frame_index
                    .saturating_mul(self.config.frame_shift_samples),
                speaker_mask: self.ov_mask_accum,
                max_active_speakers: self.ov_max_speakers,
            })
        } else {
            None
        }
    }

    pub fn clean_core_span_for(&self, spk: usize) -> Option<(u64, u64)> {
        if spk >= self.config.num_speakers {
            return None;
        }
        let mut best_start = self.clean_best_start[spk];
        let mut best_end = self.clean_best_end[spk];
        if let Some(cur_st) = self.clean_cur_start[spk] {
            let cur_ed = self.frame_index;
            let cur_len = cur_ed.saturating_sub(cur_st);
            let best_len = match (best_start, best_end) {
                (Some(bs), Some(be)) => be.saturating_sub(bs),
                _ => 0,
            };
            if cur_len > best_len {
                best_start = Some(cur_st);
                best_end = Some(cur_ed);
            }
        }
        match (best_start, best_end) {
            (Some(st), Some(ed)) if ed > st => Some((
                st.saturating_mul(self.config.frame_shift_samples),
                ed.saturating_mul(self.config.frame_shift_samples),
            )),
            _ => None,
        }
    }

    fn reset_clean_span(&mut self, spk: usize) {
        self.clean_cur_start[spk] = None;
        self.clean_best_start[spk] = None;
        self.clean_best_end[spk] = None;
    }

    fn close_clean_span_if_open(&mut self, spk: usize, end_frame: u64) {
        if let Some(cur_st) = self.clean_cur_start[spk].take() {
            let cur_len = end_frame.saturating_sub(cur_st);
            let best_len = match (self.clean_best_start[spk], self.clean_best_end[spk]) {
                (Some(bs), Some(be)) => be.saturating_sub(bs),
                _ => 0,
            };
            if cur_len > best_len {
                self.clean_best_start[spk] = Some(cur_st);
                self.clean_best_end[spk] = Some(end_frame);
            }
        }
    }

    fn median_of_window(vals: &mut [f32]) -> f32 {
        vals.sort_by(|a, b| a.total_cmp(b));
        let n = vals.len();
        if n % 2 == 1 {
            vals[n / 2]
        } else {
            0.5 * (vals[n / 2 - 1] + vals[n / 2])
        }
    }

    pub fn push_frame(&mut self, posteriors: &[f32]) -> FrameDiarUpdate {
        let t = self.frame_index;
        let n_spk = self.config.num_speakers;
        let med_w = self.config.median_window;
        let slot = (t as usize) % med_w;

        for s in 0..n_spk {
            let raw = posteriors.get(s).copied().unwrap_or(0.0);
            let clamped = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.history[slot][s] = clamped;
        }

        let valid_w = ((t + 1) as usize).min(med_w);
        let mut scratch = [0.0_f32; MAX_MEDIAN_WINDOW];
        for s in 0..n_spk {
            let med = if med_w == 1 || valid_w == 1 {
                self.history[slot][s]
            } else {
                for k in 0..valid_w {
                    scratch[k] = self.history[k][s];
                }
                Self::median_of_window(&mut scratch[..valid_w])
            };
            if t == 0 {
                self.smoothed[s] = med;
            } else {
                self.smoothed[s] =
                    self.config.ema_alpha * med + (1.0 - self.config.ema_alpha) * self.smoothed[s];
            }
        }

        let mut active_mask: u16 = 0;
        let mut active_count: u8 = 0;
        let mut best_active_spk: Option<usize> = None;
        let mut best_active_prob = -1.0_f32;

        for s in 0..n_spk {
            let val = self.smoothed[s];
            if val >= self.config.theta_on {
                self.last_strong_frame[s] = Some(t);
            }
            if !self.active[s] {
                if val >= self.config.theta_on {
                    self.on_streak[s] = self.on_streak[s].saturating_add(1);
                    if self.on_streak[s] >= self.min_on_frames {
                        self.active[s] = true;
                        let onset = t.saturating_sub((self.min_on_frames - 1) as u64);
                        self.onset_frame[s] = Some(onset);
                        if self.turn_start_frame[s].is_none() {
                            self.turn_start_frame[s] = Some(onset);
                        }
                        self.off_streak[s] = 0;
                    }
                } else {
                    self.on_streak[s] = 0;
                }
            } else if val <= self.config.theta_off {
                self.off_streak[s] = self.off_streak[s].saturating_add(1);
                if self.off_streak[s] >= self.min_off_frames {
                    self.active[s] = false;
                    self.on_streak[s] = 0;
                }
            } else {
                self.off_streak[s] = 0;
            }

            if self.active[s] {
                active_mask |= 1u16 << s;
                active_count = active_count.saturating_add(1);
                if val > best_active_prob {
                    best_active_prob = val;
                    best_active_spk = Some(s);
                }
            }
        }

        let mut ov_now_mask: u16 = 0;
        let mut ov_now_count: u8 = 0;
        for s in 0..n_spk {
            if self.smoothed[s] >= self.config.overlap_threshold {
                ov_now_mask |= 1u16 << s;
                ov_now_count = ov_now_count.saturating_add(1);
            }
        }

        for s in 0..n_spk {
            let is_clean_solo = self.active[s] && active_count == 1 && ov_now_count < 2;
            if is_clean_solo {
                if self.clean_cur_start[s].is_none() {
                    self.clean_cur_start[s] = Some(t);
                }
            } else {
                self.close_clean_span_if_open(s, t);
            }
        }

        let mut closed_overlap: Option<OverlapSpan> = None;
        let in_overlap: bool;
        if ov_now_count >= 2 {
            if self.ov_start_frame.is_none() {
                self.ov_start_frame = Some(t);
                self.ov_mask_accum = ov_now_mask;
                self.ov_max_speakers = ov_now_count;
            } else {
                self.ov_mask_accum |= ov_now_mask;
                if ov_now_count > self.ov_max_speakers {
                    self.ov_max_speakers = ov_now_count;
                }
            }
            self.ov_streak = self.ov_streak.saturating_add(1);
            in_overlap = self.ov_streak >= self.min_overlap_frames;
        } else {
            if let Some(st_f) = self.ov_start_frame.take() {
                if self.ov_streak >= self.min_overlap_frames {
                    closed_overlap = Some(OverlapSpan {
                        start_sample: st_f.saturating_mul(self.config.frame_shift_samples),
                        end_sample: t.saturating_mul(self.config.frame_shift_samples),
                        speaker_mask: self.ov_mask_accum,
                        max_active_speakers: self.ov_max_speakers,
                    });
                }
            }
            self.ov_streak = 0;
            self.ov_mask_accum = 0;
            self.ov_max_speakers = 0;
            in_overlap = false;
        }

        let mut emitted_switch: Option<SpeakerSwitchEvent> = None;
        if let Some(best_s) = best_active_spk {
            match self.dominant_speaker {
                None => {
                    self.dominant_speaker = Some(best_s);
                    if self.turn_start_frame[best_s].is_none() {
                        self.turn_start_frame[best_s] = self.onset_frame[best_s].or(Some(t));
                    }
                }
                Some(prev_s) if prev_s != best_s => {
                    let prev_inactive = !self.active[prev_s];
                    let overtook =
                        (self.smoothed[best_s] - self.smoothed[prev_s]) >= self.config.switch_margin;
                    let min_cooldown = (self.min_on_frames as u64).max(2);
                    let cooldown_ok = self
                        .last_switch_frame
                        .map(|lf| t.saturating_sub(lf) >= min_cooldown)
                        .unwrap_or(true);
                    if (prev_inactive || overtook) && cooldown_ok {
                        let prev_end_f = self.last_strong_frame[prev_s].unwrap_or(t);
                        let new_st_f = self.onset_frame[best_s]
                            .unwrap_or_else(|| t.saturating_sub((self.min_on_frames - 1) as u64));
                        let boundary_sample = if prev_end_f <= new_st_f {
                            let sum_samples = prev_end_f
                                .saturating_add(new_st_f)
                                .saturating_mul(self.config.frame_shift_samples);
                            sum_samples / 2
                        } else {
                            new_st_f.saturating_mul(self.config.frame_shift_samples)
                        };
                        let prev_turn_start_sample = self.turn_start_frame[prev_s]
                            .unwrap_or(0)
                            .saturating_mul(self.config.frame_shift_samples);
                        let prev_turn_end_sample = boundary_sample.max(prev_turn_start_sample);

                        self.close_clean_span_if_open(prev_s, t);
                        let (clean_core_start_sample, clean_core_end_sample) = self
                            .clean_core_span_for(prev_s)
                            .unwrap_or((prev_turn_start_sample, prev_turn_end_sample));

                        emitted_switch = Some(SpeakerSwitchEvent {
                            boundary_sample,
                            emit_sample: (t + 1).saturating_mul(self.config.frame_shift_samples),
                            prev_local_speaker: prev_s,
                            next_local_speaker: best_s,
                            prev_turn_start_sample,
                            prev_turn_end_sample,
                            clean_core_start_sample,
                            clean_core_end_sample,
                        });

                        self.reset_clean_span(prev_s);
                        self.turn_start_frame[prev_s] = None;
                        self.turn_start_frame[best_s] = Some(new_st_f);
                        self.dominant_speaker = Some(best_s);
                        self.last_switch_frame = Some(t);
                    }
                }
                _ => {}
            }
        }

        self.frame_index = t.saturating_add(1);

        FrameDiarUpdate {
            frame_index: t,
            active_mask,
            active_count,
            dominant_speaker: self.dominant_speaker,
            in_overlap,
            emitted_switch,
            closed_overlap,
        }
    }

    pub fn push_frames<const N: usize>(&mut self, frames: &[[f32; N]]) -> Vec<FrameDiarUpdate> {
        let mut out = Vec::with_capacity(frames.len());
        for f in frames {
            out.push(self.push_frame(f));
        }
        out
    }

    pub fn flush(&mut self) -> Option<OverlapSpan> {
        let t = self.frame_index;
        for s in 0..self.config.num_speakers {
            self.close_clean_span_if_open(s, t);
        }
        if let Some(st_f) = self.ov_start_frame.take() {
            let streak = self.ov_streak;
            let mask = self.ov_mask_accum;
            let max_s = self.ov_max_speakers;
            self.ov_streak = 0;
            self.ov_mask_accum = 0;
            self.ov_max_speakers = 0;
            if streak >= self.min_overlap_frames {
                return Some(OverlapSpan {
                    start_sample: st_f.saturating_mul(self.config.frame_shift_samples),
                    end_sample: t.saturating_mul(self.config.frame_shift_samples),
                    speaker_mask: mask,
                    max_active_speakers: max_s,
                });
            }
        }
        None
    }
}

pub fn powerset7_logits_to_spk3(logits7: &[f32; 7]) -> [f32; 3] {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits7 {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return [0.0; 3];
    }
    let mut exps = [0.0_f32; 7];
    let mut sum = 0.0_f32;
    for i in 0..7 {
        let v = if logits7[i].is_finite() {
            (logits7[i] - max_v).exp()
        } else {
            0.0
        };
        exps[i] = v;
        sum += v;
    }
    if sum <= 1e-12 {
        return [0.0; 3];
    }
    let inv = 1.0 / sum;
    let p1 = exps[1] * inv;
    let p2 = exps[2] * inv;
    let p3 = exps[3] * inv;
    let p12 = exps[4] * inv;
    let p13 = exps[5] * inv;
    let p23 = exps[6] * inv;
    [
        (p1 + p12 + p13).clamp(0.0, 1.0),
        (p2 + p12 + p23).clamp(0.0, 1.0),
        (p3 + p13 + p23).clamp(0.0, 1.0),
    ]
}

const PERMS_3: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[derive(Clone, Debug, Default)]
pub struct PowersetChunkStitcher {
    prev_aligned: Vec<[f32; 3]>,
    prev_start_frame: usize,
}

impl PowersetChunkStitcher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.prev_aligned.clear();
        self.prev_start_frame = 0;
    }

    pub fn align_and_extract_new(
        &mut self,
        chunk_frames: &[[f32; 3]],
        chunk_start_frame: usize,
        hop_frames: usize,
    ) -> Vec<[f32; 3]> {
        if chunk_frames.is_empty() {
            return Vec::new();
        }
        let mut best_perm = PERMS_3[0];
        if !self.prev_aligned.is_empty() {
            let ov_start = chunk_start_frame.max(self.prev_start_frame);
            let prev_end = self.prev_start_frame + self.prev_aligned.len();
            let chunk_end = chunk_start_frame + chunk_frames.len();
            let ov_end = prev_end.min(chunk_end);
            if ov_end.saturating_sub(ov_start) >= 4 {
                let mut best_score = f32::NEG_INFINITY;
                for &perm in &PERMS_3 {
                    let mut sc = 0.0_f32;
                    for gf in ov_start..ov_end {
                        let a = self.prev_aligned[gf - self.prev_start_frame];
                        let b = chunk_frames[gf - chunk_start_frame];
                        for c in 0..3 {
                            let bv = b[perm[c]];
                            let diff = a[c] - bv;
                            sc += a[c] * bv - 0.25 * diff * diff;
                        }
                    }
                    if sc > best_score {
                        best_score = sc;
                        best_perm = perm;
                    }
                }
            }
        }

        let aligned: Vec<[f32; 3]> = chunk_frames
            .iter()
            .map(|f| [f[best_perm[0]], f[best_perm[1]], f[best_perm[2]]])
            .collect();

        let new_from = if self.prev_aligned.is_empty() {
            0
        } else {
            let prev_end = self.prev_start_frame.saturating_add(self.prev_aligned.len());
            let _ = hop_frames;
            prev_end.saturating_sub(chunk_start_frame).min(aligned.len())
        };
        let emitted = aligned[new_from..].to_vec();
        self.prev_aligned = aligned;
        self.prev_start_frame = chunk_start_frame;
        emitted
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakerMatchFeatures {
    pub centroid_cos: f32,
    pub top2_exemplar_cos: f32,
    pub margin: f32,
    pub dur_q: f32,
    pub snr_q: f32,
    pub f0_delta: f32,
}

impl SpeakerMatchFeatures {
    pub fn from_raw(
        centroid_cos: f32,
        top2_exemplar_cos: f32,
        second_best_raw: f32,
        num_existing_speakers: usize,
        speech_ms: u32,
        snr_db: f32,
        query_f0_hz: f32,
        speaker_f0_hz: f32,
    ) -> Self {
        let raw = 0.52 * centroid_cos + 0.48 * top2_exemplar_cos;
        let margin = if num_existing_speakers >= 2 {
            (raw - second_best_raw).max(0.0)
        } else {
            (raw - 0.12).max(0.0)
        };
        let dur_q = ((speech_ms as f32 - 350.0) / 2200.0).clamp(0.15, 1.0);
        let safe_snr = if snr_db.is_finite() { snr_db } else { 18.0 };
        let snr_q = ((safe_snr - 2.0) / 18.0).clamp(0.20, 1.0);
        let f0_delta = if query_f0_hz > 65.0
            && query_f0_hz < 420.0
            && speaker_f0_hz > 65.0
            && speaker_f0_hz < 420.0
        {
            (query_f0_hz / speaker_f0_hz).log2().abs().min(1.5)
        } else {
            0.25
        };
        Self {
            centroid_cos: centroid_cos.clamp(-1.0, 1.0),
            top2_exemplar_cos: top2_exemplar_cos.clamp(-1.0, 1.0),
            margin: margin.clamp(0.0, 1.0),
            dur_q,
            snr_q,
            f0_delta,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeakerMatchDecision {
    Reuse,
    PromptMerge,
    CreateNew,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakerMatchCalibrator {
    pub weights: [f32; 6],
    pub bias: f32,
    pub accept_prob: f32,
    pub prompt_prob: f32,
}

impl SpeakerMatchCalibrator {
    pub const fn redimnet2_b3_2026() -> Self {
        Self {
            weights: [5.89912, 7.77696, 11.62229, -1.09445, -0.07288, -0.90230],
            bias: -4.46347,
            accept_prob: 0.75,
            prompt_prob: 0.22,
        }
    }

    pub const fn campplus_2026() -> Self {
        Self {
            weights: [2.97914, 6.21234, 11.76109, -1.60321, 1.89112, -1.68480],
            bias: -5.55526,
            accept_prob: 0.85,
            prompt_prob: 0.22,
        }
    }

    pub fn for_embedding_profile(profile: &str) -> Self {
        match profile.trim().to_ascii_lowercase().as_str() {
            "campplus" | "cam++" => Self::campplus_2026(),
            _ => Self::redimnet2_b3_2026(),
        }
    }

    pub fn score_probability(&self, f: &SpeakerMatchFeatures) -> f32 {
        let z = self.bias
            + self.weights[0] * f.centroid_cos
            + self.weights[1] * f.top2_exemplar_cos
            + self.weights[2] * f.margin
            + self.weights[3] * f.dur_q
            + self.weights[4] * f.snr_q
            + self.weights[5] * f.f0_delta;
        let clamped = z.clamp(-30.0, 30.0);
        1.0 / (1.0 + (-clamped).exp())
    }

    pub fn decide(&self, f: &SpeakerMatchFeatures) -> (SpeakerMatchDecision, f32) {
        let p = self.score_probability(f);
        let dec = if p >= self.accept_prob {
            SpeakerMatchDecision::Reuse
        } else if p >= self.prompt_prob {
            SpeakerMatchDecision::PromptMerge
        } else {
            SpeakerMatchDecision::CreateNew
        };
        (dec, p)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibratedRegistryV2Preset {
    pub base_thr: f32,
    pub soft_min: f32,
    pub margin_boost: f32,
    pub short_relax: f32,
    pub f0_weight: f32,
    pub centroid_weight: f32,
    pub alpha_base: f32,
    pub exemplar_admit_quality: f32,
}

pub const REDIMNET2_CALIBRATED_PRESET: CalibratedRegistryV2Preset = CalibratedRegistryV2Preset {
    base_thr: 0.432,
    soft_min: 0.254,
    margin_boost: 0.123,
    short_relax: 0.045,
    f0_weight: 0.044,
    centroid_weight: 0.52,
    alpha_base: 0.20,
    exemplar_admit_quality: 0.37,
};

pub const CAMPPLUS_CALIBRATED_PRESET: CalibratedRegistryV2Preset = CalibratedRegistryV2Preset {
    base_thr: 0.621,
    soft_min: 0.446,
    margin_boost: 0.059,
    short_relax: 0.017,
    f0_weight: 0.064,
    centroid_weight: 0.60,
    alpha_base: 0.25,
    exemplar_admit_quality: 0.35,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_gap_speaker_switch_emits_sub_250ms_with_clean_core_span() {
        let mut state = StreamingDiarizerState::from_preset(StreamingDiarPreset::SortformerV21Hop480);
        let mut switches = Vec::new();
        for _ in 0..25 {
            let upd = state.push_frame(&[0.95, 0.02, 0.01, 0.0]);
            if let Some(sw) = upd.emitted_switch {
                switches.push(sw);
            }
        }
        assert!(switches.is_empty());
        assert_eq!(state.dominant_speaker(), Some(0));

        for _ in 0..10 {
            let upd = state.push_frame(&[0.05, 0.94, 0.01, 0.0]);
            if let Some(sw) = upd.emitted_switch {
                switches.push(sw);
            }
        }
        assert_eq!(switches.len(), 1);
        let sw = switches[0];
        assert_eq!(sw.prev_local_speaker, 0);
        assert_eq!(sw.next_local_speaker, 1);
        let true_switch_sample = 25 * 1_280;
        let boundary_err_ms =
            (sw.boundary_sample as i64 - true_switch_sample as i64).unsigned_abs() * 1_000 / 16_000;
        let emit_delay_ms =
            sw.emit_sample.saturating_sub(true_switch_sample) * 1_000 / 16_000;
        assert!(boundary_err_ms <= 120, "boundary_err_ms={}", boundary_err_ms);
        assert!(emit_delay_ms <= 240, "emit_delay_ms={}", emit_delay_ms);
        assert!(sw.clean_core_end_sample > sw.clean_core_start_sample);
        assert!(sw.clean_core_end_sample - sw.clean_core_start_sample >= 16_000);
    }

    #[test]
    fn simultaneous_overlap_detector_tracks_exact_span_and_excludes_from_clean_core() {
        let mut state = StreamingDiarizerState::from_preset(StreamingDiarPreset::SortformerV21Hop480);
        for _ in 0..15 {
            let upd = state.push_frame(&[0.95, 0.03, 0.0, 0.0]);
            assert!(!upd.in_overlap);
        }
        let mut saw_live_overlap = false;
        for _ in 0..12 {
            let upd = state.push_frame(&[0.92, 0.88, 0.02, 0.0]);
            if upd.in_overlap {
                saw_live_overlap = true;
            }
        }
        assert!(saw_live_overlap);
        assert!(state.active_overlap().is_some());

        let mut closed = None;
        for _ in 0..10 {
            let upd = state.push_frame(&[0.04, 0.96, 0.0, 0.0]);
            if upd.closed_overlap.is_some() {
                closed = upd.closed_overlap;
            }
        }
        let span = closed.expect("expected closed overlap span");
        assert_eq!(span.speaker_mask, 0b0011);
        assert_eq!(span.max_active_speakers, 2);
        let dur_ms = (span.end_sample - span.start_sample) * 1_000 / 16_000;
        assert!(dur_ms >= 800, "dur_ms={}", dur_ms);
    }

    #[test]
    fn single_frame_spike_is_rejected_by_hysteresis_and_median_filter() {
        let mut cfg = StreamingDiarConfig::from_preset(StreamingDiarPreset::SortformerV21Hop480);
        cfg.median_window = 3;
        let mut state = StreamingDiarizerState::new(cfg);

        for _ in 0..10 {
            let upd = state.push_frame(&[0.92, 0.02, 0.0, 0.0]);
            assert!(upd.emitted_switch.is_none());
        }
        let spike = state.push_frame(&[0.05, 0.95, 0.0, 0.0]);
        assert!(spike.emitted_switch.is_none());
        for _ in 0..5 {
            let upd = state.push_frame(&[0.92, 0.02, 0.0, 0.0]);
            assert!(upd.emitted_switch.is_none());
        }
        assert_eq!(state.dominant_speaker(), Some(0));
    }

    #[test]
    fn powerset7_and_chunk_stitcher_align_permuted_speakers() {
        let p_s0 = powerset7_logits_to_spk3(&[-5.0, 4.0, -5.0, -5.0, -5.0, -5.0, -5.0]);
        assert!(p_s0[0] > 0.95 && p_s0[1] < 0.05 && p_s0[2] < 0.05);

        let p_ov01 = powerset7_logits_to_spk3(&[-5.0, -5.0, -5.0, -5.0, 4.0, -5.0, -5.0]);
        assert!(p_ov01[0] > 0.95 && p_ov01[1] > 0.95 && p_ov01[2] < 0.05);

        let mut stitcher = PowersetChunkStitcher::new();
        let chunk0: Vec<[f32; 3]> = (0..20)
            .map(|i| if i < 10 { [0.95, 0.02, 0.01] } else { [0.02, 0.95, 0.01] })
            .collect();
        let out0 = stitcher.align_and_extract_new(&chunk0, 0, 10);
        assert_eq!(out0.len(), 20);

        let chunk1_permuted: Vec<[f32; 3]> = (0..20)
            .map(|i| if i < 10 { [0.01, 0.02, 0.95] } else { [0.95, 0.01, 0.02] })
            .collect();
        let out1 = stitcher.align_and_extract_new(&chunk1_permuted, 10, 10);
        assert_eq!(out1.len(), 10);
        assert!(out1[5][2] > 0.90 || out1[5][0] > 0.90);
        assert!(stitcher.prev_aligned[0][1] > 0.90);
    }

    #[test]
    fn learned_logistic_calibrator_separates_genuine_and_impostor_pairs() {
        let cal_red = SpeakerMatchCalibrator::redimnet2_b3_2026();
        let genuine_clean = SpeakerMatchFeatures::from_raw(0.68, 0.72, 0.08, 4, 2400, 22.0, 140.0, 145.0);
        let (dec_g, p_g) = cal_red.decide(&genuine_clean);
        assert_eq!(dec_g, SpeakerMatchDecision::Reuse);
        assert!(p_g > 0.95, "p_g={}", p_g);

        let genuine_short = SpeakerMatchFeatures::from_raw(0.39, 0.42, 0.09, 4, 850, 10.0, 142.0, 146.0);
        let (dec_s, p_s) = cal_red.decide(&genuine_short);
        assert!(matches!(dec_s, SpeakerMatchDecision::Reuse | SpeakerMatchDecision::PromptMerge));
        assert!(p_s > 0.55, "p_s={}", p_s);

        let impostor = SpeakerMatchFeatures::from_raw(0.18, 0.20, 0.16, 4, 2200, 18.0, 235.0, 120.0);
        let (dec_i, p_i) = cal_red.decide(&impostor);
        assert_eq!(dec_i, SpeakerMatchDecision::CreateNew);
        assert!(p_i < 0.15, "p_i={}", p_i);

        let cal_cam = SpeakerMatchCalibrator::campplus_2026();
        let cam_noisy_impostor =
            SpeakerMatchFeatures::from_raw(0.50, 0.48, 0.46, 4, 2000, 5.0, 220.0, 125.0);
        let (dec_ci, p_ci) = cal_cam.decide(&cam_noisy_impostor);
        assert_eq!(dec_ci, SpeakerMatchDecision::CreateNew);
        assert!(p_ci < 0.22, "p_ci={}", p_ci);
    }

    #[test]
    fn flush_emits_open_overlap_at_end_of_stream() {
        let mut state = StreamingDiarizerState::from_preset(StreamingDiarPreset::LsEendDih3);
        for _ in 0..5 {
            state.push_frame(&[0.72, 0.70, 0.27, 0.27, 0.27, 0.27, 0.27, 0.27, 0.27, 0.27]);
        }
        let flushed = state.flush().expect("expected flushed overlap");
        assert_eq!(flushed.speaker_mask, 0b11);
        assert_eq!(flushed.end_sample, 5 * 1_600);
    }
}
