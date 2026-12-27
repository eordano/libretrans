use std::collections::{HashMap, HashSet, VecDeque};
use std::f32::consts::PI;

use crate::streaming_diar::{
    SpeakerMatchCalibrator, SpeakerMatchDecision, SpeakerMatchFeatures, CAMPPLUS_CALIBRATED_PRESET,
    REDIMNET2_CALIBRATED_PRESET,
};

pub const MAX_SPATIAL_TRACKS: usize = 16;
pub const MIXER_SAMPLE_RATE: u32 = 48_000;
pub const MIXER_BLOCK_FRAMES: usize = 960;
const SPEED_OF_SOUND_MPS: f32 = 343.0;
const HEAD_RADIUS_M: f32 = 0.0875;
const DELAY_RING_LEN: usize = 128;
const DELAY_RING_MASK: usize = DELAY_RING_LEN - 1;
const _: () = assert!(DELAY_RING_LEN.is_power_of_two());
const F0_MAX_SAMPLES_16K: usize = 32_000;
const F0_MAX_VOICED_FRAMES: usize = 15;
const SHORT_INTERJECTION_MAX_SAMPLES_48K: usize = 72_000;
const SOFT_TAIL_SAMPLES_48K: usize = 38_400;
const MAX_STAGGER_HOLD_FRAMES: usize = 96_000;
const FADE_OUT_SAMPLES_48K: usize = 720;
const SOFT_MERGE_MIN_SIM: f32 = 0.34;
const MAX_EXEMPLARS_PER_SPEAKER: usize = 8;
const F0_SOFT_WEIGHT: f32 = 0.035;

const VIRTUAL_SEATS_DEG: [f32; 12] = [
    -35.0, 35.0, 0.0, -55.0, 55.0, -15.0, 90.0, -90.0, 125.0, -125.0, 160.0, -160.0,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorityPolicy {
    SmartStagger,
    FocusDuck,
    Simultaneous,
}

impl PriorityPolicy {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "focus_duck" | "duck" => Self::FocusDuck,
            "simultaneous" | "overlay" => Self::Simultaneous,
            _ => Self::SmartStagger,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SmartStagger => "smart_stagger",
            Self::FocusDuck => "focus_duck",
            Self::Simultaneous => "simultaneous",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpeakerEntry {
    pub speaker_id: u32,
    pub centroid: Vec<f32>,
    pub exemplars: Vec<Vec<f32>>,
    pub sample_count: u32,
    pub quality_sum: f32,
    pub azimuth_deg: f32,
    pub uncertainty_deg: f32,
    pub has_direction: bool,
    pub alt_azimuth_deg: Option<f32>,
    pub median_f0_hz: f32,
    pub voice_slot: u32,
}

#[derive(Clone, Debug)]
pub struct SpeakerAssignment {
    pub speaker_id: u32,
    pub is_new: bool,
    pub azimuth_deg: f32,
    pub uncertainty_deg: f32,
    pub has_direction: bool,
    pub alt_azimuth_deg: Option<f32>,
    pub seat_label: &'static str,
    pub cosine_similarity: f32,
    pub median_f0_hz: f32,
    pub voice_slot: u32,
    pub possible_match_speaker_id: Option<u32>,
    pub possible_match_similarity: f32,
    pub possible_match_confidence: f32,
}

#[derive(Clone, Debug)]
struct MergeUndoSnapshot {
    from_entry: SpeakerEntry,
    from_pos: usize,
    into_prev_entry: SpeakerEntry,
    prev_cannot_link: HashSet<(u32, u32)>,
}

pub struct SpeakerRegistry {
    speakers: Vec<SpeakerEntry>,
    next_speaker_id: u32,
    similarity_threshold: f32,
    soft_merge_min: f32,
    margin_boost: f32,
    short_relax: f32,
    f0_weight: f32,
    centroid_weight: f32,
    alpha_base: f32,
    exemplar_admit_quality: f32,
    calibrator: Option<SpeakerMatchCalibrator>,
    cannot_link: HashSet<(u32, u32)>,
    last_merge_snapshot: Option<MergeUndoSnapshot>,
}

impl Default for SpeakerRegistry {
    fn default() -> Self {
        Self::new(0.46)
    }
}

impl SpeakerRegistry {
    pub fn new(similarity_threshold: f32) -> Self {
        let thr = similarity_threshold.clamp(0.25, 0.90);
        let soft = (thr - 0.12).clamp(0.16, thr - 0.05);
        Self {
            speakers: Vec::new(),
            next_speaker_id: 0,
            similarity_threshold: thr,
            soft_merge_min: soft,
            margin_boost: 0.06,
            short_relax: 0.02,
            f0_weight: F0_SOFT_WEIGHT,
            centroid_weight: 0.52,
            alpha_base: 0.26,
            exemplar_admit_quality: 0.36,
            calibrator: None,
            cannot_link: HashSet::new(),
            last_merge_snapshot: None,
        }
    }

    pub fn set_embedding_profile(&mut self, profile: &str) {
        match profile.trim().to_ascii_lowercase().as_str() {
            "redimnet2" | "redimnet2-b3" | "resnet293" => {
                let p = REDIMNET2_CALIBRATED_PRESET;
                self.similarity_threshold = p.base_thr;
                self.soft_merge_min = p.soft_min;
                self.margin_boost = p.margin_boost;
                self.short_relax = p.short_relax;
                self.f0_weight = p.f0_weight;
                self.centroid_weight = p.centroid_weight;
                self.alpha_base = p.alpha_base;
                self.exemplar_admit_quality = p.exemplar_admit_quality;
                self.calibrator = Some(SpeakerMatchCalibrator::redimnet2_b3_2026());
            }
            "campplus" | "cam++" => {
                let p = CAMPPLUS_CALIBRATED_PRESET;
                self.similarity_threshold = p.base_thr;
                self.soft_merge_min = p.soft_min;
                self.margin_boost = p.margin_boost;
                self.short_relax = p.short_relax;
                self.f0_weight = p.f0_weight;
                self.centroid_weight = p.centroid_weight;
                self.alpha_base = p.alpha_base;
                self.exemplar_admit_quality = p.exemplar_admit_quality;
                self.calibrator = Some(SpeakerMatchCalibrator::campplus_2026());
            }
            _ => {
                self.similarity_threshold = 0.46;
                self.soft_merge_min = SOFT_MERGE_MIN_SIM;
                self.margin_boost = 0.06;
                self.short_relax = 0.02;
                self.f0_weight = F0_SOFT_WEIGHT;
                self.centroid_weight = 0.52;
                self.alpha_base = 0.26;
                self.exemplar_admit_quality = 0.36;
                self.calibrator = None;
            }
        }
    }

    pub fn clear(&mut self) {
        self.speakers.clear();
        self.next_speaker_id = 0;
        self.cannot_link.clear();
        self.last_merge_snapshot = None;
    }

    pub fn len(&self) -> usize {
        self.speakers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.speakers.is_empty()
    }

    pub fn contains_speaker(&self, speaker_id: u32) -> bool {
        self.speakers.iter().any(|s| s.speaker_id == speaker_id)
    }

    fn canonical_pair(a: u32, b: u32) -> (u32, u32) {
        if a < b {
            (a, b)
        } else {
            (b, a)
        }
    }

    pub fn mark_speakers_different(&mut self, a: u32, b: u32) -> bool {
        if a == b {
            return false;
        }
        self.cannot_link.insert(Self::canonical_pair(a, b));
        true
    }

    pub fn is_cannot_linked(&self, a: u32, b: u32) -> bool {
        if a == b {
            return false;
        }
        self.cannot_link.contains(&Self::canonical_pair(a, b))
    }

    pub fn forget_speaker(&mut self, speaker_id: u32) -> bool {
        let Some(pos) = self.speakers.iter().position(|s| s.speaker_id == speaker_id) else {
            return false;
        };
        self.speakers.remove(pos);
        self.cannot_link
            .retain(|&(x, y)| x != speaker_id && y != speaker_id);
        if let Some(snap) = self.last_merge_snapshot.as_ref() {
            if snap.from_entry.speaker_id == speaker_id || snap.into_prev_entry.speaker_id == speaker_id {
                self.last_merge_snapshot = None;
            }
        }
        true
    }

    pub fn merge_speakers(&mut self, from_id: u32, into_id: u32) -> bool {
        if from_id == into_id {
            return false;
        }
        let Some(from_pos) = self.speakers.iter().position(|s| s.speaker_id == from_id) else {
            return false;
        };
        let Some(into_pos) = self.speakers.iter().position(|s| s.speaker_id == into_id) else {
            return false;
        };
        let from_entry = self.speakers[from_pos].clone();
        let into_prev_entry = self.speakers[into_pos].clone();
        let prev_cannot_link = self.cannot_link.clone();

        let target = &mut self.speakers[into_pos];
        let total_samples = target.sample_count.saturating_add(from_entry.sample_count).max(1);
        let total_q = (target.quality_sum + from_entry.quality_sum).max(0.1);
        let w_from = (from_entry.quality_sum / total_q).clamp(0.1, 0.9);
        if !from_entry.centroid.is_empty() && target.centroid.len() == from_entry.centroid.len() {
            for (c, &v) in target.centroid.iter_mut().zip(from_entry.centroid.iter()) {
                *c = *c * (1.0 - w_from) + v * w_from;
            }
            target.centroid = l2_normalize(&target.centroid);
        } else if target.centroid.is_empty() && !from_entry.centroid.is_empty() {
            target.centroid = from_entry.centroid.clone();
        }
        for ex in &from_entry.exemplars {
            if !ex.is_empty() && (target.centroid.is_empty() || ex.len() == target.centroid.len()) {
                Self::admit_exemplar(&mut target.exemplars, ex);
            }
        }
        if from_entry.median_f0_hz.is_finite()
            && from_entry.median_f0_hz > 60.0
            && from_entry.median_f0_hz < 420.0
        {
            target.median_f0_hz = if !target.median_f0_hz.is_finite() || target.median_f0_hz <= 0.0 {
                from_entry.median_f0_hz
            } else {
                target.median_f0_hz * (1.0 - w_from) + from_entry.median_f0_hz * w_from
            };
        }
        target.sample_count = total_samples;
        target.quality_sum = total_q;
        target.uncertainty_deg = (target.uncertainty_deg - 4.0).clamp(14.0, 42.0);

        self.speakers.remove(from_pos);
        let mut remapped = HashSet::with_capacity(self.cannot_link.len());
        for &(a, b) in &self.cannot_link {
            let na = if a == from_id { into_id } else { a };
            let nb = if b == from_id { into_id } else { b };
            if na != nb {
                remapped.insert(Self::canonical_pair(na, nb));
            }
        }
        self.cannot_link = remapped;
        self.last_merge_snapshot = Some(MergeUndoSnapshot {
            from_entry,
            from_pos,
            into_prev_entry,
            prev_cannot_link,
        });
        true
    }

    pub fn undo_last_merge(&mut self) -> Option<(u32, u32)> {
        let snap = self.last_merge_snapshot.take()?;
        let from_id = snap.from_entry.speaker_id;
        let into_id = snap.into_prev_entry.speaker_id;
        if self.contains_speaker(from_id) {
            return None;
        }
        let Some(into_pos) = self.speakers.iter().position(|s| s.speaker_id == into_id) else {
            return None;
        };
        self.speakers[into_pos] = snap.into_prev_entry;
        let insert_at = snap.from_pos.min(self.speakers.len());
        self.speakers.insert(insert_at, snap.from_entry);
        let live_ids: HashSet<u32> = self.speakers.iter().map(|s| s.speaker_id).collect();
        let mut restored_cl: HashSet<(u32, u32)> = snap
            .prev_cannot_link
            .into_iter()
            .filter(|(a, b)| live_ids.contains(a) && live_ids.contains(b))
            .collect();
        for &(a, b) in &self.cannot_link {
            if live_ids.contains(&a) && live_ids.contains(&b) {
                restored_cl.insert(Self::canonical_pair(a, b));
            }
        }
        self.cannot_link = restored_cl;
        Some((from_id, into_id))
    }

    fn admit_exemplar(exemplars: &mut Vec<Vec<f32>>, emb: &[f32]) {
        if emb.is_empty() {
            return;
        }
        if exemplars.is_empty() {
            exemplars.push(emb.to_vec());
            return;
        }
        let max_sim = exemplars
            .iter()
            .filter(|e| e.len() == emb.len())
            .map(|e| dot_product(e, emb))
            .fold(-1.0_f32, f32::max);
        if max_sim >= 0.90 {
            return;
        }
        if exemplars.len() < MAX_EXEMPLARS_PER_SPEAKER {
            exemplars.push(emb.to_vec());
            return;
        }
        let mut worst_idx = 0usize;
        let mut highest_redundancy = -1.0_f32;
        for (i, ei) in exemplars.iter().enumerate() {
            let mut sum = 0.0_f32;
            for (j, ej) in exemplars.iter().enumerate() {
                if i != j && ei.len() == ej.len() {
                    sum += dot_product(ei, ej);
                }
            }
            if sum > highest_redundancy {
                highest_redundancy = sum;
                worst_idx = i;
            }
        }
        exemplars[worst_idx] = emb.to_vec();
    }

    fn compute_quality(speech_ms: u32, snr_db: f32, overlap_ratio: f32) -> f32 {
        let dur_q = ((speech_ms as f32 - 350.0) / 2200.0).clamp(0.15, 1.0);
        let safe_snr = if snr_db.is_finite() { snr_db } else { 18.0 };
        let snr_q = ((safe_snr - 2.0) / 18.0).clamp(0.20, 1.0);
        let safe_ov = if overlap_ratio.is_finite() {
            overlap_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (dur_q * (0.45 + 0.55 * snr_q) * (1.0 - 0.45 * safe_ov)).clamp(0.10, 1.0)
    }

    fn score_speaker_detailed(
        &self,
        emb: &[f32],
        spk: &SpeakerEntry,
        f0_hz: f32,
    ) -> (f32, f32, f32, f32) {
        let c_sim = dot_product(&spk.centroid, emb);
        let ex_sim = if spk.exemplars.is_empty() {
            c_sim
        } else {
            let mut top1 = -1.0_f32;
            let mut top2 = -1.0_f32;
            let mut count = 0usize;
            for e in &spk.exemplars {
                if e.len() == emb.len() {
                    let s = dot_product(e, emb);
                    count += 1;
                    if s > top1 {
                        top2 = top1;
                        top1 = s;
                    } else if s > top2 {
                        top2 = s;
                    }
                }
            }
            if count == 0 {
                c_sim
            } else if count == 1 {
                top1
            } else {
                0.5 * (top1 + top2)
            }
        };
        let cw = self.centroid_weight;
        let mut combined = cw * c_sim + (1.0 - cw) * ex_sim;
        if f0_hz > 65.0 && f0_hz < 420.0 && spk.median_f0_hz > 65.0 && spk.median_f0_hz < 420.0 {
            let log2_ratio = (f0_hz / spk.median_f0_hz).log2().abs();
            if log2_ratio > 0.65 {
                combined -= self.f0_weight * ((log2_ratio - 0.65) * 2.0).min(1.5);
            } else if log2_ratio < 0.22 {
                combined += self.f0_weight * 0.4;
            }
        }
        (combined, c_sim.max(ex_sim), c_sim, ex_sim)
    }

    pub fn create_explicit_speaker(
        &mut self,
        embedding: &[f32],
        f0_hz: f32,
        doa_hint_deg: Option<f32>,
        doa_confidence: f32,
    ) -> SpeakerAssignment {
        let norm_emb = l2_normalize(embedding);
        let safe_f0 = if f0_hz.is_finite() && f0_hz > 0.0 { f0_hz } else { 0.0 };
        if norm_emb.is_empty() {
            if let Some(spk) = self.speakers.iter().find(|s| s.centroid.is_empty()) {
                return SpeakerAssignment {
                    speaker_id: spk.speaker_id,
                    is_new: false,
                    azimuth_deg: spk.azimuth_deg,
                    uncertainty_deg: spk.uncertainty_deg,
                    has_direction: spk.has_direction,
                    alt_azimuth_deg: spk.alt_azimuth_deg,
                    seat_label: seat_label_for_azimuth(spk.azimuth_deg),
                    cosine_similarity: 0.0,
                    median_f0_hz: spk.median_f0_hz,
                    voice_slot: spk.voice_slot,
                    possible_match_speaker_id: None,
                    possible_match_similarity: 0.0,
                    possible_match_confidence: 0.0,
                };
            }
        }
        let speaker_id = self.next_speaker_id;
        self.next_speaker_id = self.next_speaker_id.saturating_add(1);
        let azimuth_deg = self.pick_virtual_seat(doa_hint_deg, doa_confidence);
        let voice_slot = self.pick_distinct_voice_slot(safe_f0);
        let uncertainty_deg = if doa_confidence > 0.1 {
            (40.0 - 24.0 * doa_confidence).clamp(16.0, 40.0)
        } else {
            24.0
        };
        let alt_azimuth_deg =
            if doa_hint_deg.is_some() && doa_confidence >= 0.25 && doa_confidence < 0.75 {
                Some(normalize_angle_deg(180.0 - azimuth_deg))
            } else {
                None
            };
        let exemplars = if norm_emb.is_empty() {
            if self
                .last_merge_snapshot
                .as_ref()
                .is_some_and(|s| s.from_entry.centroid.is_empty() || s.into_prev_entry.centroid.is_empty())
            {
                self.last_merge_snapshot = None;
            }
            Vec::new()
        } else {
            vec![norm_emb.clone()]
        };
        let entry = SpeakerEntry {
            speaker_id,
            centroid: norm_emb,
            exemplars,
            sample_count: 1,
            quality_sum: 0.75,
            azimuth_deg,
            uncertainty_deg,
            has_direction: true,
            alt_azimuth_deg,
            median_f0_hz: safe_f0,
            voice_slot,
        };
        self.speakers.push(entry);
        SpeakerAssignment {
            speaker_id,
            is_new: true,
            azimuth_deg,
            uncertainty_deg,
            has_direction: true,
            alt_azimuth_deg,
            seat_label: seat_label_for_azimuth(azimuth_deg),
            cosine_similarity: 0.0,
            median_f0_hz: f0_hz,
            voice_slot,
            possible_match_speaker_id: None,
            possible_match_similarity: 0.0,
            possible_match_confidence: 0.0,
        }
    }

    pub fn assign_or_create(
        &mut self,
        embedding: &[f32],
        f0_hz: f32,
        doa_hint_deg: Option<f32>,
        doa_confidence: f32,
    ) -> SpeakerAssignment {
        self.assign_or_create_with_quality(
            embedding,
            f0_hz,
            2500,
            22.0,
            0.0,
            doa_hint_deg,
            doa_confidence,
        )
    }

    pub fn assign_or_create_with_quality(
        &mut self,
        embedding: &[f32],
        f0_hz: f32,
        speech_ms: u32,
        snr_db: f32,
        overlap_ratio: f32,
        doa_hint_deg: Option<f32>,
        doa_confidence: f32,
    ) -> SpeakerAssignment {
        let norm_emb = l2_normalize(embedding);
        let quality = Self::compute_quality(speech_ms, snr_db, overlap_ratio);
        let mut best_idx: Option<usize> = None;
        let mut best_sim = -1.0_f32;
        let mut best_raw = -1.0_f32;
        let mut best_c_sim = -1.0_f32;
        let mut best_ex_sim = -1.0_f32;
        let mut second_sim = -1.0_f32;
        let mut scored_count = 0usize;

        if !norm_emb.is_empty() {
            for (idx, spk) in self.speakers.iter().enumerate() {
                if spk.centroid.len() == norm_emb.len() {
                    let (score, raw, c_sim, ex_sim) =
                        self.score_speaker_detailed(&norm_emb, spk, f0_hz);
                    scored_count += 1;
                    if score > best_sim {
                        second_sim = best_sim;
                        best_sim = score;
                        best_raw = raw;
                        best_c_sim = c_sim;
                        best_ex_sim = ex_sim;
                        best_idx = Some(idx);
                    } else if score > second_sim {
                        second_sim = score;
                    }
                }
            }
        }

        let margin = if scored_count >= 2 {
            (best_sim - second_sim).max(0.0)
        } else if scored_count == 1 {
            (best_sim - (self.soft_merge_min * 0.55)).max(0.0)
        } else {
            0.0
        };
        let cal_score = best_sim + self.margin_boost * margin.min(0.30);
        let short_bonus = if margin >= 0.14 {
            self.short_relax * (1.0 - quality)
        } else {
            0.0
        };
        let eff_threshold = (self.similarity_threshold - short_bonus).max(self.soft_merge_min + 0.04);

        let calibrated_decision = if let (Some(cal), Some(idx)) = (self.calibrator, best_idx) {
            let feats = SpeakerMatchFeatures::from_raw(
                best_c_sim,
                best_ex_sim,
                second_sim.max(0.0),
                scored_count,
                speech_ms,
                snr_db,
                f0_hz,
                self.speakers[idx].median_f0_hz,
            );
            Some(cal.decide(&feats))
        } else {
            None
        };

        let reuse_idx = if norm_emb.is_empty() {
            self.speakers.iter().position(|s| s.centroid.is_empty())
        } else {
            match best_idx {
                Some(idx) => {
                    let heuristic_ok = cal_score >= eff_threshold
                        && best_sim >= (self.similarity_threshold - 0.07);
                    let cal_ok = match calibrated_decision {
                        Some((SpeakerMatchDecision::Reuse, _)) => {
                            best_sim >= self.soft_merge_min + 0.04
                        }
                        Some(_) => false,
                        None => heuristic_ok,
                    };
                    if heuristic_ok && cal_ok {
                        Some(idx)
                    } else if matches!(calibrated_decision, Some((SpeakerMatchDecision::Reuse, p)) if p >= 0.90)
                        && best_sim >= (self.similarity_threshold - 0.08)
                    {
                        Some(idx)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

        if let Some(idx) = reuse_idx {
            let spk = &mut self.speakers[idx];
            if !norm_emb.is_empty() && spk.centroid.len() == norm_emb.len() {
                let alpha = (self.alpha_base * quality / (1.0 + 0.08 * spk.sample_count as f32))
                    .clamp(0.03, 0.24);
                for (c, &v) in spk.centroid.iter_mut().zip(norm_emb.iter()) {
                    *c = *c * (1.0 - alpha) + v * alpha;
                }
                spk.centroid = l2_normalize(&spk.centroid);
                if quality >= self.exemplar_admit_quality {
                    Self::admit_exemplar(&mut spk.exemplars, &norm_emb);
                }
            }
            if f0_hz.is_finite() && f0_hz > 60.0 && f0_hz < 420.0 {
                spk.median_f0_hz = if !spk.median_f0_hz.is_finite() || spk.median_f0_hz <= 0.0 {
                    f0_hz
                } else {
                    spk.median_f0_hz * 0.75 + f0_hz * 0.25
                };
            }
            spk.sample_count = spk.sample_count.saturating_add(1);
            spk.quality_sum += quality;
            spk.uncertainty_deg = (spk.uncertainty_deg - 3.0).clamp(14.0, 42.0);
            if spk.sample_count >= 3 {
                spk.alt_azimuth_deg = None;
            }
            return SpeakerAssignment {
                speaker_id: spk.speaker_id,
                is_new: false,
                azimuth_deg: spk.azimuth_deg,
                uncertainty_deg: spk.uncertainty_deg,
                has_direction: spk.has_direction,
                alt_azimuth_deg: spk.alt_azimuth_deg,
                seat_label: seat_label_for_azimuth(spk.azimuth_deg),
                cosine_similarity: best_raw.max(best_sim).max(0.0),
                median_f0_hz: spk.median_f0_hz,
                voice_slot: spk.voice_slot,
                possible_match_speaker_id: None,
                possible_match_similarity: 0.0,
                possible_match_confidence: 0.0,
            };
        }

        let possible_match = best_idx.and_then(|idx| {
            let existing_id = self.speakers[idx].speaker_id;
            if let Some((dec, prob)) = calibrated_decision {
                if matches!(dec, SpeakerMatchDecision::PromptMerge | SpeakerMatchDecision::Reuse)
                    && best_sim >= self.soft_merge_min
                {
                    let conf = prob.clamp(0.50, 0.95);
                    Some((existing_id, best_sim, conf))
                } else if best_sim >= self.soft_merge_min
                    && cal_score < eff_threshold
                    && prob >= 0.18
                    && (margin >= 0.05 || scored_count == 1)
                {
                    let span = (eff_threshold - self.soft_merge_min).max(0.05);
                    let frac = ((cal_score - self.soft_merge_min) / span).clamp(0.0, 1.0);
                    let conf = (0.50 + 0.42 * frac).clamp(0.50, 0.95);
                    Some((existing_id, best_sim, conf))
                } else {
                    None
                }
            } else if best_sim >= self.soft_merge_min
                && cal_score < eff_threshold
                && (margin >= 0.05 || scored_count == 1)
            {
                let span = (eff_threshold - self.soft_merge_min).max(0.05);
                let frac = ((cal_score - self.soft_merge_min) / span).clamp(0.0, 1.0);
                let conf = (0.52 + 0.42 * frac).clamp(0.50, 0.95);
                Some((existing_id, best_sim, conf))
            } else {
                None
            }
        });

        let speaker_id = self.next_speaker_id;
        self.next_speaker_id = self.next_speaker_id.saturating_add(1);
        let safe_f0 = if f0_hz.is_finite() && f0_hz > 0.0 { f0_hz } else { 0.0 };
        let azimuth_deg = self.pick_virtual_seat(doa_hint_deg, doa_confidence);
        let voice_slot = self.pick_distinct_voice_slot(safe_f0);
        let uncertainty_deg = if doa_confidence > 0.1 {
            (40.0 - 24.0 * doa_confidence).clamp(16.0, 40.0)
        } else {
            24.0
        };
        let alt_azimuth_deg =
            if doa_hint_deg.is_some() && doa_confidence >= 0.25 && doa_confidence < 0.75 {
                Some(normalize_angle_deg(180.0 - azimuth_deg))
            } else {
                None
            };
        let exemplars = if norm_emb.is_empty() {
            if self
                .last_merge_snapshot
                .as_ref()
                .is_some_and(|s| s.from_entry.centroid.is_empty() || s.into_prev_entry.centroid.is_empty())
            {
                self.last_merge_snapshot = None;
            }
            Vec::new()
        } else {
            vec![norm_emb.clone()]
        };
        let entry = SpeakerEntry {
            speaker_id,
            centroid: norm_emb,
            exemplars,
            sample_count: 1,
            quality_sum: quality,
            azimuth_deg,
            uncertainty_deg,
            has_direction: true,
            alt_azimuth_deg,
            median_f0_hz: safe_f0,
            voice_slot,
        };
        self.speakers.push(entry);

        SpeakerAssignment {
            speaker_id,
            is_new: true,
            azimuth_deg,
            uncertainty_deg,
            has_direction: true,
            alt_azimuth_deg,
            seat_label: seat_label_for_azimuth(azimuth_deg),
            cosine_similarity: if best_raw > 0.0 {
                best_raw
            } else if best_sim > 0.0 {
                best_sim
            } else {
                0.0
            },
            median_f0_hz: f0_hz,
            voice_slot,
            possible_match_speaker_id: possible_match.map(|(id, _, _)| id),
            possible_match_similarity: possible_match.map(|(_, sim, _)| sim).unwrap_or(0.0),
            possible_match_confidence: possible_match.map(|(_, _, conf)| conf).unwrap_or(0.0),
        }
    }

    fn pick_virtual_seat(&self, doa_hint_deg: Option<f32>, doa_confidence: f32) -> f32 {
        let taken = |az: f32| self.speakers.iter().any(|s| (s.azimuth_deg - az).abs() < 5.0);
        if let Some(hint) = doa_hint_deg {
            if doa_confidence >= 0.65 && hint.abs() >= 18.0 {
                let preferred = if hint < 0.0 { -35.0 } else { 35.0 };
                if !taken(preferred) {
                    return preferred;
                }
            }
        }
        for &seat in &VIRTUAL_SEATS_DEG {
            if !taken(seat) {
                return seat;
            }
        }
        normalize_angle_deg((self.speakers.len() as f32) * 137.508)
    }

    fn pick_distinct_voice_slot(&self, f0_hz: f32) -> u32 {
        let prefer_male = f0_hz > 60.0 && f0_hz < 168.0;
        let preferred = if prefer_male { 1 } else { 0 };
        let used_preferred = self.speakers.iter().any(|s| s.voice_slot == preferred);
        if !used_preferred {
            return preferred;
        }
        let alt = if preferred == 0 { 1 } else { 0 };
        if !self.speakers.iter().any(|s| s.voice_slot == alt) {
            return alt;
        }
        (self.speakers.len() as u32) % 2
    }
}

pub fn seat_label_for_azimuth(azimuth_deg: f32) -> &'static str {
    if azimuth_deg <= -12.0 {
        "L"
    } else if azimuth_deg >= 12.0 {
        "R"
    } else {
        "C"
    }
}

fn frame_lag_corr(pcm: &[f32], offset: usize, win: usize, energy: f32, lag: usize) -> f32 {
    let mut num = 0.0_f32;
    let mut e2 = 0.0_f32;
    for i in 0..win {
        let a = pcm[offset + i];
        let b = pcm[offset + i + lag];
        num += a * b;
        e2 += b * b;
    }
    let denom = (energy * e2).sqrt() + 1e-8;
    if denom.is_finite() {
        num / denom
    } else {
        0.0
    }
}

pub fn estimate_f0_hz(pcm16k: &[f32]) -> f32 {
    if pcm16k.len() < 640 {
        return 0.0;
    }
    let pcm = &pcm16k[..pcm16k.len().min(F0_MAX_SAMPLES_16K)];
    let min_lag = 44usize;
    let max_lag = 220usize;
    let win = 512usize;
    let hop = 320usize;
    let mut estimates = Vec::with_capacity(F0_MAX_VOICED_FRAMES);
    let mut offset = 0usize;
    while offset + win + max_lag <= pcm.len() && estimates.len() < F0_MAX_VOICED_FRAMES {
        let frame = &pcm[offset..offset + win];
        let energy: f32 = frame.iter().map(|&x| x * x).sum();
        if energy.is_finite() && energy > 0.008 {
            let mut best_lag = 0usize;
            let mut best_corr = 0.0_f32;
            let mut lag = min_lag;
            while lag <= max_lag {
                let corr = frame_lag_corr(pcm, offset, win, energy, lag);
                if corr > best_corr {
                    best_corr = corr;
                    best_lag = lag;
                }
                lag += 2;
            }
            if best_lag > 0 {
                let fine_lo = best_lag.saturating_sub(1).max(min_lag);
                let fine_hi = (best_lag + 1).min(max_lag);
                for fl in fine_lo..=fine_hi {
                    if fl == best_lag {
                        continue;
                    }
                    let corr = frame_lag_corr(pcm, offset, win, energy, fl);
                    if corr > best_corr {
                        best_corr = corr;
                        best_lag = fl;
                    }
                }
                let mut fundamental_lag = best_lag;
                let mut fundamental_corr = best_corr;
                for div in [4usize, 3, 2] {
                    let cand = (best_lag + div / 2) / div;
                    if cand < min_lag {
                        continue;
                    }
                    let h_lo = cand.saturating_sub(1).max(min_lag);
                    let h_hi = (cand + 1).min(max_lag);
                    let mut best_sub_lag = 0usize;
                    let mut best_sub_corr = 0.0_f32;
                    for sl in h_lo..=h_hi {
                        let corr = frame_lag_corr(pcm, offset, win, energy, sl);
                        if corr > best_sub_corr {
                            best_sub_corr = corr;
                            best_sub_lag = sl;
                        }
                    }
                    if best_sub_lag > 0 && best_sub_corr >= best_corr * 0.96 {
                        fundamental_lag = best_sub_lag;
                        fundamental_corr = best_sub_corr;
                        break;
                    }
                }
                best_lag = fundamental_lag;
                best_corr = fundamental_corr;
            }
            if best_corr >= 0.42 && best_lag > 0 {
                estimates.push(16_000.0 / best_lag as f32);
            }
        }
        offset += hop;
    }
    if estimates.is_empty() {
        return 0.0;
    }
    estimates.sort_by(|a, b| a.total_cmp(b));
    estimates[estimates.len() / 2]
}

#[derive(Clone, Copy, Debug)]
pub struct DoaEstimate {
    pub azimuth_deg: f32,
    pub confidence: f32,
    pub uncertainty_deg: f32,
    pub alt_azimuth_deg: Option<f32>,
    pub tdoa_us: f32,
    pub channels_independent: bool,
}

pub fn normalize_angle_deg(a: f32) -> f32 {
    let mut x = (a + 180.0) % 360.0;
    if x < 0.0 {
        x += 360.0;
    }
    x - 180.0
}

pub fn band_limited_gcc_phat_doa_48k(
    left: &[f32],
    right: &[f32],
    mic_spacing_m: f32,
) -> DoaEstimate {
    let n = 1024usize;
    if left.len() < n || right.len() < n || !mic_spacing_m.is_finite() || mic_spacing_m < 0.02 {
        return DoaEstimate {
            azimuth_deg: 0.0,
            confidence: 0.0,
            uncertainty_deg: 45.0,
            alt_azimuth_deg: None,
            tdoa_us: 0.0,
            channels_independent: false,
        };
    }

    let mut diff_energy = 0.0_f32;
    let mut sum_energy = 0.0_f32;
    for i in 0..n {
        let d = left[i] - right[i];
        let s = left[i] + right[i];
        diff_energy += d * d;
        sum_energy += s * s;
    }
    let channels_independent = sum_energy > 1e-7 && (diff_energy / (sum_energy + 1e-9)) > 1e-4;
    if !channels_independent {
        return DoaEstimate {
            azimuth_deg: 0.0,
            confidence: 0.0,
            uncertainty_deg: 45.0,
            alt_azimuth_deg: None,
            tdoa_us: 0.0,
            channels_independent: false,
        };
    }

    let mut xl_re = vec![0.0_f32; n];
    let mut xl_im = vec![0.0_f32; n];
    let mut xr_re = vec![0.0_f32; n];
    let mut xr_im = vec![0.0_f32; n];
    for i in 0..n {
        let w = 0.5 - 0.5 * (2.0 * PI * i as f32 / (n - 1) as f32).cos();
        xl_re[i] = left[i] * w;
        xr_re[i] = right[i] * w;
    }

    fft_radix2(&mut xl_re, &mut xl_im, false);
    fft_radix2(&mut xr_re, &mut xr_im, false);

    let bin_low = ((300.0 * n as f32) / MIXER_SAMPLE_RATE as f32).ceil() as usize;
    let bin_high = ((1100.0 * n as f32) / MIXER_SAMPLE_RATE as f32).floor() as usize;

    let mut peak_mag = 0.0_f32;
    for k in bin_low..=bin_high.min(n / 2) {
        let re = xl_re[k] * xr_re[k] + xl_im[k] * xr_im[k];
        let im = xl_im[k] * xr_re[k] - xl_re[k] * xr_im[k];
        let mag = (re * re + im * im).sqrt();
        if mag > peak_mag {
            peak_mag = mag;
        }
    }
    let wiener_floor = (peak_mag * 0.02).max(1e-7);

    let mut cc_re = vec![0.0_f32; n];
    let mut cc_im = vec![0.0_f32; n];
    for k in bin_low..=bin_high.min(n / 2) {
        let re = xl_re[k] * xr_re[k] + xl_im[k] * xr_im[k];
        let im = xl_im[k] * xr_re[k] - xl_re[k] * xr_im[k];
        let mag = (re * re + im * im).sqrt() + wiener_floor;
        let nr = re / mag;
        let ni = im / mag;
        cc_re[k] = nr;
        cc_im[k] = ni;
        if k > 0 && k < n / 2 {
            cc_re[n - k] = nr;
            cc_im[n - k] = -ni;
        }
    }

    fft_radix2(&mut cc_re, &mut cc_im, true);

    let max_lag = ((mic_spacing_m / SPEED_OF_SOUND_MPS) * MIXER_SAMPLE_RATE as f32).ceil() as isize;
    let max_lag = max_lag.clamp(1, 48);

    let mut best_lag = 0isize;
    let mut best_val = f32::NEG_INFINITY;
    for lag in -max_lag..=max_lag {
        let idx = ((lag + n as isize) as usize) % n;
        let v = cc_re[idx];
        if v > best_val {
            best_val = v;
            best_lag = lag;
        }
    }
    let rms_all = (cc_re.iter().map(|&v| v * v).sum::<f32>() / n as f32).sqrt().max(1e-6);

    let idx_m = ((best_lag - 1 + n as isize) as usize) % n;
    let idx_0 = ((best_lag + n as isize) as usize) % n;
    let idx_p = ((best_lag + 1 + n as isize) as usize) % n;
    let ym = cc_re[idx_m];
    let y0 = cc_re[idx_0];
    let yp = cc_re[idx_p];
    let denom = ym - 2.0 * y0 + yp;
    let frac = if denom.abs() > 1e-8 {
        (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let lag_samples = best_lag as f32 + frac;
    let tau_s = lag_samples / MIXER_SAMPLE_RATE as f32;
    let sin_theta = ((tau_s * SPEED_OF_SOUND_MPS) / mic_spacing_m).clamp(-1.0, 1.0);
    let azimuth_deg = sin_theta.asin().to_degrees();
    let psr = (best_val / rms_all).max(0.0);
    let confidence = ((psr - 2.0) / 8.0).clamp(0.0, 1.0);
    let uncertainty_deg = (42.0 - 26.0 * confidence).clamp(14.0, 45.0);
    let alt_azimuth_deg = if confidence >= 0.25 && azimuth_deg.abs() < 80.0 {
        Some(normalize_angle_deg(180.0 - azimuth_deg))
    } else {
        None
    };

    DoaEstimate {
        azimuth_deg,
        confidence,
        uncertainty_deg,
        alt_azimuth_deg,
        tdoa_us: tau_s * 1_000_000.0,
        channels_independent: true,
    }
}

fn fft_radix2(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / len as f32;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len / 2;
        for i in (0..n).step_by(len) {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let vr = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let vi = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + vr;
                im[i + k] = u_im + vi;
                re[i + k + half] = u_re - vr;
                im[i + k + half] = u_im - vi;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f32;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

#[derive(Clone)]
pub struct BinauralHrtfPanner {
    target_azimuth_deg: f32,
    current_azimuth_deg: f32,
    delay_l: f32,
    delay_r: f32,
    gain_l: f32,
    gain_r: f32,
    shadow_l: f32,
    shadow_r: f32,
    ring_l: [f32; DELAY_RING_LEN],
    ring_r: [f32; DELAY_RING_LEN],
    write_pos: usize,
    lp_l: f32,
    lp_r: f32,
}

impl BinauralHrtfPanner {
    pub fn new(azimuth_deg: f32) -> Self {
        let az = if azimuth_deg.is_finite() {
            azimuth_deg.clamp(-85.0, 85.0)
        } else {
            0.0
        };
        let mut p = Self {
            target_azimuth_deg: az,
            current_azimuth_deg: az,
            delay_l: 2.0,
            delay_r: 2.0,
            gain_l: 1.0,
            gain_r: 1.0,
            shadow_l: 1.08,
            shadow_r: 1.08,
            ring_l: [0.0; DELAY_RING_LEN],
            ring_r: [0.0; DELAY_RING_LEN],
            write_pos: 0,
            lp_l: 0.0,
            lp_r: 0.0,
        };
        p.recompute_coeffs();
        p
    }

    fn recompute_coeffs(&mut self) {
        let rad = self.current_azimuth_deg.to_radians();
        let itd_s = (HEAD_RADIUS_M / SPEED_OF_SOUND_MPS) * (rad.abs() + rad.abs().sin());
        let itd_samples = (itd_s * MIXER_SAMPLE_RATE as f32).clamp(0.0, 48.0);
        if rad < 0.0 {
            self.delay_l = 2.0_f32;
            self.delay_r = 2.0 + itd_samples;
        } else {
            self.delay_l = 2.0 + itd_samples;
            self.delay_r = 2.0_f32;
        }
        let s = rad.sin();
        self.gain_l = (1.0 - 0.36 * s).clamp(0.42, 1.25);
        self.gain_r = (1.0 + 0.36 * s).clamp(0.42, 1.25);
        self.shadow_l = if rad > 0.0 { (1.0 - 0.62 * s).clamp(0.32, 1.0) } else { 1.08 };
        self.shadow_r = if rad < 0.0 { (1.0 + 0.62 * s).clamp(0.32, 1.0) } else { 1.08 };
    }

    pub fn set_azimuth_deg(&mut self, azimuth_deg: f32) {
        self.target_azimuth_deg = if azimuth_deg.is_finite() {
            azimuth_deg.clamp(-85.0, 85.0)
        } else {
            0.0
        };
    }

    pub fn current_azimuth_deg(&self) -> f32 {
        self.current_azimuth_deg
    }

    pub fn reset(&mut self) {
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.write_pos = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    pub fn process_sample(&mut self, x: f32) -> (f32, f32) {
        let x = if x.is_finite() { x } else { 0.0 };
        if self.target_azimuth_deg != self.current_azimuth_deg {
            let max_step = 30.0 / MIXER_SAMPLE_RATE as f32;
            let diff = self.target_azimuth_deg - self.current_azimuth_deg;
            if diff.abs() <= max_step {
                self.current_azimuth_deg = self.target_azimuth_deg;
            } else {
                self.current_azimuth_deg += diff.signum() * max_step;
            }
            self.recompute_coeffs();
        }

        let lp_alpha = 0.18_f32;
        self.lp_l += lp_alpha * (x - self.lp_l);
        self.lp_r += lp_alpha * (x - self.lp_r);
        let hf_l = x - self.lp_l;
        let hf_r = x - self.lp_r;

        let shaped_l = (self.lp_l + hf_l * self.shadow_l) * self.gain_l;
        let shaped_r = (self.lp_r + hf_r * self.shadow_r) * self.gain_r;

        self.ring_l[self.write_pos] = shaped_l;
        self.ring_r[self.write_pos] = shaped_r;

        let out_l = read_frac_delay(&self.ring_l, self.write_pos, self.delay_l);
        let out_r = read_frac_delay(&self.ring_r, self.write_pos, self.delay_r);

        self.write_pos = (self.write_pos + 1) & DELAY_RING_MASK;
        (out_l, out_r)
    }
}

fn read_frac_delay(ring: &[f32; DELAY_RING_LEN], write_pos: usize, delay: f32) -> f32 {
    let d_int = delay.floor() as usize;
    let frac = delay - d_int as f32;
    let i0 = write_pos.wrapping_sub(d_int) & DELAY_RING_MASK;
    let i1 = write_pos.wrapping_sub(d_int + 1) & DELAY_RING_MASK;
    ring[i0] * (1.0 - frac) + ring[i1] * frac
}

struct MixerTrack {
    track_id: u32,
    epoch: u64,
    queue_48k: VecDeque<f32>,
    panner: BinauralHrtfPanner,
    played_samples_48k: u64,
    total_pushed_samples_48k: u64,
    fade_remaining: usize,
    held_frames: usize,
    muted: bool,
    last_src_sample: f32,
}

impl MixerTrack {
    fn new(track_id: u32, azimuth_deg: f32) -> Self {
        Self {
            track_id,
            epoch: 0,
            queue_48k: VecDeque::with_capacity(48_000),
            panner: BinauralHrtfPanner::new(azimuth_deg),
            played_samples_48k: 0,
            total_pushed_samples_48k: 0,
            fade_remaining: 0,
            held_frames: 0,
            muted: false,
            last_src_sample: 0.0,
        }
    }

    fn is_active(&self) -> bool {
        !self.queue_48k.is_empty()
    }

    fn remaining_samples(&self) -> usize {
        self.queue_48k.len()
    }

    fn played_ms(&self) -> u64 {
        (self.played_samples_48k * 1000) / MIXER_SAMPLE_RATE as u64
    }
}

#[derive(Clone, Debug)]
pub struct TrackPlaybackSnapshot {
    pub track_id: u32,
    pub played_ms: u64,
    pub remaining_ms: u64,
    pub azimuth_deg: f32,
    pub active: bool,
    pub waiting_for_turn: bool,
}

pub struct SpatialMixer {
    tracks: Vec<MixerTrack>,
    last_epoch: HashMap<u32, u64>,
    primary_track_id: Option<u32>,
    focused_track_id: Option<u32>,
    policy: PriorityPolicy,
    spatial_bypass: bool,
    background_duck_gain: f32,
}

impl Default for SpatialMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl SpatialMixer {
    pub fn new() -> Self {
        Self {
            tracks: Vec::new(),
            last_epoch: HashMap::new(),
            primary_track_id: None,
            focused_track_id: None,
            policy: PriorityPolicy::SmartStagger,
            spatial_bypass: false,
            background_duck_gain: 0.25,
        }
    }

    pub fn set_policy(&mut self, policy: PriorityPolicy) {
        self.policy = policy;
    }

    pub fn set_spatial_bypass(&mut self, bypass: bool) {
        self.spatial_bypass = bypass;
    }

    pub fn set_focus_track(&mut self, track_id: Option<u32>) {
        self.focused_track_id = track_id;
    }

    pub fn focused_track(&self) -> Option<u32> {
        self.focused_track_id
    }

    pub fn set_track_muted(&mut self, track_id: u32, muted: bool) {
        if let Some(t) = self.tracks.iter_mut().find(|t| t.track_id == track_id) {
            t.muted = muted;
        }
    }

    pub fn set_track_azimuth(&mut self, track_id: u32, azimuth_deg: f32) {
        if let Some(t) = self.tracks.iter_mut().find(|t| t.track_id == track_id) {
            t.panner.set_azimuth_deg(azimuth_deg);
        }
    }

    pub fn push_pcm24k_mono(
        &mut self,
        track_id: u32,
        epoch: u64,
        pcm24k: &[f32],
        azimuth_deg: f32,
    ) {
        if pcm24k.is_empty() {
            return;
        }
        if let Some(&prev_ep) = self.last_epoch.get(&track_id) {
            if epoch < prev_ep {
                return;
            }
        }
        let pos = self.tracks.iter().position(|t| t.track_id == track_id);
        let idx = match pos {
            Some(i) => i,
            None => {
                if self.tracks.len() >= MAX_SPATIAL_TRACKS {
                    if let Some(idle_i) = self.tracks.iter().position(|t| !t.is_active()) {
                        self.tracks[idle_i] = MixerTrack::new(track_id, azimuth_deg);
                        idle_i
                    } else {
                        return;
                    }
                } else {
                    self.tracks.push(MixerTrack::new(track_id, azimuth_deg));
                    self.tracks.len() - 1
                }
            }
        };

        let track = &mut self.tracks[idx];
        if epoch < track.epoch {
            return;
        }
        self.last_epoch.insert(track_id, epoch);
        track.panner.set_azimuth_deg(azimuth_deg);
        let first_s = if pcm24k[0].is_finite() { pcm24k[0] } else { 0.0 };
        if epoch > track.epoch {
            track.queue_48k.clear();
            track.queue_48k.shrink_to(48_000);
            track.epoch = epoch;
            track.played_samples_48k = 0;
            track.total_pushed_samples_48k = 0;
            track.held_frames = 0;
            track.fade_remaining = 0;
            track.last_src_sample = first_s;
        }

        for &raw in pcm24k {
            let s = if raw.is_finite() { raw } else { 0.0 };
            let mid = 0.5 * (track.last_src_sample + s);
            track.queue_48k.push_back(mid);
            track.queue_48k.push_back(s);
            track.last_src_sample = s;
            track.total_pushed_samples_48k += 2;
        }

        if self.primary_track_id.is_none() {
            self.primary_track_id = Some(track_id);
        }
    }

    pub fn forget_track(&mut self, track_id: u32) {
        let _ = self.barge_in_track(track_id);
        self.last_epoch.remove(&track_id);
    }

    pub fn reset(&mut self) {
        self.tracks.clear();
        self.last_epoch.clear();
        self.primary_track_id = None;
        self.focused_track_id = None;
    }

    pub fn barge_in_track(&mut self, track_id: u32) -> u64 {
        let Some(track) = self.tracks.iter_mut().find(|t| t.track_id == track_id) else {
            return 0;
        };
        let played = track.played_ms();
        let next_ep = track.epoch.saturating_add(1);
        track.epoch = next_ep;
        self.last_epoch.insert(track_id, next_ep);
        let keep = track.queue_48k.len().min(FADE_OUT_SAMPLES_48K);
        track.queue_48k.truncate(keep);
        track.fade_remaining = keep;
        played
    }

    pub fn stop_all_immediate(&mut self) {
        for track in &mut self.tracks {
            track.queue_48k.clear();
            track.queue_48k.shrink_to(48_000);
            track.fade_remaining = 0;
            track.held_frames = 0;
            track.panner.reset();
        }
        self.primary_track_id = None;
    }

    pub fn has_active_audio(&self) -> bool {
        self.tracks.iter().any(|t| t.is_active())
    }

    pub fn render_block_48k_f32(&mut self, out_interleaved: &mut [f32]) -> Vec<TrackPlaybackSnapshot> {
        let frames = out_interleaved.len() / 2;
        out_interleaved.fill(0.0);

        if let Some(pid) = self.primary_track_id {
            let still_active = self.tracks.iter().any(|t| t.track_id == pid && t.is_active());
            if !still_active {
                self.primary_track_id = self.tracks.iter().find(|t| t.is_active()).map(|t| t.track_id);
            }
        } else {
            self.primary_track_id = self.tracks.iter().find(|t| t.is_active()).map(|t| t.track_id);
        }

        let effective_primary = self
            .focused_track_id
            .filter(|fid| self.tracks.iter().any(|t| t.track_id == *fid && t.is_active()))
            .or(self.primary_track_id);

        let primary_remaining = effective_primary
            .and_then(|pid| self.tracks.iter().find(|t| t.track_id == pid))
            .map(|t| t.remaining_samples())
            .unwrap_or(0);

        for track in &mut self.tracks {
            if !track.is_active() {
                continue;
            }
            let is_primary = Some(track.track_id) == effective_primary;
            let is_short = track.total_pushed_samples_48k <= SHORT_INTERJECTION_MAX_SAMPLES_48K as u64;

            if !is_primary
                && self.policy == PriorityPolicy::SmartStagger
                && !is_short
                && primary_remaining > SOFT_TAIL_SAMPLES_48K
                && track.held_frames < MAX_STAGGER_HOLD_FRAMES
            {
                track.held_frames += frames;
                continue;
            }

            let gain = if track.muted {
                0.0
            } else if is_primary {
                1.0
            } else if is_short {
                0.50
            } else {
                match self.policy {
                    PriorityPolicy::Simultaneous => 0.85,
                    PriorityPolicy::FocusDuck => self.background_duck_gain,
                    PriorityPolicy::SmartStagger => 0.72,
                }
            };

            for f in 0..frames {
                let Some(mut sample) = track.queue_48k.pop_front() else {
                    break;
                };
                if track.fade_remaining > 0 {
                    let env = 0.5
                        * (1.0
                            - (PI * track.fade_remaining as f32 / FADE_OUT_SAMPLES_48K as f32).cos());
                    sample *= env;
                    track.fade_remaining -= 1;
                }
                track.played_samples_48k += 1;
                let scaled = sample * gain;
                if self.spatial_bypass {
                    out_interleaved[f * 2] += scaled;
                    out_interleaved[f * 2 + 1] += scaled;
                } else {
                    let (l, r) = track.panner.process_sample(scaled);
                    out_interleaved[f * 2] += l;
                    out_interleaved[f * 2 + 1] += r;
                }
            }
        }

        let knee = 0.88_f32;
        let headroom = 1.0 - knee;
        for s in out_interleaved.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            } else if s.abs() > knee {
                *s = s.signum() * (knee + headroom * ((s.abs() - knee) / headroom).tanh());
            }
        }

        self.tracks
            .iter()
            .map(|t| TrackPlaybackSnapshot {
                track_id: t.track_id,
                played_ms: t.played_ms(),
                remaining_ms: (t.remaining_samples() as u64 * 1000) / MIXER_SAMPLE_RATE as u64,
                azimuth_deg: t.panner.current_azimuth_deg(),
                active: t.is_active(),
                waiting_for_turn: t.is_active() && t.played_samples_48k == 0 && t.held_frames > 0,
            })
            .collect()
    }
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v
        .iter()
        .map(|&x| if x.is_finite() { x * x } else { 0.0 })
        .sum::<f32>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-8 {
        return Vec::new();
    }
    v.iter()
        .map(|&x| if x.is_finite() { x / norm } else { 0.0 })
        .collect()
}

fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_conference_table_decouples_spatial_seats_from_physical_doa() {
        let mut reg = SpeakerRegistry::default();
        let emb_a = vec![1.0, 0.0, 0.0, 0.0];
        let emb_b = vec![0.0, 1.0, 0.0, 0.0];

        let a1 = reg.assign_or_create(&emb_a, 120.0, None, 0.0);
        let b1 = reg.assign_or_create(&emb_b, 210.0, None, 0.0);
        let a2 = reg.assign_or_create(&emb_a, 125.0, Some(60.0), 0.9);

        assert_eq!(a1.speaker_id, 0);
        assert_eq!(a1.seat_label, "L");
        assert_eq!(b1.speaker_id, 1);
        assert_eq!(b1.seat_label, "R");
        assert_ne!(a1.voice_slot, b1.voice_slot);
        assert!(!a2.is_new);
        assert_eq!(a2.speaker_id, 0);
        assert_eq!(a2.azimuth_deg, a1.azimuth_deg);
    }

    #[test]
    fn band_limited_gcc_phat_detects_lag_and_rejects_duplicated_mono() {
        let n = 1024usize;
        let mut left = vec![0.0_f32; n];
        let mut right = vec![0.0_f32; n];
        let delay = 10usize;
        for i in 0..n {
            let t = i as f32 / MIXER_SAMPLE_RATE as f32;
            let mut sig = 0.0_f32;
            for h in 2..=8 {
                let f = 140.0 * h as f32 + 120.0 * (2.0 * PI * 3.0 * t).sin();
                sig += (2.0 * PI * f * t + h as f32 * 0.7).sin() / (h as f32).sqrt();
            }
            left[i] = sig * 0.2;
            if i >= delay {
                right[i] = left[i - delay];
            }
        }
        let est = band_limited_gcc_phat_doa_48k(&left, &right, 0.15);
        assert!(est.channels_independent);
        assert!(est.azimuth_deg < -15.0, "expected left azimuth, got {}", est.azimuth_deg);
        assert!(est.confidence > 0.3);

        let dup = band_limited_gcc_phat_doa_48k(&left, &left, 0.15);
        assert!(!dup.channels_independent);
        assert_eq!(dup.confidence, 0.0);
    }

    #[test]
    fn binaural_panner_produces_distinct_itd_and_ild_for_left_vs_right() {
        let mut pan_l = BinauralHrtfPanner::new(-35.0);
        let mut pan_r = BinauralHrtfPanner::new(35.0);
        let mut el_l = 0.0_f32;
        let mut er_l = 0.0_f32;
        let mut el_r = 0.0_f32;
        let mut er_r = 0.0_f32;
        for i in 0..4800 {
            let t = i as f32 / MIXER_SAMPLE_RATE as f32;
            let x = 0.4 * (2.0 * PI * 2400.0 * t).sin() + 0.3 * (2.0 * PI * 600.0 * t).sin();
            let (ll, lr) = pan_l.process_sample(x);
            let (rl, rr) = pan_r.process_sample(x);
            el_l += ll * ll;
            er_l += lr * lr;
            el_r += rl * rl;
            er_r += rr * rr;
        }
        let ild_left_db = 10.0 * (el_l / er_l).log10();
        let ild_right_db = 10.0 * (el_r / er_r).log10();
        assert!(ild_left_db > 2.5, "expected positive L ILD, got {}", ild_left_db);
        assert!(ild_right_db < -2.5, "expected negative R ILD, got {}", ild_right_db);
    }

    #[test]
    fn smart_stagger_and_per_track_barge_in_prevent_dropped_speakers() {
        let mut mixer = SpatialMixer::new();
        mixer.set_policy(PriorityPolicy::SmartStagger);
        let long_a = vec![0.25_f32; 48_000];
        let long_b = vec![0.25_f32; 48_000];
        mixer.push_pcm24k_mono(0, 1, &long_a, -35.0);
        mixer.push_pcm24k_mono(1, 2, &long_b, 35.0);

        let mut buf = vec![0.0_f32; MIXER_BLOCK_FRAMES * 2];
        let snap1 = mixer.render_block_48k_f32(&mut buf);
        let t0 = snap1.iter().find(|s| s.track_id == 0).unwrap();
        let t1 = snap1.iter().find(|s| s.track_id == 1).unwrap();
        assert!(t0.played_ms >= 19);
        assert_eq!(t1.played_ms, 0);

        let cut_ms = mixer.barge_in_track(0);
        assert!(cut_ms >= 19);
        for _ in 0..3 {
            let _ = mixer.render_block_48k_f32(&mut buf);
        }
        let snap_after = mixer.render_block_48k_f32(&mut buf);
        let t1_after = snap_after.iter().find(|s| s.track_id == 1).unwrap();
        assert!(t1_after.played_ms > 0);
        assert!(!t1_after.waiting_for_turn);
    }

    #[test]
    fn speaker_registry_detects_borderline_match_and_merges_speakers() {
        let mut reg = SpeakerRegistry::default();
        let emb_a = vec![1.0, 0.0, 0.0, 0.0];
        let emb_near = vec![0.40, 0.9165, 0.0, 0.0];

        let a = reg.assign_or_create(&emb_a, 140.0, None, 0.0);
        let b = reg.assign_or_create(&emb_near, 145.0, None, 0.0);
        assert!(b.is_new);
        assert_eq!(b.possible_match_speaker_id, Some(a.speaker_id));
        assert!(b.possible_match_similarity >= SOFT_MERGE_MIN_SIM);
        assert_eq!(reg.len(), 2);

        assert!(reg.merge_speakers(b.speaker_id, a.speaker_id));
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn empty_embedding_reuses_single_fallback_without_corrupting_real_speakers() {
        let mut reg = SpeakerRegistry::default();
        let real_a = vec![1.0, 0.0, 0.0, 0.0];
        let a = reg.assign_or_create(&real_a, 130.0, None, 0.0);
        for _ in 0..8 {
            let e = reg.assign_or_create(&[], 140.0, None, 0.0);
            assert_ne!(e.speaker_id, a.speaker_id);
        }
        assert_eq!(reg.len(), 2);
    }

    #[test]
    fn unlimited_distinct_speakers_beyond_six_never_mismatch_or_corrupt_centroids() {
        let mut reg = SpeakerRegistry::default();
        let dim = 12usize;
        let mut assigned_ids = Vec::new();
        for i in 0..dim {
            let mut emb = vec![0.0_f32; dim];
            emb[i] = 1.0;
            let res = reg.assign_or_create(&emb, 110.0 + (i as f32) * 15.0, None, 0.0);
            assert!(res.is_new, "speaker {} should be new", i);
            assert_eq!(res.speaker_id, i as u32);
            assigned_ids.push(res.speaker_id);
        }
        assert_eq!(reg.len(), dim);
        for i in 0..dim {
            let mut emb = vec![0.0_f32; dim];
            emb[i] = 1.0;
            let again = reg.assign_or_create(&emb, 110.0 + (i as f32) * 15.0, None, 0.0);
            assert!(!again.is_new);
            assert_eq!(again.speaker_id, assigned_ids[i]);
            assert!(again.cosine_similarity > 0.99);
        }
    }

    #[test]
    fn spatial_mixer_rejects_stale_epoch_and_clears_queue_on_new_epoch() {
        let mut mixer = SpatialMixer::new();
        mixer.push_pcm24k_mono(0, 2, &[0.5_f32; 480], -35.0);
        mixer.push_pcm24k_mono(0, 1, &[0.9_f32; 480], -35.0);
        let mut buf = vec![0.0_f32; MIXER_BLOCK_FRAMES * 2];
        let snap1 = mixer.render_block_48k_f32(&mut buf);
        assert_eq!(snap1[0].remaining_ms, 0);
        mixer.push_pcm24k_mono(0, 2, &[0.2_f32; 2400], -35.0);
        mixer.push_pcm24k_mono(0, 3, &[0.3_f32; 240], -35.0);
        let snap2 = mixer.render_block_48k_f32(&mut buf);
        assert_eq!(snap2[0].remaining_ms, 0);
    }

    #[test]
    fn soft_clipper_is_continuous_at_knee_and_bounded() {
        let mut mixer = SpatialMixer::new();
        mixer.set_spatial_bypass(true);
        let ramp: Vec<f32> = (0..480).map(|i| 0.80 + (i as f32) * 0.002).collect();
        mixer.push_pcm24k_mono(0, 1, &ramp, 0.0);
        let mut buf = vec![0.0_f32; MIXER_BLOCK_FRAMES * 2];
        let _ = mixer.render_block_48k_f32(&mut buf);
        let left: Vec<f32> = buf.iter().step_by(2).copied().collect();
        for w in left.windows(2) {
            assert!(w[0].is_finite() && w[1].is_finite());
            assert!(w[1] <= 1.0 && w[1] >= -1.0);
            assert!(w[1] + 1e-5 >= w[0], "non-monotonic soft clip: {} -> {}", w[0], w[1]);
            assert!((w[1] - w[0]).abs() < 0.01, "discontinuity in soft clip: {} -> {}", w[0], w[1]);
        }
    }

    #[test]
    fn binaural_panner_and_l2_normalize_are_immune_to_nan() {
        let mut panner = BinauralHrtfPanner::new(f32::NAN);
        let (l0, r0) = panner.process_sample(f32::NAN);
        let (l1, r1) = panner.process_sample(f32::INFINITY);
        let (l2, r2) = panner.process_sample(0.25);
        assert!(l0.is_finite() && r0.is_finite());
        assert!(l1.is_finite() && r1.is_finite());
        assert!(l2.is_finite() && r2.is_finite());

        let norm = l2_normalize(&[3.0, f32::NAN, 4.0, f32::INFINITY]);
        assert_eq!(norm.len(), 4);
        assert!(norm.iter().all(|v| v.is_finite()));
        assert!((norm[0] - 0.6).abs() < 1e-5);
        assert_eq!(norm[1], 0.0);
        assert!((norm[2] - 0.8).abs() < 1e-5);
        assert_eq!(norm[3], 0.0);
    }

    #[test]
    fn spatial_mixer_rejects_stale_epoch_even_after_track_eviction() {
        let mut mixer = SpatialMixer::new();
        mixer.push_pcm24k_mono(0, 5, &[0.4_f32; 480], -35.0);
        let mut buf = vec![0.0_f32; MIXER_BLOCK_FRAMES * 2];
        let _ = mixer.render_block_48k_f32(&mut buf);
        assert!(!mixer.has_active_audio());

        for tid in 1..=(MAX_SPATIAL_TRACKS as u32) {
            mixer.push_pcm24k_mono(tid, 1, &[0.2_f32; 480], 0.0);
            let _ = mixer.render_block_48k_f32(&mut buf);
        }

        mixer.push_pcm24k_mono(0, 4, &[0.9_f32; 480], -35.0);
        assert!(!mixer.has_active_audio());

        mixer.push_pcm24k_mono(0, 5, &[0.3_f32; 480], -35.0);
        assert!(mixer.has_active_audio());
    }

    #[test]
    fn fast_estimate_f0_hz_recovers_fundamental_on_long_signal() {
        let n = 64_000usize;
        for &target_hz in &[110.0_f32, 180.0_f32, 240.0_f32] {
            let pcm: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / 16_000.0;
                    0.35 * (2.0 * PI * target_hz * t).sin()
                        + 0.15 * (2.0 * PI * 2.0 * target_hz * t).sin()
                })
                .collect();
            let f0 = estimate_f0_hz(&pcm);
            assert!((f0 - target_hz).abs() < 5.0, "expected ~{} Hz, got {} Hz", target_hz, f0);
        }
    }

    #[test]
    fn band_limited_gcc_phat_rejects_non_finite_mic_spacing() {
        let n = 1024usize;
        let left: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).sin() * 0.3).collect();
        let right: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05 + 0.4).sin() * 0.3).collect();
        for spacing in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.1] {
            let est = band_limited_gcc_phat_doa_48k(&left, &right, spacing);
            assert!(est.azimuth_deg.is_finite());
            assert!(est.confidence.is_finite());
            assert!(est.uncertainty_deg.is_finite());
            assert!(est.tdoa_us.is_finite());
            assert_eq!(est.azimuth_deg, 0.0);
            assert_eq!(est.confidence, 0.0);
            assert_eq!(est.uncertainty_deg, 45.0);
            assert_eq!(est.alt_azimuth_deg, None);
            assert!(!est.channels_independent);
        }
    }

    #[test]
    fn speaker_registry_v2_supports_cannot_link_undo_merge_and_explicit_split() {
        let mut reg = SpeakerRegistry::default();
        reg.set_embedding_profile("redimnet2");
        let a = reg.assign_or_create_with_quality(&[1.0, 0.0, 0.0, 0.0], 130.0, 2600, 22.0, 0.0, None, 0.0);
        let b = reg.assign_or_create_with_quality(&[0.29, 0.957, 0.0, 0.0], 135.0, 1400, 14.0, 0.0, None, 0.0);
        assert!(b.is_new);
        assert_eq!(b.possible_match_speaker_id, Some(a.speaker_id));
        assert!(b.possible_match_confidence >= 0.50 && b.possible_match_confidence <= 0.95);

        assert!(reg.mark_speakers_different(b.speaker_id, a.speaker_id));
        assert!(reg.is_cannot_linked(a.speaker_id, b.speaker_id));

        assert!(reg.merge_speakers(b.speaker_id, a.speaker_id));
        assert_eq!(reg.len(), 1);
        assert!(!reg.contains_speaker(b.speaker_id));

        let undone = reg.undo_last_merge();
        assert_eq!(undone, Some((b.speaker_id, a.speaker_id)));
        assert_eq!(reg.len(), 2);
        assert!(reg.contains_speaker(b.speaker_id));
        assert!(reg.is_cannot_linked(a.speaker_id, b.speaker_id));
        assert_eq!(reg.undo_last_merge(), None);

        let split = reg.create_explicit_speaker(&[1.0, 0.0, 0.0, 0.0], 130.0, None, 0.0);
        assert!(split.is_new);
        assert_eq!(reg.len(), 3);
    }

    #[test]
    fn speaker_registry_v2_multi_prototype_handles_intra_speaker_variation() {
        let mut reg = SpeakerRegistry::default();
        reg.set_embedding_profile("redimnet2");
        let a1 = reg.assign_or_create_with_quality(&[1.0, 0.0, 0.0, 0.0], 210.0, 3000, 25.0, 0.0, None, 0.0);
        let _b1 = reg.assign_or_create_with_quality(&[0.0, 0.0, 1.0, 0.0], 115.0, 3000, 25.0, 0.0, None, 0.0);
        let a2 = reg.assign_or_create_with_quality(&[0.72, 0.694, 0.0, 0.0], 215.0, 2800, 24.0, 0.0, None, 0.0);
        assert!(!a2.is_new);
        assert_eq!(a2.speaker_id, a1.speaker_id);
        let a3 = reg.assign_or_create_with_quality(&[0.45, 0.893, 0.0, 0.0], 212.0, 1200, 12.0, 0.0, None, 0.0);
        assert!(!a3.is_new);
        assert_eq!(a3.speaker_id, a1.speaker_id);
    }
}
