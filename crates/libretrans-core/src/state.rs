use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::chunker::{ClauseChunker, PrefixStabilizer};
use crate::types::{Epoch, ItemId, Millis, ResponseId};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionPhase {
    Pending,
    Active { created_at_ms: Millis },
    Terminated { reason: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VadPhase {
    Silent,
    Speaking { item_id: ItemId, audio_start_ms: Millis },
    Stopped { item_id: ItemId, audio_end_ms: Millis },
}

#[derive(Clone, Debug)]
pub enum RespPhase {
    None,
    Predicted {
        id: ResponseId,
        item_id: ItemId,
        epoch: Epoch,
        eou_score: f32,
    },
    Created {
        id: ResponseId,
        item_id: ItemId,
        epoch: Epoch,
    },
    Streaming {
        id: ResponseId,
        item_id: ItemId,
        epoch: Epoch,
        played_ms: Arc<AtomicU64>,
    },
    Drain {
        id: ResponseId,
        item_id: ItemId,
        epoch: Epoch,
        played_ms: Arc<AtomicU64>,
        planned_ms: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InvariantViolation {
    MutualExclusionVadResp,
    EpochNotMonotonic { prev: Epoch, cur: Epoch },
    IllegalRespTransition { from: &'static str, to: &'static str },
    SessionRewind,
}

pub struct SessionState {
    pub session: SessionPhase,
    pub vad: VadPhase,
    pub resp: RespPhase,
    pub last_epoch: Epoch,
}

impl Default for SessionState {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionState {
    pub fn new() -> Self {
        Self {
            session: SessionPhase::Pending,
            vad: VadPhase::Silent,
            resp: RespPhase::None,
            last_epoch: Epoch::zero(),
        }
    }

    pub fn activate(&mut self, now: Millis) -> Result<(), InvariantViolation> {
        if !matches!(self.session, SessionPhase::Pending) {
            return Err(InvariantViolation::SessionRewind);
        }
        self.session = SessionPhase::Active { created_at_ms: now };
        self.check_invariants()
    }

    pub fn terminate(&mut self, reason: impl Into<String>) -> Result<(), InvariantViolation> {
        self.session = SessionPhase::Terminated {
            reason: reason.into(),
        };
        self.resp = RespPhase::None;
        self.check_invariants()
    }

    pub fn on_vad_speech_started(
        &mut self,
        item_id: ItemId,
        audio_start_ms: Millis,
    ) -> Result<Option<(ResponseId, u64)>, InvariantViolation> {
        let barge_in = match &self.resp {
            RespPhase::None => None,
            RespPhase::Predicted { .. } => {
                self.last_epoch = self.last_epoch.next();
                self.resp = RespPhase::None;
                None
            }
            RespPhase::Created { id, .. } => {
                let cancelled = id.clone();
                self.last_epoch = self.last_epoch.next();
                self.resp = RespPhase::None;
                Some((cancelled, 0))
            }
            RespPhase::Streaming { id, played_ms, .. }
            | RespPhase::Drain { id, played_ms, .. } => {
                let cancelled = id.clone();
                let snap = played_ms.load(Ordering::Acquire);
                self.last_epoch = self.last_epoch.next();
                self.resp = RespPhase::None;
                Some((cancelled, snap))
            }
        };
        self.vad = VadPhase::Speaking {
            item_id,
            audio_start_ms,
        };
        self.check_invariants()?;
        Ok(barge_in)
    }

    pub fn on_vad_speech_stopped(
        &mut self,
        item_id: ItemId,
        audio_end_ms: Millis,
    ) -> Result<(), InvariantViolation> {
        self.vad = VadPhase::Stopped {
            item_id,
            audio_end_ms,
        };
        self.check_invariants()
    }

    pub fn resp_start_predicted(
        &mut self,
        id: ResponseId,
        item_id: ItemId,
        eou_score: f32,
    ) -> Result<(), InvariantViolation> {
        if !matches!(self.resp, RespPhase::None) {
            return Err(InvariantViolation::IllegalRespTransition {
                from: self.resp_label(),
                to: "Predicted",
            });
        }
        self.last_epoch = self.last_epoch.next();
        self.resp = RespPhase::Predicted {
            id,
            item_id,
            epoch: self.last_epoch,
            eou_score,
        };
        self.check_invariants()
    }

    pub fn resp_promote_or_create(
        &mut self,
        id: ResponseId,
        item_id: ItemId,
    ) -> Result<ResponseId, InvariantViolation> {
        if matches!(self.vad, VadPhase::Speaking { .. }) {
            return Err(InvariantViolation::MutualExclusionVadResp);
        }
        match &self.resp {
            RespPhase::Predicted {
                id: pred_id,
                item_id: pred_item,
                epoch,
                ..
            } => {
                let kept_id = pred_id.clone();
                let kept_item = pred_item.clone();
                let kept_epoch = *epoch;
                self.resp = RespPhase::Created {
                    id: kept_id.clone(),
                    item_id: kept_item,
                    epoch: kept_epoch,
                };
                self.check_invariants()?;
                Ok(kept_id)
            }
            RespPhase::None => {
                self.last_epoch = self.last_epoch.next();
                self.resp = RespPhase::Created {
                    id: id.clone(),
                    item_id,
                    epoch: self.last_epoch,
                };
                self.check_invariants()?;
                Ok(id)
            }
            _ => Err(InvariantViolation::IllegalRespTransition {
                from: self.resp_label(),
                to: "Created",
            }),
        }
    }

    pub fn resp_advance_streaming(&mut self) -> Result<Arc<AtomicU64>, InvariantViolation> {
        if matches!(self.vad, VadPhase::Speaking { .. }) {
            return Err(InvariantViolation::MutualExclusionVadResp);
        }
        let played = Arc::new(AtomicU64::new(0));
        match &self.resp {
            RespPhase::Created { id, item_id, epoch } => {
                self.resp = RespPhase::Streaming {
                    id: id.clone(),
                    item_id: item_id.clone(),
                    epoch: *epoch,
                    played_ms: played.clone(),
                };
                self.check_invariants()?;
                Ok(played)
            }
            _ => Err(InvariantViolation::IllegalRespTransition {
                from: self.resp_label(),
                to: "Streaming",
            }),
        }
    }

    pub fn resp_retire(&mut self) -> Result<(), InvariantViolation> {
        if !matches!(self.resp, RespPhase::None) {
            self.last_epoch = self.last_epoch.next();
            self.resp = RespPhase::None;
        }
        self.check_invariants()
    }

    pub fn check_invariants(&self) -> Result<(), InvariantViolation> {
        let vad_speaking = matches!(self.vad, VadPhase::Speaking { .. });
        let resp_visible = matches!(
            self.resp,
            RespPhase::Created { .. } | RespPhase::Streaming { .. } | RespPhase::Drain { .. }
        );
        if vad_speaking && resp_visible {
            return Err(InvariantViolation::MutualExclusionVadResp);
        }
        if let Some(ep) = self.resp_epoch() {
            if ep > self.last_epoch {
                return Err(InvariantViolation::EpochNotMonotonic {
                    prev: self.last_epoch,
                    cur: ep,
                });
            }
        }
        Ok(())
    }

    fn resp_epoch(&self) -> Option<Epoch> {
        match &self.resp {
            RespPhase::None => None,
            RespPhase::Predicted { epoch, .. }
            | RespPhase::Created { epoch, .. }
            | RespPhase::Streaming { epoch, .. }
            | RespPhase::Drain { epoch, .. } => Some(*epoch),
        }
    }

    fn resp_label(&self) -> &'static str {
        match &self.resp {
            RespPhase::None => "None",
            RespPhase::Predicted { .. } => "Predicted",
            RespPhase::Created { .. } => "Created",
            RespPhase::Streaming { .. } => "Streaming",
            RespPhase::Drain { .. } => "Drain",
        }
    }
}

pub struct TrackSession {
    pub track_id: u32,
    pub state: SessionState,
    pub chunker: ClauseChunker,
    pub stabilizer: PrefixStabilizer,
    pub active_played_ms: Option<Arc<AtomicU64>>,
}

impl TrackSession {
    pub fn new(track_id: u32, clause_min_words: usize) -> Self {
        let mut state = SessionState::new();
        let _ = state.activate(Millis::zero());
        Self {
            track_id,
            state,
            chunker: ClauseChunker::new(clause_min_words.max(1)),
            stabilizer: PrefixStabilizer::new(),
            active_played_ms: None,
        }
    }
}

pub struct MultiTrackSessionState {
    tracks: BTreeMap<u32, TrackSession>,
    default_clause_min_words: usize,
}

impl Default for MultiTrackSessionState {
    fn default() -> Self {
        Self::new(6)
    }
}

impl MultiTrackSessionState {
    pub fn new(default_clause_min_words: usize) -> Self {
        Self {
            tracks: BTreeMap::new(),
            default_clause_min_words: default_clause_min_words.max(1),
        }
    }

    pub fn set_clause_min_words(&mut self, min_words: usize) {
        self.default_clause_min_words = min_words.max(1);
        for track in self.tracks.values_mut() {
            track.chunker = ClauseChunker::new(self.default_clause_min_words);
        }
    }

    pub fn track_mut(&mut self, track_id: u32) -> &mut TrackSession {
        let min_w = self.default_clause_min_words;
        self.tracks
            .entry(track_id)
            .or_insert_with(|| TrackSession::new(track_id, min_w))
    }

    pub fn track(&self, track_id: u32) -> Option<&TrackSession> {
        self.tracks.get(&track_id)
    }

    pub fn remove_track(&mut self, track_id: u32) -> bool {
        self.tracks.remove(&track_id).is_some()
    }

    pub fn clear(&mut self) {
        self.tracks.clear();
    }

    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }
}

#[cfg(test)]
mod multi_track_tests {
    use super::*;

    #[test]
    fn concurrent_tracks_enforce_rfc_v3_per_track_without_cancelling_other_speakers() {
        let mut mt = MultiTrackSessionState::new(5);
        let _ = mt.track_mut(0).state.resp_promote_or_create(ResponseId::new("r0"), ItemId::new("i0"));
        let _ = mt.track_mut(0).state.resp_advance_streaming();

        let barge_b = mt
            .track_mut(1)
            .state
            .on_vad_speech_started(ItemId::new("i1"), Millis(120))
            .unwrap();
        assert!(barge_b.is_none());
        assert!(matches!(mt.track(0).unwrap().state.resp, RespPhase::Streaming { .. }));
        assert!(matches!(mt.track(1).unwrap().state.vad, VadPhase::Speaking { .. }));

        let clauses_a = mt.track_mut(0).chunker.feed("First speaker finishes cleanly.");
        let clauses_b = mt.track_mut(1).chunker.feed("Second speaker interrupts here.");
        assert_eq!(clauses_a.len(), 1);
        assert_eq!(clauses_b.len(), 1);
    }
}
