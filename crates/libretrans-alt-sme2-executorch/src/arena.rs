use std::fmt;

use crate::defaults;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramStage {
    Encoder,
    Decoder,
    Vocoder,
    KvCache,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramDescriptor {
    pub name: String,
    pub stage: ProgramStage,
    pub pte_path: String,
    pub scratch_bytes: usize,
    pub alignment: usize,
    pub quantized_weights_mb: u32,
}

impl ProgramDescriptor {
    pub fn default_bundle(pte_dir: &str) -> Vec<Self> {
        let base = pte_dir.trim_end_matches('/');
        vec![
            Self {
                name: "moonshine_encoder_qc8w".to_string(),
                stage: ProgramStage::Encoder,
                pte_path: format!("{base}/{}", defaults::program::ENCODER_PTE_FILE),
                scratch_bytes: defaults::arena::ENCODER_SCRATCH_BYTES,
                alignment: defaults::arena::ALIGNMENT_BYTES,
                quantized_weights_mb: defaults::arena::ENCODER_WEIGHTS_MB,
            },
            Self {
                name: "nllb_llama_decoder_int4".to_string(),
                stage: ProgramStage::Decoder,
                pte_path: format!("{base}/{}", defaults::program::DECODER_PTE_FILE),
                scratch_bytes: defaults::arena::DECODER_SCRATCH_BYTES,
                alignment: defaults::arena::ALIGNMENT_BYTES,
                quantized_weights_mb: defaults::arena::DECODER_WEIGHTS_MB,
            },
            Self {
                name: "vits_tinyvoca_24k".to_string(),
                stage: ProgramStage::Vocoder,
                pte_path: format!("{base}/{}", defaults::program::VOCODER_PTE_FILE),
                scratch_bytes: defaults::arena::VOCODER_SCRATCH_BYTES,
                alignment: defaults::arena::ALIGNMENT_BYTES,
                quantized_weights_mb: defaults::arena::VOCODER_WEIGHTS_MB,
            },
            Self {
                name: "kv_cache_planned".to_string(),
                stage: ProgramStage::KvCache,
                pte_path: format!("{base}/{}", defaults::program::KV_CACHE_PTE_FILE),
                scratch_bytes: defaults::arena::KV_CACHE_SCRATCH_BYTES,
                alignment: defaults::arena::ALIGNMENT_BYTES,
                quantized_weights_mb: defaults::arena::KV_CACHE_WEIGHTS_MB,
            },
        ]
    }

    pub fn total_required_bytes(programs: &[Self]) -> Result<usize, ArenaError> {
        let mut cursor = 0usize;
        for desc in programs {
            let aligned = align_up(cursor, desc.alignment)?;
            cursor = aligned.checked_add(desc.scratch_bytes).ok_or(ArenaError::Overflow {
                cursor,
                requested: desc.scratch_bytes,
            })?;
        }
        Ok(cursor)
    }

    pub fn pte_header_signature(&self) -> [u8; 4] {
        defaults::program::PTE_MAGIC
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaAllocation {
    pub stage: ProgramStage,
    pub offset: usize,
    pub len: usize,
    pub alignment: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArenaError {
    ZeroCapacity,
    InvalidAlignment(usize),
    Overflow {
        cursor: usize,
        requested: usize,
    },
    SlotLimitExceeded {
        max_slots: usize,
    },
    OutOfMemory {
        requested: usize,
        available: usize,
        capacity: usize,
    },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroCapacity => write!(f, "planned arena capacity must be > 0"),
            Self::InvalidAlignment(a) => {
                write!(f, "arena alignment must be a non-zero power of two, got {a}")
            }
            Self::Overflow { cursor, requested } => {
                write!(f, "arena pointer overflow at cursor {cursor} + {requested}")
            }
            Self::SlotLimitExceeded { max_slots } => {
                write!(f, "planned arena exceeded maximum slot count {max_slots}")
            }
            Self::OutOfMemory {
                requested,
                available,
                capacity,
            } => write!(
                f,
                "planned arena OOM: requested {requested} bytes, available {available} of {capacity}"
            ),
        }
    }
}

impl std::error::Error for ArenaError {}

fn align_up(offset: usize, alignment: usize) -> Result<usize, ArenaError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(ArenaError::InvalidAlignment(alignment));
    }
    let mask = alignment - 1;
    let added = offset.checked_add(mask).ok_or(ArenaError::Overflow {
        cursor: offset,
        requested: alignment,
    })?;
    Ok(added & !mask)
}

pub struct PlannedArena {
    buffer: Vec<u8>,
    cursor: usize,
    high_water_mark: usize,
    slots: [Option<ArenaAllocation>; defaults::arena::MAX_PLANNED_SLOTS],
    slot_count: usize,
}

impl PlannedArena {
    pub fn new(capacity_bytes: usize) -> Result<Self, ArenaError> {
        if capacity_bytes == 0 {
            return Err(ArenaError::ZeroCapacity);
        }
        Ok(Self {
            buffer: vec![0u8; capacity_bytes],
            cursor: 0,
            high_water_mark: 0,
            slots: [None; defaults::arena::MAX_PLANNED_SLOTS],
            slot_count: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.buffer.len()
    }

    pub fn used(&self) -> usize {
        self.cursor
    }

    pub fn remaining(&self) -> usize {
        self.buffer.len().saturating_sub(self.cursor)
    }

    pub fn high_water_mark(&self) -> usize {
        self.high_water_mark
    }

    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    pub fn buffer_ptr(&self) -> *const u8 {
        self.buffer.as_ptr()
    }

    pub fn allocate(
        &mut self,
        stage: ProgramStage,
        bytes: usize,
        alignment: usize,
    ) -> Result<ArenaAllocation, ArenaError> {
        if self.slot_count >= self.slots.len() {
            return Err(ArenaError::SlotLimitExceeded {
                max_slots: self.slots.len(),
            });
        }
        let aligned = align_up(self.cursor, alignment)?;
        let end = aligned.checked_add(bytes).ok_or(ArenaError::Overflow {
            cursor: aligned,
            requested: bytes,
        })?;
        if end > self.buffer.len() {
            return Err(ArenaError::OutOfMemory {
                requested: bytes,
                available: self.buffer.len().saturating_sub(aligned),
                capacity: self.buffer.len(),
            });
        }
        let alloc = ArenaAllocation {
            stage,
            offset: aligned,
            len: bytes,
            alignment,
        };
        self.cursor = end;
        if end > self.high_water_mark {
            self.high_water_mark = end;
        }
        self.slots[self.slot_count] = Some(alloc);
        self.slot_count += 1;
        Ok(alloc)
    }

    pub fn plan_program(&mut self, desc: &ProgramDescriptor) -> Result<ArenaAllocation, ArenaError> {
        self.allocate(desc.stage, desc.scratch_bytes, desc.alignment)
    }

    pub fn verify_budget(&self, descriptors: &[ProgramDescriptor]) -> Result<usize, ArenaError> {
        let required = ProgramDescriptor::total_required_bytes(descriptors)?;
        if required > self.buffer.len() {
            return Err(ArenaError::OutOfMemory {
                requested: required,
                available: self.buffer.len(),
                capacity: self.buffer.len(),
            });
        }
        Ok(required)
    }

    pub fn slice(&self, alloc: ArenaAllocation) -> &[u8] {
        &self.buffer[alloc.offset..alloc.offset + alloc.len]
    }

    pub fn slice_mut(&mut self, alloc: ArenaAllocation) -> &mut [u8] {
        &mut self.buffer[alloc.offset..alloc.offset + alloc.len]
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
        self.slot_count = 0;
        self.slots.fill(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planned_arena_allocates_aligned_scratchpads_without_reallocation() {
        let bundle = ProgramDescriptor::default_bundle(defaults::program::DEFAULT_PTE_DIR);
        let mut arena = PlannedArena::new(defaults::arena::DEFAULT_ARENA_BYTES).unwrap();
        let initial_ptr = arena.buffer_ptr();
        let required = arena.verify_budget(&bundle).unwrap();
        assert!(required <= arena.capacity());

        let enc = arena.plan_program(&bundle[0]).unwrap();
        let dec = arena.plan_program(&bundle[1]).unwrap();
        let voc = arena.plan_program(&bundle[2]).unwrap();
        let kv = arena.plan_program(&bundle[3]).unwrap();

        assert_eq!(enc.offset % defaults::arena::ALIGNMENT_BYTES, 0);
        assert_eq!(dec.offset % defaults::arena::ALIGNMENT_BYTES, 0);
        assert_eq!(voc.offset % defaults::arena::ALIGNMENT_BYTES, 0);
        assert_eq!(kv.offset % defaults::arena::ALIGNMENT_BYTES, 0);
        assert_eq!(arena.used(), required);

        arena.slice_mut(enc)[0] = 0x5A;
        assert_eq!(arena.slice(enc)[0], 0x5A);

        arena.reset();
        assert_eq!(arena.used(), 0);
        assert_eq!(arena.high_water_mark(), required);
        assert_eq!(arena.buffer_ptr(), initial_ptr);
    }

    #[test]
    fn planned_arena_guards_oom_alignment_and_overflow() {
        assert_eq!(PlannedArena::new(0).err(), Some(ArenaError::ZeroCapacity));

        let mut arena = PlannedArena::new(1024).unwrap();
        assert_eq!(
            arena.allocate(ProgramStage::Encoder, 64, 3),
            Err(ArenaError::InvalidAlignment(3))
        );

        let a1 = arena.allocate(ProgramStage::Encoder, 512, 64).unwrap();
        assert_eq!(a1.offset, 0);
        assert_eq!(a1.len, 512);

        let oom = arena.allocate(ProgramStage::Decoder, 600, 64);
        assert_eq!(
            oom,
            Err(ArenaError::OutOfMemory {
                requested: 600,
                available: 512,
                capacity: 1024,
            })
        );

        let overflow = arena.allocate(ProgramStage::Vocoder, usize::MAX, 64);
        assert!(matches!(overflow, Err(ArenaError::Overflow { .. })));
    }
}
