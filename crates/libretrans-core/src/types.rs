use std::fmt;

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default)]
pub struct Millis(pub u64);

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default)]
pub struct DurationMs(pub u64);

impl Millis {
    pub fn zero() -> Self {
        Self(0)
    }

    pub fn raw(self) -> u64 {
        self.0
    }

    pub fn saturating_sub_dur(self, d: DurationMs) -> Self {
        Self(self.0.saturating_sub(d.0))
    }
}

impl DurationMs {
    pub fn zero() -> Self {
        Self(0)
    }

    pub fn raw(self) -> u64 {
        self.0
    }

    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }
}

impl fmt::Display for Millis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}ms@T", self.0)
    }
}

impl fmt::Display for DurationMs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}ms", self.0)
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Default)]
pub struct Epoch(pub u64);

impl Epoch {
    pub fn zero() -> Self {
        Self(0)
    }

    pub fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    pub fn raw(self) -> u64 {
        self.0
    }
}

macro_rules! id_newtype {
    ($name:ident, $prefix:expr) => {
        #[derive(Clone, Eq, PartialEq, Hash, Debug)]
        pub struct $name(pub String);

        impl $name {
            pub fn new(s: impl Into<String>) -> Self {
                Self(s.into())
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn prefix() -> &'static str {
                $prefix
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl From<&str> for $name {
            fn from(s: &str) -> Self {
                Self(s.to_string())
            }
        }

        impl From<String> for $name {
            fn from(s: String) -> Self {
                Self(s)
            }
        }
    };
}

id_newtype!(SessionId, "sess_");
id_newtype!(ItemId, "item_");
id_newtype!(ResponseId, "resp_");
id_newtype!(EventId, "evt_");

#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub struct LangCode(pub String);

impl LangCode {
    pub fn new(code: impl Into<String>) -> Self {
        Self(code.into().trim().to_ascii_lowercase())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for LangCode {
    fn default() -> Self {
        Self("en".to_string())
    }
}

impl fmt::Display for LangCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

macro_rules! audio_newtype_f32 {
    ($name:ident, $rate:expr) => {
        #[derive(Debug, Clone, Default, PartialEq)]
        pub struct $name(pub Vec<f32>);

        impl $name {
            pub const SAMPLE_RATE: u32 = $rate;

            pub fn new(samples: Vec<f32>) -> Self {
                Self(samples)
            }

            pub fn samples(&self) -> &[f32] {
                &self.0
            }

            pub fn into_vec(self) -> Vec<f32> {
                self.0
            }

            pub fn len(&self) -> usize {
                self.0.len()
            }

            pub fn is_empty(&self) -> bool {
                self.0.is_empty()
            }

            pub fn duration_ms(&self) -> DurationMs {
                DurationMs((self.0.len() as u64) * 1000 / Self::SAMPLE_RATE as u64)
            }
        }
    };
}

audio_newtype_f32!(MonoF32At16k, 16_000);
audio_newtype_f32!(MonoF32At24k, 24_000);
audio_newtype_f32!(MonoF32At48k, 48_000);

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StereoS16At48k(pub Vec<i16>);

impl StereoS16At48k {
    pub const SAMPLE_RATE: u32 = 48_000;
    pub const CHANNELS: u32 = 2;

    pub fn new(samples: Vec<i16>) -> Self {
        Self(samples)
    }

    pub fn samples(&self) -> &[i16] {
        &self.0
    }
}
