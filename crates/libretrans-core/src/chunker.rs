use crate::defaults;

#[derive(Default, Debug, Clone)]
pub struct ClauseChunker {
    buf: String,
    min_clause_words: usize,
}

impl ClauseChunker {
    pub fn new(min_clause_words: usize) -> Self {
        Self {
            buf: String::new(),
            min_clause_words: min_clause_words.max(1),
        }
    }

    pub fn default_mobile() -> Self {
        Self::new(defaults::mobile_budget::FIRST_CLAUSE_MIN_WORDS)
    }

    pub fn feed(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let strong = self
                .buf
                .find(|c: char| matches!(c, '.' | '!' | '?' | '\n' | '。' | '！' | '？'));
            let soft = self
                .buf
                .match_indices(|c: char| matches!(c, ',' | ';' | ':' | '，' | '；'))
                .map(|(idx, _)| idx)
                .take_while(|&idx| strong.is_none_or(|s| idx < s))
                .find(|&idx| self.buf[..idx].split_whitespace().count() >= self.min_clause_words);

            let cut = match (strong, soft) {
                (_, Some(c)) => Some(c),
                (Some(s), None) => Some(s),
                (None, None) => None,
            };

            let Some(idx) = cut else { break };
            let ch_len = self.buf[idx..].chars().next().unwrap().len_utf8();
            let end = idx + ch_len;
            let clause = self.buf[..end].trim().to_string();
            self.buf = self.buf[end..].to_string();
            if !clause.is_empty() {
                out.push(clause);
            }
        }
        out
    }

    pub fn take_flush(&mut self) -> Option<String> {
        let trimmed = self.buf.trim().to_string();
        self.buf.clear();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PrefixStabilizer {
    prev_words: Vec<String>,
    committed_count: usize,
}

impl PrefixStabilizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, hypothesis: &str) -> Vec<String> {
        let cur: Vec<String> = hypothesis.split_whitespace().map(|s| s.to_string()).collect();
        let common = self
            .prev_words
            .iter()
            .zip(cur.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let newly_committed = if common > self.committed_count {
            let slice = cur[self.committed_count..common].to_vec();
            self.committed_count = common;
            slice
        } else {
            Vec::new()
        };
        self.prev_words = cur;
        newly_committed
    }

    pub fn flush(&mut self) -> Vec<String> {
        if self.prev_words.len() > self.committed_count {
            let rest = self.prev_words[self.committed_count..].to_vec();
            self.committed_count = self.prev_words.len();
            rest
        } else {
            Vec::new()
        }
    }

    pub fn reset(&mut self) {
        self.prev_words.clear();
        self.committed_count = 0;
    }
}
