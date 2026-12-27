use std::collections::HashMap;
use std::fs;
use std::path::Path;

const FASTTEXT_MAGIC: i32 = 793_712_314;

#[derive(Debug, Clone)]
pub struct LidPrediction {
    pub lang: String,
    pub prob: f32,
    pub top_lang: String,
    pub top_prob: f32,
}

enum Matrix {
    Dense {
        m: usize,
        n: usize,
        data: Vec<f32>,
    },
    Quant {
        qnorm: bool,
        m: usize,
        n: usize,
        codes: Vec<u8>,
        nsubq: usize,
        dsub: usize,
        lastdsub: usize,
        centroids: Vec<f32>,
        norm_codes: Vec<u8>,
        norm_centroids: Vec<f32>,
    },
}

impl Matrix {
    fn add_row_to(&self, row: usize, dst: &mut [f32]) {
        match self {
            Matrix::Dense { m, n, data } => {
                if row >= *m || dst.len() < *n {
                    return;
                }
                let base = row * *n;
                for j in 0..*n {
                    dst[j] += data[base + j];
                }
            }
            Matrix::Quant {
                qnorm,
                m,
                n,
                codes,
                nsubq,
                dsub,
                lastdsub,
                centroids,
                norm_codes,
                norm_centroids,
            } => {
                if row >= *m || dst.len() < *n {
                    return;
                }
                let norm = if *qnorm {
                    norm_centroids[norm_codes[row] as usize]
                } else {
                    1.0_f32
                };
                let base_code = row * *nsubq;
                let mut off = 0usize;
                for s in 0..*nsubq {
                    let c = codes[base_code + s] as usize;
                    let ds = if s + 1 == *nsubq { *lastdsub } else { *dsub };
                    let cbase = (s * *dsub * 256) + c * ds;
                    for j in 0..ds {
                        dst[off + j] += centroids[cbase + j] * norm;
                    }
                    off += ds;
                }
            }
        }
    }

    fn dot_row(&self, row: usize, vec: &[f32]) -> f32 {
        match self {
            Matrix::Dense { m, n, data } => {
                if row >= *m || vec.len() < *n {
                    return 0.0;
                }
                let base = row * *n;
                let mut acc = 0.0_f32;
                for j in 0..*n {
                    acc += data[base + j] * vec[j];
                }
                acc
            }
            Matrix::Quant { n, .. } => {
                let mut tmp = vec![0.0_f32; *n];
                self.add_row_to(row, &mut tmp);
                tmp.iter().zip(vec.iter()).map(|(a, b)| a * b).sum()
            }
        }
    }
}

pub struct FastTextLid {
    dim: usize,
    loss: i32,
    bucket: usize,
    minn: usize,
    maxn: usize,
    nwords: usize,
    word_to_id: HashMap<String, usize>,
    labels: Vec<String>,
    pruneidx: Option<HashMap<u32, usize>>,
    input: Matrix,
    output: Matrix,
    hs_paths: Vec<Vec<(usize, bool)>>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "lid cursor overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF reading fastText model".to_string());
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let bytes = self.read_bytes(
            count
                .checked_mul(4)
                .ok_or_else(|| "f32 count overflow".to_string())?,
        )?;
        let mut out = Vec::with_capacity(count);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_cstr(&mut self) -> Result<String, String> {
        let start = self.pos;
        while self.pos < self.buf.len() && self.buf[self.pos] != 0 {
            self.pos += 1;
        }
        if self.pos >= self.buf.len() {
            return Err("unterminated string in fastText dictionary".to_string());
        }
        let s = String::from_utf8_lossy(&self.buf[start..self.pos]).into_owned();
        self.pos += 1;
        Ok(s)
    }
}

fn read_qmatrix(cur: &mut Cursor<'_>) -> Result<Matrix, String> {
    let qnorm = cur.read_u8()? != 0;
    let m = cur.read_i64()?.max(0) as usize;
    let n = cur.read_i64()?.max(0) as usize;
    let codesize = cur.read_u32()? as usize;
    let codes = cur.read_bytes(codesize)?.to_vec();
    let pq_dim = cur.read_i32()?.max(0) as usize;
    let nsubq = cur.read_i32()?.max(0) as usize;
    let dsub = cur.read_i32()?.max(0) as usize;
    let lastdsub = cur.read_i32()?.max(0) as usize;
    let centroids = cur.read_f32_vec(pq_dim * 256)?;
    let (norm_codes, norm_centroids) = if qnorm {
        let nc = cur.read_bytes(m)?.to_vec();
        let _npq_dim = cur.read_i32()?;
        let _npq_nsubq = cur.read_i32()?;
        let _npq_dsub = cur.read_i32()?;
        let _npq_lastdsub = cur.read_i32()?;
        let ncent = cur.read_f32_vec(256)?;
        (nc, ncent)
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(Matrix::Quant {
        qnorm,
        m,
        n,
        codes,
        nsubq,
        dsub,
        lastdsub,
        centroids,
        norm_codes,
        norm_centroids,
    })
}

fn read_dense_matrix(cur: &mut Cursor<'_>) -> Result<Matrix, String> {
    let m = cur.read_i64()?.max(0) as usize;
    let n = cur.read_i64()?.max(0) as usize;
    let data = cur.read_f32_vec(m.checked_mul(n).ok_or_else(|| "matrix overflow".to_string())?)?;
    Ok(Matrix::Dense { m, n, data })
}

fn fnv1a_fasttext(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &b in bytes {
        let sb = (b as i8) as i32 as u32;
        h = (h ^ sb).wrapping_mul(16_777_619);
    }
    h
}

fn build_huffman_paths(counts: &[i64]) -> Vec<Vec<(usize, bool)>> {
    let osz = counts.len();
    if osz <= 1 {
        return vec![Vec::new(); osz];
    }
    let total = 2 * osz - 1;
    let mut parent = vec![-1_i32; total];
    let mut binary = vec![false; total];
    let mut tree_counts = Vec::with_capacity(total);
    tree_counts.extend_from_slice(counts);
    tree_counts.resize(total, 1_000_000_000_000_000_i64);
    let mut leaf = osz as i32 - 1;
    let mut node = osz;
    for i in osz..total {
        let mut mini = [0usize; 2];
        for slot in &mut mini {
            if leaf >= 0 && tree_counts[leaf as usize] < tree_counts[node] {
                *slot = leaf as usize;
                leaf -= 1;
            } else {
                *slot = node;
                node += 1;
            }
        }
        binary[mini[1]] = true;
        tree_counts[i] = tree_counts[mini[0]].saturating_add(tree_counts[mini[1]]);
        parent[mini[0]] = i as i32;
        parent[mini[1]] = i as i32;
    }
    let mut paths = Vec::with_capacity(osz);
    for i in 0..osz {
        let mut p = Vec::new();
        let mut j = i;
        while parent[j] != -1 {
            let par = parent[j] as usize;
            p.push((par - osz, binary[j]));
            j = par;
        }
        paths.push(p);
    }
    paths
}

fn sigmoid_f32(x: f32) -> f32 {
    if x < -20.0 {
        1e-9
    } else if x > 20.0 {
        1.0 - 1e-9
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

impl FastTextLid {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("failed reading {:?}: {}", path, e))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_i32()?;
        if magic != FASTTEXT_MAGIC {
            return Err(format!("invalid fastText magic: {}", magic));
        }
        let _version = cur.read_i32()?;
        let dim = cur.read_i32()?.max(1) as usize;
        let _ws = cur.read_i32()?;
        let _epoch = cur.read_i32()?;
        let _min_count = cur.read_i32()?;
        let _neg = cur.read_i32()?;
        let _word_ngrams = cur.read_i32()?;
        let loss = cur.read_i32()?;
        let _model = cur.read_i32()?;
        let bucket = cur.read_i32()?.max(1) as usize;
        let minn = cur.read_i32()?.max(0) as usize;
        let maxn = cur.read_i32()?.max(0) as usize;
        let _lr_update_rate = cur.read_i32()?;
        let _t = cur.read_bytes(8)?;

        let size = cur.read_i32()?.max(0) as usize;
        let nwords = cur.read_i32()?.max(0) as usize;
        let nlabels = cur.read_i32()?.max(0) as usize;
        let _ntokens = cur.read_i64()?;
        let pruneidx_size = cur.read_i64()?;

        let mut word_to_id = HashMap::with_capacity(nwords);
        let mut labels = Vec::with_capacity(nlabels);
        let mut label_counts = Vec::with_capacity(nlabels);
        let mut next_word_id = 0usize;
        for _ in 0..size {
            let w = cur.read_cstr()?;
            let cnt = cur.read_i64()?;
            let etype = cur.read_u8()?;
            if etype == 0 {
                word_to_id.insert(w, next_word_id);
                next_word_id += 1;
            } else {
                let code = w.strip_prefix("__label__").unwrap_or(&w).to_string();
                labels.push(code);
                label_counts.push(cnt);
            }
        }

        let pruneidx = if pruneidx_size >= 0 {
            let mut map = HashMap::with_capacity(pruneidx_size as usize);
            for _ in 0..pruneidx_size {
                let k = cur.read_i32()? as u32;
                let v = cur.read_i32()?.max(0) as usize;
                map.insert(k, v);
            }
            Some(map)
        } else {
            None
        };

        let quant_input = cur.read_u8()? != 0;
        let input = if quant_input {
            read_qmatrix(&mut cur)?
        } else {
            read_dense_matrix(&mut cur)?
        };
        let qout = cur.read_u8()? != 0;
        let output = if qout {
            read_qmatrix(&mut cur)?
        } else {
            read_dense_matrix(&mut cur)?
        };

        let hs_paths = if loss == 1 {
            build_huffman_paths(&label_counts)
        } else {
            Vec::new()
        };

        Ok(Self {
            dim,
            loss,
            bucket,
            minn,
            maxn,
            nwords,
            word_to_id,
            labels,
            pruneidx,
            input,
            output,
            hs_paths,
        })
    }

    fn collect_word_ids(&self, word: &str, out: &mut Vec<usize>) {
        if let Some(&id) = self.word_to_id.get(word) {
            out.push(id);
        }
        if word == "</s>" || self.maxn == 0 || self.minn > self.maxn {
            return;
        }
        let mut bounded = String::with_capacity(word.len() + 2);
        bounded.push('<');
        bounded.push_str(word);
        bounded.push('>');
        let bytes = bounded.as_bytes();
        let mut char_bounds = Vec::with_capacity(bounded.len() + 1);
        for (idx, _) in bounded.char_indices() {
            char_bounds.push(idx);
        }
        char_bounds.push(bytes.len());
        let nch = char_bounds.len().saturating_sub(1);
        for i in 0..nch {
            for n in self.minn..=self.maxn {
                if i + n > nch {
                    break;
                }
                if i == 0 && n == nch {
                    continue;
                }
                let ng = &bytes[char_bounds[i]..char_bounds[i + n]];
                let h = fnv1a_fasttext(ng) % (self.bucket as u32);
                if let Some(ref pmap) = self.pruneidx {
                    if let Some(&mapped) = pmap.get(&h) {
                        out.push(self.nwords + mapped);
                    }
                } else {
                    out.push(self.nwords + h as usize);
                }
            }
        }
    }

    pub fn predict_all(&self, text: &str) -> Vec<(String, f32)> {
        let trimmed = text.trim();
        if trimmed.is_empty() || self.labels.is_empty() {
            return Vec::new();
        }
        let mut ids = Vec::with_capacity(64);
        for tok in trimmed.split_whitespace() {
            self.collect_word_ids(tok, &mut ids);
        }
        self.collect_word_ids("</s>", &mut ids);
        if ids.is_empty() {
            return Vec::new();
        }

        let mut hidden = vec![0.0_f32; self.dim];
        for &id in &ids {
            self.input.add_row_to(id, &mut hidden);
        }
        let inv = 1.0_f32 / (ids.len() as f32);
        for v in &mut hidden {
            *v *= inv;
        }

        let osz = self.labels.len();
        let mut probs = Vec::with_capacity(osz);
        if self.loss == 1 && self.hs_paths.len() == osz {
            let internal = osz.saturating_sub(1);
            let mut sigs = Vec::with_capacity(internal);
            for nd in 0..internal {
                sigs.push(sigmoid_f32(self.output.dot_row(nd, &hidden)));
            }
            for i in 0..osz {
                let mut lp = 0.0_f64;
                for &(nd, is_right) in &self.hs_paths[i] {
                    let p_nd = if is_right { sigs[nd] } else { 1.0 - sigs[nd] };
                    lp += (p_nd.max(1e-12) as f64).ln();
                }
                probs.push((self.labels[i].clone(), lp.exp() as f32));
            }
        } else {
            let mut logits = Vec::with_capacity(osz);
            let mut max_l = f32::NEG_INFINITY;
            for i in 0..osz {
                let l = self.output.dot_row(i, &hidden);
                if l > max_l {
                    max_l = l;
                }
                logits.push(l);
            }
            let mut sum_e = 0.0_f64;
            let exps: Vec<f64> = logits
                .iter()
                .map(|&l| {
                    let e = ((l - max_l) as f64).exp();
                    sum_e += e;
                    e
                })
                .collect();
            let inv_s = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            for i in 0..osz {
                probs.push((self.labels[i].clone(), (exps[i] * inv_s) as f32));
            }
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        probs
    }

    pub fn predict_with_candidates(
        &self,
        text: &str,
        candidates: &[String],
    ) -> Option<LidPrediction> {
        let all = self.predict_all(text);
        let (top_lang, top_prob) = all.first()?.clone();
        if candidates.is_empty() {
            return Some(LidPrediction {
                lang: top_lang.clone(),
                prob: top_prob,
                top_lang,
                top_prob,
            });
        }
        let mut best_lang = top_lang.clone();
        let mut best_prob = 0.0_f32;
        let mut cand_sum = 0.0_f32;
        let mut found = false;
        for (lang, prob) in &all {
            if candidates.iter().any(|c| c.eq_ignore_ascii_case(lang)) {
                cand_sum += *prob;
                if !found || *prob > best_prob {
                    best_lang = lang.clone();
                    best_prob = *prob;
                    found = true;
                }
            }
        }
        if !found {
            return Some(LidPrediction {
                lang: top_lang.clone(),
                prob: top_prob,
                top_lang,
                top_prob,
            });
        }
        let norm_prob = if cand_sum > 1e-6 {
            (best_prob / cand_sum).clamp(0.0, 1.0)
        } else {
            best_prob
        };
        Some(LidPrediction {
            lang: best_lang,
            prob: norm_prob,
            top_lang,
            top_prob,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn fasttext_lid_classifies_multilingual_utterances_accurately() {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/lid/lid.176.ftz");
        if !model_path.exists() {
            return;
        }
        let lid = FastTextLid::from_file(&model_path).expect("load lid.176.ftz");
        let cases = [
            ("¿Me escuchas? No está traduciendo bien.", "es"),
            ("Me llamo Juan, probando uno dos tres", "es"),
            ("Écrivains tels que Goethe, Fichte et Schlegel.", "fr"),
            ("Guten Tag, wie spät ist es?", "de"),
            ("Check the clock please, don't forget it.", "en"),
            ("おはようございます、元気ですか？", "ja"),
            ("你好，今天天气很好。", "zh"),
            ("Ciao, come stai oggi?", "it"),
            ("Olá, tudo bem com você?", "pt"),
        ];
        for (text, expected) in cases {
            let pred = lid.predict_with_candidates(text, &[]).expect("prediction");
            assert_eq!(
                pred.lang, expected,
                "text='{}' got={} ({:.3})",
                text, pred.lang, pred.prob
            );
            assert!(pred.prob >= 0.5, "low confidence for '{}': {:.3}", text, pred.prob);
        }
    }
}
