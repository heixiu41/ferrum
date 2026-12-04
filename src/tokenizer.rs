//! BPE 分词器,从 GGUF 词表重建。
//!
//! ## 为什么搞这么复杂
//!
//! GPT-2 / Qwen 用的是 **byte-level BPE**:先把文本的每个字节映射成一个
//! "可见字符",再做 BPE。好处是任何输入(包括 emoji、二进制垃圾)都能编码,
//! 永远不会出现 UNK。
//!
//! GGUF 里存的 token 是**字节经过 γ 映射后的字符串**,所以加载时要反着映射
//! 回真实字节。比如 token `"Ġhello"` 实际是 `" hello"`(`Ġ` 代表空格 0x20)。
//!
//! ## 流程
//!
//! ```text
//! 文本 → 预切分(正则)→ 每段:字节 → (字节id) → BPE 合并 → token id
//! ```

use crate::error::{bail, Context, Result};
use crate::gguf::GgufFile;
use std::collections::{HashMap, HashSet};

pub type TokenId = u32;

pub struct Tokenizer {
    /// id → 真实字节(已从 γ 映射还原)。
    pub vocab: Vec<Vec<u8>>,
    /// 字节序列 → id。
    pub token_to_id: HashMap<Vec<u8>, TokenId>,
    /// `(左 id, 右 id) -> (合并优先级, 合并后 id)`
    pub merges: HashMap<(TokenId, TokenId), (u32, TokenId)>,
    pub bos_id: Option<TokenId>,
    pub eos_id: Option<TokenId>,
    pub add_bos: bool,
    /// 所有 CONTROL 类型 token(含 eos)。生成时命中任何一个都要停,
    /// 否则模型会吐出 `<|im_end|>` 之后继续自言自语。
    pub stop_ids: HashSet<TokenId>,
    /// γ 映射:字节 → 字符(GPT-2 的 bytes_to_unicode)。
    byte_encoder: [char; 256],
    /// 反向映射:字符 → 字节。
    byte_decoder: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let (byte_encoder, byte_decoder) = bytes_to_unicode();

        let tokens = g
            .get("tokenizer.ggml.tokens")?
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("tokenizer.ggml.tokens 不是数组"))?;

        let mut vocab = Vec::with_capacity(tokens.len());
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            let s = t
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("第 {id} 个 token 不是字符串"))?;
            let bytes = decode_gamma(s, &byte_decoder);
            if token_to_id.insert(bytes.clone(), id as TokenId).is_none() {
                vocab.push(bytes);
            } else {
                // 理论上 GGUF 词表里不会有重复字节序列
                bail!("词表里有重复 token:{s:?}");
            }
        }

        let mut merges = HashMap::new();
        if let Some(list) = g
            .get("tokenizer.ggml.merges")
            .ok()
            .and_then(|v| v.as_array())
        {
            for (rank, m) in list.iter().enumerate() {
                let s = m
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("merges 里有非字符串"))?;
                let (a, b) = s
                    .split_once(' ')
                    .with_context(|| format!("merges 第 {rank} 条格式不对:{s:?}"))?;
                let ab = decode_gamma(a, &byte_decoder);
                let bb = decode_gamma(b, &byte_decoder);
                let id_a = *token_to_id
                    .get(&ab)
                    .with_context(|| format!("merges 第 {rank} 条左侧不在词表:{a:?}"))?;
                let id_b = *token_to_id
                    .get(&bb)
                    .with_context(|| format!("merges 第 {rank} 条右侧不在词表:{b:?}"))?;
                let mut merged = ab.clone();
                merged.extend_from_slice(&bb);
                let id_m = *token_to_id
                    .get(&merged)
                    .with_context(|| format!("merges 第 {rank} 条合并结果不在词表:{s:?}"))?;
                merges.insert((id_a, id_b), (rank as u32, id_m));
            }
        }

        // CONTROL 类型(token_type == 3)全部作为停止符。
        let mut stop_ids = HashSet::new();
        if let Some(types) = g
            .get("tokenizer.ggml.token_type")
            .ok()
            .and_then(|v| v.as_array())
        {
            for (id, t) in types.iter().enumerate() {
                if t.as_u64() == Some(3) {
                    stop_ids.insert(id as TokenId);
                }
            }
        }
        let eos_id = int_meta(g, "tokenizer.ggml.eos_token_id");
        if let Some(eos) = eos_id {
            stop_ids.insert(eos);
        }

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            bos_id: int_meta(g, "tokenizer.ggml.bos_token_id"),
            eos_id,
            add_bos: bool_meta(g, "tokenizer.ggml.add_bos_token", false),
            stop_ids,
            byte_encoder,
            byte_decoder,
        })
    }

    /// 文本 → token id。
    pub fn encode(&self, text: &str) -> Result<Vec<TokenId>> {
        let mut out = Vec::new();
        if self.add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        for piece in pre_tokenize(text) {
            self.bpe_into(piece, &mut out)?;
        }
        Ok(out)
    }

    /// 对一段字节做 BPE。
    fn bpe_into(&self, piece: &str, out: &mut Vec<TokenId>) -> Result<()> {
        // 初始:每个字节一个 token
        let mut ids: Vec<TokenId> = Vec::with_capacity(piece.len());
        for &b in piece.as_bytes() {
            let id = self
                .token_to_id
                .get(&[b][..])
                .with_context(|| format!("词表里没有单字节 token 0x{b:02x}"))?;
            ids.push(*id);
        }

        // 反复合并优先级最高(rank 最小)的相邻对
        loop {
            let mut best: Option<(u32, usize, TokenId)> = None;
            for w in 0..ids.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[w], ids[w + 1])) {
                    if best.map_or(true, |(br, _, _)| rank < br) {
                        best = Some((rank, w, merged));
                    }
                }
            }
            let Some((_, at, merged)) = best else { break };
            ids[at] = merged;
            ids.remove(at + 1);
        }

        out.extend_from_slice(&ids);
        Ok(())
    }

    /// token id → 文本。
    ///
    /// 必须**先拼字节再解码**:一个汉字可能被切成多个 token,单独一块
    /// 不是合法 UTF-8。
    pub fn decode(&self, ids: &[TokenId]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(v) = self.vocab.get(id as usize) {
                bytes.extend_from_slice(v);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// 单个 token 的字节(流式输出用)。
    pub fn token_bytes(&self, id: TokenId) -> Option<&[u8]> {
        self.vocab.get(id as usize).map(|v| v.as_slice())
    }

    /// 调试用:把一段文本切成 (片段, token id, token 字节) 列表。
    pub fn explain(&self, text: &str) -> Result<Vec<(String, TokenId, String)>> {
        let mut out = Vec::new();
        for piece in pre_tokenize(text) {
            let mut ids = Vec::new();
            self.bpe_into(piece, &mut ids)?;
            for id in ids {
                let bytes = self.token_bytes(id).unwrap_or(&[]);
                out.push((
                    piece.to_string(),
                    id,
                    String::from_utf8_lossy(bytes).into_owned(),
                ));
            }
        }
        Ok(out)
    }

    /// γ 映射表,给调试用。
    pub fn gamma_char(&self, byte: u8) -> char {
        self.byte_encoder[byte as usize]
    }

    #[allow(dead_code)]
    fn gamma_byte(&self, c: char) -> Option<u8> {
        self.byte_decoder.get(&c).copied()
    }
}

fn int_meta(g: &GgufFile, key: &str) -> Option<TokenId> {
    g.metadata.get(key).and_then(|v| v.as_u64()).map(|v| v as TokenId)
}

fn bool_meta(g: &GgufFile, key: &str, default: bool) -> bool {
    match g.metadata.get(key) {
        Some(crate::gguf::MetaValue::Bool(b)) => *b,
        _ => default,
    }
}

/// GPT-2 的 `bytes_to_unicode`:把 0..255 映射到一批"可见且不重复"的字符。
///
/// 可见 ASCII 直接对应;剩下的字节映射到 256.. 区间的 Unicode 码点。
/// 这就是为什么词表里会出现 `Ġ`(空格)、`Ċ`(换行)这种怪字符。
fn bytes_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1..=0xAC);
    bs.extend(0xAE..=0xFF);

    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut encoder = ['\0'; 256];
    let mut decoder = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).expect("码点合法");
        encoder[b as usize] = ch;
        decoder.insert(ch, b);
    }
    (encoder, decoder)
}

/// γ 字符串 → 原始字节。
fn decode_gamma(s: &str, decoder: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        match decoder.get(&ch) {
            Some(&b) => out.push(b),
            // 不在映射表里的字符(老格式文件可能直接存原文)按 UTF-8 原样保留
            None => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 预切分
// ---------------------------------------------------------------------------
//
// 目标正则(Qwen2/GPT-2 同款):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// Rust 的 `regex` 不支持 lookahead,所以这里手写一个扫描器。规则顺序一致,
// 只有最后的空白规则做了简化(合并成一个连续空白段)。

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

fn is_number(c: char) -> bool {
    c.is_numeric()
}

fn is_punct(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

fn pre_tokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut k = 0usize;

    while k < n {
        let c = chars[k].1;
        let start = chars[k].0;

        // 1. 英文缩写:'s 't 're 've 'm 'll 'd
        if c == '\'' {
            if let Some(len) = contraction_len(&chars[k..]) {
                let end = chars[k + len - 1].0 + chars[k + len - 1].1.len_utf8();
                out.push(&text[start..end]);
                k += len;
                continue;
            }
        }

        // 2. 可选单个空格 + 字母串
        if c == ' ' && k + 1 < n && is_letter(chars[k + 1].1) {
            let mut j = k + 1;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            let end = chars[j - 1].0 + chars[j - 1].1.len_utf8();
            out.push(&text[start..end]);
            k = j;
            continue;
        }
        if is_letter(c) {
            let mut j = k;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            let end = chars[j - 1].0 + chars[j - 1].1.len_utf8();
            out.push(&text[start..end]);
            k = j;
            continue;
        }

        // 3. 单个数字
        if is_number(c) {
            out.push(&text[start..start + c.len_utf8()]);
            k += 1;
            continue;
        }

        // 4. 可选空格 + 标点串 + 尾随换行
        let punct_start = if c == ' ' && k + 1 < n && is_punct(chars[k + 1].1) {
            k + 1
        } else if is_punct(c) {
            k
        } else {
            usize::MAX
        };
        if punct_start != usize::MAX {
            let mut j = punct_start;
            while j < n && is_punct(chars[j].1) {
                j += 1;
            }
            while j < n && (chars[j].1 == '\r' || chars[j].1 == '\n') {
                j += 1;
            }
            let end = chars[j - 1].0 + chars[j - 1].1.len_utf8();
            out.push(&text[start..end]);
            k = j;
            continue;
        }

        // 5. 空白串
        if c.is_whitespace() {
            let mut j = k;
            while j < n && chars[j].1.is_whitespace() {
                j += 1;
            }
            let end = chars[j - 1].0 + chars[j - 1].1.len_utf8();
            out.push(&text[start..end]);
            k = j;
            continue;
        }

        // 兜底:单字符
        out.push(&text[start..start + c.len_utf8()]);
        k += 1;
    }
    out
}

/// 从 `'` 开始能匹配多长的缩写(返回 char 个数)。
fn contraction_len(chars: &[(usize, char)]) -> Option<usize> {
    let rest: String = chars.iter().take(4).map(|(_, c)| c).collect();
    let lower = rest.to_ascii_lowercase();
    for s in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
        if lower.starts_with(s) {
            return Some(s.chars().count());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn gamma_table_is_a_bijection() {
        let (enc, dec) = bytes_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for b in 0u16..256 {
            let ch = enc[b as usize];
            assert!(seen.insert(ch), "字符 {ch:?} 重复");
            assert_eq!(dec[&ch], b as u8);
        }
        assert_eq!(seen.len(), 256);
        // 已知映射:空格 → Ġ,换行 → Ċ
        assert_eq!(enc[0x20], 'Ġ');
        assert_eq!(enc[0x0A], 'Ċ');
    }

    #[test]
    fn pre_tokenize_splits_common_input() {
        assert_eq!(pre_tokenize("Hello world"), vec!["Hello", " world"]);
        assert_eq!(pre_tokenize("你好，世界"), vec!["你好", "，", "世界"]);
        assert_eq!(pre_tokenize("I'm ok"), vec!["I", "'m", " ok"]);
        assert_eq!(pre_tokenize("123"), vec!["1", "2", "3"]);
    }

    fn model() -> Option<std::path::PathBuf> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/Qwen3-0.6B-Q4_K_M.gguf");
        p.exists().then_some(p)
    }

    #[test]
    fn loads_real_vocab() {
        let Some(p) = model() else {
            eprintln!("跳过:模型不在");
            return;
        };
        let g = GgufFile::open(&p).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(tok.vocab_size(), 151936);
        assert_eq!(tok.merges.len(), 151387);
        assert_eq!(tok.eos_id, Some(151645));
        assert!(tok.stop_ids.contains(&151645), "eos 必须在 stop_ids 里");
        assert!(tok.stop_ids.len() > 1, "应该还有其它 control token");
        // 空格这个 token 应该是单字节 0x20
        assert!(tok.token_to_id.contains_key(&b" "[..]));
    }

    #[test]
    fn round_trip_text() {
        let Some(p) = model() else {
            eprintln!("跳过:模型不在");
            return;
        };
        let g = GgufFile::open(&p).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        for s in [
            "Hello, world!",
            "你好，世界",
            "Transformer 推理引擎 2026",
            "  leading spaces",
            "line1\nline2",
        ] {
            let ids = tok.encode(s).unwrap();
            assert!(!ids.is_empty(), "{s:?} 编码为空");
            assert_eq!(tok.decode(&ids), s, "{s:?} 往返不一致");
        }
    }

    /// 用模型自己的词表做自检:对一个"纯单词"token,直接编码它的文本
    /// 应该还原出同一个 id。这同时验证了 γ 映射、merges 和预切分。
    #[test]
    fn vocab_tokens_reencode_to_themselves() {
        let Some(p) = model() else {
            eprintln!("跳过:模型不在");
            return;
        };
        let g = GgufFile::open(&p).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();

        let mut checked = 0;
        let mut bad = Vec::new();
        for (id, bytes) in tok.vocab.iter().enumerate() {
            // 只测"ASCII 字母或带一个前导空格的字母串",绕开控制符和字节碎片
            let s = String::from_utf8_lossy(bytes);
            let core = s.strip_prefix(' ').unwrap_or(&s);
            if core.is_empty() || !core.chars().all(|c| c.is_ascii_alphabetic()) {
                continue;
            }
            if s.chars().count() > 12 {
                continue;
            }
            let ids = tok.encode(&s).unwrap();
            if ids != vec![id as TokenId] {
                bad.push((id, s.to_string(), ids));
            }
            checked += 1;
            if checked >= 800 {
                break;
            }
        }
        assert!(checked > 100, "样本太少: {checked}");
        assert!(
            bad.is_empty(),
            "有 {} 个 token 无法还原,前 3 个: {:?}",
            bad.len(),
            &bad[..bad.len().min(3)]
        );
    }
}
