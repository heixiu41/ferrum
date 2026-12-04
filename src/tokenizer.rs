//! BPE 分词器。
//!
//! 我们从 GGUF 里**重建** tokenizer:文件里已经存好了
//! `tokenizer.ggml.tokens`(id → 词表字节)和 `tokenizer.ggml.merges`
//! (合并规则),不用自己训练,但要复现 GPT-2 系的分词流程。
//!
//! ## 为什么一个 token 是一串字节而不是一个字符串
//!
//! GPT-2 用的是 **byte-level BPE**:先把 UTF-8 文本的每个字节映射成一个
//! 可见的 unicode 字符,再做 BPE。这样任何语言的任何字节序列都能被编码,
//! 不会出现 UNK。所以 `tokens[i]` 是 `Vec<u8>`,不是 `String` ——
//! 一个中文 token 可能是半个字的字节序列,解码时必须先拼字节再 `from_utf8`。
//!
//! 好消息:GGUF 里存的 token 已经是**真实的 UTF-8 字节**了,不需要再做
//! byte↔unicode 的映射转换,直接当字节用。
//!
//! ## 编码流程
//!
//! ```text
//! 文本
//!  → 预切分(正则,见下)
//!  → 每一段:初始为单字节序列 → 反复合并 rank 最小的相邻对 → token id
//! ```
//!
//! ## 预切分的正则(Qwen / GPT-2 同款)
//!
//! ```text
//! ('s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! ```
//!
//! 写这个正则有点痛苦。**第一版可以偷懒**:按空格 + 标点粗切,先把模型跑通,
//! 准确率不够再补。区别只在某些边界情况的 token 切法。

use crate::error::{bail, Result};
use crate::gguf::GgufFile;
use std::collections::HashMap;

pub type TokenId = u32;

pub struct Tokenizer {
    /// id → 该 token 的原始字节。
    pub vocab: Vec<Vec<u8>>,
    /// 反向索引:字节序列 → id。预切分后查表用。
    pub token_to_id: HashMap<Vec<u8>, TokenId>,
    /// BPE 合并规则:`(左 id, 右 id) -> 合并后的 id`,以及它的优先级。
    pub merges: HashMap<(TokenId, TokenId), (u32, TokenId)>,
    pub bos_id: Option<TokenId>,
    pub eos_id: Option<TokenId>,
    pub add_bos: bool,
}

impl Tokenizer {
    /// # TODO(M3)
    ///
    /// 1. 读 `tokenizer.ggml.tokens`(字符串数组)→ `vocab`,顺手建 `token_to_id`。
    /// 2. 读 `tokenizer.ggml.merges`(字符串数组,每条形如 `"Ġ t"` 或 `"a b"`)
    ///    → 拆成两个 id,存进 `merges`,rank 就是数组下标。
    ///    注意:merges 里的两半可能是**字节序列**而不是现成的 id,
    ///    需要先在 `token_to_id` 里查到 id 再存。
    /// 3. 读 `tokenizer.ggml.bos_token_id` / `eos_token_id` /
    ///    `tokenizer.ggml.add_bos_token`。
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let _ = g;
        bail!("M3:分词器还没实现(见 docs/ROADMAP.md),暂时只能跑 `ferrum info`")
    }

    /// 文本 → token id 序列。
    ///
    /// # TODO(M3)
    ///
    /// 1. 预切分成若干段(见模块注释里的正则)。
    /// 2. 每段转成字节数组,再转成"每个字节一个 id"的序列
    ///    (注意:这里查的是单字节 token 的 id,不一定等于字节值)。
    /// 3. 循环:在序列里找所有相邻对中 merge rank 最小的那个,
    ///    把它替换成合并后的 id,直到没有可合并的对。
    ///    > 朴素实现是 O(n²),先写朴素版;M6 再用 `Vec` 的原地压缩优化。
    /// 4. 如果 `add_bos`,在最前面插 bos_id。
    pub fn encode(&self, text: &str) -> Result<Vec<TokenId>> {
        let _ = text;
        bail!("M3:分词器还没实现(见 docs/ROADMAP.md),现在只能跑 `ferrum info`")
    }

    /// token id 序列 → 文本。
    ///
    /// 注意:单个 token 的字节可能不是合法 UTF-8(可能是半个汉字),
    /// 所以不能逐个 `from_utf8`,要**全部拼起来再解码**,遇到不完整序列
    /// 用 `String::from_utf8_lossy` 兜底。流式输出时还要处理"半个字"的
    /// 边界(见 `engine.rs` 里的说明)。
    pub fn decode(&self, ids: &[TokenId]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(v) = self.vocab.get(id as usize) {
                bytes.extend_from_slice(v);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
