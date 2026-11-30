//! Qwen3 模型结构 + KV cache + forward。
//!
//! ## 一个 decoder layer 的计算顺序
//!
//! ```text
//! h = x
//! x = x + Attention(RMSNorm(h))          ← pre-norm,残差在外面
//! h = x
//! x = x + SwiGLU_MLP(RMSNorm(h))
//! ```
//!
//! Attention 内部:
//!
//! ```text
//! q = Wq · norm(x)        [n_heads    * head_dim]
//! k = Wk · norm(x)        [n_kv_heads * head_dim]
//! v = Wv · norm(x)        [n_kv_heads * head_dim]
//! q = q_norm(q)           ← 每头一个 RMSNorm!Qwen3 特有,漏了就全错
//! k = k_norm(k)           ← 同上
//! q, k = RoPE(q, k, pos)
//! 写入 KV cache
//! out = GQA_attention(q, K_cache, V_cache)
//! out = Wo · out
//! ```
//!
//! ## 三个最容易错的点
//!
//! 1. **QK-norm**:`attn_q_norm.weight` / `attn_k_norm.weight`,形状是
//!    `[head_dim]`,对**每个头**分别做 RMSNorm。Qwen2 没有这个,Qwen3 有。
//! 2. **没有 bias**:Qwen3 所有权重矩阵都没有 bias 项。
//! 3. **权重是 `[out, in]`**:GGUF 的 dims 已经逆序过了,
//!    `attn_q.weight` 的形状应该是 `[n_heads*head_dim, hidden]`。

use crate::cpu;
use crate::error::{bail, Result};
use crate::gguf::GgufFile;
use crate::tensor::Tensor;
use std::collections::HashMap;

/// Qwen3 的超参。全部来自 GGUF metadata,不要硬编码。
#[derive(Debug, Clone)]
pub struct Qwen3Config {
    pub n_layers: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// Qwen3-0.6B 是 tie 的:没有 `output.weight`,直接复用 `token_embd.weight`。
    pub tie_embeddings: bool,
}

impl Qwen3Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.arch()?;
        if arch != "qwen3" {
            bail!("只支持 qwen3 架构,当前文件是 {arch}");
        }
        let u = |k: &str| -> Result<usize> {
            g.get_arch(k)?
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| anyhow::anyhow!("metadata {arch}.{k} 不是整数"))
        };
        let head_count = u("attention.head_count")?;
        let hidden = u("embedding_length")?;
        // key_length 是可选的:没有就用 hidden / n_heads。
        let head_dim = g
            .get_arch("attention.key_length")
            .ok()
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(hidden / head_count);

        Ok(Self {
            n_layers: u("block_count")?,
            hidden_size: hidden,
            n_heads: head_count,
            n_kv_heads: g
                .get_arch("attention.head_count_kv")
                .ok()
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(head_count),
            head_dim,
            intermediate_size: u("feed_forward_length")?,
            vocab_size: g
                .metadata
                .get("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0),
            max_seq_len: g
                .get_arch("context_length")
                .ok()
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(40960),
            rms_eps: g
                .get_arch("attention.layer_norm_rms_epsilon")?
                .as_f32()
                .unwrap_or(1e-6),
            rope_theta: g
                .get_arch("rope.freq_base")
                .ok()
                .and_then(|v| v.as_f32())
                .unwrap_or(1_000_000.0),
            tie_embeddings: g.tensor("output.weight").is_none(),
        })
    }

    /// QKV 投影的输出维度。
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// KV cache:每层存 `n_kv_heads × max_seq × head_dim` 个 f32。
///
/// 容量估算(Qwen3-0.6B,28 层,8 kv 头,head_dim 128,f32):
/// `28 × 2 × 4096 × 8 × 128 × 4 B ≈ 0.94 GB`。
/// 真实引擎几乎都用 f16 存 KV,或者只开 4k 上下文。
pub struct KvCache {
    /// 每层一个 `[max_seq, n_kv_heads, head_dim]` 的扁平 buffer。
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub len: usize,
    pub max_seq: usize,
    pub kv_dim: usize,
}

impl KvCache {
    pub fn new(cfg: &Qwen3Config, max_seq: usize) -> Self {
        let per_layer = max_seq * cfg.kv_dim();
        Self {
            k: vec![vec![0.0; per_layer]; cfg.n_layers],
            v: vec![vec![0.0; per_layer]; cfg.n_layers],
            len: 0,
            max_seq,
            kv_dim: cfg.kv_dim(),
        }
    }

    /// 第 `layer` 层、前 `len` 个位置的 key,形状 `[len, kv_dim]`。
    pub fn k_prefix(&self, layer: usize) -> &[f32] {
        &self.k[layer][..self.len * self.kv_dim]
    }

    pub fn v_prefix(&self, layer: usize) -> &[f32] {
        &self.v[layer][..self.len * self.kv_dim]
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }
}

pub struct Model {
    pub cfg: Qwen3Config,
    /// 张量名 → 张量。注意这里存的是 `TensorInfo` 的索引,
    /// 真实的字节还在 mmap 里 —— 避免写自引用结构体(Rust 里很痛苦)。
    pub tensors: HashMap<String, usize>,
    pub file: GgufFile,
    /// 预计算的 RoPE cos/sin 表,`[max_seq, head_dim/2]`。
    pub rope_cache: Option<(Vec<f32>, Vec<f32>)>,
}

impl Model {
    pub fn load(path: impl AsRef<std::path::Path>, max_seq: usize) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let cfg = Qwen3Config::from_gguf(&file)?;
        let tensors = file
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        let _ = max_seq;
        Ok(Self {
            cfg,
            tensors,
            file,
            rope_cache: None,
        })
    }

    /// 取一个张量并检查形状。
    pub fn tensor(&self, name: &str, expected: &[usize]) -> Result<Tensor<'_>> {
        let t = Tensor::from_gguf(&self.file, name)?;
        if t.shape != expected {
            bail!(
                "张量 {name} 形状不符:期望 {expected:?},实际 {:?}",
                t.shape
            );
        }
        Ok(t)
    }

    /// 跑一次 forward,返回**最后一个位置**的 logits(`[vocab_size]`)。
    ///
    /// 输入 `tokens` 通常是:prompt 的整段(第一次调用),或者上一个采样出的 token
    /// (之后每次调用 1 个)。`start_pos` 是这些 token 在序列里的起始位置,
    /// 也就是当前 KV cache 的长度。
    ///
    /// # TODO(M4 → M5)
    ///
    /// 建议分两步做,不要一次写完:
    ///
    /// **M4 第一步:单 token、无 cache、单层循环**
    /// 1. `x = token_embd[tokens[0]]`(查表,`[hidden]`)
    /// 2. 对 `layer in 0..n_layers`:
    ///    - `h = rms_norm(x, attn_norm[layer])`
    ///    - `q = matvec(wq[layer], h)` → `[q_dim]`
    ///    - `k = matvec(wk[layer], h)` → `[kv_dim]`
    ///    - `v = matvec(wv[layer], h)` → `[kv_dim]`
    ///    - 对每个头做 `q_norm` / `k_norm`(RMSNorm,权重是 `[head_dim]`)
    ///    - RoPE
    ///    - 写 KV cache,然后做 attention(此时 cache 只有 1 个位置)
    ///    - `x += matvec(wo[layer], attn_out)`
    ///    - `h = rms_norm(x, ffn_norm[layer])`
    ///    - `gate = matvec(ffn_gate[layer], h)`,`up = matvec(ffn_up[layer], h)`
    ///    - `silu(gate) *= up`,`x += matvec(ffn_down[layer], gate)`
    /// 3. `x = rms_norm(x, output_norm)`
    /// 4. `logits = matvec(token_embd.T, x)`(tie 的情况)或 `output.weight`
    ///
    /// **M5 第二步:接上 cache 和多 token**
    /// - 每次只把**新的** token 喂进来,`start_pos` 之前的 k/v 直接从 cache 读。
    /// - prompt 阶段可以把整段一起算(prefill),那时是 `[seq, hidden]` 的批量,
    ///   需要 `matmul` 而不是 `matvec`。第一版可以偷懒:prefill 也逐 token 算。
    ///
    /// **验证方法(重要)**:把你的 logits 和 HuggingFace transformers
    /// 跑同一个模型、同一个 prompt 的输出做对比。第一个 token 的 top-1 id
    /// 必须完全一致,logits 的绝对误差应该 < 1e-3。对不上就说明前面某一步
    /// 写错了 —— 从最后一层往前逐层导出中间值比对。
    pub fn forward(
        &mut self,
        _tokens: &[u32],
        _start_pos: usize,
        _cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let _ = cpu::add_inplace;
        todo!("M4: 先实现单 token 无 cache 版本;M5: 接 KV cache")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_size_estimate() {
        let cfg = Qwen3Config {
            n_layers: 28,
            hidden_size: 1024,
            n_heads: 16,
            n_kv_heads: 8,
            head_dim: 128,
            intermediate_size: 3072,
            vocab_size: 151936,
            max_seq_len: 40960,
            rms_eps: 1e-6,
            rope_theta: 1e6,
            tie_embeddings: true,
        };
        let c = KvCache::new(&cfg, 1024);
        // 28 层 × 2(k/v)× 1024 pos × 8 head × 128 dim × 4 B
        let bytes = c
            .k
            .iter()
            .chain(c.v.iter())
            .map(|v| v.len() * 4)
            .sum::<usize>();
        assert_eq!(bytes, 28 * 2 * 1024 * 8 * 128 * 4);
        println!("KV cache @1024 ctx = {:.2} MiB", bytes as f64 / (1024.0 * 1024.0));
    }
}
