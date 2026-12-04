//! Qwen3 超参数。全部来自 GGUF metadata,一个都不硬编码。

use crate::error::{bail, Result};
use crate::gguf::GgufFile;
use crate::ops::RopeTable;

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3Config {
    pub n_layers: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    /// 模型训练时的最大上下文(可以自己调小来省显存)。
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

        let n_heads = u("attention.head_count")?;
        let hidden = u("embedding_length")?;
        // key_length 是可选的:没有就用 hidden / n_heads。
        let head_dim = g
            .get_arch("attention.key_length")
            .ok()
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(hidden / n_heads);

        let cfg = Self {
            n_layers: u("block_count")?,
            hidden_size: hidden,
            n_heads,
            n_kv_heads: g
                .get_arch("attention.head_count_kv")
                .ok()
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(n_heads),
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
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// 加载阶段就把"结构上不可能成立"的配置挡掉。
    pub fn validate(&self) -> Result<()> {
        if self.n_heads == 0 || self.n_kv_heads == 0 {
            bail!("注意力头数不能为 0");
        }
        if self.n_heads % self.n_kv_heads != 0 {
            bail!(
                "n_heads {} 不能被 n_kv_heads {} 整除",
                self.n_heads,
                self.n_kv_heads
            );
        }
        if self.head_dim % 2 != 0 {
            bail!("head_dim {} 必须是偶数(RoPE 要成对旋转)", self.head_dim);
        }
        if self.vocab_size == 0 {
            bail!("词表为空:tokenizer.ggml.tokens 缺失");
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn rope_table(&self, max_seq: usize) -> RopeTable {
        RopeTable::new(self.head_dim, max_seq, self.rope_theta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen3_06b() -> Qwen3Config {
        Qwen3Config {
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
        }
    }

    #[test]
    fn derived_dims() {
        let c = qwen3_06b();
        assert_eq!(c.q_dim(), 2048);
        assert_eq!(c.kv_dim(), 1024);
    }

    #[test]
    fn rejects_bad_head_ratio() {
        let mut c = qwen3_06b();
        c.n_kv_heads = 5;
        assert!(c.validate().is_err());
    }

    #[test]
    fn rejects_odd_head_dim() {
        let mut c = qwen3_06b();
        c.head_dim = 127;
        assert!(c.validate().is_err());
    }
}
