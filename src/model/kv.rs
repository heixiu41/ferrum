//! KV cache。
//!
//! 布局:`[max_seq, n_kv_heads, head_dim]`,每层一份,扁平 `Vec<f32>`。
//!
//! 为什么按"位置优先"排(而不是 `[head, pos, dim]`)?
//! 因为 attention 里最内层循环是沿 `dim` 做点积,`dim` 连续 → 顺序访存。
//! 换成头部优先会退化成跨步读,慢 2-3 倍。
//!
//! 显存估算(Qwen3-0.6B,4096 上下文,f32):
//! `28 层 × 2(k/v)× 4096 × 8 头 × 128 维 × 4 B ≈ 0.94 GB`。

use crate::error::{bail, Result};
use crate::model::config::Qwen3Config;

pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// 已经写入的位置数。
    pub len: usize,
    pub max_seq: usize,
    pub kv_dim: usize,
}

impl KvCache {
    pub fn new(cfg: &Qwen3Config, max_seq: usize) -> Result<Self> {
        if max_seq == 0 {
            bail!("max_seq 必须大于 0");
        }
        let per_layer = max_seq * cfg.kv_dim();
        Ok(Self {
            k: vec![vec![0.0f32; per_layer]; cfg.n_layers],
            v: vec![vec![0.0f32; per_layer]; cfg.n_layers],
            len: 0,
            max_seq,
            kv_dim: cfg.kv_dim(),
        })
    }

    /// 把第 `layer` 层在位置 `pos` 的 k/v 写进去。
    pub fn write(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<()> {
        if layer >= self.k.len() {
            bail!("层号 {layer} 越界(共 {} 层)", self.k.len());
        }
        if pos >= self.max_seq {
            bail!("位置 {pos} 超出 KV cache 容量 {}", self.max_seq);
        }
        if k.len() != self.kv_dim || v.len() != self.kv_dim {
            bail!("kv 维度不匹配:{} vs {}", k.len(), self.kv_dim);
        }
        let off = pos * self.kv_dim;
        self.k[layer][off..off + self.kv_dim].copy_from_slice(k);
        self.v[layer][off..off + self.kv_dim].copy_from_slice(v);
        self.len = self.len.max(pos + 1);
        Ok(())
    }

    /// 第 `layer` 层的 k 缓冲。attention 用前 `cache_len * kv_dim` 个元素。
    pub fn k(&self, layer: usize) -> &[f32] {
        &self.k[layer]
    }

    pub fn v(&self, layer: usize) -> &[f32] {
        &self.v[layer]
    }

    /// 清空(复用进程内存,不重新分配)。
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// 缓冲总共占多少字节。
    pub fn bytes(&self) -> usize {
        self.k.iter().chain(self.v.iter()).map(|l| l.len() * 4).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Qwen3Config {
        Qwen3Config {
            n_layers: 2,
            hidden_size: 8,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            intermediate_size: 16,
            vocab_size: 32,
            max_seq_len: 8,
            rms_eps: 1e-6,
            rope_theta: 1e4,
            tie_embeddings: true,
        }
    }

    #[test]
    fn write_then_read() {
        let c = cfg();
        let mut cache = KvCache::new(&c, 8).unwrap();
        let k = vec![1.0f32; c.kv_dim()];
        let v = vec![2.0f32; c.kv_dim()];
        cache.write(1, 3, &k, &v).unwrap();
        assert_eq!(cache.len, 4);
        let off = 3 * c.kv_dim();
        assert_eq!(&cache.k(1)[off..off + c.kv_dim()], &k[..]);
        assert_eq!(&cache.v(1)[off..off + c.kv_dim()], &v[..]);
    }

    #[test]
    fn rejects_out_of_range() {
        let c = cfg();
        let mut cache = KvCache::new(&c, 4).unwrap();
        let k = vec![0.0f32; c.kv_dim()];
        assert!(cache.write(0, 4, &k, &k).is_err());
        assert!(cache.write(9, 0, &k, &k).is_err());
    }

    #[test]
    fn reset_keeps_capacity() {
        let c = cfg();
        let mut cache = KvCache::new(&c, 4).unwrap();
        let bytes = cache.bytes();
        cache.write(0, 0, &vec![0.0; c.kv_dim()], &vec![0.0; c.kv_dim()])
            .unwrap();
        cache.reset();
        assert_eq!(cache.len, 0);
        assert_eq!(cache.bytes(), bytes);
    }
}
