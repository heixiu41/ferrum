//! Qwen3 模型:权重布局、加载、前向。
//!
//! ## 一个 decoder layer
//!
//! ```text
//! h = RMSNorm(x, attn_norm)
//! q = Wq·h   k = Wk·h   v = Wv·h
//! q = per_head_RMSNorm(q, q_norm)      ← Qwen3 特有,漏了就全错
//! k = per_head_RMSNorm(k, k_norm)
//! RoPE(q, k, pos)
//! KV cache 写入 pos
//! o = GQA_attention(q, K, V)
//! x = x + Wo·o                          ← 残差
//! h = RMSNorm(x, ffn_norm)
//! g = silu(Wgate·h) * (Wup·h)
//! x = x + Wdown·g                       ← 残差
//! ```
//!
//! ## 三个关键设计
//!
//! 1. **大张量懒加载**:`LayerPlan` 里只存 [`TensorSpec`](名字+偏移),真正的
//!    字节在需要时从 mmap 切一片,零拷贝、零额外内存。
//! 2. **小张量急切加载**:norm 权重只有几千个 f32,加载时直接反量化成
//!    `Vec<f32>`,省掉每个 token 每层重复解码。
//! 3. **计算只通过 [`Backend`] trait**:换 CPU/GPU 不改这个文件。

pub mod config;
pub mod kv;

use crate::backend::Backend;
use crate::error::{bail, Context, Result};
use crate::gguf::GgufFile;
use crate::ops::{self, AttentionParams};
use crate::tensor::{Tensor, TensorSpec};
use std::path::Path;

pub use config::Qwen3Config;
pub use kv::KvCache;

/// 一层的权重清单。
pub struct LayerPlan {
    pub attn_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub wq: TensorSpec,
    pub wk: TensorSpec,
    pub wv: TensorSpec,
    pub wo: TensorSpec,
    pub gate: TensorSpec,
    pub up: TensorSpec,
    pub down: TensorSpec,
}

/// 前向过程的临时缓冲区。每轮生成只分配一次,避免 28 层 × 9 个 Vec 的抖动。
struct Scratch {
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
}

impl Scratch {
    fn new(cfg: &Qwen3Config) -> Self {
        Self {
            h: vec![0.0; cfg.hidden_size],
            q: vec![0.0; cfg.q_dim()],
            k: vec![0.0; cfg.kv_dim()],
            v: vec![0.0; cfg.kv_dim()],
            attn: vec![0.0; cfg.q_dim()],
            proj: vec![0.0; cfg.hidden_size],
            gate: vec![0.0; cfg.intermediate_size],
            up: vec![0.0; cfg.intermediate_size],
        }
    }
}

pub struct Model {
    pub cfg: Qwen3Config,
    pub file: GgufFile,
    pub backend: Box<dyn Backend>,
    pub embed: TensorSpec,
    pub final_norm: Vec<f32>,
    /// tie embedding 时为 `None`,logits 直接用 `embed` 算。
    pub output: Option<TensorSpec>,
    pub layers: Vec<LayerPlan>,
    pub rope: crate::ops::RopeTable,
}

impl Model {
    pub fn load(
        path: impl AsRef<Path>,
        backend: Box<dyn Backend>,
        max_seq: usize,
    ) -> Result<Self> {
        let path = path.as_ref();
        let file = GgufFile::open(path)
            .with_context(|| format!("加载模型失败:{}", path.display()))?;
        let cfg = Qwen3Config::from_gguf(&file)?;

        if max_seq == 0 {
            bail!("max_seq 必须大于 0");
        }
        if max_seq > cfg.max_seq_len {
            eprintln!(
                "警告:请求上下文 {max_seq} 超过模型训练长度 {},RoPE 表会按 {max_seq} 生成",
                cfg.max_seq_len
            );
        }

        let embed = spec_checked(
            &file,
            "token_embd.weight",
            &[cfg.vocab_size, cfg.hidden_size],
        )?;
        let final_norm = norm_weight(&file, "output_norm.weight", cfg.hidden_size)?;
        let output = if cfg.tie_embeddings {
            None
        } else {
            Some(spec_checked(
                &file,
                "output.weight",
                &[cfg.vocab_size, cfg.hidden_size],
            )?)
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("blk.{l}.");
            let layer = LayerPlan {
                attn_norm: norm_weight(&file, &format!("{p}attn_norm.weight"), cfg.hidden_size)?,
                q_norm: norm_weight(&file, &format!("{p}attn_q_norm.weight"), cfg.head_dim)
                    .with_context(|| format!("第 {l} 层缺少 QK-norm,Qwen3 必须有"))?,
                k_norm: norm_weight(&file, &format!("{p}attn_k_norm.weight"), cfg.head_dim)?,
                ffn_norm: norm_weight(&file, &format!("{p}ffn_norm.weight"), cfg.hidden_size)?,
                wq: spec_checked(
                    &file,
                    &format!("{p}attn_q.weight"),
                    &[cfg.q_dim(), cfg.hidden_size],
                )?,
                wk: spec_checked(
                    &file,
                    &format!("{p}attn_k.weight"),
                    &[cfg.kv_dim(), cfg.hidden_size],
                )?,
                wv: spec_checked(
                    &file,
                    &format!("{p}attn_v.weight"),
                    &[cfg.kv_dim(), cfg.hidden_size],
                )?,
                wo: spec_checked(
                    &file,
                    &format!("{p}attn_output.weight"),
                    &[cfg.hidden_size, cfg.q_dim()],
                )?,
                gate: spec_checked(
                    &file,
                    &format!("{p}ffn_gate.weight"),
                    &[cfg.intermediate_size, cfg.hidden_size],
                )?,
                up: spec_checked(
                    &file,
                    &format!("{p}ffn_up.weight"),
                    &[cfg.intermediate_size, cfg.hidden_size],
                )?,
                down: spec_checked(
                    &file,
                    &format!("{p}ffn_down.weight"),
                    &[cfg.hidden_size, cfg.intermediate_size],
                )?,
            };
            layers.push(layer);
        }

        let rope = cfg.rope_table(max_seq);
        Ok(Self {
            cfg,
            file,
            backend,
            embed,
            final_norm,
            output,
            layers,
            rope,
        })
    }

    /// 权重视图。数据仍留在 mmap 里,这里只是切一片。
    fn t<'a>(&'a self, spec: &'a TensorSpec) -> Result<Tensor<'a>> {
        spec.view(self.file.data())
    }

    /// 跑一段 token,返回**最后一个位置**的 logits。
    ///
    /// `start_pos` 是这些 token 在序列中的起始位置,也等于调用前 `cache.len`。
    /// prefill 时传整段 prompt,解码时每次传 1 个 token。
    pub fn forward(
        &self,
        tokens: &[u32],
        start_pos: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("forward 至少需要 1 个 token");
        }
        let end = start_pos + tokens.len();
        if end > cache.max_seq {
            bail!(
                "上下文超限:需要到位置 {end},KV cache 只有 {}",
                cache.max_seq
            );
        }
        if cache.len != start_pos {
            bail!(
                "KV cache 长度 {} 与 start_pos {} 不一致",
                cache.len,
                start_pos
            );
        }

        let cfg = &self.cfg;
        let mut x = vec![0.0f32; cfg.hidden_size];
        let mut scratch = Scratch::new(cfg);

        for (i, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + i;
            self.embed_token(tok, &mut x)?;
            for l in 0..cfg.n_layers {
                self.layer_forward(l, &mut x, pos, cache, &mut scratch)?;
            }
        }

        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.finalize(&x, &mut logits)?;
        Ok(logits)
    }

    fn embed_token(&self, tok: u32, out: &mut [f32]) -> Result<()> {
        let emb = self.t(&self.embed)?;
        if tok as usize >= emb.rows() {
            bail!("token id {tok} 超出词表大小 {}", emb.rows());
        }
        emb.row_to_f32(tok as usize, out)
    }

    fn finalize(&self, x: &[f32], logits: &mut [f32]) -> Result<()> {
        let mut h = vec![0.0f32; x.len()];
        self.backend
            .rms_norm(x, &self.final_norm, self.cfg.rms_eps, &mut h)?;
        match &self.output {
            Some(spec) => self.backend.matvec(&self.t(spec)?, &h, logits),
            None => self.backend.matvec(&self.t(&self.embed)?, &h, logits),
        }
    }

    fn layer_forward(
        &self,
        l: usize,
        x: &mut [f32],
        pos: usize,
        cache: &mut KvCache,
        s: &mut Scratch,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let p = &self.layers[l];
        let eps = cfg.rms_eps;

        // ---- attention ----
        self.backend.rms_norm(x, &p.attn_norm, eps, &mut s.h)?;
        self.backend.matvec(&self.t(&p.wq)?, &s.h, &mut s.q)?;
        self.backend.matvec(&self.t(&p.wk)?, &s.h, &mut s.k)?;
        self.backend.matvec(&self.t(&p.wv)?, &s.h, &mut s.v)?;

        // QK-norm:每个头独立做一次 head_dim 的 RMSNorm
        self.per_head_norm(&p.q_norm, &mut s.q, cfg.n_heads)?;
        self.per_head_norm(&p.k_norm, &mut s.k, cfg.n_kv_heads)?;

        self.backend.rope(&mut s.q, cfg.n_heads, pos, &self.rope)?;
        self.backend
            .rope(&mut s.k, cfg.n_kv_heads, pos, &self.rope)?;

        cache.write(l, pos, &s.k, &s.v)?;

        let params = AttentionParams {
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            cache_len: pos + 1,
        };
        self.backend
            .attention(&s.q, cache.k(l), cache.v(l), &mut s.attn, &params)?;

        self.backend.matvec(&self.t(&p.wo)?, &s.attn, &mut s.proj)?;
        ops::add_inplace(x, &s.proj)?;

        // ---- SwiGLU FFN ----
        self.backend.rms_norm(x, &p.ffn_norm, eps, &mut s.h)?;
        self.backend.matvec(&self.t(&p.gate)?, &s.h, &mut s.gate)?;
        self.backend.matvec(&self.t(&p.up)?, &s.h, &mut s.up)?;
        self.backend.silu_mul(&mut s.gate, &s.up)?;
        self.backend.matvec(&self.t(&p.down)?, &s.gate, &mut s.proj)?;
        ops::add_inplace(x, &s.proj)?;

        Ok(())
    }

    /// 对 `[n_heads, head_dim]` 逐头做 RMSNorm(权重是 `[head_dim]`)。
    fn per_head_norm(&self, w: &[f32], x: &mut [f32], n_heads: usize) -> Result<()> {
        let hd = self.cfg.head_dim;
        let mut tmp = vec![0.0f32; hd];
        for h in 0..n_heads {
            let head = &mut x[h * hd..(h + 1) * hd];
            self.backend.rms_norm(head, w, self.cfg.rms_eps, &mut tmp)?;
            head.copy_from_slice(&tmp);
        }
        Ok(())
    }

    /// 这张表里多少参数是"真"的(去掉 padding)。
    pub fn weight_bytes(&self) -> usize {
        let mut n = self.embed.nbytes;
        if let Some(o) = &self.output {
            n += o.nbytes;
        }
        for l in &self.layers {
            n += l.wq.nbytes + l.wk.nbytes + l.wv.nbytes + l.wo.nbytes;
            n += l.gate.nbytes + l.up.nbytes + l.down.nbytes;
        }
        n
    }
}

fn spec_checked(g: &GgufFile, name: &str, expected: &[usize]) -> Result<TensorSpec> {
    let s = TensorSpec::from_gguf(g, name)?;
    if s.shape != expected {
        bail!(
            "张量 {name} 形状不符:期望 {expected:?},实际 {:?}",
            s.shape
        );
    }
    Ok(s)
}

fn norm_weight(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>> {
    let s = spec_checked(g, name, &[len])?;
    let data = g.data();
    s.view(data)?.to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;

    /// 结构级验证:不跑数学,但把 310 个张量的名字、形状、dtype 全部走一遍。
    /// 模型不在时自动跳过。
    #[test]
    fn loads_real_model_structure() {
        let path = std::path::Path::new("models/Qwen3-0.6B-Q4_K_M.gguf");
        if !path.exists() {
            eprintln!("跳过:没找到 {}", path.display());
            return;
        }
        let model = Model::load(path, Box::new(CpuBackend::new()), 512).unwrap();

        assert_eq!(model.cfg.n_layers, 28);
        assert_eq!(model.cfg.hidden_size, 1024);
        assert_eq!(model.cfg.n_heads, 16);
        assert_eq!(model.cfg.n_kv_heads, 8);
        assert_eq!(model.cfg.head_dim, 128);
        assert!(model.cfg.tie_embeddings);
        assert_eq!(model.cfg.q_dim(), 2048);
        assert_eq!(model.cfg.kv_dim(), 1024);

        assert_eq!(model.layers.len(), 28);
        let l0 = &model.layers[0];
        assert_eq!(l0.wq.shape, vec![2048, 1024]);
        assert_eq!(l0.wk.shape, vec![1024, 1024]);
        assert_eq!(l0.wo.shape, vec![1024, 2048]);
        assert_eq!(l0.gate.shape, vec![3072, 1024]);
        assert_eq!(l0.down.shape, vec![1024, 3072]);
        // QK-norm 是每头一个 128 维向量
        assert_eq!(l0.q_norm.len(), 128);
        assert_eq!(l0.k_norm.len(), 128);
        assert_eq!(l0.attn_norm.len(), 1024);

        assert_eq!(model.embed.shape, vec![151936, 1024]);
        assert_eq!(model.output, None, "tie embedding 不该有 output.weight");
        assert_eq!(model.rope.max_seq(), 512);

        // 大张量总字节 = 文件总权重 - 所有 norm(262144 字节)
        assert_eq!(model.weight_bytes(), 390_753_280 - 262_144);
    }
}
