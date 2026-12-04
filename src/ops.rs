//! 数值算子的**标量参考实现** —— 正确性优先,性能留给 M6。
//!
//! 这一层的价值:
//! 1. 任何后端(CUDA)写完后,都可以拿这里的输出做对拍;
//! 2. 单元测试可以手工算几个数验证,不依赖模型文件;
//! 3. 所有花招(量化、SIMD、kernel 融合)都藏在这一层下面,
//!    上层模型代码看到的就是干净的 f32 语义。

use crate::error::{bail, Result};

// ---------------------------------------------------------------------------
// 归一化 / 激活
// ---------------------------------------------------------------------------

/// RMSNorm:`out[i] = x[i] / rms(x) * w[i]`,`rms = sqrt(mean(x²) + eps)`。
///
/// 和 LayerNorm 的区别:**不减均值**,没有 bias。
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    if x.len() != w.len() {
        bail!("rms_norm 维度不匹配:x={} w={}", x.len(), w.len());
    }
    if out.len() != x.len() {
        bail!("rms_norm 输出维度不匹配:out={} x={}", out.len(), x.len());
    }
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (sum_sq / x.len() as f32 + eps).sqrt();
    for ((o, &v), &wi) in out.iter_mut().zip(x).zip(w) {
        *o = v * scale * wi;
    }
    Ok(())
}

/// SiLU:`x * sigmoid(x)`,原地。
pub fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let t = *v;
        *v = t / (1.0 + (-t).exp());
    }
}

/// SwiGLU 的合并写法:`gate = silu(gate) * up`,原地。
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) -> Result<()> {
    if gate.len() != up.len() {
        bail!("silu_mul 维度不匹配:{} vs {}", gate.len(), up.len());
    }
    for (g, &u) in gate.iter_mut().zip(up) {
        let t = *g;
        *g = t / (1.0 + (-t).exp()) * u;
    }
    Ok(())
}

/// 原地 softmax,数值稳定版(先减最大值,防止 exp 溢出成 inf)。
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

// ---------------------------------------------------------------------------
// 逐元素
// ---------------------------------------------------------------------------

pub fn add_inplace(a: &mut [f32], b: &[f32]) -> Result<()> {
    if a.len() != b.len() {
        bail!("add 维度不匹配:{} vs {}", a.len(), b.len());
    }
    for (x, &y) in a.iter_mut().zip(b) {
        *x += y;
    }
    Ok(())
}

pub fn copy_into(dst: &mut [f32], offset: usize, src: &[f32]) -> Result<()> {
    if offset + src.len() > dst.len() {
        bail!("copy_into 越界:{}..{} > {}", offset, offset + src.len(), dst.len());
    }
    dst[offset..offset + src.len()].copy_from_slice(src);
    Ok(())
}

// ---------------------------------------------------------------------------
// 矩阵向量乘
// ---------------------------------------------------------------------------

/// `y = W · x`。`W` 是 `[out, in]` 行主序,`x` 是 `[in]`,`y` 是 `[out]`。
///
/// 用 rayon 按输出行并行 —— 行与行完全独立,这是最省事的并行切分。
pub fn matvec_f32(w: &[f32], x: &[f32], y: &mut [f32]) -> Result<()> {
    let k = x.len();
    let n = y.len();
    if w.len() != n * k {
        bail!("matvec 维度不匹配:w={} out*in={}", w.len(), n * k);
    }
    use rayon::prelude::*;
    y.par_iter_mut().enumerate().for_each(|(i, o)| {
        let row = &w[i * k..(i + 1) * k];
        let mut acc = 0.0f32;
        for (&wv, &xv) in row.iter().zip(x) {
            acc += wv * xv;
        }
        *o = acc;
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

/// 预计算的旋转位置编码表。
///
/// 为什么预计算:每个 token 每层都要算一次 cos/sin,而 `sin/cos` 是几十个
/// 周期的调用。表大小 = `max_seq × head_dim/2 × 2 × 4 B`,4096 上下文
/// (head_dim=128)只有 2 MB —— 用内存换掉全部三角函数。
pub struct RopeTable {
    pub head_dim: usize,
    half: usize,
    max_seq: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    /// `theta` 是底数:Qwen3 用 1_000_000,大多数老模型用 10_000。
    pub fn new(head_dim: usize, max_seq: usize, theta: f32) -> Self {
        assert!(head_dim % 2 == 0, "head_dim 必须是偶数");
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; max_seq * half];
        let mut sin = vec![0.0f32; max_seq * half];
        for pos in 0..max_seq {
            for i in 0..half {
                // inv_freq = theta ^ (-2i / head_dim)
                let inv_freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
                let angle = pos as f32 * inv_freq;
                cos[pos * half + i] = angle.cos();
                sin[pos * half + i] = angle.sin();
            }
        }
        Self {
            head_dim,
            half,
            max_seq,
            cos,
            sin,
        }
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// 原地旋转 `[n_heads, head_dim]`。
    ///
    /// ## 配对方式(最容易搞错的地方)
    ///
    /// Qwen / Llama 的 HF 实现用 `rotate_half`:
    ///
    /// ```text
    /// rotate_half(x) = cat(-x[half:], x[:half])
    /// q' = q * cos + rotate_half(q) * sin
    /// ```
    ///
    /// 展开后是**前后半段配对** `(i, i + half)`:
    ///
    /// ```text
    /// q'[i]      = q[i]      * cos(θ_i) - q[i+half]      * sin(θ_i)
    /// q'[i+half] = q[i+half] * cos(θ_i) + q[i]           * sin(θ_i)
    /// ```
    ///
    /// 而不是"相邻维度配对" `(2i, 2i+1)` —— 那个是 GPT-J/GPT-2 之外的
    /// 少数实现用的。搞混了不会报错,只会让模型输出变成复读机。
    pub fn apply(&self, x: &mut [f32], n_heads: usize, pos: usize) -> Result<()> {
        if pos >= self.max_seq {
            bail!("RoPE 位置 {pos} 超出预计算范围 {}", self.max_seq);
        }
        if x.len() != n_heads * self.head_dim {
            bail!(
                "RoPE 维度不匹配:x={} heads*head_dim={}",
                x.len(),
                n_heads * self.head_dim
            );
        }
        let base = pos * self.half;
        for h in 0..n_heads {
            let head = &mut x[h * self.head_dim..(h + 1) * self.head_dim];
            for i in 0..self.half {
                let c = self.cos[base + i];
                let s = self.sin[base + i];
                let a = head[i];
                let b = head[i + self.half];
                head[i] = a * c - b * s;
                head[i + self.half] = a * s + b * c;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// 一次解码步的 attention 参数。
#[derive(Debug, Clone, Copy)]
pub struct AttentionParams {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// KV cache 里已有的位置数(含当前 token)。
    pub cache_len: usize,
}

/// 单 token 的因果注意力。
///
/// - `q`:`[n_heads * head_dim]`
/// - `k_cache` / `v_cache`:`[cache_len, n_kv_heads, head_dim]`,扁平存放
/// - `out`:`[n_heads * head_dim]`
///
/// GQA:每 `n_heads / n_kv_heads` 个 query 头共用一组 kv 头。
pub fn attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    p: &AttentionParams,
) -> Result<()> {
    if p.n_heads % p.n_kv_heads != 0 {
        bail!("n_heads {} 不能整除 n_kv_heads {}", p.n_heads, p.n_kv_heads);
    }
    let expected_kv = p.cache_len * p.n_kv_heads * p.head_dim;
    if k_cache.len() < expected_kv || v_cache.len() < expected_kv {
        bail!(
            "KV cache 太小:需要 {expected_kv},实际 k={} v={}",
            k_cache.len(),
            v_cache.len()
        );
    }
    if q.len() != p.n_heads * p.head_dim || out.len() != q.len() {
        bail!("q/out 维度不匹配");
    }

    let group = p.n_heads / p.n_kv_heads;
    let hd = p.head_dim;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut scores = vec![0.0f32; p.cache_len];

    for h in 0..p.n_heads {
        let kv_head = h / group;
        let qh = &q[h * hd..(h + 1) * hd];

        // 1. scores[t] = q · k[t] * scale
        for (t, scores_t) in scores.iter_mut().enumerate() {
            let base = (t * p.n_kv_heads + kv_head) * hd;
            let kt = &k_cache[base..base + hd];
            let mut dot = 0.0f32;
            for (&a, &b) in qh.iter().zip(kt) {
                dot += a * b;
            }
            *scores_t = dot * scale;
        }

        // 2. softmax
        softmax_inplace(&mut scores);

        // 3. out = Σ scores[t] * v[t]
        let oh = &mut out[h * hd..(h + 1) * hd];
        oh.fill(0.0);
        for (t, &s) in scores.iter().enumerate() {
            if s == 0.0 {
                continue;
            }
            let base = (t * p.n_kv_heads + kv_head) * hd;
            let vt = &v_cache[base..base + hd];
            for d in 0..hd {
                oh[d] += s * vt[d];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn rms_norm_matches_hand_calc() {
        // x = [3, 4],rms = sqrt(25/2) = 3.5355
        let x = [3.0, 4.0];
        let w = [1.0, 1.0];
        let mut out = [0.0; 2];
        rms_norm(&x, &w, 0.0, &mut out).unwrap();
        let rms = (25.0f32 / 2.0).sqrt();
        assert!(close(out[0], 3.0 / rms, 1e-6));
        assert!(close(out[1], 4.0 / rms, 1e-6));
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [1.0, 2.0, 3.0, -5.0];
        softmax_inplace(&mut x);
        let sum: f32 = x.iter().sum();
        assert!(close(sum, 1.0, 1e-6));
        assert!(x[2] > x[1] && x[1] > x[0] && x[0] > x[3]);
    }

    #[test]
    fn softmax_is_shift_invariant() {
        let mut a = [1.0, 2.0, 3.0];
        let mut b = [101.0, 102.0, 103.0];
        softmax_inplace(&mut a);
        softmax_inplace(&mut b);
        for i in 0..3 {
            assert!(close(a[i], b[i], 1e-5));
        }
    }

    #[test]
    fn matvec_identity() {
        let w = [1.0, 0.0, 0.0, 1.0]; // 2x2 单位阵
        let x = [3.0, 5.0];
        let mut y = [0.0; 2];
        matvec_f32(&w, &x, &mut y).unwrap();
        assert_eq!(y, [3.0, 5.0]);
    }

    #[test]
    fn matvec_dimension_check() {
        let w = [1.0, 0.0, 0.0]; // 长度 3,但 out*in = 4
        let mut y = [0.0; 2];
        assert!(matvec_f32(&w, &[1.0, 2.0], &mut y).is_err());
    }

    #[test]
    fn rope_preserves_norm() {
        let table = RopeTable::new(8, 16, 1_000_000.0);
        let mut x: Vec<f32> = (0..8).map(|i| i as f32 * 0.5).collect();
        let before: f32 = x.iter().map(|v| v * v).sum();
        table.apply(&mut x, 1, 3).unwrap();
        let after: f32 = x.iter().map(|v| v * v).sum();
        // 旋转是正交变换,长度必须不变
        assert!(close(before, after, 1e-5), "{before} vs {after}");
    }

    #[test]
    fn rope_position_zero_is_identity() {
        let table = RopeTable::new(8, 16, 1_000_000.0);
        let orig: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let mut x = orig.clone();
        table.apply(&mut x, 1, 0).unwrap();
        for (a, b) in x.iter().zip(&orig) {
            assert!(close(*a, *b, 1e-6));
        }
    }

    /// 钉死配对约定:必须是 (i, i+half),不是 (2i, 2i+1)。
    #[test]
    fn rope_pairs_first_half_with_second_half() {
        let head_dim = 8;
        let half = head_dim / 2;
        // 用较大的 pos,让 i=2 那个频率真的转起来(sin 不能接近 0)
        let table = RopeTable::new(head_dim, 4096, 1_000_000.0);
        let pos = 1000;

        // 只有 x[2] 非零 → 旋转后能量应该出现在下标 2 和 2+half 上
        let mut x = vec![0.0f32; head_dim];
        x[2] = 1.0;
        table.apply(&mut x, 1, pos).unwrap();

        let energy: f32 = x.iter().map(|v| v * v).sum();
        assert!(close(energy, 1.0, 1e-5));
        assert!(x[2].abs() > 0.1, "x[2] 应该守恒到 cos 分量,实际 {}", x[2]);
        assert!(
            x[2 + half].abs() > 0.1,
            "x[2+half] 应该拿到 sin 分量,实际 {}",
            x[2 + half]
        );
        // 相邻配对的话能量会跑到 x[3];这里断言它没有
        assert!(x[3].abs() < 1e-6, "x[3] 不该被动到(说明用了相邻配对)");
    }

    #[test]
    fn rope_exceeding_max_seq_errors() {
        let table = RopeTable::new(4, 2, 10000.0);
        let mut x = [0.0; 4];
        assert!(table.apply(&mut x, 1, 2).is_err());
    }

    #[test]
    fn attention_single_position_returns_value() {
        // cache 只有 1 个位置时 softmax 恒为 1,输出必然等于 v
        let hd = 4;
        let q = vec![0.7f32; hd];
        let k = vec![0.1f32; hd];
        let v: Vec<f32> = (0..hd).map(|i| i as f32 + 1.0).collect();
        let mut out = vec![0.0f32; hd];
        let p = AttentionParams {
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: hd,
            cache_len: 1,
        };
        attention(&q, &k, &v, &mut out, &p).unwrap();
        for d in 0..hd {
            assert!(close(out[d], v[d], 1e-6));
        }
    }

    #[test]
    fn attention_gqa_heads_share_kv() {
        // 2 个 q 头共享 1 个 kv 头,两个头的输出应该相同
        let hd = 2;
        let q = vec![1.0, 0.0, 1.0, 0.0];
        let k = vec![1.0, 0.0];
        let v = vec![7.0, 9.0];
        let mut out = vec![0.0f32; 4];
        let p = AttentionParams {
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: hd,
            cache_len: 1,
        };
        attention(&q, &k, &v, &mut out, &p).unwrap();
        assert_eq!(out[0], out[2]);
        assert_eq!(out[1], out[3]);
    }

    #[test]
    fn silu_mul_matches_formula() {
        let mut g = [0.0f32, 1.0, -1.0];
        let u = [2.0f32, 3.0, 4.0];
        silu_mul_inplace(&mut g, &u).unwrap();
        assert!(close(g[0], 0.0, 1e-6));
        // 1 * sigmoid(1) * 3
        let expect = 1.0 / (1.0 + (-1.0f32).exp()) * 3.0;
        assert!(close(g[1], expect, 1e-6));
    }
}
