//! CPU 数值 kernel —— 引擎 90% 的时间花在这个文件里。
//!
//! ## 性能心智模型
//!
//! 大模型推理是**内存带宽瓶颈**,不是算力瓶颈。生成阶段(batch=1)每算一个
//! token,要把整个模型的权重从内存读一遍:
//!
//! ```text
//! 14B 模型 Q4_K ≈ 8 GB 权重
//! 内存带宽 ≈ 50 GB/s(Xeon E5 v3 四通道)
//! → 理论上限 ≈ 6 tok/s
//! ```
//!
//! 所以优化的第一原则是**少搬数据**:权重量化后直接参与乘加,绝不先反量化
//! 成 f32 再乘(那样带宽需求翻 7 倍)。第二原则才是用 SIMD。
//!
//! ## 数据布局约定(全局统一,别改)
//!
//! - 行主序(row-major)。
//! - 线性层权重 `w` 的形状是 `[out_features, in_features]`,
//!   计算 `y = w @ x`,即 `y[i] = dot(w[i, :], x)`。**不做转置。**
//! - 激活值 `x` 是 `[in_features]`(单 token)或 `[seq, in_features]`。

/// 运行时探测到的 CPU 能力。M6 用它决定走哪条 SIMD 分支。
#[derive(Debug, Clone, Copy)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub fma: bool,
    pub avx512: bool,
}

impl CpuFeatures {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::is_x86_feature_detected!("avx2"),
                fma: std::is_x86_feature_detected!("fma"),
                avx512: std::is_x86_feature_detected!("avx512f"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                avx2: false,
                fma: false,
                avx512: false,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 矩阵乘
// ---------------------------------------------------------------------------

/// `y = W @ x`,其中 `w` 是 `[out, in]` 行主序,`x` 是 `[in]`,`y` 是 `[out]`。
///
/// 这是**整个引擎最热的函数**,单 token 生成时每个线性层调用一次。
///
/// # TODO(M4: 正确性;M6: 性能)
///
/// 正确性版本就是三重循环里的一句 `y[i] += w[i*k+j] * x[j]`,先别管快慢。
/// 性能版本按这个顺序做:
///
/// 1. **循环顺序**:外层 `i`(输出行),内层 `j`。这样 `w` 是顺序读,
///    `x` 会被反复读但很小,能待在 L1 里。
/// 2. **rayon 并行**:`(0..out).into_par_iter()` 按行切,行与行完全独立。
/// 32 线程的 Xeon 这里能拿到 ~10x。
/// 3. **AVX2 + FMA**:一次处理 8 个 f32。注意写 `#[target_feature(enable = "avx2,fma")]`
///    的 unsafe 函数,再用 `is_x86_feature_detected!` 分派。
/// 4. **多累加器**:一个 `__m256` 累加器会被 FMA 的 4 周期延迟卡住,
///    用 4 个累加器交错,吞吐能翻 2-3 倍。
/// 5. **量化版本**:见 [`matvec_q4k`]。
pub fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    let _ = (w, x, out);
    todo!("M4: 先写朴素三重循环,再按注释逐步优化")
}

/// 量化权重的矩阵向量乘:权重是 Q4_K,激活是 f32。
///
/// # TODO(M6)
///
/// 关键:**不要**先 `dequantize_row` 到临时 buffer 再乘,那样每个 token
/// 都要多写一遍 8 GB 的临时数据。正确做法是在内层循环里边解边乘:
///
/// ```text
/// for each block of 256 weights:
///     (d, dmin) = block 的全局 scale
///     for sub in 0..8:
///         (sc, m) = get_scale_min_k4(sub, block.scales)
///         for j in 0..32:
///             q = 4bit 取值
///             w = d * sc * q - dmin * m
///             acc += w * x[...]
/// ```
///
/// 这一步做完,14B Q4_K 在你的机器上应该能到 5-8 tok/s。
pub fn matvec_q4k(_w: &[u8], _x: &[f32], _out: &mut [f32]) {
    todo!("M6: 实现 Q4_K 边解边乘")
}

// ---------------------------------------------------------------------------
// 归一化 / 激活 / 位置编码
// ---------------------------------------------------------------------------

/// RMSNorm:`out[i] = x[i] / rms(x) * w[i]`,`rms = sqrt(mean(x²) + eps)`。
///
/// Qwen3 全用这个,没有 bias,也没有减均值(和 LayerNorm 的区别就在这)。
///
/// # TODO(M4)
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let _ = (x, w, eps, out);
    todo!("M4: 两遍循环 —— 先求平方和的均值,再缩放")
}

/// SiLU:`x * sigmoid(x)`。原地。
pub fn silu_inplace(_x: &mut [f32]) {
    todo!("M4: x / (1 + exp(-x)) * x,顺便用 f32::exp")
}

/// 原地 softmax(数值稳定版:先减最大值)。
pub fn softmax_inplace(_x: &mut [f32]) {
    todo!("M4: 减 max → exp → 除 sum。别漏了减 max,不然长序列会溢出成 NaN")
}

/// 逐元素乘:`a[i] *= b[i]`。SwiGLU 里用。
pub fn mul_inplace(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    for (x, y) in a.iter_mut().zip(b) {
        *x *= *y;
    }
}

/// 逐元素加:`a[i] += b[i]`。残差连接用。
pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    for (x, y) in a.iter_mut().zip(b) {
        *x += *y;
    }
}

/// 把 `src` 拷进 `dst` 的某个区间。写 KV cache 时用。
pub fn copy_into(dst: &mut [f32], offset: usize, src: &[f32]) {
    dst[offset..offset + src.len()].copy_from_slice(src);
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

/// 旋转位置编码,原地作用在 `[n_heads, head_dim]` 的 q 或 k 上。
///
/// ```text
/// 对每一对 (x[2i], x[2i+1]):
///   θ_i = pos / (rope_theta ^ (2i / head_dim))
///   x'[2i]   = x[2i]   * cos θ_i - x[2i+1] * sin θ_i
///   x'[2i+1] = x[2i]   * sin θ_i + x[2i+1] * cos θ_i
/// ```
///
/// 注意:
/// - Qwen3 的 `rope_theta = 1_000_000`(不是 10000),别抄错。
/// - 有的实现是"相邻两维配对",有的是"前后半段配对"(GPT-NeoX 风格)。
///   **Qwen3 用相邻配对**,即上面的公式。搞错了模型会输出乱码但不会报错,
///   这种 bug 只能靠对拍发现。
/// - 建议把 cos/sin 表预先算好缓存起来(`[max_seq, head_dim/2]`),
///   每步查表,比每次调 `sin/cos` 快得多。
pub fn rope_inplace(_x: &mut [f32], _pos: usize, _head_dim: usize, _rope_theta: f32) {
    todo!("M4: 相邻维度配对 + 预计算 cos/sin 表")
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// 单头、单 token 的注意力:`out = softmax(q·k / sqrt(d)) @ v`,带因果掩码。
///
/// 输入:
/// - `q`:`[head_dim]`,当前 token 的 query
/// - `k`:`[cache_len, head_dim]`,该层所有历史 key
/// - `v`:`[cache_len, head_dim]`,该层所有历史 value
/// - `out`:`[head_dim]`
///
/// # TODO(M5)
///
/// 1. `scores[i] = dot(q, k[i]) * scale`,`scale = 1/sqrt(head_dim)`。
/// 2. `softmax_inplace(&mut scores)`。
/// 3. `out = Σ scores[i] * v[i]`。
///
/// 因果掩码在这里天然满足:cache 里最后一个位置就是当前 token,
/// 更远的未来根本不存在。
pub fn attention_decode(
    _q: &[f32],
    _k: &[f32],
    _v: &[f32],
    _cache_len: usize,
    _head_dim: usize,
    _out: &mut [f32],
) {
    todo!("M5: dot → softmax → 加权求和")
}

/// GQA 的 key/value 头映射:query 头 `h` 应该用哪一个 kv 头。
///
/// `kv_head = h / (n_heads / n_kv_heads)`,即相邻的 query 头共用同一个 kv 头。
/// Qwen3-0.6B 是 16 个 q 头配 8 个 kv 头 → 每 2 个 q 头共享 1 组 kv。
pub fn kv_head_for(q_head: usize, n_heads: usize, n_kv_heads: usize) -> usize {
    debug_assert!(n_heads % n_kv_heads == 0);
    q_head / (n_heads / n_kv_heads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gqa_mapping() {
        // 16 q heads / 8 kv heads → q 头 0,1 用 kv 头 0
        assert_eq!(kv_head_for(0, 16, 8), 0);
        assert_eq!(kv_head_for(1, 16, 8), 0);
        assert_eq!(kv_head_for(2, 16, 8), 1);
        assert_eq!(kv_head_for(15, 16, 8), 7);
    }

    #[test]
    fn detect_does_not_panic() {
        let f = CpuFeatures::detect();
        println!("{f:?}");
    }
}
