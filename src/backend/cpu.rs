//! CPU 后端:现在唯一能跑的实现,也是所有 GPU kernel 的对拍基准。

use super::Backend;
use crate::error::{bail, Result};
use crate::ops::{self, AttentionParams, RopeTable};
use crate::tensor::{DType, Tensor};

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

pub struct CpuBackend {
    pub features: CpuFeatures,
}

impl CpuBackend {
    pub fn new() -> Self {
        Self {
            features: CpuFeatures::detect(),
        }
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// AVX2 版 Q6_K 行点积。
///
/// 6 bit 的量化值拆在两处:低 4 位在 `ql`,高 2 位在 `qh`。每 8 个值一组:
/// 需要 8 字节 `ql[l..]`、8 字节 `ql[l+32..]`、8 字节 `qh[l..]`,
/// 组合出 q1..q4 四组,各乘自己的 scale 再累加。
///
/// 每 8 个 l 的 `is = l/16` 是常量,所以 scale 仍在标量侧算。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6k_row_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm256_setzero_ps();
    let mask_lo = _mm256_set1_epi32(0x0F);
    let mask_3 = _mm256_set1_epi32(3);
    let c32 = _mm256_set1_epi32(32);
    let mut xi = 0usize;

    for blk in row.chunks_exact(210) {
        let ql = blk.as_ptr();
        let qh = blk.as_ptr().add(128);
        let sc = blk.as_ptr().add(192) as *const i8;
        let d = half_at(blk, 208);

        for n in 0..2 {
            let ql_n = ql.add(n * 64);
            let qh_n = qh.add(n * 32);
            let sc_n = sc.add(n * 8);
            let xb = x.as_ptr().add(xi + n * 128);

            for l in (0..32).step_by(8) {
                let v1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql_n.add(l) as *const __m128i));
                let v2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql_n.add(32 + l) as *const __m128i));
                let v3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh_n.add(l) as *const __m128i));

                let q1 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(v1, mask_lo),
                        _mm256_slli_epi32(_mm256_and_si256(v3, mask_3), 4),
                    ),
                    c32,
                );
                let q2 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(v2, mask_lo),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(v3, 2), mask_3), 4),
                    ),
                    c32,
                );
                let q3 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_srli_epi32(v1, 4),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(v3, 4), mask_3), 4),
                    ),
                    c32,
                );
                let q4 = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_srli_epi32(v2, 4),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(v3, 6), mask_3), 4),
                    ),
                    c32,
                );

                let is = l / 16;
                let s0 = _mm256_set1_ps(d * *sc_n.add(is) as f32);
                let s2 = _mm256_set1_ps(d * *sc_n.add(is + 2) as f32);
                let s4 = _mm256_set1_ps(d * *sc_n.add(is + 4) as f32);
                let s6 = _mm256_set1_ps(d * *sc_n.add(is + 6) as f32);

                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q1), s0),
                    _mm256_loadu_ps(xb.add(l)),
                    acc,
                );
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q2), s2),
                    _mm256_loadu_ps(xb.add(l + 32)),
                    acc,
                );
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q3), s4),
                    _mm256_loadu_ps(xb.add(l + 64)),
                    acc,
                );
                acc = _mm256_fmadd_ps(
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q4), s6),
                    _mm256_loadu_ps(xb.add(l + 96)),
                    acc,
                );
            }
        }
        xi += 256;
    }

    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let mut s128 = _mm_add_ps(lo, hi);
    s128 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    s128 = _mm_add_ss(s128, _mm_movehl_ps(s128, s128));
    _mm_cvtss_f32(s128)
}

/// AVX2 版 Q4_K 行点积。
///
/// 内层一次处理 8 个权重:8 字节 → 8 个 i32 → 取低/高半字节 → 转 f32 →
/// `w = d*sc*q - dmin*m` → FMA 累加。scale/min 每 32 个权重才解一次,
/// 留在标量侧,不进内层循环。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4k_row_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mask = _mm256_set1_epi32(0x0F);
    let mut xi = 0usize;

    for blk in row.chunks_exact(144) {
        let d = half_at(blk, 0);
        let dmin = half_at(blk, 2);
        let scales = &blk[4..16];
        let qs = blk[16..144].as_ptr();

        let mut is = 0usize;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = _mm256_set1_ps(d * sc1 as f32);
            let n1 = _mm256_set1_ps(dmin * m1 as f32);
            let d2 = _mm256_set1_ps(d * sc2 as f32);
            let n2 = _mm256_set1_ps(dmin * m2 as f32);

            let q = qs.add((is / 2) * 32);
            let xp0 = x.as_ptr().add(xi + j);
            let xp1 = x.as_ptr().add(xi + j + 32);

            for k in 0..4 {
                let bytes = _mm_loadl_epi64(q.add(k * 8) as *const __m128i);
                let v = _mm256_cvtepu8_epi32(bytes);
                let lo = _mm256_and_si256(v, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi32(v, 4), mask);

                let w_lo = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(lo), d1), n1);
                let w_hi = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(hi), d2), n2);

                acc0 = _mm256_fmadd_ps(w_lo, _mm256_loadu_ps(xp0.add(k * 8)), acc0);
                acc1 = _mm256_fmadd_ps(w_hi, _mm256_loadu_ps(xp1.add(k * 8)), acc1);
            }
            is += 2;
        }
        xi += 256;
    }

    let s = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let mut s128 = _mm_add_ps(lo, hi);
    s128 = _mm_add_ps(s128, _mm_movehdup_ps(s128));
    s128 = _mm_add_ss(s128, _mm_movehl_ps(s128, s128));
    _mm_cvtss_f32(s128)
}

/// Q6_K 的 AVX2 并行外壳。
#[cfg(target_arch = "x86_64")]
fn matvec_q6k_avx2(w: &Tensor<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
    let row_bytes = w.row_bytes();
    let k = x.len();
    if k % 256 != 0 {
        bail!("列数 {k} 不是 256 的整数倍");
    }
    if w.data.len() < y.len() * row_bytes {
        bail!("量化权重数据不足");
    }
    use rayon::prelude::*;
    let data = w.data;
    y.par_iter_mut().enumerate().for_each(|(i, o)| {
        let row = &data[i * row_bytes..(i + 1) * row_bytes];
        *o = unsafe { dot_q6k_row_avx2(row, x) };
    });
    Ok(())
}

/// Q4_K 的 AVX2 并行外壳。特性在运行时检查过才会进来。
#[cfg(target_arch = "x86_64")]
fn matvec_q4k_avx2(w: &Tensor<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
    let row_bytes = w.row_bytes();
    let k = x.len();
    if k % 256 != 0 {
        bail!("列数 {k} 不是 256 的整数倍");
    }
    if w.data.len() < y.len() * row_bytes {
        bail!("量化权重数据不足");
    }
    use rayon::prelude::*;
    let data = w.data;
    y.par_iter_mut().enumerate().for_each(|(i, o)| {
        let row = &data[i * row_bytes..(i + 1) * row_bytes];
        // SAFETY: 调用方已确认 avx2 与 fma 可用。
        *o = unsafe { dot_q4k_row_avx2(row, x) };
    });
    Ok(())
}

/// 量化 matvec 的**参考实现**:按行解码到线程局部缓冲,再点积。
///
/// 实测比"边解边乘"的手写融合版本更快 —— 因为这两个朴素循环
/// (解码、点积)都能被 LLVM 自动向量化,而带分支的融合循环不行。
/// 手写 SIMD 是下一步,不是现在。
fn matvec_quantized_ref(w: &Tensor<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
    let row_bytes = w.row_bytes();
    let k = x.len();
    let (blk_elems, _) = w.dtype.block();
    if k % blk_elems != 0 {
        bail!("列数 {k} 不是块大小 {blk_elems} 的整数倍");
    }
    if w.data.len() < y.len() * row_bytes {
        bail!(
            "量化权重数据不足:需要 {} 字节,只有 {}",
            y.len() * row_bytes,
            w.data.len()
        );
    }
    use rayon::prelude::*;
    let data = w.data;
    let dtype = w.dtype;
    y.par_iter_mut()
        .enumerate()
        .for_each_init(|| vec![0.0f32; k], |row_buf, (i, o)| {
            let row = &data[i * row_bytes..(i + 1) * row_bytes];
            crate::quant::dequantize_row(dtype, row, row_buf).expect("行长已校验");
            let mut acc = 0.0f32;
            for (&a, &b) in row_buf.iter().zip(x) {
                acc += a * b;
            }
            *o = acc;
        });
    Ok(())
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn matvec(&self, w: &Tensor<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
        if w.rows() != y.len() || w.cols() != x.len() {
            bail!(
                "matvec 维度不匹配:{} 是 {:?},x={} y={}",
                w.name,
                w.shape,
                x.len(),
                y.len()
            );
        }
        match w.dtype {
            DType::F32 => {
                let ws: &[f32] =
                    bytemuck::try_cast_slice(w.data).map_err(|e| anyhow::anyhow!("{e}"))?;
                ops::matvec_f32(ws, x, y)
            }
            DType::F16 => {
                let ws: &[half::f16] =
                    bytemuck::try_cast_slice(w.data).map_err(|e| anyhow::anyhow!("{e}"))?;
                matvec_half(ws, x, y, |v| v.to_f32())
            }
            DType::Bf16 => {
                let ws: &[u16] =
                    bytemuck::try_cast_slice(w.data).map_err(|e| anyhow::anyhow!("{e}"))?;
                matvec_half(ws, x, y, |v| f32::from_bits((v as u32) << 16))
            }
            // Q4_K 占权重的大头,有 AVX2 就走手写内核
            #[cfg(target_arch = "x86_64")]
            DType::Q4K if self.features.avx2 && self.features.fma => matvec_q4k_avx2(w, x, y),
            #[cfg(target_arch = "x86_64")]
            DType::Q6K if self.features.avx2 && self.features.fma => matvec_q6k_avx2(w, x, y),

            // 其余量化权重:朴素路径(编译器自动向量化)
            DType::Q4K | DType::Q6K | DType::Q8_0 => matvec_quantized_ref(w, x, y),

            other => bail!(
                "张量 {} 是 {other:?},这个量化格式的 matvec 还没实现",
                w.name
            ),
        }
    }

    fn rms_norm(&self, x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
        ops::rms_norm(x, w, eps, out)
    }

    fn softmax(&self, x: &mut [f32]) -> Result<()> {
        ops::softmax_inplace(x);
        Ok(())
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) -> Result<()> {
        ops::silu_mul_inplace(gate, up)
    }

    fn rope(&self, x: &mut [f32], n_heads: usize, pos: usize, table: &RopeTable) -> Result<()> {
        table.apply(x, n_heads, pos)
    }

    fn attention(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        out: &mut [f32],
        p: &AttentionParams,
    ) -> Result<()> {
        ops::attention(q, k_cache, v_cache, out, p)
    }
}

/// 半精度权重的 matvec:用泛型避免写两遍 f16/bf16。
///
/// 注意:这里每读一个权重就转一次 f32,看起来"浪费"。
/// 但瓶颈是内存带宽,不是转换的几条指令;真正的优化(M6)是把
/// `to_f32` 变成向量化转换,以及让 Q4_K 直接参与乘加。
fn matvec_half<T, F>(w: &[T], x: &[f32], y: &mut [f32], to_f32: F) -> Result<()>
where
    T: Copy + Send + Sync,
    F: Fn(T) -> f32 + Sync,
{
    let k = x.len();
    use rayon::prelude::*;
    y.par_iter_mut().enumerate().for_each(|(i, o)| {
        let row = &w[i * k..(i + 1) * k];
        let mut acc = 0.0f32;
        for (&wv, &xv) in row.iter().zip(x) {
            acc += to_f32(wv) * xv;
        }
        *o = acc;
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// 量化权重的融合 matvec:边解码边累加,不落地临时 buffer
// ---------------------------------------------------------------------------
//
// 为什么值得单独写:每个 token 要把全部权重过一遍(0.6B 模型 Q4_K ≈ 0.39 GB)。
// "先 dequant 到 Vec<f32> 再点积"会多写一遍 L1、多读一遍;融合之后每个权重
// 只经过寄存器。
//
// 用 4 个累加器交错:FMA 延迟约 4 周期,单累加器会被流水线卡住,
// 4 个正好填满。

use crate::quant::get_scale_min_k4;
use half::f16;

#[inline(always)]
fn half_at(b: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

/// Q4_K 的一行点积:`y = row · x`。
fn dot_q4k_row(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % 144, 0);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut xi = 0usize;

    for blk in row.chunks_exact(144) {
        let d = half_at(blk, 0);
        let dmin = half_at(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        let mut is = 0usize;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q = &qs[(is / 2) * 32..(is / 2) * 32 + 32];
            let x0 = &x[xi + j..xi + j + 32];
            let x1 = &x[xi + j + 32..xi + j + 64];

            for l in 0..32 {
                let w0 = d1 * (q[l] & 0x0F) as f32 - min1;
                let w1 = d2 * (q[l] >> 4) as f32 - min2;
                match l & 3 {
                    0 => {
                        acc0 += w0 * x0[l];
                        acc1 += w1 * x1[l];
                    }
                    1 => {
                        acc2 += w0 * x0[l];
                        acc3 += w1 * x1[l];
                    }
                    2 => {
                        acc0 += w0 * x0[l];
                        acc1 += w1 * x1[l];
                    }
                    _ => {
                        acc2 += w0 * x0[l];
                        acc3 += w1 * x1[l];
                    }
                }
            }
            is += 2;
        }
        xi += 256;
    }
    (acc0 + acc1) + (acc2 + acc3)
}

/// Q6_K 的一行点积。
fn dot_q6k_row(row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row.len() % 210, 0);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut xi = 0usize;

    for blk in row.chunks_exact(210) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc: &[i8] = bytemuck::cast_slice(&blk[192..208]);
        let d = half_at(blk, 208);

        for n in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let h = qh[n * 32 + l];
                let lo1 = ql[n * 64 + l];
                let lo2 = ql[n * 64 + 32 + l];

                let q1 = ((lo1 & 0x0F) | ((h >> 0) & 3) << 4) as i32 - 32;
                let q2 = ((lo2 & 0x0F) | ((h >> 2) & 3) << 4) as i32 - 32;
                let q3 = ((lo1 >> 4) | ((h >> 4) & 3) << 4) as i32 - 32;
                let q4 = ((lo2 >> 4) | ((h >> 6) & 3) << 4) as i32 - 32;

                let base = xi + n * 128 + l;
                let s0 = d * sc[n * 8 + is] as f32;
                let s2 = d * sc[n * 8 + is + 2] as f32;
                let s4 = d * sc[n * 8 + is + 4] as f32;
                let s6 = d * sc[n * 8 + is + 6] as f32;

                acc0 += (s0 * q1 as f32) * x[base]
                    + (s4 * q3 as f32) * x[base + 64];
                acc1 += (s2 * q2 as f32) * x[base + 32]
                    + (s6 * q4 as f32) * x[base + 96];
            }
        }
        xi += 256;
    }
    acc0 + acc1
}

/// 量化 matvec 的并行外壳:按输出行切分,行间独立。
fn matvec_fused(w: &Tensor<'_>, x: &[f32], y: &mut [f32]) -> Result<()> {
    let row_bytes = w.row_bytes();
    let k = x.len();
    let rows = y.len();
    let (blk_elems, _) = w.dtype.block();
    if k % blk_elems != 0 {
        bail!("列数 {k} 不是块大小 {blk_elems} 的整数倍");
    }
    if w.data.len() < rows * row_bytes {
        bail!(
            "量化权重数据不足:需要 {} 字节,只有 {}",
            rows * row_bytes,
            w.data.len()
        );
    }

    use rayon::prelude::*;
    let data = w.data;
    let dtype = w.dtype;
    y.par_iter_mut().enumerate().for_each(|(i, o)| {
        let row = &data[i * row_bytes..(i + 1) * row_bytes];
        *o = match dtype {
            DType::Q4K => dot_q4k_row(row, x),
            DType::Q6K => dot_q6k_row(row, x),
            _ => unreachable!("只处理 Q4_K / Q6_K"),
        };
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_matvec_matches_f32() {
        let w32: Vec<f32> = (0..12).map(|i| i as f32 * 0.25).collect();
        let w16: Vec<half::f16> = w32.iter().map(|&v| half::f16::from_f32(v)).collect();
        let w16_bytes: &[u8] = bytemuck::cast_slice(&w16);
        let t = Tensor {
            name: "w",
            shape: &[3, 4],
            dtype: DType::F16,
            data: w16_bytes,
        };
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let mut y = [0.0f32; 3];
        let backend = CpuBackend::new();
        backend.matvec(&t, &x, &mut y).unwrap();

        let mut expect = [0.0f32; 3];
        ops::matvec_f32(&w32, &x, &mut expect).unwrap();
        for i in 0..3 {
            assert!((y[i] - expect[i]).abs() < 1e-3, "{} vs {}", y[i], expect[i]);
        }
    }

    #[test]
    fn quantized_matvec_runs() {
        // 构造一个 Q8_0 行:d = 1.0,qs = 0..31,配全 1 的 x
        // 期望 y = Σ 0..31 = 496
        let mut data = vec![0u8; 34];
        data[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
        for i in 0..32 {
            data[2 + i] = i as u8;
        }
        let t = Tensor {
            name: "w",
            shape: &[1, 32],
            dtype: DType::Q8_0,
            data: &data,
        };
        let x = vec![1.0f32; 32];
        let mut y = [0.0f32; 1];
        CpuBackend::new().matvec(&t, &x, &mut y).unwrap();
        assert!((y[0] - 496.0).abs() < 1e-4, "y = {}", y[0]);
    }

    /// 手写 AVX2 内核必须和标量版本一致。
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_q4k_matches_scalar() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            eprintln!("跳过:CPU 没有 AVX2+FMA");
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/Qwen3-0.6B-Q4_K_M.gguf");
        if !path.exists() {
            eprintln!("跳过:模型不在");
            return;
        }
        let g = crate::gguf::GgufFile::open(&path).unwrap();
        let spec = crate::tensor::TensorSpec::from_gguf(&g, "blk.0.attn_q.weight").unwrap();
        let view = spec.view(g.data()).unwrap();
        let k = view.cols();
        let rb = view.row_bytes();
        let x: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();

        for r in [0usize, 1, 7, 2047] {
            let row = &view.data[r * rb..(r + 1) * rb];
            let want = dot_q4k_row(row, &x);
            let got = unsafe { dot_q4k_row_avx2(row, &x) };
            let tol = want.abs().max(1.0) * 1e-4;
            assert!((got - want).abs() < tol, "row {r}: avx2={got} scalar={want}");
        }
    }

    /// Q6_K 的 AVX2 内核同样要和标量版一致。
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_q6k_matches_scalar() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            eprintln!("跳过:CPU 没有 AVX2+FMA");
            return;
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/Qwen3-0.6B-Q4_K_M.gguf");
        if !path.exists() {
            eprintln!("跳过:模型不在");
            return;
        }
        let g = crate::gguf::GgufFile::open(&path).unwrap();
        let spec = crate::tensor::TensorSpec::from_gguf(&g, "token_embd.weight").unwrap();
        let view = spec.view(g.data()).unwrap();
        let k = view.cols();
        let rb = view.row_bytes();
        let x: Vec<f32> = (0..k).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();

        for r in [0usize, 1, 12345, 151935] {
            let row = &view.data[r * rb..(r + 1) * rb];
            let want = dot_q6k_row(row, &x);
            let got = unsafe { dot_q6k_row_avx2(row, &x) };
            let tol = want.abs().max(1.0) * 1e-4;
            assert!((got - want).abs() < tol, "row {r}: avx2={got} scalar={want}");
        }
    }

    #[test]
    fn quantized_matvec_rejects_bad_shape() {
        // 列数 250 不是 256 的整数倍
        let t = Tensor {
            name: "w",
            shape: &[1, 250],
            dtype: DType::Q4K,
            data: &[0u8; 144],
        };
        let mut y = [0.0f32; 1];
        let err = CpuBackend::new().matvec(&t, &[0.0; 250], &mut y).unwrap_err();
        assert!(err.to_string().contains("整数倍"), "err = {err}");
    }

    /// 融合 kernel 必须和"解码到缓冲再点积"的参考路径一致。
    /// 这是 M6 所有优化的正确性锚点。
    #[test]
    fn fused_q4k_matches_reference_path() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/Qwen3-0.6B-Q4_K_M.gguf");
        if !path.exists() {
            eprintln!("跳过:模型不在");
            return;
        }
        let g = crate::gguf::GgufFile::open(&path).unwrap();
        for name in ["blk.0.attn_q.weight", "blk.3.ffn_down.weight"] {
            let spec = crate::tensor::TensorSpec::from_gguf(&g, name).unwrap();
            let view = spec.view(g.data()).unwrap();
            let k = view.cols();
            let rb = view.row_bytes();
            let row = &view.data[..rb];

            let x: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
            let mut buf = vec![0.0f32; k];
            crate::quant::dequantize_row(spec.dtype, row, &mut buf).unwrap();
            let want: f32 = buf.iter().zip(&x).map(|(a, b)| a * b).sum();

            let got = match spec.dtype {
                DType::Q4K => dot_q4k_row(row, &x),
                DType::Q6K => dot_q6k_row(row, &x),
                _ => unreachable!(),
            };
            let tol = want.abs().max(1.0) * 1e-4;
            assert!(
                (got - want).abs() < tol,
                "{name}: fused={got} reference={want} 差值 {}",
                (got - want).abs()
            );
        }
    }
}
