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
            // M2 之前,量化权重直接说不支持 —— 但错误信息要能指导下一步。
            other => bail!(
                "张量 {} 是 {other:?},量化 matvec 还没实现(见 docs/ROADMAP.md 的 M2)",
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
    fn quantized_matvec_reports_todo() {
        let t = Tensor {
            name: "w",
            shape: &[1, 256],
            dtype: DType::Q4K,
            data: &[0u8; 144],
        };
        let mut y = [0.0f32; 1];
        let err = CpuBackend::new().matvec(&t, &[0.0; 256], &mut y).unwrap_err();
        assert!(err.to_string().contains("M2"));
    }
}
