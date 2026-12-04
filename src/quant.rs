//! 量化块格式与反量化。
//!
//! 一条 `Q4_K` 的整数权重,和 f32 权重占用差 7 倍。你的 22 GB 显存能跑
//! 30B MoE 模型,靠的就是这个。
//!
//! 所有 K-quant 都是 **256 个元素为一个 super-block**:先存两个 f16 的
//! 全局 scale(`d` / `dmin`),再把 256 个元素切成 8 个 32 元素的子块,
//! 每个子块有自己的 6-bit scale 和 6-bit min,最后是 4-bit 的量化值。
//!
//! 反量化公式(Q4_K):
//!
//! ```text
//! w[j] = d * sc[j/32] * q[j] - dmin * m[j/32]
//! ```
//!
//! 其中 `q[j] ∈ [0, 15]`,`sc` 和 `m` 是 6-bit 的 scale/min,需要用
//! `get_scale_min_k4` 从 12 字节的 `scales[]` 里解包出来。

use half::f16;

use crate::error::{bail, Result};
use crate::tensor::DType;

/// K-quant 的 super-block 元素数。
pub const QK_K: usize = 256;

/// 这些结构体是 `#[repr(C)]` 的,可以直接 `bytemuck::cast_slice` 从文件字节转过来。
/// 但**务必先用单元测试校验 size_of**,再用真实的 GGUF 文件对拍一遍反量化结果。
///
/// 参考实现:`llama.cpp` 的 `ggml/src/ggml-common.h` 与 `ggml-quants.c`。

/// Q4_K:144 字节 / 256 个元素 = 4.5 bit/weight。
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ4K {
    /// super-block 的 scale(f16)。
    pub d: f16,
    /// super-block 的 min(f16)。
    pub dmin: f16,
    /// 8 个子块的 6-bit scale 和 6-bit min,紧凑打包成 12 字节。
    pub scales: [u8; 12],
    /// 256 个 4-bit 量化值 = 128 字节。
    pub qs: [u8; 128],
}

/// Q6_K:210 字节 / 256 个元素 = 6.5625 bit/weight。
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ6K {
    /// 低 4 bit。
    pub ql: [u8; 128],
    /// 高 2 bit。
    pub qh: [u8; 64],
    /// 16 个 int8 scale(每 16 个元素一个)。
    pub scales: [i8; 16],
    /// 最后才是 super-block 的 d —— 注意顺序和 Q4_K 不同。
    pub d: f16,
}

/// Q8_0:34 字节 / 32 个元素 = 8.5 bit/weight。最简单的量化格式,拿它入门。
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_0 {
    pub d: f16,
    pub qs: [i8; 32],
}

/// 把一行量化权重反量化成 f32。
///
/// # TODO(M2)
///
/// 实现顺序建议:
/// 1. 先做 `Q8_0`(最简单,`w = d * q`)。
/// 2. 再做 `Q4_K`:关键是 `get_scale_min_k4(j, scales) -> (sc, m)` 的解包,
///    注意 j < 4 和 j >= 4 用的是 `scales[]` 里不同的字节和不同的位移。
/// 3. 最后 `Q6_K`。
///
/// 验证方法:用 `llama.cpp` 的 `gguf-py` 或者随便一个 Python 脚本把同一个
/// 张量反量化出来,和你 Rust 的结果逐元素比对,误差应该在 1e-6 以内。
pub fn dequantize_row(dtype: DType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    match dtype {
        DType::Q8_0 => dequantize_q8_0(src, dst),
        DType::Q4K => dequantize_q4_k(src, dst),
        DType::Q6K => dequantize_q6_k(src, dst),
        other => bail!("{other:?} 不是量化类型,不需要反量化"),
    }
}

/// Q8_0:34 字节解 32 个数,`w = d * q`。最简单的格式,用它验证链路。
fn dequantize_q8_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 34;
    const QK: usize = 32;
    if dst.is_empty() || dst.len() % QK != 0 {
        bail!("Q8_0 输出长度 {} 不是 {QK} 的整数倍", dst.len());
    }
    let nblocks = dst.len() / QK;
    if src.len() < nblocks * BLOCK_BYTES {
        bail!(
            "Q8_0 输入太短:需要 {} 字节,只有 {}",
            nblocks * BLOCK_BYTES,
            src.len()
        );
    }
    for i in 0..nblocks {
        let b = &src[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];
        let d = f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
        let qs: &[i8] = bytemuck::cast_slice(&b[2..34]);
        let out = &mut dst[i * QK..(i + 1) * QK];
        for j in 0..QK {
            out[j] = d * qs[j] as f32;
        }
    }
    Ok(())
}

/// Q4_K:144 字节解 256 个数,`w = d * sc * q - dmin * m`。
fn dequantize_q4_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 144;
    const QK: usize = 256;
    if dst.is_empty() || dst.len() % QK != 0 {
        bail!("Q4_K 输出长度 {} 不是 {QK} 的整数倍", dst.len());
    }
    let nblocks = dst.len() / QK;
    if src.len() < nblocks * BLOCK_BYTES {
        bail!(
            "Q4_K 输入太短:需要 {} 字节,只有 {}",
            nblocks * BLOCK_BYTES,
            src.len()
        );
    }

    for i in 0..nblocks {
        let b = &src[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];
        let d = f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([b[2], b[3]])).to_f32();
        let scales = &b[4..16];
        let qs = &b[16..144];
        let out = &mut dst[i * QK..(i + 1) * QK];

        let mut is = 0usize; // 第几个子块(0..8)
        for j in (0..QK).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q = &qs[(is / 2) * 32..(is / 2) * 32 + 32];
            for l in 0..32 {
                out[j + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                out[j + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
            }
            is += 2;
        }
    }
    Ok(())
}

/// Q6_K:210 字节解 256 个数。
///
/// 6 bit 的量化值被拆成两份:低 4 位在 `ql`,高 2 位在 `qh`。
/// 每 16 个值共用一个 int8 scale。
fn dequantize_q6_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    const BLOCK_BYTES: usize = 210;
    const QK: usize = 256;
    if dst.is_empty() || dst.len() % QK != 0 {
        bail!("Q6_K 输出长度 {} 不是 {QK} 的整数倍", dst.len());
    }
    let nblocks = dst.len() / QK;
    if src.len() < nblocks * BLOCK_BYTES {
        bail!(
            "Q6_K 输入太短:需要 {} 字节,只有 {}",
            nblocks * BLOCK_BYTES,
            src.len()
        );
    }

    for i in 0..nblocks {
        let b = &src[i * BLOCK_BYTES..(i + 1) * BLOCK_BYTES];
        let ql = &b[0..128];
        let qh = &b[128..192];
        let sc: &[i8] = bytemuck::cast_slice(&b[192..208]);
        let d = f16::from_bits(u16::from_le_bytes([b[208], b[209]])).to_f32();
        let out = &mut dst[i * QK..(i + 1) * QK];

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

                let base = n * 128 + l;
                out[base] = d * sc[n * 8 + is] as f32 * q1 as f32;
                out[base + 32] = d * sc[n * 8 + is + 2] as f32 * q2 as f32;
                out[base + 64] = d * sc[n * 8 + is + 4] as f32 * q3 as f32;
                out[base + 96] = d * sc[n * 8 + is + 6] as f32 * q4 as f32;
            }
        }
    }
    Ok(())
}

/// Q4_K 的 6-bit scale/min 解包 —— 全项目最反直觉的一段代码。
///
/// 12 个字节装了 8 个 scale + 8 个 min,每个 6 bit。所以第 4 个之后的值,
/// 高 2 bit 塞在前面的字节里,必须交叉提取。和 llama.cpp 的
/// `get_scale_min_k4` 逐字节对应。
pub fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    debug_assert!(scales.len() >= 12);
    debug_assert!(j < 8);
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::tensor::{DType, TensorSpec};
    use std::mem::size_of;
    use std::path::Path;

    #[test]
    fn block_sizes_match_gguf_tables() {
        assert_eq!(size_of::<BlockQ4K>(), 144);
        assert_eq!(size_of::<BlockQ8_0>(), 34);
        assert_eq!(size_of::<BlockQ6K>(), 210);
    }

    /// 手工构造一个 Q8_0 块:d = 0.5,qs = 0..31。
    #[test]
    fn q8_0_hand_built_block() {
        let mut block = vec![0u8; 34];
        block[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        for i in 0..32 {
            block[2 + i] = i as u8;
        }
        let mut out = vec![0.0f32; 32];
        dequantize_row(DType::Q8_0, &block, &mut out).unwrap();
        assert_eq!(out[0], 0.0);
        assert!((out[1] - 0.5).abs() < 1e-6);
        assert!((out[31] - 15.5).abs() < 1e-6);
    }

    #[test]
    fn rejects_wrong_output_length() {
        let mut out = vec![0.0f32; 100];
        assert!(dequantize_row(DType::Q4K, &[0u8; 144], &mut out).is_err());
    }

    // ---- 和 Python(scripts/dequant_ref.py)的对拍 ----

    fn golden(rel: &str) -> Option<Vec<f32>> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/golden")
            .join(rel);
        let text = std::fs::read_to_string(path).ok()?;
        Some(
            text.lines()
                .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
                .map(|l| l.trim().parse::<f32>().expect("golden 里有非法数字"))
                .collect(),
        )
    }

    fn compare(name: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{name} 长度不一致");
        let mut worst = 0.0f32;
        let mut worst_i = 0;
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            let err = (a - b).abs();
            if err > worst {
                worst = err;
                worst_i = i;
            }
        }
        assert!(
            worst < 1e-6,
            "{name} 第 {worst_i} 个值偏差 {worst}:rust={} python={}",
            got[worst_i],
            want[worst_i]
        );
    }

    /// 从真实模型里取一个张量的前 `nblocks` 块,反量化后和 golden 比。
    fn check_tensor(model: &Path, tensor: &str, dtype: DType, block_bytes: usize, nblocks: usize, golden_file: &str) {
        let want = match golden(golden_file) {
            Some(v) => v,
            None => {
                eprintln!("跳过:{golden_file} 不存在");
                return;
            }
        };
        let g = GgufFile::open(model).unwrap();
        let spec = TensorSpec::from_gguf(&g, tensor).unwrap();
        assert_eq!(spec.dtype, dtype, "{tensor} 的 dtype 和预期不符");
        let view = spec.view(g.data()).unwrap();

        let n = nblocks * 256;
        let mut got = vec![0.0f32; n];
        let src = &view.data[..nblocks * block_bytes];
        dequantize_row(dtype, src, &mut got).unwrap();
        compare(golden_file, &got, &want);
    }

    #[test]
    fn q4k_matches_python_golden() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/Qwen3-0.6B-Q4_K_M.gguf");
        if !model.exists() {
            eprintln!("跳过:模型不在");
            return;
        }
        check_tensor(&model, "blk.0.attn_q.weight", DType::Q4K, 144, 2, "q4k_attn_q.txt");
    }

    #[test]
    fn q6k_matches_python_golden() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/Qwen3-0.6B-Q4_K_M.gguf");
        if !model.exists() {
            eprintln!("跳过:模型不在");
            return;
        }
        check_tensor(&model, "token_embd.weight", DType::Q6K, 210, 2, "q6k_token_embd.txt");
    }
}
