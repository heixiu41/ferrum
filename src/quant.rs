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

fn dequantize_q8_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let _ = (src, dst);
    todo!("M2 热身:Q8_0 每 34 字节解 32 个数,w = d * q,d 是 f16")
}

fn dequantize_q4_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let _ = (src, dst);
    todo!("M2 主菜:Q4_K 每 144 字节解 256 个数,注意 6-bit scale 的交叉打包")
}

fn dequantize_q6_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let _ = (src, dst);
    todo!("M2:Q6_K 每 210 字节解 256 个数,quants 分散在 ql 的低 4 位和 qh 的高 2 位")
}

/// Q4_K 的 6-bit scale/min 解包。最反直觉的一段代码。
///
/// # TODO(M2)
///
/// `scales[0..12]` 里塞了 8 个 6-bit scale 和 8 个 6-bit min = 16 个 6-bit 值
/// = 96 bit = 12 字节,刚好塞满。所以第 4 个之后的子块,它的 scale 的高 2 bit
/// 藏在**前面**某个字节的高 2 bit 里,必须交叉提取。
///
/// 提示:llama.cpp 里这个函数叫 `get_scale_min_k4`。
pub fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    let _ = (j, scales);
    todo!("M2: 实现 6-bit scale/min 解包,参考 llama.cpp get_scale_min_k4")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn block_sizes_match_gguf_tables() {
        assert_eq!(size_of::<BlockQ4K>(), 144);
        assert_eq!(size_of::<BlockQ8_0>(), 34);
        assert_eq!(size_of::<BlockQ6K>(), 210);
    }
}
