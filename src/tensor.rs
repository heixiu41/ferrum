//! 张量抽象。
//!
//! 设计上刻意**不拥有数据**:张量只是一段借来的字节 + 形状 + dtype。
//! 数据来自 `GgufFile` 的 mmap,所以加载 14B 模型几乎不花时间和内存 ——
//! 权重还在磁盘的 page cache 里,按需缺页载入。
//!
//! > 为什么不让 `Tensor` 直接 `Vec<f32>`?因为把 30B 模型反量化成 f32
//! > 要 120 GB 内存。量化权重必须**保持量化**,在 matmul 里边乘边解,
//! > 这才是能跑 30B 的原因。

use crate::error::Result;
use crate::gguf::{GgmlType, GgufFile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Q6K,
}

impl DType {
    pub fn from_ggml(t: GgmlType) -> Option<Self> {
        Some(match t {
            GgmlType::F32 => DType::F32,
            GgmlType::F16 => DType::F16,
            GgmlType::Bf16 => DType::Bf16,
            GgmlType::Q8_0 => DType::Q8_0,
            GgmlType::Q4K => DType::Q4K,
            GgmlType::Q6K => DType::Q6K,
            _ => return None,
        })
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, DType::Q8_0 | DType::Q4K | DType::Q6K)
    }
}

/// 一个只读张量视图。
pub struct Tensor<'a> {
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub data: &'a [u8],
}

impl<'a> Tensor<'a> {
    /// 从 GGUF 里取一个张量。
    ///
    /// 这里要处理"形状是逆序的"这件事:直接用 `TensorInfo::shape()`
    /// 已经帮你翻转好了。
    pub fn from_gguf(file: &'a GgufFile, name: &str) -> Result<Self> {
        let info = file
            .tensor(name)
            .ok_or_else(|| anyhow::anyhow!("找不到张量 {name}"))?;
        let dtype = DType::from_ggml(info.ggml_type)
            .ok_or_else(|| anyhow::anyhow!("张量 {name} 的量化类型暂不支持: {:?}", info.ggml_type))?;
        Ok(Self {
            shape: info.shape(),
            dtype,
            data: file.tensor_bytes(name)?,
        })
    }

    pub fn nelements(&self) -> usize {
        self.shape.iter().product()
    }

    /// 反量化成 f32。
    ///
    /// 只用于调试和小张量(embedding 的某一行、norm 的权重)。
    /// 大矩阵千万别走这里,内存会炸 —— 应该在 matmul 里直接吃量化数据。
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let n = self.nelements();
        let mut out = vec![0.0f32; n];
        match self.dtype {
            DType::F32 => {
                let src: &[f32] = bytemuck::cast_slice(self.data);
                out.copy_from_slice(&src[..n]);
            }
            DType::F16 => {
                let src: &[half::f16] = bytemuck::cast_slice(self.data);
                for (o, &v) in out.iter_mut().zip(src.iter()) {
                    *o = v.to_f32();
                }
            }
            DType::Bf16 => {
                // bf16 就是 f32 的高 16 位,移位即可,不需要查表。
                let src: &[u16] = bytemuck::cast_slice(self.data);
                for (o, &v) in out.iter_mut().zip(src.iter()) {
                    *o = f32::from_bits((v as u32) << 16);
                }
            }
            _ => todo!("M2: 量化张量请走 quant::dequantize_row"),
        }
        Ok(out)
    }
}
