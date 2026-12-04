//! 张量视图与权重规格。
//!
//! 分两层,这是整个引擎能扩展到 CUDA 的关键:
//!
//! - [`TensorSpec`]:**元信息**(名字、形状、dtype、在文件数据区里的偏移)。
//!   加载模型时构造一次,和具体后端无关。
//! - [`Tensor`]:**元信息 + 一段借来的字节**。只在真正计算时才构造。
//!
//! 这样做有两个好处:
//! 1. 不会有自引用结构体(模型只存 `TensorSpec`,不存 `Tensor`);
//! 2. GPU 后端可以只认 `TensorSpec` + 自己的显存缓存,不依赖宿主指针。

use crate::error::{bail, Result};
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

    /// 非量化类型的单元素字节数;量化类型返回 `None`。
    pub fn element_size(&self) -> Option<usize> {
        match self {
            DType::F32 => Some(4),
            DType::F16 | DType::Bf16 => Some(2),
            _ => None,
        }
    }

    /// `(每块元素数, 每块字节数)`。非量化类型是 `(1, 元素字节数)`。
    pub fn block(&self) -> (usize, usize) {
        match self {
            DType::F32 => (1, 4),
            DType::F16 | DType::Bf16 => (1, 2),
            DType::Q8_0 => (32, 34),
            DType::Q4K => (256, 144),
            DType::Q6K => (256, 210),
        }
    }

    /// 每元素平均占多少 bit。
    pub fn bits_per_weight(&self) -> f64 {
        let (elems, bytes) = self.block();
        bytes as f64 * 8.0 / elems as f64
    }
}

/// 权重的位置描述,不含数据。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    /// 按 **PyTorch 习惯**排序的形状,例如 `[out, in]`。
    pub shape: Vec<usize>,
    pub dtype: DType,
    /// 相对文件数据区起点的字节偏移。
    pub offset: usize,
    pub nbytes: usize,
}

impl TensorSpec {
    pub fn from_gguf(g: &GgufFile, name: &str) -> Result<Self> {
        let info = g
            .tensor(name)
            .ok_or_else(|| anyhow::anyhow!("模型里没有张量 {name}"))?;
        let dtype = DType::from_ggml(info.ggml_type).ok_or_else(|| {
            anyhow::anyhow!("张量 {name} 的类型 {:?} 尚未支持", info.ggml_type)
        })?;
        Ok(Self {
            name: info.name.clone(),
            shape: info.shape(),
            dtype,
            offset: info.offset as usize,
            nbytes: info.nbytes() as usize,
        })
    }

    pub fn nelements(&self) -> usize {
        self.shape.iter().product()
    }

    /// 二维权重的行数(= 输出维度)。
    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    /// 二维权重的列数(= 输入维度)。
    pub fn cols(&self) -> usize {
        self.shape.last().copied().unwrap_or(0)
    }

    /// 绑定数据区,得到可计算的视图。
    pub fn view<'a>(&'a self, tensor_data: &'a [u8]) -> Result<Tensor<'a>> {
        let end = self.offset + self.nbytes;
        if end > tensor_data.len() {
            bail!(
                "张量 {} 越界:需要 {}..{},数据区只有 {} 字节",
                self.name,
                self.offset,
                end,
                tensor_data.len()
            );
        }
        Ok(Tensor {
            name: &self.name,
            shape: &self.shape,
            dtype: self.dtype,
            data: &tensor_data[self.offset..end],
        })
    }
}

/// 只读张量视图:元信息 + 借来的字节。
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub name: &'a str,
    pub shape: &'a [usize],
    pub dtype: DType,
    pub data: &'a [u8],
}

impl<'a> Tensor<'a> {
    pub fn nelements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    pub fn cols(&self) -> usize {
        self.shape.last().copied().unwrap_or(0)
    }

    /// 一行占多少字节。量化权重一行必须能整除块大小。
    pub fn row_bytes(&self) -> usize {
        let (blk_elems, blk_bytes) = self.dtype.block();
        debug_assert_eq!(self.cols() % blk_elems, 0, "{} 的列数不是块大小整数倍", self.name);
        self.cols() / blk_elems * blk_bytes
    }

    /// 取第 `row` 行并转成 f32。embedding 查表用。
    ///
    /// 量化 embedding 也能用:只解一行(1024 个权重),不会把 15 万行的表全解出来。
    pub fn row_to_f32(&self, row: usize, out: &mut [f32]) -> Result<()> {
        if row >= self.rows() {
            bail!("行号 {row} 越界(共 {} 行)", self.rows());
        }
        if out.len() != self.cols() {
            bail!("输出长度 {} 与列数 {} 不匹配", out.len(), self.cols());
        }
        let rb = self.row_bytes();
        let needed = self.rows() * rb;
        if self.data.len() < needed {
            bail!(
                "张量 {} 数据不足:需要 {needed} 字节,只有 {}",
                self.name,
                self.data.len()
            );
        }
        let row_data = &self.data[row * rb..(row + 1) * rb];
        match self.dtype {
            DType::F32 => {
                let src: &[f32] =
                    bytemuck::try_cast_slice(row_data).map_err(|e| anyhow::anyhow!("{e}"))?;
                out.copy_from_slice(&src[..out.len()]);
                Ok(())
            }
            DType::F16 => {
                let src: &[half::f16] =
                    bytemuck::try_cast_slice(row_data).map_err(|e| anyhow::anyhow!("{e}"))?;
                for (o, &v) in out.iter_mut().zip(src.iter()) {
                    *o = v.to_f32();
                }
                Ok(())
            }
            DType::Bf16 => {
                let src: &[u16] =
                    bytemuck::try_cast_slice(row_data).map_err(|e| anyhow::anyhow!("{e}"))?;
                for (o, &v) in out.iter_mut().zip(src.iter()) {
                    *o = f32::from_bits((v as u32) << 16);
                }
                Ok(())
            }
            q => crate::quant::dequantize_row(q, row_data, out),
        }
    }

    /// 反量化 / 转换为 f32。
    ///
    /// 只用于小张量(norm 权重、embedding 的某一行)和调试。
    /// 大矩阵走 `Backend::matvec` 的量化分支,绝不先整体转 f32。
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let n = self.nelements();
        let mut out = vec![0.0f32; n];
        match self.dtype {
            DType::F32 => {
                let src: &[f32] = bytemuck::try_cast_slice(self.data)
                    .map_err(|e| anyhow::anyhow!("f32 张量对齐或长度不合法: {e:?}"))?;
                out.copy_from_slice(&src[..n]);
            }
            DType::F16 => {
                let src: &[half::f16] = bytemuck::try_cast_slice(self.data)
                    .map_err(|e| anyhow::anyhow!("f16 张量对齐或长度不合法: {e:?}"))?;
                for (o, &v) in out.iter_mut().zip(src.iter()) {
                    *o = v.to_f32();
                }
            }
            DType::Bf16 => {
                // bf16 就是 f32 的高 16 位,左移 16 位即可,不需要查表。
                let src: &[u16] = bytemuck::try_cast_slice(self.data)
                    .map_err(|e| anyhow::anyhow!("bf16 张量对齐或长度不合法: {e:?}"))?;
                for (o, &v) in out.iter_mut().zip(src.iter()) {
                    *o = f32::from_bits((v as u32) << 16);
                }
            }
            _ => crate::quant::dequantize_row(self.dtype, self.data, &mut out)?,
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_tables() {
        assert_eq!(DType::Q4K.block(), (256, 144));
        assert!((DType::Q4K.bits_per_weight() - 4.5).abs() < 1e-9);
        assert!((DType::Q6K.bits_per_weight() - 6.5625).abs() < 1e-9);
        assert_eq!(DType::F32.element_size(), Some(4));
        assert_eq!(DType::Q4K.element_size(), None);
    }

    #[test]
    fn spec_view_bounds_check() {
        let spec = TensorSpec {
            name: "w".into(),
            shape: vec![2, 2],
            dtype: DType::F32,
            offset: 8,
            nbytes: 16,
        };
        let data = vec![0u8; 24];
        assert!(spec.view(&data).is_ok());
        // 数据区少一个字节就该报错
        assert!(spec.view(&data[..23]).is_err());
    }

    #[test]
    fn row_bytes_for_quantized() {
        let t = Tensor {
            name: "w",
            shape: &[2, 512],
            dtype: DType::Q4K,
            data: &[],
        };
        // 512 / 256 * 144 = 288
        assert_eq!(t.row_bytes(), 288);
    }
}
