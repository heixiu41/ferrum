//! GGUF 容器格式解析。
//!
//! GGUF 是 llama.cpp 定义的模型容器,一个文件里同时装了三样东西:
//! **超参数(metadata)**、**张量目录(tensor info)**、**张量数据**。
//!
//! ```text
//! 偏移 0  [u32] magic         = 0x46554747  // "GGUF" 按小端读
//! +4      [u32] version       = 2 或 3
//! +8      [u64] tensor_count
//! +16     [u64] metadata_kv_count
//!         [metadata_kv] × metadata_kv_count
//!         [tensor_info] × tensor_count
//!         <padding 到 alignment,默认 32 字节>
//!         [tensor_data]  ← 所有张量按 info.offset 顺序紧挨着排
//! ```
//!
//! 三个容易踩的坑:
//!
//! 1. **字符串是 `[u64] len + bytes`**,不是 C 风格 `\0` 结尾。读的时候别用
//!    `read_line`。
//! 2. **dims 是逆序的**。GGUF 存的是 `ne[0..n]`,其中 `ne[0]` 是**最快变化**
//!    的维度(列主序直觉)。所以 PyTorch 里 shape `[out, in]` 的 `attn_q.weight`,
//!    在 GGUF 里是 `dims = [in, out]`。这个反转是新手最常写错的地方,
//!    建议在 `tensor_shape()` 里统一翻转一次,之后全程用 PyTorch 习惯。
//! 3. **alignment 不是常量**。要读 `general.alignment`(u32),缺省才是 32。
//!    对齐的是 *tensor data 区起点*,而不是每个张量。

use crate::error::{bail, Context, Result};
use crate::Error as EngineError;
use std::collections::HashMap;
use std::path::Path;

/// "GGUF" 的小端 u32。
pub const MAGIC: u32 = 0x4655_4747;
/// 没有 `general.alignment` 时的默认对齐。
pub const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufVersion {
    V2,
    V3,
}

impl GgufVersion {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            2 => Ok(Self::V2),
            3 => Ok(Self::V3),
            other => bail!("不支持的 GGUF 版本 {other}(只支持 2 和 3)"),
        }
    }
}

/// metadata 的值。GGUF 用一个 u32 tag 区分类型。
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    /// metadata 的类型 tag → 值。`read_meta_value` 会用到。
    pub fn tag(&self) -> u32 {
        match self {
            MetaValue::U8(_) => 0,
            MetaValue::I8(_) => 1,
            MetaValue::U16(_) => 2,
            MetaValue::I16(_) => 3,
            MetaValue::U32(_) => 4,
            MetaValue::I32(_) => 5,
            MetaValue::F32(_) => 6,
            MetaValue::Bool(_) => 7,
            MetaValue::String(_) => 8,
            MetaValue::Array(_) => 9,
            MetaValue::U64(_) => 10,
            MetaValue::I64(_) => 11,
            MetaValue::F64(_) => 12,
        }
    }

    // ---- 取值辅助:metadata 里同一个数字可能是 U32 也可能是 U64,
    // ---- llamacpp 自己导出的文件经常混用,所以这里统一做一次归一化。
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            MetaValue::I8(v) if v >= 0 => Some(v as u64),
            MetaValue::I16(v) if v >= 0 => Some(v as u64),
            MetaValue::I32(v) if v >= 0 => Some(v as u64),
            MetaValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            MetaValue::F32(v) => Some(v),
            MetaValue::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }

    /// 把字符串数组 / int 数组取出来,tokenizer 和词表要用。
    pub fn as_str_array(&self) -> Option<Vec<&str>> {
        self.as_array()?
            .iter()
            .map(|v| v.as_str())
            .collect::<Option<Vec<_>>>()
    }
}

/// GGML 张量的数据类型。数字是 GGUF 文件里写死的枚举值。
///
/// 完整列表见 `docs/GGUF.md`,这里只列我们会用到的。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Bf16,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            30 => Self::Bf16,
            other => Self::Unknown(other),
        }
    }

    /// 一个"块"里包含多少个元素。非量化类型是 1。
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => 256,
            Self::Unknown(_) => 1,
        }
    }

    /// 一个块占多少**字节**(含 scale)。`block_bytes / block_size` 就是每元素平均字节数。
    pub fn type_size(&self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 => 18,   // f16 scale + 16B 的 4bit 数据
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,   // f16 scale + 32 个 i8
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::Unknown(_) => 1,
        }
    }

    /// 每元素平均占多少 bit,打日志时很好用。
    pub fn bits_per_weight(&self) -> f64 {
        (self.type_size() as f64 * 8.0) / self.block_size() as f64
    }
}

/// 张量目录里的一条。注意 `offset` 是**相对于 tensor data 区起点**的,不是文件绝对偏移。
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// 原始 dims,**逆序**(ne[0] 最快变化)。用 [`TensorInfo::shape`] 取习惯的顺序。
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    /// 元素总数。
    pub fn nelements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// 按 PyTorch 习惯(最后一维最快变化)返回形状。
    pub fn shape(&self) -> Vec<usize> {
        self.dims.iter().rev().map(|&d| d as usize).collect()
    }

    /// 这个张量应该占多少字节。
    pub fn nbytes(&self) -> u64 {
        let n = self.nelements() as usize;
        let bs = self.ggml_type.block_size();
        assert!(n % bs == 0, "张量 {} 元素数不是块大小的整数倍", self.name);
        (n / bs * self.ggml_type.type_size()) as u64
    }
}

/// 解析后的 GGUF 文件。整个文件用 mmap 映射,张量数据零拷贝访问。
pub struct GgufFile {
    pub version: GgufVersion,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// 文件映射。`tensor_bytes` 返回的切片指向这块内存,生命周期跟着 `GgufFile`。
    mmap: memmap2::Mmap,
    /// tensor data 区(对齐之后)在文件里的绝对偏移。
    data_offset: usize,
}

impl GgufFile {
    /// # TODO(M1)
    ///
    /// 1. `File::open` + `unsafe { Mmap::map(&file) }`(unsafe 是因为别的进程
    ///    改文件会导致 UB;在这个项目里可以接受,但要写注释说明)。
    /// 2. 用一个游标结构体包住 `&[u8]`,提供 `read_u32/read_u64/read_string`。
    ///    建议自己写 `struct Cursor<'a> { buf: &'a [u8], pos: usize }`,
    ///    比 `std::io::Cursor` + `Read` 更顺手。
    /// 3. 读 magic / version / 两个 count。
    /// 4. 循环 `metadata_kv_count` 次读 KV,存进 HashMap。
    /// 5. 循环 `tensor_count` 次读 TensorInfo。
    /// 6. 读 `general.alignment`(没有就用 32),把 `data_offset` 向上取整到 alignment。
    ///
    /// 防御性检查:每个 count 都要和剩余字节数比对,防止损坏文件让我们分配
    /// 一个 10^12 大小的 Vec 直接 OOM。
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let _ = path.as_ref();
        todo!("M1: 实现 GGUF 解析,先读 magic/version/count,再读 metadata 和 tensor 目录")
    }

    /// 取一个必需的 metadata。
    pub fn get(&self, key: &str) -> Result<&MetaValue> {
        self.metadata
            .get(key)
            .ok_or_else(|| anyhow::anyhow!(EngineError::MissingMetadata(key.to_string())))
    }

    /// 模型架构,例如 `"qwen3"`。
    pub fn arch(&self) -> Result<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                anyhow::anyhow!(EngineError::MissingMetadata("general.architecture".into()))
            })
    }

    /// 写成 `format!("{arch}.block_count")` 形式取超参。
    pub fn get_arch(&self, key: &str) -> Result<&MetaValue> {
        let full = format!("{}.{}", self.arch()?, key);
        self.metadata
            .get(&full)
            .ok_or_else(|| anyhow::anyhow!(EngineError::MissingMetadata(full)))
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// 拿到张量的原始字节(可能是量化的)。
    ///
    /// `data_offset + info.offset` 就是文件里的绝对位置,长度是 `info.nbytes()`。
    /// 顺手用 `info.nbytes()` 做一次越界检查——损坏文件最常见的表现就是这里越界。
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensor(name)
            .with_context(|| format!("找不到张量 {name}"))?;
        let start = self.data_offset + info.offset as usize;
        let end = start + info.nbytes() as usize;
        if end > self.mmap.len() {
            bail!(
                "张量 {name} 越界:需要 {start}..{end},文件只有 {} 字节",
                self.mmap.len()
            );
        }
        Ok(&self.mmap[start..end])
    }

    /// 打印人类可读的摘要,`ferrum info` 用它。
    pub fn summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("GGUF 版本: {:?}\n", self.version));
        out.push_str(&format!("对齐: {} 字节\n", self.alignment));
        out.push_str(&format!("张量数量: {}\n", self.tensors.len()));
        let total: u64 = self.tensors.iter().map(|t| t.nbytes()).sum();
        out.push_str(&format!("权重总量: {:.2} GiB\n", total as f64 / 1e9));
        out.push_str("\n--- metadata ---\n");
        let mut keys: Vec<_> = self.metadata.keys().collect();
        keys.sort();
        for k in keys {
            if k.starts_with("tokenizer.ggml.tokens")
                || k.starts_with("tokenizer.ggml.merges")
                || k.starts_with("tokenizer.ggml.scores")
            {
                out.push_str(&format!("{k}: <省略,内容太大>\n"));
                continue;
            }
            out.push_str(&format!("{k} = {:?}\n", self.metadata[k]));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_tables_are_sane() {
        // 每元素比特数的几个已知值,写错表会立刻被这条测试抓住。
        assert!((GgmlType::Q4K.bits_per_weight() - 4.5).abs() < 1e-9);
        assert!((GgmlType::Q6K.bits_per_weight() - 6.5625).abs() < 1e-9);
        assert!((GgmlType::Q8_0.bits_per_weight() - 8.5).abs() < 1e-9);
        assert_eq!(GgmlType::F16.bits_per_weight(), 16.0);
    }

    #[test]
    fn dims_are_reversed() {
        let info = TensorInfo {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![2048, 1024],
            ggml_type: GgmlType::Q4K,
            offset: 0,
        };
        // GGUF: ne = [in=2048, out=1024] → 习惯形状 [out=1024, in=2048]
        assert_eq!(info.shape(), vec![1024, 2048]);
        assert_eq!(info.nelements(), 2048 * 1024);
        assert_eq!(info.nbytes(), (2048 * 1024 / 256 * 144) as u64);
    }
}
