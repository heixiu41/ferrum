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
    /// 张量名 → `tensors` 下标。M4 每个 token 要查几百次,不能线性扫。
    index: HashMap<String, usize>,
}

// ---------------------------------------------------------------------------
// 字节游标
// ---------------------------------------------------------------------------

/// 在内存字节片上顺序读取的游标。
///
/// 为什么自己写,不用 `std::io::Cursor<&[u8]> + Read`:
///
/// 1. 越界时要能说清"在哪个偏移、想读多少、还剩多少",而不是一个笼统的
///    `UnexpectedEof`;
/// 2. 要能直接返回 `&'a [u8]` 切片(张量数据用),`Read` 必须先拷进 `Vec`;
/// 3. 需要 `remaining()` —— 这是解析二进制格式最重要的防御武器。
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

/// 批量生成 `u8/u16/u32/f32/...` 的读取方法。
/// Rust 没有函数重载,8 个几乎一样的函数用宏消除重复。
macro_rules! le_reader {
    ($name:ident, $ty:ty) => {
        fn $name(&mut self) -> Result<$ty> {
            const N: usize = std::mem::size_of::<$ty>();
            let bytes: [u8; N] = self.take(N)?.try_into().expect("take 已校验长度");
            Ok(<$ty>::from_le_bytes(bytes))
        }
    };
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn position(&self) -> usize {
        self.pos
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// 取 `n` 个字节并前移游标。越界返回**错误**而不是 panic:
    /// 输入文件可能是坏的,库代码不该让调用方的进程崩掉。
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            bail!(
                "GGUF 数据提前结束:偏移 {} 处想读 {} 字节,只剩 {}",
                self.pos,
                n,
                self.remaining()
            );
        }
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    le_reader!(u8, u8);
    le_reader!(i8, i8);
    le_reader!(u16, u16);
    le_reader!(i16, i16);
    le_reader!(u32, u32);
    le_reader!(i32, i32);
    le_reader!(u64, u64);
    le_reader!(i64, i64);
    le_reader!(f32, f32);
    le_reader!(f64, f64);

    fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => bail!("非法 bool 值 {other}"),
        }
    }

    /// `u64 长度 + UTF-8 字节`,没有结尾的 `\0`。
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        if n > self.remaining() {
            bail!("字符串长度 {n} 超过剩余字节 {}", self.remaining());
        }
        let bytes = self.take(n)?;
        Ok(std::str::from_utf8(bytes)
            .context("字符串不是合法 UTF-8")?
            .to_string())
    }

    /// 按 tag 读一个 metadata 值。数组可以嵌套,用 `depth` 防止恶意文件爆栈。
    fn value(&mut self, tag: u32, depth: usize) -> Result<MetaValue> {
        if depth > 8 {
            bail!("metadata 数组嵌套过深");
        }
        Ok(match tag {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.i8()?),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.i16()?),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.i32()?),
            6 => MetaValue::F32(self.f32()?),
            7 => MetaValue::Bool(self.bool()?),
            8 => MetaValue::String(self.string()?),
            9 => {
                let elem_tag = self.u32()?;
                let count = self.u64()?;
                // 防御:先按"每个元素至少占几字节"估算,再决定要不要分配。
                // 否则一个损坏的 count 就能让我们 new 一个几十 GB 的 Vec。
                let min = min_elem_bytes(elem_tag)?;
                if (count as u64).saturating_mul(min) > self.remaining() as u64 {
                    bail!(
                        "数组长度 {count} 与剩余字节 {} 不匹配",
                        self.remaining()
                    );
                }
                let mut items = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    items.push(self.value(elem_tag, depth + 1)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.i64()?),
            12 => MetaValue::F64(self.f64()?),
            other => bail!("未知的 metadata 类型 tag {other}"),
        })
    }
}

/// 某类型在文件里**最少**占多少字节(字符串的 u64 长度算 8,嵌套数组算 12)。
fn min_elem_bytes(tag: u32) -> Result<u64> {
    Ok(match tag {
        0 | 1 | 7 => 1,   // u8 / i8 / bool
        2 | 3 => 2,       // u16 / i16
        4 | 5 | 6 => 4,   // u32 / i32 / f32
        8 => 8,           // string 的 u64 长度
        9 => 12,          // 数组头:u32 elem_tag + u64 count
        10 | 11 | 12 => 8, // u64 / i64 / f64
        other => bail!("未知的 metadata 类型 tag {other}"),
    })
}

impl GgufFile {
    /// 打开并解析一个 GGUF 文件。
    ///
    /// 顺序就是文件布局顺序:header → metadata → tensor 目录 → 对齐。
    /// 解析完立刻对每个张量做一次越界校验,把"文件损坏"和"代码写错"
    /// 这两类问题在加载阶段就分开 —— 推理到第 20 层才发现越界是最难受的。
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path)
            .with_context(|| format!("打不开文件 {}", path.display()))?;
        let file_len = file.metadata().context("读不到文件大小")?.len();

        // SAFETY: 这里假定模型文件在推理期间不会被其他进程改写。
        // mmap 的经典风险是文件被截断后访问会 SIGBUS;对本地只读的模型文件,
        // llama.cpp 等实现同样接受这个权衡。换来的是 400 MB 权重零拷贝。
        let mmap = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("mmap 失败 {}", path.display()))?;

        let mut cur = Cursor::new(&mmap);

        if cur.u32()? != MAGIC {
            return Err(EngineError::NotGguf.into());
        }
        let version = GgufVersion::from_u32(cur.u32()?)?;
        let tensor_count = cur.u64()?;
        let kv_count = cur.u64()?;

        // 防御:一条 metadata 至少 12 字节(空 key + tag),一条 tensor 至少 24 字节。
        // 先按最小体积估算,避免损坏的 count 触发巨额分配。
        if (kv_count as u64).saturating_mul(12) > file_len {
            bail!("metadata 条数 {kv_count} 与文件大小 {file_len} 不匹配,文件可能损坏");
        }
        if (tensor_count as u64).saturating_mul(24) > file_len {
            bail!("张量条数 {tensor_count} 与文件大小 {file_len} 不匹配,文件可能损坏");
        }

        let mut metadata = HashMap::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = cur.string()?;
            let tag = cur.u32()?;
            let value = cur.value(tag, 0)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = cur.string()?;
            let n_dims = cur.u32()?;
            if n_dims == 0 || n_dims > 8 {
                bail!("张量 {name} 的维度数 {n_dims} 不在 1..=8 内");
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let ggml_type = GgmlType::from_u32(cur.u32()?);
            let offset = cur.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        // alignment 在 metadata 里,缺省才是 32。
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            bail!("general.alignment = {alignment} 不是 2 的幂");
        }

        // 张量数据区从"当前游标位置向上取整到 alignment"开始。
        let data_offset = (cur.position() as u64).div_ceil(alignment) * alignment;
        if data_offset > file_len {
            bail!("张量数据区起点 {data_offset} 超过文件大小 {file_len}");
        }

        // 逐个校验:元素数必须是块大小的整数倍,且数据必须落在文件内。
        for t in &tensors {
            let n = t.nelements();
            let block = t.ggml_type.block_size() as u64;
            if n % block != 0 {
                bail!(
                    "张量 {} 的元素数 {n} 不是块大小 {block} 的整数倍",
                    t.name
                );
            }
            let end = data_offset + t.offset + t.nbytes();
            if end > file_len {
                bail!(
                    "张量 {} 越界:结束于 {end},文件只有 {file_len} 字节",
                    t.name
                );
            }
        }

        let mut index = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            if index.insert(t.name.clone(), i).is_some() {
                bail!("张量名重复:{}", t.name);
            }
        }

        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            mmap,
            data_offset: data_offset as usize,
            index,
        })
    }

    /// tensor data 区(对齐之后)的整个切片。
    ///
    /// `TensorSpec::offset` 就是相对这个切片起点的偏移。
    pub fn data(&self) -> &[u8] {
        &self.mmap[self.data_offset..]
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
        self.index.get(name).map(|&i| &self.tensors[i])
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
        out.push_str(&format!("GGUF 版本  : {:?}\n", self.version));
        out.push_str(&format!("对齐       : {} 字节\n", self.alignment));
        out.push_str(&format!("数据区偏移 : {}\n", self.data_offset));
        out.push_str(&format!("metadata   : {} 条\n", self.metadata.len()));
        out.push_str(&format!("张量       : {} 个\n", self.tensors.len()));
        let total: u64 = self.tensors.iter().map(|t| t.nbytes()).sum();
        out.push_str(&format!("权重总量   : {:.2} GB\n", total as f64 / 1e9));

        out.push_str("\n--- metadata ---\n");
        let mut keys: Vec<&String> = self.metadata.keys().collect();
        keys.sort();
        for k in keys {
            out.push_str(&format!("{k} = {}\n", preview_value(&self.metadata[k])));
        }
        out
    }

    /// 张量目录,`ferrum info --tensors` 用它。
    pub fn tensor_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "{:<32} {:<6} {:<24} {:>9}\n",
            "name", "type", "shape", "MB"
        ));
        for t in &self.tensors {
            out.push_str(&format!(
                "{:<32} {:<6} {:<24} {:>9.2}\n",
                t.name,
                format!("{:?}", t.ggml_type),
                format!("{:?}", t.shape()),
                t.nbytes() as f64 / 1e6
            ));
        }
        out
    }
}

/// 值的单行预览:数组只报长度,长字符串只报开头。
/// 否则 `tokenizer.ggml.tokens`(15 万个 token)会把终端刷爆。
fn preview_value(v: &MetaValue) -> String {
    match v {
        MetaValue::Array(items) if items.len() > 8 => format!("[{} 项]", items.len()),
        MetaValue::String(s) if s.chars().count() > 80 => {
            let head: String = s.chars().take(60).collect();
            format!("{head:?}... (共 {} 字符)", s.chars().count())
        }
        other => format!("{other:?}"),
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

    // ------------------------------------------------------------------
    // 手工构造一个最小 GGUF 文件。
    // 能从"写"这一侧理解格式,比只读代码快得多。
    // ------------------------------------------------------------------

    fn push_u32(b: &mut Vec<u8>, x: u32) {
        b.extend_from_slice(&x.to_le_bytes());
    }

    fn push_u64(b: &mut Vec<u8>, x: u64) {
        b.extend_from_slice(&x.to_le_bytes());
    }

    fn push_str(b: &mut Vec<u8>, s: &str) {
        push_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    fn build_sample_gguf() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 1); // tensor_count
        push_u64(&mut b, 3); // kv_count

        // kv 1: general.architecture = "qwen3"
        push_str(&mut b, "general.architecture");
        push_u32(&mut b, 8); // tag: string
        push_str(&mut b, "qwen3");

        // kv 2: general.alignment = 32
        push_str(&mut b, "general.alignment");
        push_u32(&mut b, 4); // tag: u32
        push_u32(&mut b, 32);

        // kv 3: test.arr = [7, 8, 9]
        push_str(&mut b, "test.arr");
        push_u32(&mut b, 9); // tag: array
        push_u32(&mut b, 4); // 元素类型 u32
        push_u64(&mut b, 3); // 元素个数
        for x in [7u32, 8, 9] {
            push_u32(&mut b, x);
        }

        // 张量:t.weight, dims = [4, 3],F32,offset 0
        push_str(&mut b, "t.weight");
        push_u32(&mut b, 2); // 2 维
        push_u64(&mut b, 4);
        push_u64(&mut b, 3);
        push_u32(&mut b, 0); // F32
        push_u64(&mut b, 0); // 数据区偏移

        while b.len() % 32 != 0 {
            b.push(0);
        }
        for i in 0..12u32 {
            b.extend_from_slice(&((i + 1) as f32).to_le_bytes());
        }
        b
    }

    fn temp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("ferrum_{tag}_{}.gguf", std::process::id()))
    }

    #[test]
    fn parses_synthetic_file() {
        let path = temp_path("synth");
        std::fs::write(&path, build_sample_gguf()).unwrap();

        let g = GgufFile::open(&path).unwrap();
        assert_eq!(g.version, GgufVersion::V3);
        assert_eq!(g.alignment, 32);
        assert_eq!(g.metadata.len(), 3);
        assert_eq!(g.arch().unwrap(), "qwen3");
        assert_eq!(g.get("test.arr").unwrap().as_array().unwrap().len(), 3);
        assert_eq!(g.data_offset % 32, 0);

        assert_eq!(g.tensors.len(), 1);
        let t = g.tensor("t.weight").unwrap();
        // 文件里是 ne = [4, 3],习惯形状要翻转
        assert_eq!(t.shape(), vec![3, 4]);
        assert_eq!(t.nelements(), 12);
        assert_eq!(t.nbytes(), 48);

        let bytes = g.tensor_bytes("t.weight").unwrap();
        assert_eq!(bytes.len(), 48);
        assert_eq!(f32::from_le_bytes(bytes[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(bytes[44..48].try_into().unwrap()), 12.0);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn rejects_bad_magic() {
        let path = temp_path("magic");
        let mut b = build_sample_gguf();
        b[0] = b'X';
        std::fs::write(&path, b).unwrap();
        assert!(GgufFile::open(&path).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn rejects_truncated_file() {
        let path = temp_path("trunc");
        let mut b = build_sample_gguf();
        b.truncate(20);
        std::fs::write(&path, b).unwrap();
        assert!(GgufFile::open(&path).is_err());
        std::fs::remove_file(&path).ok();
    }

    /// 和 Python 解析器(scripts/gguf_dump.py)对拍。
    /// 模型不在时自动跳过,不会在别的机器上挂掉。
    #[test]
    fn matches_python_oracle_on_real_model() {
        let path = std::path::Path::new("models/Qwen3-0.6B-Q4_K_M.gguf");
        if !path.exists() {
            eprintln!("跳过:没找到 {}", path.display());
            return;
        }
        let g = GgufFile::open(path).unwrap();

        assert_eq!(g.version, GgufVersion::V3);
        assert_eq!(g.alignment, 32);
        assert_eq!(g.metadata.len(), 32);
        assert_eq!(g.tensors.len(), 310);
        assert_eq!(g.data_offset, 5_952_192); // 来自 gguf_dump.py
        assert_eq!(g.arch().unwrap(), "qwen3");

        let total: u64 = g.tensors.iter().map(|t| t.nbytes()).sum();
        assert_eq!(total, 390_753_280);

        let emb = g.tensor("token_embd.weight").unwrap();
        assert_eq!(emb.shape(), vec![151936, 1024]);
        assert_eq!(emb.ggml_type, GgmlType::Q6K);
        assert_eq!(emb.offset, 4096);

        let q = g.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(q.shape(), vec![2048, 1024]);
        assert_eq!(q.ggml_type, GgmlType::Q4K);

        assert!(g.tensor("output.weight").is_none(), "这是 tie embedding 模型");
        assert_eq!(g.tensor_bytes("token_embd.weight").unwrap().len(), emb.nbytes() as usize);
    }
}
