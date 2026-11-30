//! 统一错误类型。
//!
//! 现在用 [`anyhow`] 图省事:引擎里所有的错误都带上下文,调用方只要能打印
//! 一条能看懂的链就够了。等里程碑 7 做 HTTP 服务时,再引入 `thiserror`
//! 把"用户输入错误 / 模型不兼容 / IO 错误"区分开,映射成不同的 HTTP 状态码。

pub use anyhow::{anyhow, bail, Context, Result};

/// 引擎内部的可恢复错误。
///
/// 目前只有一种用途:模型文件"看起来能读,但内容不符合预期"。
/// 这类错误必须在加载阶段全部暴露,绝不能拖到生成第 500 个 token 时才炸。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// 文件不是 GGUF,或版本不受支持。
    NotGguf,
    /// 缺少必需的 metadata,例如 `qwen3.block_count`。
    MissingMetadata(String),
    /// 张量维度与配置不符,例如 `attn_q.weight` 的 out 维对不上 head 数。
    ShapeMismatch {
        tensor: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// 模型架构尚未支持(我们只打算支持 Qwen3 系)。
    UnsupportedArch(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotGguf => write!(f, "不是 GGUF 文件(魔数不匹配)"),
            Error::MissingMetadata(k) => write!(f, "缺少 metadata: {k}"),
            Error::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "张量 {tensor} 形状不符:期望 {expected:?},实际 {actual:?}"
            ),
            Error::UnsupportedArch(a) => write!(f, "不支持的模型架构: {a}"),
        }
    }
}

impl std::error::Error for Error {}
