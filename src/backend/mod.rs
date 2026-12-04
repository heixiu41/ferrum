//! 后端抽象:模型层唯一依赖的计算接口。
//!
//! 设计目标很明确 —— **让 CUDA 进来时不改模型代码**。
//!
//! 模型层(`model/`)只说"这是权重、这是输入,给我算 `W·x`",
//! 完全不知道:
//!
//! - 权重是 f32 还是 Q4_K(那是 [`Tensor::dtype`],由后端分派)
//! - 数据在内存还是显存
//! - 用了几条线程、几个 SM
//!
//! ## M8 加 CUDA 时会发生什么
//!
//! 1. 写 `backend/cuda.rs`,实现同一个 trait;
//! 2. 在 `CudaBackend` 内部维护一个 `HashMap<(指针, 长度), CudaBuffer>`:
//!    第一次遇到某个权重就上传到显存,之后命中缓存;
//! 3. `Engine::load` 里换一行 `Box::new(CudaBackend::new()?)`。
//!
//! 模型代码零改动。这就是这个 trait 存在的全部理由。

pub mod cpu;

use crate::error::{bail, Result};
use crate::ops::{AttentionParams, RopeTable};
use crate::tensor::Tensor;

/// 后端种类。命令行用 `--backend cpu|cuda` 选。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Cuda,
}

impl BackendKind {
    pub fn from_name(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::Cuda),
            other => bail!("未知后端 {other}(可选:cpu, cuda)"),
        }
    }

    /// 工厂:这是"换后端"的唯一入口。
    ///
    /// M8 的落地就是在这里加一个 `Ok(Box::new(cuda::CudaBackend::new()?))`,
    /// 模型层、引擎层、CLI 都不用改。
    pub fn create(self) -> Result<Box<dyn Backend>> {
        match self {
            Self::Cpu => Ok(Box::new(cpu::CpuBackend::new())),
            Self::Cuda => bail!(
                "CUDA 后端尚未实现(M8):目前只有 CPU 后端。\
                 规划见 docs/ARCHITECTURE.md 第 7 节(惰性上传 + 混合执行)"
            ),
        }
    }
}

/// 计算后端。所有方法都要求 `Send + Sync`,方便将来做多序列并发。
pub trait Backend: Send + Sync {
    /// 人类可读的名字,`ferrum doctor` 会打印。
    fn name(&self) -> &'static str;

    /// `y = W · x`。`W` 是 `[out, in]`,可能带量化。
    fn matvec(&self, w: &Tensor<'_>, x: &[f32], y: &mut [f32]) -> Result<()>;

    /// RMSNorm。`w` 是已经转成 f32 的 norm 权重(它很小,不心疼)。
    fn rms_norm(&self, x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<()>;

    /// 原地 softmax(只在调试/参考路径用,真正的 attention 内部自带)。
    fn softmax(&self, x: &mut [f32]) -> Result<()>;

    /// `gate = silu(gate) * up`,SwiGLU 的核心一步。
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) -> Result<()>;

    /// 原地 RoPE,作用于 `[n_heads, head_dim]`。
    fn rope(&self, x: &mut [f32], n_heads: usize, pos: usize, table: &RopeTable) -> Result<()>;

    /// 单 token 的因果注意力(GQA)。
    fn attention(
        &self,
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        out: &mut [f32],
        p: &AttentionParams,
    ) -> Result<()>;
}
