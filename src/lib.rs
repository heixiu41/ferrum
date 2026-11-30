//! # Ferrum
//!
//! 一个从零实现的 LLM 推理引擎,纯 Rust,目标是 CPU 先跑通、再上 CUDA。
//!
//! ## 模块地图
//!
//! | 模块 | 职责 | 对应里程碑 |
//! |------|------|-----------|
//! | [`gguf`] | 解析 GGUF 容器(metadata + tensor 表) | M1 |
//! | [`quant`] | 量化块格式(Q4_K / Q6_K / Q8_0)与反量化 | M2 |
//! | [`tensor`] | 张量抽象与 dtype | M2 |
//! | [`tokenizer`] | 从 GGUF 词表重建 BPE 分词器 | M3 |
//! | [`cpu`] | 数值 kernel(RMSNorm / RoPE / matmul / attention) | M4, M6 |
//! | [`model`] | Qwen3 结构、KV cache、forward | M4, M5 |
//! | [`sampler`] | 采样策略(temperature / top-k / top-p / 重复惩罚) | M5 |
//! | [`engine`] | 把上面这些拼成"加载模型 → 生成文本"的门面 | M5, M7 |
//!
//! 路线图见 `docs/ROADMAP.md`,架构与数学推导见 `docs/ARCHITECTURE.md`。

#![allow(dead_code)]

pub mod cpu;
pub mod engine;
pub mod error;
pub mod gguf;
pub mod model;
pub mod quant;
pub mod sampler;
pub mod tensor;
pub mod tokenizer;

pub use error::{Error, Result};

/// 引擎版本号,`ferrum --version` 用它。
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
