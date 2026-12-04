//! # Ferrum
//!
//! 一个从零实现的 LLM 推理引擎,纯 Rust。目标:CPU 先跑通,再上 CUDA。
//!
//! ## 分层
//!
//! ```text
//!  main / engine        门面:加载模型、跑生成循环
//!      │
//!  model/ (qwen3)       结构:层权重清单、forward、KV cache
//!      │  只调用 trait
//!  backend::Backend     ← 唯一的计算接口(CPU 现在,CUDA 以后)
//!      │
//!  ops / quant          标量参考实现、量化块解码
//!      │
//!  tensor / gguf        零拷贝视图、文件解析
//! ```
//!
//! 关键约束:**`model/` 不许直接调 `ops/`**。所有计算都经过 `Backend`,
//! 这样换后端时模型代码一行不改。
//!
//! ## 模块地图
//!
//! | 模块 | 职责 | 里程碑 |
//! |------|------|--------|
//! | [`gguf`] | 解析 GGUF 容器 | M1 ✅ |
//! | [`tensor`] | 张量视图 + 权重规格(零拷贝) | M1 ✅ |
//! | [`ops`] | 标量算子(rmsnorm / rope / attention / matvec) | M4 ✅ |
//! | [`backend`] | 后端 trait + CPU 实现 | M4 ✅ |
//! | [`quant`] | 量化块解码(Q8_0 / Q4_K / Q6_K) | M2 |
//! | [`model`] | Qwen3 布局、加载、forward | M4/M5 |
//! | [`sampler`] | 温度 / top-k / top-p / 重复惩罚 | M5 ✅ |
//! | [`tokenizer`] | 从 GGUF 词表重建 BPE | M3 |
//! | [`engine`] | 加载 → 生成的门面 | M5 |
//!
//! 路线图见 `docs/ROADMAP.md`,架构与数学见 `docs/ARCHITECTURE.md`。

#![allow(dead_code)]

pub mod backend;
pub mod engine;
pub mod error;
pub mod gguf;
pub mod model;
pub mod ops;
pub mod quant;
pub mod sampler;
pub mod server;
pub mod tensor;
pub mod tokenizer;

pub use error::{Error, Result};

/// 引擎版本号,`ferrum --version` 用它。
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
