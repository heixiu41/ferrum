//! `ferrum` 命令行入口�?//!
//! ```bash
//! cargo run --release -- doctor
//! cargo run --release -- info  models/qwen3-0.6b-q4_k_m.gguf
//! cargo run --release -- run   models/qwen3-0.6b-q4_k_m.gguf -p "你好,请自我介�?
//! ```

use anyhow::Result;
use clap::{Parser, Subcommand};
use ferrum::backend::Backend;
use ferrum::engine::{Engine, GenOptions};
use ferrum::gguf::GgufFile;
use ferrum::sampler::SamplingParams;
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "ferrum", version, about = "Ferrum —�?�?Rust LLM 推理引擎")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 检查编�?运行环境(不需要模�?现在就能�?
    Doctor,
    /// 打印 GGUF 文件的元数据和张量目�?    Info {
        /// 模型文件路径
        model: PathBuf,
        /// 额外打印完整的张量表(310 �?
        #[arg(long)]
        tensors: bool,
    },
    /// 启动 OpenAI 兼容�?HTTP 服务
    Serve {
        /// 模型文件路径
        model: PathBuf,
        /// 监听端口
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// 上下文长度上�?        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// 后端:cpu �?cuda
        #[arg(long, default_value = "cpu")]
        backend: String,
    },
    /// 加载模型并生成文�?    Run {
        /// 模型文件路径
        model: PathBuf,
        /// 提示�?        #[arg(short, long, default_value = "你好,请用一句话介绍你自己�?)]
        prompt: String,
        /// 最多生成多少个 token
        #[arg(short = 'n', long, default_value_t = 256)]
        max_tokens: usize,
        /// 0 表示贪心解码
        #[arg(short, long, default_value_t = 0.7)]
        temperature: f32,
        /// 上下文长度上�?        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// �?Qwen3 �?chat template 包裹提示�?Qwen3 �?instruct 模型,强烈建议开)
        #[arg(long)]
        chat: bool,
        /// 后端:cpu �?cuda
        #[arg(long, default_value = "cpu")]
        backend: String,
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Cmd::Doctor => doctor(),
        Cmd::Info { model, tensors } => {
            let g = GgufFile::open(&model)?;
            println!("{}", g.summary());
            if tensors {
                println!("\n--- 张量目录 ---");
                println!("{}", g.tensor_table());
            }
            Ok(())
        }
        Cmd::Serve {
            model,
            port,
            ctx,
            backend,
        } => {
            let kind = ferrum::backend::BackendKind::from_name(&backend)?;
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(ferrum::server::serve(model, ctx, port, kind))
        }
        Cmd::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            ctx,
            chat,
            backend,
        } => {
            println!("加载模型:{}", model.display());
            let kind = ferrum::backend::BackendKind::from_name(&backend)?;
            let backend = kind.create()?;
            println!("后端:{}", backend.name());
            let loaded = ferrum::model::Model::load(&model, backend, ctx)?;
            println!(
                "结构:{} �?hidden={},q/kv �?{}/{},权重 {:.2} GB",
                loaded.cfg.n_layers,
                loaded.cfg.hidden_size,
                loaded.cfg.n_heads,
                loaded.cfg.n_kv_heads,
                loaded.weight_bytes() as f64 / 1e9
            );
            let mut engine = Engine::from_model(loaded, ctx)?;

            let mut opts = GenOptions {
                max_tokens,
                ..Default::default()
            };
            opts.sampling = if temperature <= 0.0 {
                SamplingParams::greedy()
            } else {
                SamplingParams {
                    temperature,
                    ..Default::default()
                }
            };

            // Qwen3 �?chat template。`<think></think>` 是空�?等于关掉思维�?—�?            // Qwen3 默认会先输出一大段推理,0.6B 模型上那通常是噪音�?            let prompt = if chat {
                format!(
                    "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
            } else {
                prompt
            };

            println!("--- prompt ---\n{prompt}\n--- output ---");
            let mut out = std::io::stdout();
            let text = engine.generate(&prompt, &opts, &mut |piece| {
                // 直接写原始字�?避免半个汉字被拆开�?panic
                let _ = out.write_all(piece);
                let _ = out.flush();
            })?;
            println!("\n--- �?{} 字符 ---", text.chars().count());
            Ok(())
        }
    }
}

/// 环境自检。不依赖 tokenizer / 量化 kernel,现在就能验证工具链通了�?fn doctor() -> Result<()> {
    let backend = CpuBackend::new();
    let f = backend.features;
    println!("Ferrum {}", ferrum::VERSION);
    println!("后端: {}", backend.name());
    println!("CPU 特�? AVX2={} FMA={} AVX-512={}", f.avx2, f.fma, f.avx512);
    println!("rayon 线程�? {}", rayon::current_num_threads());
    println!(
        "编译目标: {} / {}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );

    if !f.avx2 {
        println!("�?没有 AVX2,里程�?6 �?SIMD 优化不会生效�?);
    }

    println!("\n下一�?");
    println!("  1. cargo test --release         # 单元测试");
    println!("  2. cargo run --release -- info models\\Qwen3-0.6B-Q4_K_M.gguf");
    println!("  3. 实现 M2 反量化后,`run` 就能跑�?);
    Ok(())
}
