//! `ferrum` 命令行入口。
//!
//! ```bash
//! cargo run --release -- doctor
//! cargo run --release -- info  models/qwen3-0.6b-q4_k_m.gguf
//! cargo run --release -- run   models/qwen3-0.6b-q4_k_m.gguf -p "你好,请自我介绍"
//! ```

use anyhow::Result;
use clap::{Parser, Subcommand};
use ferrum::cpu::CpuFeatures;
use ferrum::engine::{Engine, GenOptions};
use ferrum::gguf::GgufFile;
use ferrum::sampler::SamplingParams;
use std::io::Write;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "ferrum", version, about = "Ferrum —— 纯 Rust LLM 推理引擎")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// 检查编译/运行环境(不需要模型,现在就能跑)
    Doctor,
    /// 打印 GGUF 文件的元数据和张量目录
    Info {
        /// 模型文件路径
        model: PathBuf,
        /// 额外打印完整的张量表(310 行)
        #[arg(long)]
        tensors: bool,
    },
    /// 加载模型并生成文本
    Run {
        /// 模型文件路径
        model: PathBuf,
        /// 提示词
        #[arg(short, long, default_value = "你好,请用一句话介绍你自己。")]
        prompt: String,
        /// 最多生成多少个 token
        #[arg(short = 'n', long, default_value_t = 256)]
        max_tokens: usize,
        /// 0 表示贪心解码
        #[arg(short, long, default_value_t = 0.7)]
        temperature: f32,
        /// 上下文长度上限
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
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
        Cmd::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            ctx,
        } => {
            println!("加载模型:{}", model.display());
            let mut engine = Engine::load(&model, ctx)?;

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

            println!("--- prompt ---\n{prompt}\n--- output ---");
            let mut out = std::io::stdout();
            let text = engine.generate(&prompt, &opts, &mut |piece| {
                // 直接写原始字节,避免半个汉字被拆开时 panic
                let _ = out.write_all(piece);
                let _ = out.flush();
            })?;
            println!("\n--- 共 {} 字符 ---", text.chars().count());
            Ok(())
        }
    }
}

/// 环境自检。这个函数不依赖任何未实现的模块,现在就能验证工具链通了。
fn doctor() -> Result<()> {
    let f = CpuFeatures::detect();
    println!("Ferrum {}", ferrum::VERSION);
    println!("CPU 特性: AVX2={} FMA={} AVX-512={}", f.avx2, f.fma, f.avx512);
    println!("rayon 线程数: {}", rayon::current_num_threads());
    println!(
        "编译目标: {} / {}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );

    if !f.avx2 {
        println!("⚠ 没有 AVX2,里程碑 6 的 SIMD 优化不会生效。");
    }

    println!("\n下一步:");
    println!("  1. 把 Qwen3-0.6B 的 GGUF 放到 models/ 下");
    println!("  2. cargo run --release -- info models/你的模型.gguf");
    println!("  3. 从 docs/ROADMAP.md 的 M1 开始写");
    Ok(())
}
