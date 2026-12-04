//! 引擎门面:把 tokenizer / model / sampler / kv cache 拼成"能生成文本"的东西。
//!
//! 上层(CLI、将来的 HTTP server)只跟这里打交道,不直接碰 `Model`。

use crate::backend::Backend;
use crate::error::{bail, Result};
use crate::model::{KvCache, Model};
use crate::sampler::{sample, SamplingParams};
use crate::tokenizer::{TokenId, Tokenizer};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct GenOptions {
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    /// 生成到 EOS 就停。
    pub stop_at_eos: bool,
}

impl Default for GenOptions {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            sampling: SamplingParams::default(),
            stop_at_eos: true,
        }
    }
}

pub struct Engine {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub cache: KvCache,
}

impl Engine {
    pub fn load(
        path: impl AsRef<Path>,
        backend: Box<dyn Backend>,
        max_seq: usize,
    ) -> Result<Self> {
        let model = Model::load(path, backend, max_seq)?;
        Self::from_model(model, max_seq)
    }

    /// 模型已经加载好时用它,方便上层先打印模型信息再建引擎。
    pub fn from_model(model: Model, max_seq: usize) -> Result<Self> {
        let tokenizer = Tokenizer::from_gguf(&model.file)?;
        let cache = KvCache::new(&model.cfg, max_seq)?;
        Ok(Self {
            model,
            tokenizer,
            cache,
        })
    }

    /// 丢弃历史,准备开始一段新对话。
    pub fn reset(&mut self) {
        self.cache.reset();
    }

    /// 生成文本,每产出一个 token 就回调一次 `on_piece`。
    ///
    /// 回调收到的是**原始字节**而不是 `&str`:一个汉字可能被切成多个 token,
    /// 单独一块不是合法 UTF-8。流式输出时上游要自己缓冲到能解出完整 `char`。
    pub fn generate(
        &mut self,
        prompt: &str,
        opts: &GenOptions,
        on_piece: &mut dyn FnMut(&[u8]),
    ) -> Result<String> {
        let ids = self.tokenizer.encode(prompt)?;
        if ids.is_empty() {
            bail!("prompt 编码后为空");
        }
        if ids.len() >= self.cache.max_seq {
            bail!(
                "prompt 有 {} 个 token,超过上下文上限 {}",
                ids.len(),
                self.cache.max_seq
            );
        }

        self.cache.reset();

        // prefill:一次把整段 prompt 喂进去。目前内部是逐 token 算,
        // 换成批量 GEMM 是 M6 的优化项,不影响正确性。
        let mut logits = self.model.forward(&ids, 0, &mut self.cache)?;

        let mut generated: Vec<TokenId> = Vec::with_capacity(opts.max_tokens);
        let mut bytes: Vec<u8> = Vec::new();

        for _ in 0..opts.max_tokens {
            let next = sample(&logits, &opts.sampling, &generated);

            if opts.stop_at_eos && self.tokenizer.stop_ids.contains(&next) {
                break;
            }
            generated.push(next);

            if let Some(piece) = self.tokenizer.vocab.get(next as usize) {
                on_piece(piece);
                bytes.extend_from_slice(piece);
            }

            if generated.len() >= opts.max_tokens {
                break;
            }
            if self.cache.len >= self.cache.max_seq {
                break;
            }
            logits = self.model.forward(&[next], self.cache.len, &mut self.cache)?;
        }

        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}
