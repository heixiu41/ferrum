//! 引擎门面:把 tokenizer / model / sampler / kv cache 拼成一个"能生成文本"的东西。
//!
//! 上层(CLI、HTTP server)只跟这个文件打交道,不该直接碰 `Model`。

use crate::error::Result;
use crate::model::{KvCache, Model};
use crate::sampler::{sample, SamplingParams};
use crate::tokenizer::Tokenizer;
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
    pub fn load(path: impl AsRef<Path>, max_seq: usize) -> Result<Self> {
        let _ = path.as_ref();
        let _ = max_seq;
        todo!("M5: 依次调用 GgufFile::open → Qwen3Config → Model::load → Tokenizer::from_gguf")
    }

    /// 生成文本,每产出一个 token 就回调一次 `on_piece`。
    ///
    /// 回调收到的是**原始字节片段**而不是 `&str`,因为一个汉字可能被切成
    /// 多个 token,单独一块不是合法 UTF-8。流式输出时上游要自己缓冲,
    /// 直到能解出完整的 `char` 再发给客户端。
    ///
    /// # TODO(M5)
    ///
    /// ```text
    /// ids = tokenizer.encode(prompt)
    /// logits = model.forward(&ids, 0, &mut cache)     // prefill
    /// for step in 0..max_tokens:
    ///     next = sampler::sample(&logits, params, &generated)
    ///     if stop_at_eos && next == eos: break
    ///     generated.push(next)
    ///     on_piece(&tokenizer.vocab[next])
    ///     logits = model.forward(&[next], cache.len, &mut cache)
    /// ```
    ///
    /// 注意 `start_pos` 要传 **cache 当前长度**,不是 `generated.len()` ——
    /// prefill 之后 cache 里已经装了整段 prompt。
    pub fn generate(
        &mut self,
        _prompt: &str,
        _opts: &GenOptions,
        _on_piece: &mut dyn FnMut(&[u8]),
    ) -> Result<String> {
        let _ = sample;
        todo!("M5: prefill + 逐 token 解码,串起 forward 和 sample")
    }
}
