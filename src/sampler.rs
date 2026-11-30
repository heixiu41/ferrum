//! 采样:从 logits 里挑下一个 token。
//!
//! 温度 / top-k / top-p 三件套的顺序有讲究,顺序错了分布就变形:
//!
//! ```text
//! logits
//!  → 重复惩罚(在 softmax 之前,直接改 logits)
//!  → 除以 temperature
//!  → softmax
//!  → top-k 截断(保留概率最高的 k 个)
//!  → top-p 截断(按概率降序累加,到 p 就砍掉尾巴)
//!  → 重新归一化
//!  → 按概率采样
//! ```
//!
//! greedy(temperature = 0)时直接 `argmax`,跳过后面所有步骤 ——
//! 这条捷径必须走,否则浮点误差会让"贪心"偶尔选出第二个 token,
//! 调试时会被折磨疯。

use crate::tokenizer::TokenId;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    /// 0 表示贪心解码。
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// 1.0 表示不惩罚;>1 抑制已出现的 token。
    pub repeat_penalty: f32,
    /// 惩罚窗口:只看最近多少个 token。0 表示看全部。
    pub repeat_last_n: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
        }
    }
}

impl SamplingParams {
    /// 确定性的贪心配置,用来和 PyTorch 对拍 —— 对拍时**必须**用它,
    /// 否则两边采样不同,你永远不知道是模型算错了还是随机数不一样。
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
        }
    }
}

/// 从 logits 里采一个 token。`recent` 是最近生成的 token,用于重复惩罚。
///
/// # TODO(M5)
///
/// 1. temperature == 0 → 返回 argmax,直接 return。
/// 2. 重复惩罚:`logits[t] /= repeat_penalty`,注意在 llama.cpp 里是
///    "正数除以、负数乘以",保持符号不变。
/// 3. 除以 temperature。
/// 4. softmax(可以复用 `cpu::softmax_inplace`)。
/// 5. top-k:找出第 k 大的概率作为阈值,小于它的置 0。
///    用 `select_nth_unstable_by` 是 O(n),别整个排序。
/// 6. top-p:把剩余项按概率降序排,累加到 p 为止,后面的置 0。
/// 7. 重新归一化后,用 `rand` 按累积分布抽一个。
///
/// 随机数:加 `rand = "0.8"` 依赖,或者自己写个 xorshift。
/// 建议先用 `fastrand`(零依赖、够快),别为了一个采样引 `rand` 全家桶。
pub fn sample(_logits: &[f32], _params: &SamplingParams, _recent: &[TokenId]) -> TokenId {
    todo!("M5: 先实现 greedy(temperature=0),能跑通之后再加 top-k/top-p")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_params_are_deterministic() {
        let p = SamplingParams::greedy();
        assert_eq!(p.temperature, 0.0);
        assert_eq!(p.repeat_penalty, 1.0);
    }
}
