//! 采样:从 logits 里挑下一个 token。
//!
//! 顺序很重要,顺序错了分布就变形:
//!
//! ```text
//! logits
//!  → 重复惩罚(直接改 logits,必须在 softmax 之前)
//!  → temperature 缩放(贪心则直接 argmax)
//!  → softmax
//!  → top-k 截断
//!  → top-p(核采样)截断
//!  → 重新归一化
//!  → 按概率抽一个
//! ```

use crate::tokenizer::TokenId;

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// 0 表示贪心解码。
    pub temperature: f32,
    /// 0 表示不截断。
    pub top_k: usize,
    /// 1.0 表示不截断。
    pub top_p: f32,
    /// 1.0 表示不惩罚;>1 抑制已经出现过的 token。
    pub repeat_penalty: f32,
    /// 惩罚窗口只看最近多少个 token;0 表示看全部。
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
    /// 确定性贪心。**和 PyTorch 对拍时必须用它**,否则两边随机数不同,
    /// 你永远分不清是模型算错了还是采样不一样。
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

/// 用默认随机源采样。
pub fn sample(logits: &[f32], params: &SamplingParams, recent: &[TokenId]) -> TokenId {
    let mut rng = fastrand::Rng::new();
    sample_with(logits, params, recent, &mut rng)
}

/// 可注入随机源 —— 测试里必须能复现。
pub fn sample_with(
    logits: &[f32],
    params: &SamplingParams,
    recent: &[TokenId],
    rng: &mut fastrand::Rng,
) -> TokenId {
    assert!(!logits.is_empty(), "logits 不能为空");
    let mut scores = logits.to_vec();

    apply_repetition_penalty(&mut scores, params.repeat_penalty, params.repeat_last_n, recent);

    // 贪心:直接 argmax,跳过后面全部步骤。
    // 这条捷径必须走,否则浮点误差会让"贪心"偶尔选出第二个 token。
    if params.temperature <= 0.0 {
        return argmax(&scores);
    }

    let inv_t = 1.0 / params.temperature;
    for v in scores.iter_mut() {
        *v *= inv_t;
    }
    let mut probs = softmax(&scores);

    if params.top_k > 0 && params.top_k < probs.len() {
        top_k_filter(&mut probs, params.top_k);
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        top_p_filter(&mut probs, params.top_p);
    }

    let sum: f32 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        // 全部被截断了,退回贪心,至少不会崩
        return argmax(&scores);
    }

    let mut r = rng.f32() * sum;
    let mut last = 0u32;
    for (i, &p) in probs.iter().enumerate() {
        if p == 0.0 {
            continue;
        }
        last = i as u32;
        r -= p;
        if r <= 0.0 {
            return i as u32;
        }
    }
    last
}

fn argmax(x: &[f32]) -> TokenId {
    let mut best = 0usize;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best as TokenId
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = out.iter().sum();
    if sum > 0.0 {
        out.iter_mut().for_each(|v| *v /= sum);
    }
    out
}

/// 重复惩罚:正数除以惩罚系数,负数乘以惩罚系数(保持符号与量级对称)。
fn apply_repetition_penalty(
    logits: &mut [f32],
    penalty: f32,
    last_n: usize,
    recent: &[TokenId],
) {
    if penalty == 1.0 || recent.is_empty() {
        return;
    }
    let start = if last_n == 0 {
        0
    } else {
        recent.len().saturating_sub(last_n)
    };
    for &t in &recent[start..] {
        let i = t as usize;
        if i < logits.len() {
            if logits[i] > 0.0 {
                logits[i] /= penalty;
            } else {
                logits[i] *= penalty;
            }
        }
    }
}

/// 保留概率最高的 k 个。用 `select_nth_unstable` 做 O(n) 选择,
/// 不要对整个 15 万词表排序。
fn top_k_filter(probs: &mut [f32], k: usize) {
    let mut idx: Vec<u32> = (0..probs.len() as u32).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| {
        probs[b as usize]
            .partial_cmp(&probs[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let threshold = probs[idx[k - 1] as usize];
    for p in probs.iter_mut() {
        if *p < threshold {
            *p = 0.0;
        }
    }
}

/// 核采样:按概率降序累加,累计到 `p` 就把尾巴砍掉。
fn top_p_filter(probs: &mut [f32], p: f32) {
    let mut idx: Vec<u32> = (0..probs.len() as u32)
        .filter(|&i| probs[i as usize] > 0.0)
        .collect();
    idx.sort_unstable_by(|&a, &b| {
        probs[b as usize]
            .partial_cmp(&probs[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut cum = 0.0f32;
    let mut keep = idx.len();
    for (n, &i) in idx.iter().enumerate() {
        cum += probs[i as usize];
        if cum >= p {
            keep = n + 1;
            break;
        }
    }
    for &i in &idx[keep..] {
        probs[i as usize] = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let logits = [0.1, 5.0, 0.2, 3.0];
        let t = sample(&logits, &SamplingParams::greedy(), &[]);
        assert_eq!(t, 1);
    }

    #[test]
    fn top_k_one_equals_greedy() {
        let logits = [0.1, 5.0, 4.9, 0.2];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            ..Default::default()
        };
        let mut rng = fastrand::Rng::with_seed(42);
        for _ in 0..20 {
            assert_eq!(sample_with(&logits, &params, &[], &mut rng), 1);
        }
    }

    #[test]
    fn sampling_respects_distribution() {
        // 概率 0.75 / 0.25,抽 2000 次看比例
        let logits = [3.0f32.ln(), 1.0f32.ln()];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
        };
        let mut rng = fastrand::Rng::with_seed(7);
        let mut counts = [0usize; 2];
        for _ in 0..2000 {
            counts[sample_with(&logits, &params, &[], &mut rng) as usize] += 1;
        }
        let ratio = counts[0] as f64 / 2000.0;
        assert!((ratio - 0.75).abs() < 0.05, "ratio = {ratio}");
    }

    #[test]
    fn repetition_penalty_suppresses_seen_token() {
        let logits = [2.0f32, 1.9];
        let params = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 2.0,
            repeat_last_n: 0,
            ..Default::default()
        };
        // 没惩罚时 argmax 是 0
        assert_eq!(sample(&logits, &SamplingParams::greedy(), &[]), 0);
        // 惩罚后 0 的 logit 变成 1.0,小于 1.9 → argmax 变成 1
        assert_eq!(sample(&logits, &params, &[0]), 1);
    }

    #[test]
    fn top_p_keeps_at_least_one() {
        let logits = [1.0, 2.0, 3.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.0001,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
        };
        let mut rng = fastrand::Rng::with_seed(1);
        // 概率最大的那个本身可能都不到 0.0001,但至少要留一个,不能返回空集
        let t = sample_with(&logits, &params, &[], &mut rng);
        assert_eq!(t, 2);
    }
}
