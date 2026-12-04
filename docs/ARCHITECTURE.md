# 架构与数学

## 1. 数据流

```
GGUF 文件
   │ mmap(零拷贝)
   ├─ metadata ──→ Qwen3Config
   ├─ tokenizer 词表 ──→ Tokenizer
   └─ tensor 字节 ──→ 按需切片 ──→ kernel
                                      │
prompt ──encode──→ token ids ──→ forward ──→ logits ──→ sample ──→ token
                                   ↑                              │
                                   └────── KV cache ←─────────────┘
```

## 2. Qwen3-0.6B 参数

| 项 | 值 |
|---|---|
| 层数 | 28 |
| hidden | 1024 |
| q 头数 / kv 头数 | 16 / 8(GQA 2:1) |
| head_dim | 128 |
| FFN 中间维 | 3072 |
| 词表 | 151936 |
| RMSNorm eps | 1e-6 |
| RoPE theta | 1e6 |
| 上下文 | 40960 |

单层参数量:

| 部分 | 计算 | 参数量 |
|---|---|---|
| attn q/k/v/o | 1024×2048 + 1024×1024 + 1024×1024 + 2048×1024 | 6.29 M |
| FFN gate/up/down | 3 × 1024×3072 | 9.44 M |
| 合计 | | **15.7 M** |

× 28 层 = 440 M,再加 embedding 151936×1024 = 155.6 M(tie,不重复计),
总计 **596 M ≈ 0.6B**。Q4_K_M 量化后文件 0.39 GB。

## 3. 前向数学

### RMSNorm

```
rms = sqrt( (1/n) Σ x_i² + eps )
y_i = x_i / rms * w_i
```

和 LayerNorm 的区别:**不减均值**,没有 bias。

### RoPE(前后半段配对,Qwen/Llama 用这个)

HuggingFace 的实现是 `rotate_half(x) = cat(-x[half:], x[:half])`,
展开后即对 `i ∈ [0, half)`:

```
θ = pos * rope_theta^(-2i / head_dim)
x'[i]      = x[i]      · cosθ - x[i+half] · sinθ
x'[i+half] = x[i+half] · cosθ + x[i]      · sinθ
```

`rope_theta = 1e6`(Qwen3),每头 `half = head_dim / 2 = 64` 个频率。

> ⚠️ 别写成"相邻维度配对" `(2i, 2i+1)`。那是对角线排布的实现(如 GPT-J
> 的部分变体)用的,和 Qwen 不兼容。**搞错了不会报错**,但位置信息全乱,
> 模型的典型症状是变成复读机(`4,4,4,4`,`the the`)。

### GQA Attention

```python
for h in range(n_heads):
    kv = h // (n_heads // n_kv_heads)      # 16/8 = 2,即 h//2
    q_h = q[h]                              # [head_dim]
    K   = k_cache[layer][:, kv]             # [len, head_dim]
    V   = v_cache[layer][:, kv]
    s = (K @ q_h) / sqrt(head_dim)          # [len]
    s = softmax(s)
    out[h] = s @ V                          # [head_dim]
```

### SwiGLU FFN

```
y = W_down · ( silu(W_gate · h) ⊙ (W_up · h) )
```

`⊙` 是逐元素乘。三个矩阵,FFN 占整层计算量的 2/3。

## 4. 精度策略

| 数据 | 精度 | 原因 |
|---|---|---|
| 权重(磁盘/显存) | Q4_K / Q6_K | 省带宽,这是性能命门 |
| 激活 | f32 | 累加必须 f32,f16 会累积误差 |
| RMSNorm / softmax | f32 | 数值稳定 |
| KV cache | f32(第一版)/ f16(优化) | 省一半显存 |

> **RTX 2080 Ti 是 Turing(sm_75),没有 bf16 指令**。网上很多 kernel 教程用
> `__nv_bfloat16`,在这张卡上会退化成软件模拟,慢一个数量级。**必须用 f16**。
> 同理,FlashAttention-2 的很多实现要求 sm_80+,你需要找 Turing 兼容版本,
> 或者自己写。

## 5. 内存预算

| 模型 | Q4_K 权重 | KV cache @4k | 你的 22 GB 显存 |
|---|---|---|---|
| 0.6B | 0.4 GB | 1.5 GB(f32) | 轻松,能开 32k 上下文 |
| 8B | 4.9 GB | 2 GB | 轻松 |
| 14B | 8.5 GB | 3 GB | 够 |
| 30B-A3B (MoE) | 18 GB | 1.5 GB | **极限,可跑** |
| 32B (dense) | 19 GB | 4 GB | 跑不动,要卸载到 CPU |

CPU 侧:64 GB 内存 + 通道带宽是唯一瓶颈。

## 6. 性能模型(先算,再优化)

生成一个 token 需要把**全部权重读一遍**:

```
tok/s 上限 = 内存带宽 / 权重字节数
```

| 场景 | 带宽 | 权重 | 理论上限 |
|---|---|---|---|
| Xeon E5-2698B v3(四通道 DDR4-2133) | ~55 GB/s | 0.4 GB | ~137 tok/s |
| 同上 | | 8.5 GB (14B) | ~6.5 tok/s |
| RTX 2080 Ti (GDDR6) | ~616 GB/s | 0.4 GB | ~1500 tok/s |
| 同上 | | 8.5 GB | ~72 tok/s |

**所以 CPU 上优化 Q4_K 唯一有意义的方向是减少内存流量**,不是加 SIMD
（SIMD 是用来让你能摸到这个上限的）。

2080 Ti 的实测带宽利用率通常 60-70%,所以 14B 实际 45 tok/s 左右是合理目标。

## 7. 后端抽象(已实现)

核心是一个 object-safe 的 trait:

```rust
pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;
    fn matvec(&self, w: &Tensor<'_>, x: &[f32], y: &mut [f32]) -> Result<()>;
    fn rms_norm(&self, x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) -> Result<()>;
    fn softmax(&self, x: &mut [f32]) -> Result<()>;
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) -> Result<()>;
    fn rope(&self, x: &mut [f32], n_heads: usize, pos: usize, table: &RopeTable) -> Result<()>;
    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], out: &mut [f32],
                 p: &AttentionParams) -> Result<()>;
}
```

三个刻意的设计:

1. **`matvec` 收的是 `&Tensor`,不是 `&[f32]`。**
   dtype 分派藏在后端里:后端拿到 Q4_K 权重就走进量化 kernel,
   拿到 f32 就走朴素循环。模型层永远只看到"给我算 W·x"。

2. **trait 保持 object-safe(没有泛型方法、没有关联类型)。**
   这样 `Box<dyn Backend>` 可以直接塞进 `Model`,`Engine::load` 里换一行就换后端。
   代价是虚调用开销 —— 但一次 `matvec` 要跑几百万次乘加,一次虚调用(~2 ns)不值得优化。

3. **GPU 的显存分配不进 trait。**
   `CudaBackend` 内部用 `HashMap<(数据指针, 字节数), CudaBuffer>` 做**惰性上传**:
   第一次看到某块权重就拷进显存,之后命中缓存。这样 trait 不用为 GPU 变形,
   而 CPU 路径零成本。

M8 的落地顺序建议:先实现 `matvec` 的 f16 版本(其它算子先落回 CPU),
**混合执行**能最早跑出第一个 token;再逐个把 attention、rmsnorm 搬上 GPU。
一上来就写完整 CUDA 后端,大概率两周看不到输出。
