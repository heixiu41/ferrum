# GGUF 格式速查

> 权威定义在 llama.cpp 的 `gguf.md` 和 `ggml/include/ggml.h`。这份是给你实现
> `src/gguf.rs` 时手边用的摘要。

## 1. 整体布局

```
┌─────────────────────────────────────────┐
│ u32  magic      = 0x46554747 ("GGUF")   │  注意:小端读取后是 "GGUF" 的 ASCII
│ u32  version    = 2 | 3                 │
│ u64  tensor_count                       │
│ u64  metadata_kv_count                  │
├─────────────────────────────────────────┤
│ metadata KV × metadata_kv_count         │  变长
├─────────────────────────────────────────┤
│ tensor_info × tensor_count              │  变长
├─────────────────────────────────────────┤
│ padding 到 alignment(默认 32)           │
├─────────────────────────────────────────┤
│ tensor data                             │  按 info.offset 顺序紧密排列
└─────────────────────────────────────────┘
```

v2 和 v3 的差别只在少数类型支持和字符串长度字段,布局一致。
**v1 不要支持**,已经废弃。

## 2. 基础类型

| 类型 | 编码 |
|---|---|
| 字符串 | `u64 len` + `len` 字节 UTF-8(**不含**结尾 `\0`) |
| 数组 | `u32 elem_type` + `u64 count` + `count` 个元素 |
| 整数 | 小端 |

## 3. metadata 值类型表

`u32` tag 决定后面跟什么:

| tag | 类型 | 大小 |
|---|---|---|
| 0 | u8 | 1 |
| 1 | i8 | 1 |
| 2 | u16 | 2 |
| 3 | i16 | 2 |
| 4 | u32 | 4 |
| 5 | i32 | 4 |
| 6 | f32 | 4 |
| 7 | bool | 1 |
| 8 | string | 变长 |
| 9 | array | 变长(可嵌套) |
| 10 | u64 | 8 |
| 11 | i64 | 8 |
| 12 | f64 | 8 |

> 坑:同一个"层数"在不同导出器里可能是 u32 也可能是 u64。所有取值都走
> `MetaValue::as_u64()` 归一化,别直接 match。

## 4. tensor_info

```
string  name
u32     n_dims
u64     ne[n_dims]      ← 逆序!ne[0] 是最快变化的维度
u32     ggml_type
u64     offset          ← 相对 tensor data 区起点
```

**dims 逆序是最容易错的地方**:

| PyTorch shape | GGUF dims |
|---|---|
| `[4096, 4096]` | `[4096, 4096]`(方阵看不出来) |
| `[1024, 2048]` (`[out, in]`) | `[2048, 1024]` |
| `[151936, 1024]` (embedding) | `[1024, 151936]` |

所以 `TensorInfo::shape()` 里 `dims.iter().rev()` 一次,之后全程按 PyTorch 习惯。

## 5. ggml_type 表(常用子集)

| id | 名称 | 每块元素 | 每块字节 | bit/weight |
|---|---|---|---|---|
| 0 | F32 | 1 | 4 | 32 |
| 1 | F16 | 1 | 2 | 16 |
| 2 | Q4_0 | 32 | 18 | 4.5 |
| 3 | Q4_1 | 32 | 20 | 5.0 |
| 6 | Q5_0 | 32 | 22 | 5.5 |
| 7 | Q5_1 | 32 | 24 | 6.0 |
| 8 | Q8_0 | 32 | 34 | 8.5 |
| 10 | Q2_K | 256 | 84 | 2.625 |
| 11 | Q3_K | 256 | 110 | 3.4375 |
| 12 | Q4_K | 256 | 144 | 4.5 |
| 13 | Q5_K | 256 | 176 | 5.5 |
| 14 | Q6_K | 256 | 210 | 6.5625 |
| 15 | Q8_K | 256 | 292 | 9.125 |
| 30 | BF16 | 1 | 2 | 16 |

`nbytes = nelements / block_size * type_size`。

## 6. Qwen3 会用到的 metadata

```
general.architecture                         = "qwen3"
general.name                                 = "Qwen3-0.6B"
general.alignment                            = 32
general.file_type                            = 15 (Q4_K_M) 等

qwen3.block_count                            = 28
qwen3.context_length                         = 40960
qwen3.embedding_length                       = 1024
qwen3.feed_forward_length                    = 3072
qwen3.attention.head_count                   = 16
qwen3.attention.head_count_kv                = 8
qwen3.attention.key_length                   = 128   (可能缺省)
qwen3.attention.value_length                 = 128   (可能缺省)
qwen3.attention.layer_norm_rms_epsilon       = 1e-6
qwen3.rope.freq_base                         = 1000000.0

tokenizer.ggml.model                         = "gpt2"
tokenizer.ggml.pre                           = "qwen2"             ← 预切分规则
tokenizer.ggml.tokens                        = [string; 151936]    ← 很大
tokenizer.ggml.merges                        = [string; 151387]    ← 很大
tokenizer.ggml.token_type                    = [i32; 151936]
tokenizer.ggml.bos_token_id                  = 151643
tokenizer.ggml.eos_token_id                  = 151645
tokenizer.ggml.padding_token_id              = 151654
tokenizer.ggml.add_bos_token                 = false
tokenizer.chat_template                      = "..."
```

## 7. 张量名单(Qwen3-0.6B Q4_K_M,共 310 个,0.39 GB)

下面的形状是**习惯顺序**(`TensorInfo::shape()` 翻转之后),不是 GGUF 里的 ne 顺序。

```
token_embd.weight                  Q6_K  [151936, 1024]   ← 一半的参数量在这
output_norm.weight                 F32   [1024]
blk.{i}.attn_norm.weight           F32   [1024]
blk.{i}.attn_q.weight              Q4_K  [2048, 1024]     16 头 × 128
blk.{i}.attn_q_norm.weight         F32   [128]            ← Qwen3 特有
blk.{i}.attn_k.weight              Q4_K  [1024, 1024]     8 个 kv 头 × 128
blk.{i}.attn_k_norm.weight         F32   [128]            ← Qwen3 特有
blk.{i}.attn_v.weight              Q6_K  [1024, 1024]
blk.{i}.attn_output.weight         Q4_K  [1024, 2048]     ← 注意 in=2048
blk.{i}.ffn_norm.weight            F32   [1024]
blk.{i}.ffn_gate.weight            Q4_K  [3072, 1024]
blk.{i}.ffn_up.weight              Q4_K  [3072, 1024]
blk.{i}.ffn_down.weight            Q6_K  [1024, 3072]
```

几个实测结论:

- **没有 `output.weight`** → 这是 tie embedding 模型,`logits = token_embd · x`。
- **同一次量化里 dtype 是混的**:`Q4_K_M` 的 embedding / `attn_v` / `ffn_down`
  是 Q6_K,其余是 Q4_K。所以 kernel 必须按张量分别分派,不能假设全文件一种类型。
- 所有 norm 权重都是 **F32**,不是 f16。
- 28 层 × 11 个张量 + 2 = **310**。


## 8. 调试技巧

```powershell
# 看头部
Format-Hex -Path model.gguf -Count 128

# 看 magic 对不对(应该是 47 47 55 46)
```

magic 读成 u32 应该是 `0x46554747`。如果读到 `0x47475546`,说明你字节序搞反了。
