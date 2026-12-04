# 开发路线图

每个里程碑都是**可验证的**,做完一个就 `git commit` 一次。不要跳步 ——
LLM 推理的 bug 不会报错,只会让输出变成乱码,没有里程碑切分你根本定位不到。

---

## M0 — 环境与骨架 ✅ 已完成

- [x] MSVC Build Tools(`D:\BuildTools2022`)
- [x] rustup + stable-x86_64-pc-windows-msvc
- [x] 项目骨架、模块划分、单元测试框架
- [x] `ferrum doctor` 可运行

**验收**:`cargo run --release -- doctor` 打印出 AVX2=true。

---

## M1 — GGUF 解析 ✅ 已完成

目标:`ferrum info model.gguf` 能打印出全部超参和 310 个张量名。

- [x] `Cursor`:带边界检查的顺序读取器
- [x] `GgufFile::open`:读 magic / version / 两个 count
- [x] metadata KV 循环(13 种类型 + 嵌套 ARRAY,含递归深度与长度防御)
- [x] tensor info 循环
- [x] `general.alignment` 向上取整
- [x] 逐个张量做越界校验
- [x] `ferrum info --tensors` 输出张量表

**验收结果**(和 `scripts/gguf_dump.py` 对拍):

| 项 | Rust | Python |
|---|---|---|
| metadata 条数 | 32 | 32 |
| 张量数 | 310 | 310 |
| data_offset | 5952192 | 5952192 |
| 权重总字节 | 390753280 | 390753280 |
| 张量名/类型/形状 | 310 条全一致 | — |

另外还有 3 条单元测试用**手工构造的 GGUF** 覆盖了正常解析、魔数错误、文件截断。

---

## M2 — 反量化 ✅ 已完成

- [x] `dequantize_row` 支持 Q8_0
- [x] 支持 Q4_K(6-bit scale 交叉解包 `get_scale_min_k4`)
- [x] 支持 Q6_K(低 4 位在 `ql`,高 2 位在 `qh`)
- [x] 和 Python 参考实现逐元素对拍,误差 < 1e-6
- [x] CPU 后端的量化 matvec(先按行解码再做点积,作为正确性基准)

**验收结果**:`tests/golden/` 里的三份 golden(Q4_K ×2、Q6_K ×1)全部通过。

> 对拍时抓到过一个真 bug:Python 参考实现里 Q6_K 用 `append` 写成了交错顺序,
> 而 ggml 的布局是 `[y0..y31, y32..y63, ...]`。**参考实现也会错** ——
> 这就是为什么要两边都写、然后逐元素比。

---

## M3 — 分词器 ✅ 已完成

- [x] 从 `tokenizer.ggml.tokens` / `merges` 重建词表
- [x] GPT-2 的 byte→unicode γ 映射(空格 → `Ġ`,换行 → `Ċ`)
- [x] 预切分扫描器(缩写 / 字母串 / 单个数字 / 标点串 / 空白)
- [x] `encode`:字节 → 单字节 token → 按 rank 反复合并
- [x] `decode`:先拼字节再 `from_utf8_lossy`
- [x] 自检:800 个纯字母 token 编码后还原成自身 id

**验收结果**:词表 151936、merges 151387;中英文往返一致。

---

## M3 — 分词器 ✅ 已完成(见上)

---

## M4 — Forward 跑通(3–5 天)★ 最关键的里程碑

先做**单 token、无 KV cache、batch=1**,慢无所谓。

- [ ] `matvec` 朴素实现
- [ ] `rms_norm` / `silu` / `softmax`
- [ ] `rope_inplace`(注意 Qwen3 是相邻配对 + theta=1e6)
- [ ] `attention_decode`
- [ ] `Model::forward` 单层 → 28 层
- [ ] **QK-norm**(`attn_q_norm` / `attn_k_norm`),漏了就全错
- [ ] tie embedding 处理

**验收(唯一标准)**:同一个 prompt,你的 logits 和 HuggingFace transformers 的输出
- top-1 token id 完全一致
- `max(|Δlogits|) < 1e-3`

对不上怎么办:从 embedding 开始,逐层 dump 中间向量和 PyTorch 比,
第一个出错的层就是 bug 所在。99% 的情况是 RoPE 配对方式或 QK-norm。

---

## M5 — 采样 + KV cache,能说人话(2–3 天)

- [ ] KV cache 写入/读取
- [ ] `forward` 支持多 token(至少逐 token)
- [ ] `sampler`:先 greedy,再 top-k/top-p
- [ ] EOS 停止、最大长度截断
- [ ] `Engine::generate` 串起来

**验收**:`ferrum run model.gguf -p "你好"` 输出通顺中文。

**里程碑达成后的目标**:0.6B Q4_K 在 32 线程 CPU 上 ≥ 3 tok/s(朴素实现)。

---

## M6 — CPU 性能优化(1–2 周)

按收益排序,一条条上,每步都 benchmark:

- [ ] `matvec` 用 rayon 按行并行 → 预期 8–10x
- [ ] AVX2 + FMA 手写内积 → 预期再 2–3x
- [ ] 4 个累加器交错,打满 FMA 吞吐
- [ ] Q4_K 边解边乘(不要先反量化到临时 buffer)→ 内存流量降 7 倍
- [ ] mmap + `madvise`(Windows 用 `PrefetchVirtualMemory`)
- [ ] 预计算 RoPE cos/sin 表
- [ ] `.cargo/config.toml` 打开 `target-cpu=native`

**验收**:0.6B Q4_K ≥ 25 tok/s;14B Q4_K ≥ 5 tok/s。
（理论上限 = 内存带宽 / 权重体积,先算出来再优化,别蛮干。）

---

## M7 — HTTP 服务(3–5 天)

- [ ] axum + tokio
- [ ] `POST /v1/chat/completions`,OpenAI 兼容
- [ ] SSE 流式输出
- [ ] 优雅处理"半个汉字"的流式边界

**验收**:`curl` 能用,并且能被 Cherry Studio / Open WebUI 直接接上。

---

## M8 — CUDA 后端(2–4 周)

- [ ] `cudarc` 接入,设备内存分配
- [ ] f16 GEMV kernel(Turing **没有 bf16**,必须 f16)
- [ ] `dp4a` 做 INT8 量化矩阵乘
- [ ] KV cache 放显存
- [ ] kernel 融合:rmsnorm+matvec、silu+mul
- [ ] CUDA Graph 消除 launch 开销

**验收**:0.6B 在 2080 Ti 上 ≥ 200 tok/s;14B Q4 能跑起来。

**卡住时**:先写一个"把数据拷到 GPU 再原样拷回"的 kernel 验证链路,
再逐个替换算子。别一上来就写 flash attention。

---

## M9 — 进阶(可选)

- 连续批处理(continuous batching)
- PagedAttention(块式 KV cache)
- 投机解码(小模型 draft + 大模型 verify)
- 多模型热切换
- 结构化输出(JSON schema 约束采样)

---

## 时间预期

| 阶段 | 累计 |
|---|---|
| M1–M5(能跑出通顺中文) | 2–3 周(每天 3 小时) |
| M6(CPU 够快) | +1–2 周 |
| M7(能当服务用) | +1 周 |
| M8(CUDA) | +1 个月 |

真正的难点不是写代码,是**M4 的对拍**。留足时间。
