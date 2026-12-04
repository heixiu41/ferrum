# 交接文档

> 状态:M1–M7 完成并验证;M8(CUDA)未实现。仓库始终可编译、52 个测试全绿。

## 一分钟跑起来

```powershell
cargo test --release                                   # 52 passed
cargo run --release -- doctor                          # 环境自检
cargo run --release -- info models\Qwen3-0.6B-Q4_K_M.gguf --tensors
cargo run --release -- run  models\Qwen3-0.6B-Q4_K_M.gguf --chat -p "你好" -t 0
cargo run --release -- serve models\Qwen3-0.6B-Q4_K_M.gguf --port 8080
```

`-t 0` 是贪心解码。**验证正确性必须用贪心**;带温度的输出只能评价"好不好用"。

## 已经做过什么

| 里程碑 | 交付 | 验证方式 |
|---|---|---|
| M1 | GGUF 解析、名字索引、越界防御 | 与 `scripts/gguf_dump.py` 对拍:310 张量 / 32 metadata 零差异 |
| M2 | Q8_0 / Q4_K / Q6_K 解码 + 量化 matvec | `tests/golden/` 三份 golden,误差 < 1e-6 |
| M3 | BPE 分词器(γ 映射 + 预切分 + merges) | 151936 词表、往返一致、800 token 自还原 |
| M4 | Qwen3 forward(QK-norm、RoPE、GQA) | 事实性补全正确 |
| M5 | KV cache + 采样 + chat template | 贪心两次输出逐字相同 |
| M6 | AVX2 Q4_K/Q6_K 内核 | 24 tok/s;内核与标量版逐值对拍 |
| M7 | OpenAI 兼容 HTTP + SSE | `/v1/models`、流式中文正确 |
| M8 | 后端工厂 + `--backend` | ⬜ CUDA 内核未写 |

## 代码地图

```
src/
  gguf.rs     解析(游标、防御、索引)
  tensor.rs   TensorSpec(元信息)/ Tensor(视图)分离,避免自引用
  quant.rs    Q8_0 / Q4_K / Q6_K 解码
  ops.rs      标量参考算子(rmsnorm / rope / attention / matvec)
  backend/    Backend trait + BackendKind 工厂 + CPU 实现(含 AVX2)
  model/      Qwen3 布局、forward、KV cache、配置校验
  sampler.rs  温度 / top-k / top-p / 重复惩罚
  tokenizer.rs γ 映射 + BPE
  engine.rs   加载 → 生成
  server.rs   axum + SSE
```

## 继续做 M8 的路径

1. `cargo add cudarc`(注意选支持 CUDA 12.8 的版本);
2. 先写"分配显存 → 拷 host→device → 拷回 → 逐值比对"的最小 kernel,**验证链路**;
3. f16 GEMV(Turing sm_75 **没有 bf16**,别照抄 bf16 教程);
4. `CudaBackend` 只实现 `matvec`,其余算子转发给 `CpuBackend`(混合执行);
5. 用 `avx2_q4k_matches_scalar` 的同款思路做 GPU/CPU 逐值对拍;
6. 最后改 `BackendKind::create` 的一行 —— 模型层不用动。

## 踩过的坑(按价值排序)

1. **RoPE 配对**:Qwen/Llama 是 `(i, i+half)`(HF 的 `rotate_half`),不是 `(2i, 2i+1)`。错了不会崩,模型变复读机。已有回归测试钉死。
2. **参考实现也会错**:Python 版 Q6_K 用 `append` 写成交错顺序,被 Rust 对拍抓出。两边都写、逐元素比。
3. **融合 kernel 可能更慢**:LLVM 能向量化"解码 + zip 点积"两个干净循环,手写带分支的融合循环反而退化成标量。
4. **编辑源码只能用 edit/write 工具**:PowerShell 的 `Get-Content | Set-Content` 按系统代码页重写,中文注释必坏(本仓库真的被这样写坏过两个文件)。
5. **汇报前必须看到测试输出**:把 `cargo test` 结果用 `Select-String` 过滤,会恰好滤掉失败行,把"没看见失败"误当成"通过"。
6. **贪心 vs 采样**:0.6B 模型在 temperature 0.7 下会输出 JSON 垃圾,那不是 bug,是分布太平。

## 性能现状

- 每 token 41 ms(24 tok/s),加载 + prefill 约 950 ms;
- 有效带宽仅 ~9.3 GB/s,远低于硬件上限,说明还有空间 —— 但需要 profiler,不要再靠猜;
- Q4_K 与 Q6_K 都已有 AVX2 内核;`target-cpu=native` 已开(二进制仅限本机)。
