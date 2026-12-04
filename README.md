# Ferrum

一个从零实现的 **Rust LLM 推理引擎**。CPU 优先,之后接 CUDA。

> 目标不是"再写一个 llama.cpp",而是把大模型推理的每一层都亲手写一遍:
> 从 GGUF 字节、量化块、BPE 分词,到 attention kernel 和 CUDA 图。

```
☑ 环境与骨架
☑ GGUF 解析         M1  310 张量 / 32 metadata 与 Python 零差异
☑ 反量化 Q4_K/Q6_K  M2  golden 对拍误差 < 1e-6
☑ BPE 分词器        M3  151936 词表,中英文往返一致
☑ Forward 跑通      M4  "The capital of France is" → " Paris."
☑ KV cache + 采样   M5  ~3 tok/s(朴素实现)
☐ CPU 性能优化      M6  → 25+ tok/s
☐ HTTP 服务         M7  → OpenAI 兼容
☐ CUDA 后端         M8
```

完整路线图:**[docs/ROADMAP.md](docs/ROADMAP.md)**
GGUF 格式速查:**[docs/GGUF.md](docs/GGUF.md)**
架构与数学:**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**

---

## 快速开始

```powershell
# 1. 环境自检(不需要模型,现在就能跑)
cargo run --release -- doctor

# 2. 模型已经下好了(378 MB,魔数已校验);换一个的话用这个脚本
.\scripts\fetch-model.ps1

# 3. 看看 GGUF 里有什么(M1 做完后可用)
cargo run --release -- info models\Qwen3-0.6B-Q4_K_M.gguf

# 4. 生成(Qwen3 是 instruct 模型,加 --chat 才正常回答)
cargo run --release -- run models\Qwen3-0.6B-Q4_K_M.gguf --chat -p "请用一句话介绍你自己"
```

模型已经下到 `models\Qwen3-0.6B-Q4_K_M.gguf`(实际链接到 `D:\models\`,不占 C 盘)。

`cargo` 不在 PATH 里的话,开新终端即可,或者:

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
```

---

## 环境说明(这台机器)

| 项 | 值 | 影响 |
|---|---|---|
| rustc | 1.100.1 stable-msvc | |
| MSVC | `D:\BuildTools2022`(VS 2022 17.14) | 链接器,不需要手动 vcvars |
| CUDA | 12.8(`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8`) | M8 用 |
| GPU | RTX 2080 Ti 22 GB,**sm_75 Turing** | **无 bf16,只能 f16** |
| CPU | Xeon E5-2698B v3,16C/32T,AVX2 | 无 AVX-512 |
| 内存 | 64 GB | |
| 编译产物 | `D:\rust-target` | C 盘只剩 20 GB,别放 C 盘 |
| crates 源 | rsproxy 镜像 | 见 `~\.cargo\config.toml` |

---

## 项目结构

```
src/
  main.rs          CLI(doctor / info / run)
  lib.rs           模块地图 + 分层约束
  error.rs         错误类型
  gguf.rs          M1 ✅ 容器解析(游标 + 防御校验 + 名字索引)
  tensor.rs        M1 ✅ TensorSpec/Tensor 零拷贝视图
  ops.rs           M4 ✅ 标量算子(rmsnorm / rope / attention / matvec)
  quant.rs         M2 ⬜ 量化块解码(Q8_0 / Q4_K / Q6_K)
  tokenizer.rs     M3 ⬜ BPE
  sampler.rs       M5 ✅ 温度 / top-k / top-p / 重复惩罚
  engine.rs        ✅ 加载 → 生成门面
  backend/
    mod.rs         M4 ✅ Backend trait —— 唯一的计算接口
    cpu.rs         M4 ✅ CPU 实现(权重 dtype 分派)
  model/
    mod.rs         M4 ✅ Qwen3 层布局 + forward
    config.rs      ✅ 超参解析与校验
    kv.rs          ✅ KV cache
docs/
  ROADMAP.md     里程碑与验收标准
  GGUF.md        格式速查表
  ARCHITECTURE.md 分层、前向数学、精度策略、性能模型
scripts/
  fetch-model.ps1 下载模型(ModelScope 源,~8 MB/s)
  gguf_dump.py    独立 GGUF 解析器 —— M1 的对拍基准
  reference.py    transformers 参考实现 —— M4 的对拍基准
```

### 分层约束(改代码前先看这个)

```
engine / main
    ↓
model/  ── 只调用 Backend trait,不直接调 ops
    ↓
backend::Backend  ←── CPU / CUDA 在这里切换
    ↓
ops / quant
    ↓
tensor / gguf
```

**模型层不知道权重是 f32 还是 Q4_K,也不知道跑在内存还是显存。**
加 CUDA 后端时,`model/` 一行都不用改。

---

## 两个对拍工具(M1 / M4 会天天用)

```powershell
# M1:Python 解析结果必须和你的 Rust 解析结果逐条一致
python scripts\gguf_dump.py models\Qwen3-0.6B-Q4_K_M.gguf --tensors

# M4:导出 PyTorch 的 logits,和你的 Rust logits 比
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers -i https://pypi.tuna.tsinghua.edu.cn/simple
python scripts\reference.py --prompt "你好" --out ref.json
```

已经用 `gguf_dump.py` 实测过这个模型,确认的事实:

- 310 个张量,权重 0.39 GB,32 条 metadata
- `attn_q.weight` 是 `[2048, 1024]`,`attn_output.weight` 是 `[1024, 2048]`
- **没有 `output.weight`** → tie embedding
- 同一次 Q4_K_M 量化里混了两种 dtype:embedding / `attn_v` / `ffn_down` 是 Q6_K

---

## 几条硬规则(写在前面,省得返工)

1. **权重保持量化,绝不预先反量化**。14B 反量化成 f32 要 56 GB 内存,
   而且每个 token 都多搬 7 倍数据。matmul 里边解边乘。
2. **累加用 f32,存储可以用 f16**。f16 累加几十层之后误差会爆炸。
3. **dims 是逆序的**。`TensorInfo::shape()` 已经翻转,别在别处再翻一次。
4. **Qwen3 有 QK-norm**(`attn_q_norm` / `attn_k_norm`)。漏了不报错,
   只是输出变乱码。
5. **每个里程碑都要有对拍**。LLM 的 bug 不会崩溃,只会让文字变烂,
   没有参考实现比对等于盲写。

---

## 许可

MIT OR Apache-2.0
