"""M4 对拍用的参考实现:用 transformers 跑同一个模型,导出 logits 和中间层。

为什么必须做这件事:
    LLM 推理的 bug 不会崩溃、不会报错,只会让输出变成一团乱码。
    没有参考实现,你无法判断是 RoPE 写错了、QK-norm 漏了、还是维度转置了。
    有了这份 logits,"第一个 token 的 top-1 是否一致" 就能定位 90% 的 bug。

安装(约 3-4 GB,C 盘剩 20 GB 请留意):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers safetensors -i https://pypi.tuna.tsinghua.edu.cn/simple

用法:
    python scripts/reference.py --prompt "你好" --out ref.json
    python scripts/reference.py --prompt "你好" --out ref.json --dump-layers

产物 ref.json:
    {
      "prompt": "...",
      "input_ids": [...],
      "logits": [...],          # 151936 个 float,最后一个位置的 logits
      "top10": [[id, logit], ...],
      "layers": [[...], ...]    # 可选:每层 hidden state 的最后位置
    }

然后在 Rust 侧打印同样内容,做逐元素比对:
    max(|Δlogits|) 应该 < 1e-3(top-1 必须完全一致)
"""

import argparse
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--prompt", default="你好")
    p.add_argument("--out", default="ref.json")
    p.add_argument("--dump-layers", action="store_true",
                   help="导出每层 hidden state(定位 bug 用,文件会大很多)")
    args = p.parse_args()

    print(f"[1/4] loading tokenizer: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print("[2/4] tokenizing")
    ids = tok(args.prompt, return_tensors="pt").input_ids
    print("      input_ids =", ids[0].tolist())

    print("[3/4] loading model (fp32 on CPU, 0.6B 约 2.4 GB 内存)")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float32,      # 注意: transformers>=4.56 用 dtype,老版本用 torch_dtype
        device_map="cpu",
        trust_remote_code=True,
    )
    model.eval()

    print("[4/4] forward")
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=args.dump_layers, use_cache=False)

    logits = out.logits[0, -1, :]          # 最后一个位置
    top = torch.topk(logits, 10)

    result = {
        "prompt": args.prompt,
        "input_ids": ids[0].tolist(),
        "logits": [round(float(v), 6) for v in logits.tolist()],
        "top10": [
            [int(i), round(float(v), 6)]
            for i, v in zip(top.indices.tolist(), top.values.tolist())
        ],
    }

    if args.dump_layers:
        # hidden_states[0] 是 embedding 输出,之后每层一个
        result["layers"] = [
            [round(float(v), 6) for v in h[0, -1, :].tolist()]
            for h in out.hidden_states
        ]
        print(f"      dumped {len(out.hidden_states)} hidden states")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)

    print(f"\nwrote {args.out}")
    print("top-10 next tokens:")
    for tid, val in result["top10"]:
        token = tok.decode([tid])
        print(f"  {tid:>7}  {val:>10.4f}  {token!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
