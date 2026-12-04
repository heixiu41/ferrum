"""量化块解码的 Python 参考实现 + golden 数据生成器。

用途:
    生成"标准答案",让 Rust 的 `quant::dequantize_row` 有东西可以对拍。
    没有这个,量化 bug 的表现是"模型输出乱码",根本定位不到。

实现严格照抄 llama.cpp 的 ggml-quants.c(只保留 dequantize 部分),
所以这份 Python 和 llama.cpp 的行为一致。

用法:
    python scripts/dequant_ref.py --tensor blk.0.attn_q.weight --blocks 2 \
        --out tests/golden/q4k_attn_q.txt
    python scripts/dequant_ref.py --list-types
"""

import argparse
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gguf_dump import parse  # noqa: E402

QK_K = 256


def f16(b, off):
    return struct.unpack_from("<e", b, off)[0]


def dequant_q8_0(data, nblocks):
    """block_q8_0: f16 d; int8 qs[32];  ->  32 个值, w = d * q"""
    out = []
    for i in range(nblocks):
        base = i * 34
        d = f16(data, base)
        qs = struct.unpack_from("<32b", data, base + 2)
        out.extend(d * q for q in qs)
    return out


def get_scale_min_k4(j, scales):
    """6-bit scale/min 解包 —— 这段是最反直觉的,和 ggml 完全一致。"""
    if j < 4:
        d = scales[j] & 63
        m = scales[j + 4] & 63
    else:
        d = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
        m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return d, m


def dequant_q4_k(data, nblocks):
    """block_q4_K: f16 d; f16 dmin; u8 scales[12]; u8 qs[128]"""
    out = []
    for i in range(nblocks):
        base = i * 144
        d = f16(data, base)
        dmin = f16(data, base + 2)
        scales = data[base + 4 : base + 16]
        qs = data[base + 16 : base + 144]

        is_ = 0
        for _j in range(0, QK_K, 64):
            sc1, m1 = get_scale_min_k4(is_ + 0, scales)
            sc2, m2 = get_scale_min_k4(is_ + 1, scales)
            d1, min1 = d * sc1, dmin * m1
            d2, min2 = d * sc2, dmin * m2
            q = qs[(is_ // 2) * 32 : (is_ // 2) * 32 + 32]
            for l in range(32):
                out.append(d1 * (q[l] & 0xF) - min1)
            for l in range(32):
                out.append(d2 * (q[l] >> 4) - min2)
            is_ += 2
    return out


def dequant_q6_k(data, nblocks):
    """block_q6_K: u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d

    注意:必须按**下标**写入,不能 append。ggml 的写入顺序是 y[l], y[l+32],
    y[l+64], y[l+96],在 l 上循环 —— 直接 append 会变成交错顺序。
    """
    out = [0.0] * (nblocks * QK_K)
    for i in range(nblocks):
        base = i * 210
        ql = data[base : base + 128]
        qh = data[base + 128 : base + 192]
        sc = struct.unpack_from("<16b", data, base + 192)
        d = f16(data, base + 208)

        for n in range(0, QK_K, 128):
            buf = base_ = i * QK_K + n
            for l in range(32):
                is_ = l // 16
                q1 = ((ql[l + 0] & 0xF) | ((qh[l] >> 0 & 3) << 4)) - 32
                q2 = ((ql[l + 32] & 0xF) | ((qh[l] >> 2 & 3) << 4)) - 32
                q3 = ((ql[l + 0] >> 4) | ((qh[l] >> 4 & 3) << 4)) - 32
                q4 = ((ql[l + 32] >> 4) | ((qh[l] >> 6 & 3) << 4)) - 32
                out[base_ + l + 0] = d * sc[is_ + 0] * q1
                out[base_ + l + 32] = d * sc[is_ + 2] * q2
                out[base_ + l + 64] = d * sc[is_ + 4] * q3
                out[base_ + l + 96] = d * sc[is_ + 6] * q4
            ql = ql[64:]
            qh = qh[32:]
            sc = sc[8:]
    return out


DECODERS = {
    "Q8_0": (34, dequant_q8_0),
    "Q4_K": (144, dequant_q4_k),
    "Q6_K": (210, dequant_q6_k),
}


def tensor_data(path, name):
    g = parse(path)
    info = next(t for t in g["tensors"] if t["name"] == name)
    with open(path, "rb") as f:
        f.seek(g["data_offset"] + info["offset"])
        raw = f.read(info["nbytes"])
    return info, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B-Q4_K_M.gguf")
    ap.add_argument("--tensor", help="张量名,例如 blk.0.attn_q.weight")
    ap.add_argument("--blocks", type=int, default=2, help="解多少个块")
    ap.add_argument("--out", help="输出文件(每行一个 float,首行是注释)")
    ap.add_argument("--list-types", action="store_true")
    args = ap.parse_args()

    if args.list_types:
        g = parse(args.model)
        seen = {}
        for t in g["tensors"]:
            seen.setdefault(t["type_name"], []).append(t["name"])
        for ty, names in seen.items():
            print(f"{ty:<6} {len(names):>4} 个,例如 {names[0]}")
        return 0

    if not args.tensor:
        ap.error("需要 --tensor 或 --list-types")

    info, raw = tensor_data(args.model, args.tensor)
    ty = info["type_name"]
    if ty not in DECODERS:
        print(f"不支持的量化类型 {ty}", file=sys.stderr)
        return 1

    block_bytes, fn = DECODERS[ty]
    need = args.blocks * block_bytes
    if len(raw) < need:
        print(f"张量只有 {len(raw)} 字节,不够 {args.blocks} 块", file=sys.stderr)
        return 1

    values = fn(raw[:need], args.blocks)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(f"# tensor={args.tensor} dtype={ty} n={len(values)}\n")
            for v in values:
                f.write(f"{v!r}\n")
        print(f"wrote {args.out}: {ty} x {len(values)} 个值")
    else:
        print(f"{ty}: {values[:8]} ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
