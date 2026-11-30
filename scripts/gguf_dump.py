"""独立的 GGUF 解析器 —— 只用标准库,不依赖 gguf / llama.cpp。

用途:
  1. 验证 docs/GGUF.md 里的格式说明对不对
  2. 你的 Rust `GgufFile::open` 写完后,用它做对拍:
     同一份文件,Python 和 Rust 打印的 metadata / 张量形状必须逐条一致

用法:
    python scripts/gguf_dump.py models/Qwen3-0.6B-Q4_K_M.gguf
    python scripts/gguf_dump.py model.gguf --tensors          # 列出全部张量
    python scripts/gguf_dump.py model.gguf --json out.json    # 机器可读
"""

import argparse
import json
import struct
import sys

GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    30: ("BF16", 1, 2),
}

# metadata value type -> struct fmt (None = variable length)
VALUE_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 8: None, 9: None, 10: "<Q", 11: "<q", 12: "<d",
}


class Reader:
    def __init__(self, fh):
        self.fh = fh

    def read(self, n):
        b = self.fh.read(n)
        if len(b) != n:
            raise EOFError(f"unexpected EOF: wanted {n}, got {len(b)}")
        return b

    def scalar(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.scalar("<Q")
        return self.read(n).decode("utf-8", errors="replace")

    def value(self, vtype):
        if vtype == 9:  # array
            etype = self.scalar("<I")
            count = self.scalar("<Q")
            if count > 50_000_000:
                raise ValueError(f"absurd array length {count}")
            return [self.value(etype) for _ in range(count)]
        if vtype == 8:
            return self.string()
        fmt = VALUE_FMT.get(vtype)
        if fmt is None:
            raise ValueError(f"unknown value type {vtype}")
        return self.scalar(fmt)


def parse(path):
    with open(path, "rb") as fh:
        r = Reader(fh)

        magic = r.read(4)
        if magic != b"GGUF":
            raise ValueError(f"bad magic {magic!r}")
        version = r.scalar("<I")
        if version < 2:
            raise ValueError(f"unsupported version {version} (only v2/v3)")
        n_tensors = r.scalar("<Q")
        n_kv = r.scalar("<Q")

        meta = {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.scalar("<I")
            meta[key] = r.value(vtype)

        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.scalar("<I")
            dims = [r.scalar("<Q") for _ in range(n_dims)]
            ttype = r.scalar("<I")
            offset = r.scalar("<Q")
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})

        align = meta.get("general.alignment", 32)
        pos = fh.tell()
        data_offset = (pos + align - 1) // align * align

        total = 0
        for t in tensors:
            name, blk, size = GGML_TYPES.get(t["type"], (f"UNKNOWN({t['type']})", 1, 1))
            n = 1
            for d in t["dims"]:
                n *= d
            t["type_name"] = name
            t["nbytes"] = n // blk * size if blk else 0
            t["shape"] = list(reversed(t["dims"]))  # PyTorch 习惯
            total += t["nbytes"]

        return {
            "version": version,
            "n_tensors": n_tensors,
            "n_kv": n_kv,
            "alignment": align,
            "data_offset": data_offset,
            "file_size": fh.tell() if False else None,
            "total_weight_bytes": total,
            "metadata": meta,
            "tensors": tensors,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--tensors", action="store_true", help="list every tensor")
    ap.add_argument("--json", help="write full result as json")
    args = ap.parse_args()

    g = parse(args.path)

    print(f"GGUF version : {g['version']}")
    print(f"alignment    : {g['alignment']}")
    print(f"data offset  : {g['data_offset']}")
    print(f"metadata k/v : {g['n_kv']}")
    print(f"tensors      : {g['n_tensors']}")
    print(f"weights      : {g['total_weight_bytes'] / 1e9:.2f} GB")

    print("\n--- metadata ---")
    for k in sorted(g["metadata"]):
        v = g["metadata"][k]
        if isinstance(v, list) and len(v) > 8:
            print(f"{k} = <{len(v)} items>")
        elif isinstance(v, str) and len(v) > 100:
            print(f"{k} = <{len(v)} chars>")
        else:
            print(f"{k} = {v!r}")

    print("\n--- tensors (first 40) ---")
    shown = g["tensors"] if args.tensors else g["tensors"][:40]
    print(f"{'name':<34} {'type':<6} {'shape':<24} {'MB':>8}")
    for t in shown:
        mb = t["nbytes"] / 1e6
        print(f"{t['name']:<34} {t['type_name']:<6} {str(t['shape']):<24} {mb:>8.1f}")
    if not args.tensors and len(g["tensors"]) > 40:
        print(f"... ({len(g['tensors']) - 40} more, use --tensors)")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(g, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    sys.exit(main())
