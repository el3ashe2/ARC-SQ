"""Measure Shannon entropy of the 16-bit ARC code streams inside a .arc file.

Usage:
  python entropy_measure.py --arc qwen1.5-moe-v4.arc [--out entropy.json]

Handles both plain payloads and Zstd-compressed payloads (`--zstd`), and only
counts the code streams of the layers listed in the header (skipping padding).
"""
import argparse
import bisect
import json
import struct

import numpy as np


def measure(path, out_path=None):
    f = open(path, "rb")
    magic = f.read(8)
    if magic != b"ARCFMT01":
        raise SystemExit(f"not an .arc file: {path}")
    (hl,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(hl).decode("utf-8"))
    payload_start = f.tell()
    zstd_size = int(header.get("zstd_size", 0))
    raw_total = int(header.get("raw_stream_total", 0))

    ranges = sorted(
        (int(l["stream_off"]), int(l["stream_off"]) + int(l["stream_size"]))
        for l in header["layers"]
    )
    starts = [r[0] for r in ranges]
    ends = [r[1] for r in ranges]
    total_bytes = sum(e - s for s, e in ranges)

    hist = np.zeros(65536, dtype=np.int64)
    total_codes = 0
    CHUNK = 64 * 1024 * 1024

    def process(buf, base):
        nonlocal total_codes, hist
        lo, hi = base, base + len(buf)
        i = bisect.bisect_right(ends, lo)
        while i < len(ranges) and starts[i] < hi:
            s, e = ranges[i]
            a = max(s, lo) - base
            b = min(e, hi) - base
            sub = np.frombuffer(buf, dtype=np.uint8, count=b - a, offset=a)
            if (s + a) % 2 == 1:
                sub = sub[1:]
            if sub.size % 2 == 1:
                sub = sub[:-1]
            if sub.size:
                codes = sub.view(np.uint16)
                hist += np.bincount(codes.astype(np.int64), minlength=65536)
                total_codes += codes.size
            i += 1

    if zstd_size > 0:
        import zstandard as zstd
        f.seek(payload_start)
        with zstd.ZstdDecompressor().stream_reader(f, read_size=CHUNK) as reader:
            base = 0
            while True:
                if raw_total and base >= raw_total:
                    break
                want = CHUNK if not raw_total else min(CHUNK, raw_total - base)
                try:
                    buf = reader.read(want)
                except Exception:
                    break  # trailing non-zstd payload after the frame
                if not buf:
                    break
                process(buf, base)
                base += len(buf)
    else:
        f.seek(payload_start)
        base = 0
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            process(buf, base)
            base += len(buf)
    f.close()

    probs = hist / max(total_codes, 1)
    mask = probs > 0
    H = float(-np.sum(probs[mask] * np.log2(probs[mask])))
    res = {
        "file": path,
        "total_codes": int(total_codes),
        "num_layers": len(header["layers"]),
        "code_bits": 16,
        "weights_per_code": 3.0,
        "entropy_bits_per_code": H,
        "entropy_bits_per_weight": H / 3.0,
        "current_size_bits_per_code": 16.0,
        "current_size_bits_per_weight": 16.0 / 3.0,
        "coding_efficiency_pct": H / 16.0 * 100.0,
        "savings_pct": (1.0 - H / 16.0) * 100.0,
        "num_nonzero_codes": int(np.count_nonzero(hist)),
        "top_code": int(np.argmax(hist)),
        "min_prob": float(probs[mask].min()),
        "max_prob": float(probs[mask].max()),
        "stream_bytes": int(total_bytes),
        "zstd": bool(zstd_size > 0),
    }
    if out_path:
        json.dump(res, open(out_path, "w"), indent=2)
    return res


def main():
    ap = argparse.ArgumentParser(description="Shannon entropy of ARC code streams")
    ap.add_argument("--arc", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    r = measure(args.arc, args.out)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
