
import json, struct, numpy as np, time

path = "/home/pc/arc_test/qwen1.5-moe-v4.arc"
f = open(path, "rb")
magic = f.read(8)
hl = struct.unpack("<Q", f.read(8))[0]
header = json.loads(f.read(hl).decode("utf-8"))
payload_start = f.tell()
comp_bytes = header["compressed_bytes"]

hist = np.zeros(65536, dtype=np.int64)
total_codes = 0

t0 = time.time()
for i, layer in enumerate(header["layers"]):
    s_off = layer["stream_off"]
    s_size = layer["stream_size"]
    f.seek(payload_start + s_off)
    raw = f.read(s_size)
    arr = np.frombuffer(raw, dtype=np.uint8)
    codes = arr.view(np.uint16) if arr.size % 2 == 0 else arr[:arr.size//2*2].view(np.uint16)
    bc = np.bincount(codes.astype(np.int64), minlength=65536)
    hist += bc
    total_codes += len(codes)
    if (i+1) % 20 == 0:
        print(f"processed {i+1}/{len(header['layers'])} layers, {total_codes} codes, {time.time()-t0:.1f}s", flush=True)

f.close()
print(f"Total codes: {total_codes}")

probs = hist / total_codes
mask = probs > 0
entropy_per_code = -np.sum(probs[mask] * np.log2(probs[mask]))
weights_per_code = 3.0
entropy_per_weight = entropy_per_code / weights_per_code
savings_pct = (1.0 - (entropy_per_code / 16.0)) * 100

result = {
    "total_codes": int(total_codes),
    "num_layers": len(header["layers"]),
    "code_bits": 16,
    "weights_per_code": weights_per_code,
    "entropy_bits_per_code": float(entropy_per_code),
    "entropy_bits_per_weight": float(entropy_per_weight),
    "current_size_bits_per_code": 16.0,
    "current_size_bits_per_weight": 16.0/3.0,
    "savings_pct": float(savings_pct),
    "num_nonzero_codes": int(np.count_nonzero(hist)),
    "max_code": int(np.argmax(hist)),
    "min_prob": float(probs[mask].min()) if mask.any() else 0,
    "max_prob": float(probs[mask].max()) if mask.any() else 0,
}

import json as j
with open("/home/pc/arc_test/entropy_moe_v4.json", "w") as out:
    j.dump(result, out, indent=2)

print(f"\n=== Shannon Entropy Results ===")
print(f"الحجم المحجوز حالياً   : 16.00 بت/متجه ({16.0/3:.2f} بت/وزن)")
print(f"حد شانون الفعلي (H)  : {entropy_per_code:.2f} بت/متجه ({entropy_per_weight:.2f} بت/وزن)")
print(f"المساحة القابلة للعصر: {savings_pct:.1f}% (بدون فقدان أي دقة!)")
print(f"عدد الأكواد غير صفرية: {np.count_nonzero(hist)} / 65536")
print(f"Results saved to /home/pc/arc_test/entropy_moe_v4.json")
