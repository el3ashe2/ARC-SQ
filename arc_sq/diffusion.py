"""ARC v4-Vision: تطبيق ضغط ARC v4 (5+5+6) على طبقات nn.Linear في SDXL-Turbo.

الخطوات:
  1) تحميل pipeline SDXL-Turbo على CPU (VAE + Text Encoders تبقى fp16).
  2) ضغط كل nn.Linear في UNet بـ ARC v4 (r_bits=6, codes16).
  3) نقل المكونات إلى GPU (fp16) مع enable_attention_slicing + empty_cache.
  4) توليد صورة مضغوطة (arc_v4_img.png) بنفس الوصف والبذرة.
  5) حساب Weight Err%, PSNR, SSIM, VRAM مقارنة بـ orig_img.png.
  6) حفظ report_vision_v4.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from . import format as arc_format
from .format import pack_arc_layer
from .torch_gpu import TorchArcLinear, TorchArcFusedOps
from .fast import build_dir_table

PROMPT = "a photo of a cat sitting on a windowsill, sunlight, high quality"
SEED = 42
STEPS = 4


def mib(b):
    return b / (1 << 20)


def vram_mib(device):
    if device.type != "cuda":
        return 0.0
    try:
        free_m, total_m = torch.cuda.mem_get_info(device)
        return (total_m - free_m) / (1 << 20)
    except Exception:
        return 0.0


def psnr(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def ssim_simple(a, b):
    from scipy.ndimage import gaussian_filter
    a = a.mean(axis=2).astype(np.float64)
    b = b.mean(axis=2).astype(np.float64)
    K1, K2 = 0.01, 0.03
    L = 255.0
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2
    mu_a = gaussian_filter(a, 1.5)
    mu_b = gaussian_filter(b, 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sigma_a2 = gaussian_filter(a * a, 1.5) - mu_a2
    sigma_b2 = gaussian_filter(b * b, 1.5) - mu_b2
    sigma_ab = gaussian_filter(a * b, 1.5) - mu_ab
    num = (2 * mu_ab + C1) * (2 * sigma_ab + C2)
    den = (mu_a2 + mu_b2 + C1) * (sigma_a2 + sigma_b2 + C2)
    return float(np.mean(num / (den + 1e-12)))


def replace_unet_linears(unet, ops, r_bits=6):
    sq_err = 0.0
    sq_orig = 0.0
    n_layers = 0
    from .torch_gpu import TorchArcUnpacker as _TorchUnpacker
    _cpu_unpacker = _TorchUnpacker(arc_format.DIR_TABLE, device="cpu")
    if hasattr(ops, "unpacker"):
        ops.unpacker.r_bits = int(r_bits)
        if hasattr(ops.unpacker, "inv_r"):
            ops.unpacker.inv_r = 1.0 / float((1 << int(r_bits)) - 1)
    to_replace = []
    for name, mod in unet.named_modules():
        if isinstance(mod, nn.Linear) and mod.weight is not None:
            to_replace.append((name, mod))

    for name, mod in to_replace:
        w = mod.weight.detach().cpu().numpy()
        packed = pack_arc_layer(w.astype(np.float32), codes16=True, r_bits=r_bits)
        out_dim, in_dim = mod.out_features, mod.in_features
        has_bias = mod.bias is not None

        new_mod = TorchArcLinear(out_dim, in_dim, bias=has_bias, ops=ops, dtype=torch.float16)
        stream_np = np.zeros(packed["stream"].size + 128, dtype=np.uint8)
        stream_np[:packed["stream"].size] = packed["stream"]
        stream_t = torch.from_numpy(stream_np).to(ops.device if hasattr(ops, "device") else torch.device("cpu"))
        rmax_t = torch.from_numpy(np.ascontiguousarray(packed["r_max"], dtype=np.float32)).to(stream_t.device)
        new_mod.code_bits = int(packed["code_bits"])
        new_mod.r_bits = int(r_bits)
        new_mod.set_compressed(stream_t, rmax_t)
        if has_bias:
            new_mod.bias = torch.nn.Parameter(mod.bias.detach().to(torch.float16).clone())

        w_rec = _cpu_unpacker.unpack_f16_dev({
            "stream": stream_t[:packed["stream"].size].cpu(),
            "r_max": rmax_t.cpu(),
            "shape": packed["shape"],
            "nv": packed["nv"],
            "n": packed["n"],
            "code_bits": packed["code_bits"],
            "r_bits": r_bits,
        })
        w_orig_t = torch.from_numpy(w).to(torch.float16)
        sq_err += float(((w_orig_t.float() - w_rec.float().cpu()) ** 2).sum().item())
        sq_orig += float((w_orig_t.float() ** 2).sum().item())

        if "." in name:
            parent_name, attr = name.rsplit(".", 1)
            parent = unet.get_submodule(parent_name)
        else:
            parent = unet
            attr = name
        setattr(parent, attr, new_mod)
        n_layers += 1

    weight_err_pct = float(np.sqrt(sq_err / sq_orig) * 100.0) if sq_orig > 0 else 0.0
    return unet, weight_err_pct, n_layers


def move_unet_to_gpu(unet, gpu_ops):
    for m in unet.modules():
        if isinstance(m, TorchArcLinear):
            m.ops = gpu_ops
            if m.stream is not None:
                m.stream = m.stream.to("cuda")
            if m.r_max is not None:
                m.r_max = m.r_max.to("cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stabilityai/sdxl-turbo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--report", default="report_vision_v4.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from diffusers import AutoPipelineForText2Image
    print("Loading SDXL-Turbo pipeline on CPU...", flush=True)
    t0 = time.perf_counter()
    pipe = AutoPipelineForText2Image.from_pretrained(
        args.model, torch_dtype=torch.float16, variant="fp16"
    )
    load_s = time.perf_counter() - t0
    print(f"loaded in {load_s:.1f}s", flush=True)

    # --- compress UNet on CPU ---
    print("\n=== Compressing UNet Linear layers (ARC v4) on CPU ===", flush=True)
    ops_cpu = TorchArcFusedOps(arc_format.DIR_TABLE, device="cpu", scratch_elems=0)
    t0 = time.perf_counter()
    unet_comp, weight_err_pct, n_layers = replace_unet_linears(pipe.unet, ops_cpu, r_bits=6)
    comp_time = time.perf_counter() - t0
    print(f"compressed {n_layers} Linear layers in {comp_time:.1f}s | Weight Err% = {weight_err_pct:.2f}%", flush=True)
    pipe.unet = unet_comp

    # --- move components to GPU one at a time ---
    print("\n=== Moving components to GPU ===", flush=True)
    import time as _t
    for _cname in ("vae", "text_encoder", "unet"):
        for _try in range(5):
            try:
                getattr(pipe, _cname).to(device)
                break
            except Exception as _e:
                print(f"retry {_try+1} for {_cname}: {_e}", flush=True)
                _t.sleep(2)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    # text_encoder_2 stays on CPU; wrap forward to move output to GPU
    _orig_forward = pipe.text_encoder_2.forward
    def _wrapped_forward(*a, **kw):
        out = _orig_forward(*a, **kw)
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            out.last_hidden_state = out.last_hidden_state.to(device)
        if hasattr(out, "hidden_states") and out.hidden_states is not None:
            out.hidden_states = tuple(h.to(device) for h in out.hidden_states)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            out.pooler_output = out.pooler_output.to(device)
        return out
    pipe.text_encoder_2.forward = _wrapped_forward

    # swap ops/streams to GPU
    gpu_ops = TorchArcFusedOps(arc_format.DIR_TABLE, device="cuda", scratch_elems=0)
    if hasattr(gpu_ops, "unpacker"):
        gpu_ops.unpacker.r_bits = 6
        if hasattr(gpu_ops.unpacker, "inv_r"):
            gpu_ops.unpacker.inv_r = 1.0 / float((1 << 6) - 1)
    move_unet_to_gpu(pipe.unet, gpu_ops)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pipe.enable_attention_slicing()
    print("attention slicing enabled", flush=True)

    # --- generate compressed image ---
    print("\n=== Generating compressed image ===", flush=True)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = pipe(prompt=args.prompt, num_inference_steps=args.steps,
                   guidance_scale=0.0, generator=gen)
    comp_img_time = time.perf_counter() - t0
    comp_img = out.images[0]
    comp_img.save(out_dir / "arc_v4_img.png")
    print(f"compressed image generated in {comp_img_time:.2f}s", flush=True)
    vram_comp = vram_mib(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- metrics vs orig_img.png on disk ---
    orig_path = out_dir / "orig_img.png"
    orig_img = Image.open(orig_path)
    orig_arr = np.array(orig_img)
    comp_arr = np.array(comp_img)
    if orig_arr.shape != comp_arr.shape:
        comp_arr = np.array(comp_img.resize(orig_img.size))
    p = psnr(orig_arr, comp_arr)
    s = ssim_simple(orig_arr, comp_arr)
    print(f"PSNR = {p:.2f} dB | SSIM = {s:.4f}", flush=True)

    res = {
        "model": args.model,
        "prompt": args.prompt,
        "seed": args.seed,
        "steps": args.steps,
        "weight_err_pct": weight_err_pct,
        "n_compressed_layers": n_layers,
        "psnr_db": p,
        "ssim": s,
        "comp_gen_time_s": comp_img_time,
        "compress_time_s": comp_time,
        "vram_comp_mib": vram_comp,
        "load_time_s": load_s,
    }
    Path(args.report).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report: {args.report}")


if __name__ == "__main__":
    main()
