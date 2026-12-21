"""صيغة .arc لحفظ وتحميل نموذج مضغوط بـ arc_t5r5 (ملف واحد).

بنية الملف:
  [8 بايت]  السحر "ARCFMT01"
  [8 بايت]  طول الترويسة (uint64 little-endian)
  [ترويسة]  JSON: إعدادات النموذج + بيانات كل طبقة + مواقع البيانات داخل الحمولة
  [حمولة]   بايتات متسلسلة: تيارات arc المحشوة لكل طبقة، r_max، الأوزان غير المضغوطة
            (embed_tokens، biases، norms) بصيغة fp16، ثم ملفات الـtokenizer.

الاستخدام:
  python -m arc_sq.format pack --model Qwen/Qwen2.5-0.5B-Instruct --out qwen2.5-0.5b.arc
  python -m arc_sq.format chat --arc qwen2.5-0.5b.arc
أو من بايثون:
  from arc_sq.format import save_arc, load_arc
  save_arc(model, "m.arc", tokenizer=tokenizer)
  model, tokenizer = load_arc("m.arc")
"""
import argparse
import hashlib
import importlib
import inspect
import json
import mmap
import sys
import os
import re
import shutil
import struct
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PretrainedConfig,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from .fast import build_dir_table, pack_codes15
from .fast_gpu import ArcGpuUnpacker, numba_cuda_ok
from .torch_gpu import (
    ChunkedArcLinear,
    Q8Embedding,
    TorchArcFusedOps,
    TorchArcLinear,
    TorchArcUnpacker,
    make_unpacker,
)
from .triton_gpu import TritonArcUnpacker, triton_ok

from .header import MAGIC
from . import v5 as _v5

FORMAT_VERSION = 1

from .codec import (
    ARC_R_GROUPS,
    COS_CENTERS,
    COS_EDGES,
    DIR_TABLE,
    N_THETA,
    THETA_CENTERS,
    THETA_STEP,
    pack_arc_layer,
)


# =========================================================================
# الحفظ
# =========================================================================

def save_arc(model, path, tokenizer=None, model_id=None, verbose=True, codes16=False, r_bits=6):
    """يضغط أوزان Linear (باستثناء lm_head) بـ arc_t5r5 ويحفظ ملف .arc واحد."""
    t_start = time.perf_counter()
    path = Path(path)

    linear_mods = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name
    ]
    compressed_keys = {name + ".weight" for name, _ in linear_mods}
    if not linear_mods:
        raise ValueError("No compressible Linear layers found in model")

    parts = []
    payload_off = 0

    def add_blob(data):
        nonlocal payload_off
        pad = (-payload_off) % 8
        if pad:
            parts.append(b"\x00" * pad)
            payload_off += pad
        off = payload_off
        parts.append(data)
        payload_off += len(data)
        return off, len(data)

    layers = []
    t_pack = time.perf_counter()
    for i, (name, mod) in enumerate(linear_mods):
        w = mod.weight.detach().to(device="cpu", dtype=torch.float32).numpy()
        p = pack_arc_layer(w, codes16=codes16, r_bits=r_bits)
        stream = np.ascontiguousarray(p["stream"], dtype=np.uint8)
        # 128 بايت أصفار في النهاية للقراءة الآمنة من نواة CUDA
        stream_padded = np.zeros(stream.size + 128, dtype=np.uint8)
        stream_padded[: stream.size] = stream
        r_max32 = np.ascontiguousarray(p["r_max"], dtype=np.float32)

        s_off, s_size = add_blob(stream_padded.tobytes())
        r_off, r_size = add_blob(r_max32.tobytes())
        layers.append(
            {
                "name": name,
                "shape": list(p["shape"]),
                "nv": p["nv"],
                "n": p["n"],
                "pad": p["pad"],
                "stream_off": s_off,
                "stream_size": s_size,
                "rmax_off": r_off,
                "rmax_size": r_size,
                "code_bits": p["code_bits"],
                "r_bits": int(r_bits),
            }
        )
        if verbose and ((i + 1) % 24 == 0 or i + 1 == len(linear_mods)):
            print(
                f"  packed {i + 1}/{len(linear_mods)} layers "
                f"({time.perf_counter() - t_pack:.1f}s, {payload_off / (1 << 20):.1f} MiB)",
                flush=True,
            )
    t_pack = time.perf_counter() - t_pack
    compressed_bytes = payload_off

    # الأوزان غير المضغوطة (embed_tokens/bias/norms/...) بدقة fp16
    state = model.state_dict()
    nonlinear = {}
    seen_ptrs = set()
    for key, tensor in state.items():
        if key in compressed_keys:
            continue
        t = tensor.detach()
        ptr = t.data_ptr()
        if ptr in seen_ptrs:  # تخطي الأوزان المربوطة المكررة (lm_head/embed)
            continue
        seen_ptrs.add(ptr)
        th = t.to(device="cpu", dtype=torch.float16).contiguous()
        off, size = add_blob(th.numpy().tobytes())
        nonlinear[key] = {
            "shape": list(th.shape),
            "dtype": "float16",
            "off": off,
            "size": size,
        }

    # المخزنات غير الدائمة (مثل rotary_emb.inv_freq) ليست في state_dict
    for key, buf in model.named_buffers():
        if key in nonlinear:
            continue
        b = buf.detach().to(device="cpu").contiguous()
        dt_name = str(b.dtype).replace("torch.", "")
        off, size = add_blob(b.numpy().tobytes())
        nonlinear[key] = {
            "shape": list(b.shape),
            "dtype": dt_name,
            "off": off,
            "size": size,
        }

    # ملفات الـtokenizer داخل الملف (اختياري)
    tok_manifest = {}
    tok_id = None
    if tokenizer is not None:
        tmpdir = tempfile.mkdtemp(prefix="arc_tok_")
        try:
            tokenizer.save_pretrained(tmpdir)
            for fn in sorted(os.listdir(tmpdir)):
                fp = os.path.join(tmpdir, fn)
                if os.path.isfile(fp):
                    data = Path(fp).read_bytes()
                    off, size = add_blob(data)
                    tok_manifest[fn] = {"off": off, "size": size}
                    if fn == "tokenizer.json":
                        tok_id = hashlib.sha1(data).hexdigest()
        finally:
            for fn in os.listdir(tmpdir):
                try:
                    os.remove(os.path.join(tmpdir, fn))
                except OSError:
                    pass
            os.rmdir(tmpdir)
        if tok_id is None:
            tok_id = hashlib.sha1(
                json.dumps(tok_manifest, sort_keys=True).encode()
            ).hexdigest()

    cfg_dict = model.config.to_dict()
    header = {
        "format": "arc_t5r5",
        "version": FORMAT_VERSION,
        "model_id": model_id or getattr(model.config, "_name_or_path", "") or "",
        "config": cfg_dict,
        "architectures": list(getattr(model.config, "architectures", None) or []),
        "arc_params": {"n_theta": N_THETA, "r_groups": ARC_R_GROUPS, "r_bits": int(r_bits)},
        "layers": layers,
        "nonlinear": nonlinear,
        "tokenizer_files": tok_manifest,
        "tokenizer_id": tok_id,
        "compressed_bytes": compressed_bytes,
        "payload_bytes": payload_off,
    }
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        try:
            header["generation_config"] = gen_cfg.to_dict()
        except Exception:
            pass

    header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for part in parts:
            f.write(part)
    os.replace(tmp_path, path)

    # تسخين/ترجمة نواة CUDA مرة واحدة إن توفرت GPU (لتصبح الترجمة محفوظة للملفات القادمة)
    if torch.cuda.is_available():
        try:
            ArcGpuUnpacker(DIR_TABLE).warmup()
        except Exception:
            pass

    file_size = path.stat().st_size
    stats = {
        "path": str(path),
        "file_bytes": file_size,
        "payload_bytes": payload_off,
        "compressed_bytes": compressed_bytes,
        "n_layers": len(layers),
        "t_pack": t_pack,
        "t_total": time.perf_counter() - t_start,
    }
    if verbose:
        print(
            f"Saved {path} | {file_size / (1 << 20):.2f} MiB total "
            f"({compressed_bytes / (1 << 20):.2f} MiB compressed linear weights) "
            f"in {stats['t_total']:.1f}s",
            flush=True,
        )
    return stats


# =========================================================================
# الحفظ المتدفق من safetensors (بدون تحميل النموذج كامل في RAM)
# =========================================================================

def _reconstruct_buffer_value(model, cfg, key):
    """يعيد بناء مخزن غير دائم (مثل inv_freq) من إعدادات الموديل بدون أوزان."""
    module_path, _, buf_name = key.rpartition(".")
    mod = model.get_submodule(module_path) if module_path else model
    target = getattr(mod, buf_name, None)
    cfg_candidates = []
    if "visual" in module_path and hasattr(cfg, "vision_config"):
        cfg_candidates.append(cfg.vision_config)
    if hasattr(cfg, "text_config"):
        cfg_candidates.append(cfg.text_config)
    cfg_candidates.append(cfg)
    if hasattr(cfg, "vision_config"):
        cfg_candidates.append(cfg.vision_config)

    sig = inspect.signature(type(mod).__init__).parameters
    errs = []
    for c in cfg_candidates:
        kwargs = {}
        ok = True
        for pname, param in sig.items():
            if pname == "self":
                continue
            if pname in ("config", "cfg"):
                kwargs[pname] = c
            elif pname == "device":
                continue
            elif hasattr(mod, pname) and not isinstance(getattr(mod, pname), torch.Tensor):
                kwargs[pname] = getattr(mod, pname)
            elif hasattr(cfg, pname) and not isinstance(getattr(cfg, pname), torch.Tensor):
                kwargs[pname] = getattr(cfg, pname)
            elif param.default is not inspect.Parameter.empty:
                continue
            else:
                ok = False
                break
        if not ok:
            continue
        try:
            inst = type(mod)(**kwargs)
            b = inst.get_buffer(buf_name)
            if target is not None and tuple(b.shape) != tuple(target.shape):
                errs.append(f"shape mismatch {tuple(b.shape)} vs {tuple(target.shape)}")
                continue
            return b.detach().to("cpu").clone()
        except Exception as e:
            errs.append(f"{type(e).__name__}: {e}")
    raise RuntimeError(f"Cannot reconstruct non-persistent buffer {key}: {errs[:2]}")


_ORIGINAL_TORCH_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _reject_quantized_weight(key, t):
    """الأوزان المقروءة من safetensors لازم تكون FP16/BF16/FP32 أصلية.

    نسخ GPTQ/AWQ/GGUF بتفشل أصلاً (المفاتيح qweight/qzeros/... مش موجودة ->
    KeyError، ومفيش safetensors -> FileNotFoundError)، لكن نسخ FP8/bnb بتحتفظ
    بنفس اسم `*.weight` بدقة مختلفة، و .to(float32) عليها بدون weight_scale_inv
    هيدي أوزان غلط بصمت — فبترفض من هنا.
    """
    if os.environ.get("ARC_ALLOW_NON_16BIT") == "1":
        return t
    is_weight = key.endswith(".weight") or ".experts." in key
    if is_weight and t.dtype not in _ORIGINAL_TORCH_DTYPES:
        raise SystemExit(
            f"Refusing {key}: safetensors dtype is {t.dtype}, not FP16/BF16/FP32 — "
            "this is an already-quantized checkpoint (FP8/bnb style). ARC-SQ packs "
            "only the original FP16/BF16 safetensors weights (e.g. Qwen/Qwen3.5-4B)."
        )
    return t


_LOOKUP_TABLE_HINTS = ("ngram_embedding", "lookup_table")


def _is_lookup_table_name(name):
    """جداول lookup ضخمة (مثل PLE/n-gram embeddings في Qwen4) — تُخزَّن في قسم مستقل."""
    low = name.lower()
    return any(h in low for h in _LOOKUP_TABLE_HINTS)


def _lookup_shard_keys(tensor_to_shard, key):
    """مفاتيح الشاردات `...ngram_embedding.shard_S.weight` المرتبة لو الجدول متقسّم في الـcheckpoint."""
    stem = key[:-len(".weight")] if key.endswith(".weight") else key
    prefix = stem + ".shard_"
    out = []
    for k in tensor_to_shard:
        if k.startswith(prefix) and k.endswith(".weight"):
            mid = k[len(prefix):-len(".weight")]
            if mid.isdigit():
                out.append((int(mid), k))
    out.sort()
    return [k for _, k in out]


def save_arc_streaming(model_id, path, tokenizer=None, with_tokenizer=True,
                       local_files_only=False, verbose=True,
                       compress_lm_head=False, quant_embed=False, codes16=False,
                       r_bits=6, compress_experts=True, zstd_compress=False,
                       zstd_level=3, stream_shards=False,
                       v5=False, v5_target_bits=4.5, v5_force_mode=None,
                       v5_low_mode="h4_16", v5_high_mode="h4_19"):
    """يقرأ أوزان النموذج طبقة بطبقة من safetensors ويحزمها في .arc مباشرة.

    compress_lm_head=True: يضغط lm_head أيضاً بـ arc_t5r5 (كطبقة Linear عادية).
    quant_embed=True: يضغط جداول nn.Embedding بصيغة Q8 (per-row) بدل تخزينها fp16.
    stream_shards=True: (للنماذج الضخمة) ينزّل شاردات safetensors من HF عند الحاجة فقط
        ويحذف كل شارد بعد حزمه — الذروة على القرص = شارد واحد + ملف .arc.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    t_start = time.perf_counter()
    path = Path(path)
    model_id_str = str(model_id)
    src = Path(model_id)
    _stream_repo = None
    if not src.is_dir():
        if stream_shards:
            # الإعداد/التوكنيزر فقط؛ الأوزان تُنزَّل شارداً شارداً وقت الحزم
            src = Path(snapshot_download(
                model_id_str, local_files_only=local_files_only,
                allow_patterns=["*.json", "*.py", "*.model", "*.txt", "*.jinja",
                                "tokenizer*", "tokenizer-compat/*"],
            ))
            _stream_repo = model_id_str
        else:
            src = Path(snapshot_download(model_id_str, local_files_only=local_files_only))

    try:
        cfg = AutoConfig.from_pretrained(str(src), local_files_only=True, trust_remote_code=True)
    except TypeError:
        cfg = AutoConfig.from_pretrained(str(src), local_files_only=True)
    if hasattr(cfg, "_name_or_path"):
        cfg._name_or_path = model_id_str
    model_cls = _model_cls_for(cfg, getattr(cfg, "architectures", None))
    with torch.device("meta"):
        model = _instantiate_model(model_cls, cfg, dtype=torch.float16)
    if getattr(cfg, "tie_word_embeddings", False):
        model.tie_weights()

    linear_mods = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and ("lm_head" not in name or compress_lm_head)
    ]
    if not linear_mods:
        raise ValueError("No compressible Linear layers found in model")
    compressed_keys = {name + ".weight" for name, _ in linear_mods}
    all_embed_mods = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, torch.nn.Embedding)]
    lookup_mods = [(name, mod) for name, mod in all_embed_mods if _is_lookup_table_name(name)]
    embed_mods = (
        [(name, mod) for name, mod in all_embed_mods if not _is_lookup_table_name(name)]
        if quant_embed else []
    )
    embed_keys = {name + ".weight" for name, _ in embed_mods}
    lookup_keys = {name + ".weight" for name, _ in lookup_mods}

    # معاملات الخبراء ثلاثية الأبعاد (num_experts, out_features, in_features):
    # تُضغط كل مصفوفة خبير على حدة بـ ARC v4 مع فهرسة (Layer_ID, Expert_ID)
    expert_params = []
    if compress_experts:
        num_experts_cfg = getattr(cfg, "num_experts", None)
        for name, p in model.named_parameters():
            if p.ndim != 3:
                continue
            if (name.endswith("experts.gate_up_proj")
                    or name.endswith("experts.down_proj")
                    or (num_experts_cfg is not None
                        and int(p.shape[0]) == int(num_experts_cfg))):
                expert_params.append((name, p))
    expert_keys = {name for name, _ in expert_params}
    if v5:
        if stream_shards:
            raise SystemExit("--v5 does not support --stream-shards yet; download the checkpoint locally first")
        if expert_params:
            raise SystemExit("--v5 currently supports dense models only (3D expert params found)")
        if v5_force_mode is not None and v5_force_mode not in _v5.ALL_MODES:
            raise SystemExit(f"unknown --v5-mode {v5_force_mode}; choose from {sorted(_v5.ALL_MODES)}")

    # فهرس ملفات safetensors (واحد أو عدة shards) — مع --stream-shards تُنزَّل الشاردات عند الحاجة فقط
    _shards_dir = src / "_arc_shards"
    tensor_to_shard = {}
    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        for k, fn in wm.items():
            tensor_to_shard[k] = fn if _stream_repo is not None else str(src / fn)
    else:
        files = sorted(src.glob("*.safetensors"))
        if not files and _stream_repo is not None:
            snapshot_download(_stream_repo, local_files_only=local_files_only,
                              allow_patterns=["*.safetensors"])
            files = sorted(src.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files in {src}")
        for fn in files:
            with safe_open(str(fn), framework="pt", device="cpu") as f:
                for k in f.keys():
                    tensor_to_shard[k] = str(fn)

    shard_handles = {}
    shard_paths = {}
    _used_remaining = set()
    _shard_pending = {}

    def _resolve_shard(fn):
        p = shard_paths.get(fn)
        if p is not None:
            return p
        if _stream_repo is not None and not Path(fn).is_absolute() and not (src / fn).exists():
            from huggingface_hub import hf_hub_download
            _shards_dir.mkdir(parents=True, exist_ok=True)
            p = str(hf_hub_download(_stream_repo, filename=fn,
                                    local_files_only=local_files_only,
                                    local_dir=str(_shards_dir)))
        else:
            p = fn if Path(fn).exists() else str(src / fn)
        shard_paths[fn] = p
        return p

    def _release_shard_if_done(fn):
        if _stream_repo is None or fn not in _shard_pending or _shard_pending[fn] > 0:
            return
        h = shard_handles.pop(fn, None)
        if h is not None:
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        p = shard_paths.pop(fn, None)
        if p is not None:
            try:
                if Path(p).is_file() and Path(p).parent == _shards_dir:
                    os.remove(p)
            except OSError:
                pass

    def get_source_tensor(key):
        fn = tensor_to_shard.get(key)
        if fn is None:
            return None
        h = shard_handles.get(fn)
        if h is None:
            h = safe_open(_resolve_shard(fn), framework="pt", device="cpu")
            shard_handles[fn] = h
        t = h.get_tensor(key)
        if key in _used_remaining:
            _used_remaining.discard(key)
            _shard_pending[fn] = _shard_pending.get(fn, 1) - 1
            _release_shard_if_done(fn)
        return _reject_quantized_weight(key, t)

    param_keys = set(dict(model.named_parameters()).keys())
    buffer_keys = [k for k, _ in model.named_buffers()]
    canonical_keys = param_keys | set(buffer_keys)

    def get_any_tensor(key):
        t = get_source_tensor(key)
        if t is not None:
            return t
        if key == "lm_head.weight":
            for alt in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                t = get_source_tensor(alt)
                if t is not None:
                    return t
        return _reconstruct_buffer_value(model, cfg, key)

    path.parent.mkdir(parents=True, exist_ok=True)
    payload_path = path.with_suffix(path.suffix + ".payload.tmp")
    fh_p = open(payload_path, "wb")
    payload_off = 0

    def write_blob_bytes(mv):
        nonlocal payload_off
        nbytes = mv.nbytes if isinstance(mv, memoryview) else len(mv)
        pad = (-payload_off) % 8
        if pad:
            fh_p.write(b"\x00" * pad)
            payload_off += pad
        off = payload_off
        fh_p.write(mv)
        payload_off += nbytes
        return off, nbytes

    if _stream_repo is not None:
        _used = set(compressed_keys)
        _used |= {"model.language_model.embed_tokens.weight", "model.embed_tokens.weight"}
        for _pname, _pex in expert_params:
            if _pname in tensor_to_shard:
                _used.add(_pname)
                continue
            _E = int(_pex.shape[0])
            if _pname.endswith("gate_up_proj"):
                _pre = _pname[: -len("gate_up_proj")]
                for _ei in range(_E):
                    _used.add(f"{_pre}{_ei}.gate_proj.weight")
                    _used.add(f"{_pre}{_ei}.up_proj.weight")
            elif _pname.endswith("down_proj"):
                _pre = _pname[: -len("down_proj")]
                for _ei in range(_E):
                    _used.add(f"{_pre}{_ei}.down_proj.weight")
            else:
                _used.add(_pname)
        for _n, _m in embed_mods:
            _k = _n + ".weight"
            if _k in tensor_to_shard:
                _used.add(_k)
        for _n, _m in lookup_mods:
            _k = _n + ".weight"
            if _k in tensor_to_shard:
                _used.add(_k)
            else:
                _used.update(_lookup_shard_keys(tensor_to_shard, _k))
        for _k in model.state_dict().keys():
            if (_k in compressed_keys or _k in embed_keys or _k in lookup_keys
                    or _k in expert_keys):
                continue
            if _k == "lm_head.weight" and getattr(cfg, "tie_word_embeddings", False):
                continue
            if _k in tensor_to_shard:
                _used.add(_k)
        for _k in buffer_keys:
            if _k in tensor_to_shard:
                _used.add(_k)
        _used_remaining = {_k for _k in _used if _k in tensor_to_shard}
        _shard_pending = {}
        for _k in _used_remaining:
            _fn = tensor_to_shard[_k]
            _shard_pending[_fn] = _shard_pending.get(_fn, 0) + 1
        if verbose:
            print(f"  stream-shards: {len(_used_remaining)} tensors across "
                  f"{len(_shard_pending)} shards will be fetched on demand", flush=True)

    expert_entries = {}
    expert_compressed_bytes = 0
    raw_stream_total = 0
    zstd_size = 0
    stats_zstd_s = 0.0

    try:
        layers = []
        v5_stats = {}
        v5_scores = {}
        v5_modes = {}
        v5_avg_bits = 0.0
        if v5:
            # pass 1: analytical sensitivity from the weights only (no calibration data)
            t_sens = time.perf_counter()
            for name, mod in linear_mods:
                src_t = get_source_tensor(name + ".weight")
                if src_t is None and name == "lm_head":
                    for alt in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                        src_t = get_source_tensor(alt)
                        if src_t is not None:
                            break
                if src_t is None:
                    raise KeyError(f"Weight missing from safetensors: {name}.weight")
                w_stat = src_t.detach().to(device="cpu", dtype=torch.float32).numpy()
                v5_stats[name] = _v5.weight_sensitivity(w_stat, name)
                del w_stat, src_t
            v5_scores = _v5.score_layers(v5_stats)
            if v5_force_mode is not None:
                v5_modes = {nm: v5_force_mode for nm in v5_stats}
            else:
                v5_modes = _v5.analytical_mixed_precision(
                    v5_stats, target_bits=float(v5_target_bits),
                    low_mode=v5_low_mode, high_mode=v5_high_mode,
                )
            tot_n = sum(int(s["n"]) for s in v5_stats.values())
            v5_avg_bits = sum(
                _v5.mode_bits_per_weight(v5_modes[nm]) * int(v5_stats[nm]["n"])
                for nm in v5_stats
            ) / max(1, tot_n)
            if verbose:
                counts = {}
                for m in v5_modes.values():
                    counts[m] = counts.get(m, 0) + 1
                print(
                    f"  v5 analytical mixed precision: target {float(v5_target_bits):.3f} | "
                    f"achieved {v5_avg_bits:.3f} bits/w | modes {counts} "
                    f"({time.perf_counter() - t_sens:.1f}s)",
                    flush=True,
                )
        t_pack = time.perf_counter()
        for i, (name, mod) in enumerate(linear_mods):
            out_dim, in_dim = (int(v) for v in mod.weight.shape)
            src_t = get_source_tensor(name + ".weight")
            if src_t is None and name == "lm_head":
                # lm_head مربوط بـ embed_tokens في بعض النماذج (tie_word_embeddings)
                for alt in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                    src_t = get_source_tensor(alt)
                    if src_t is not None:
                        break
            if src_t is None:
                raise KeyError(f"Weight missing from safetensors: {name}.weight")
            w = src_t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            if v5:
                mode = v5_modes[name]
                p = _v5.pack_layer_v5(w, mode)
            else:
                p = pack_arc_layer(w, codes16=codes16, r_bits=r_bits)
            del w, src_t
            stream = np.ascontiguousarray(p["stream"], dtype=np.uint8)
            stream_padded = np.zeros(stream.size + 128, dtype=np.uint8)
            stream_padded[: stream.size] = stream
            s_off, s_size = write_blob_bytes(memoryview(stream_padded).cast("B"))
            if v5:
                hi = np.ascontiguousarray(p.get("hi", np.zeros(0, dtype=np.uint8)), dtype=np.uint8)
                if hi.size:
                    hi_padded = np.zeros(hi.size + 128, dtype=np.uint8)
                    hi_padded[: hi.size] = hi
                    h_off, h_size = write_blob_bytes(memoryview(hi_padded).cast("B"))
                else:
                    h_off, h_size = 0, 0
                rmax16 = np.ascontiguousarray(p["rmax"], dtype=np.float16)
                r_off, r_size = write_blob_bytes(memoryview(rmax16).cast("B"))
                layers.append(
                    {
                        "name": name,
                        "shape": list(p["shape"]),
                        "nv": p["nv"],
                        "n": p["n"],
                        "pad": p["pad"],
                        "v5_mode": mode,
                        "stream_off": s_off,
                        "stream_size": s_size,
                        "hi_off": h_off,
                        "hi_size": h_size,
                        "rmax_off": r_off,
                        "rmax_size": r_size,
                        "code_bits": p["code_bits"],
                        "r_bits": 0,
                        "r_groups": int(p.get("r_groups", _v5.V5_R_GROUPS)),
                        "bits_per_weight": float(p["bits_per_weight"]),
                        "sensitivity": round(float(v5_scores.get(name, 0.0)), 5),
                        "kurtosis": round(float(v5_stats[name]["kurtosis"]), 4),
                        "anisotropy": round(float(v5_stats[name]["anisotropy"]), 4),
                    }
                )
            else:
                r_max32 = np.ascontiguousarray(p["r_max"], dtype=np.float32)
                r_off, r_size = write_blob_bytes(memoryview(r_max32).cast("B"))
                layers.append(
                    {
                        "name": name,
                        "shape": list(p["shape"]),
                        "nv": p["nv"],
                        "n": p["n"],
                        "pad": p["pad"],
                        "stream_off": s_off,
                        "stream_size": s_size,
                        "rmax_off": r_off,
                        "rmax_size": r_size,
                        "code_bits": p["code_bits"],
                        "r_bits": int(r_bits),
                    }
                )
            if verbose and ((i + 1) % 24 == 0 or i + 1 == len(linear_mods)):
                print(
                    f"  packed {i + 1}/{len(linear_mods)} layers "
                    f"({time.perf_counter() - t_pack:.1f}s, {payload_off / (1 << 20):.1f} MiB)",
                    flush=True,
                )
        t_pack = time.perf_counter() - t_pack
        compressed_bytes = payload_off

        # ------------------------------------------------------------
        # ضغط مصفوفات الخبراء (3D) بـ ARC v4 — كل خبير مستقل (Layer_ID, Expert_ID)
        # تيارات الأكواد لكل خبير: stream_off/rmax_off نسبية لبداية منطقة الخبراء
        # ------------------------------------------------------------
        expert_region_start = payload_off
        t_exp = time.perf_counter()
        n_expert_mats = 0
        for pi, (pname, pex) in enumerate(expert_params):
            E, out_dim, in_dim = (int(v) for v in pex.shape)
            m_layer = re.search(r"\.layers\.(\d+)\.", pname)
            layer_id = int(m_layer.group(1)) if m_layer else pi
            if pname.endswith("gate_up_proj"):
                proj = "gate_up"
                prefix = pname[: -len("gate_up_proj")]
            elif pname.endswith("down_proj"):
                proj = "down"
                prefix = pname[: -len("down_proj")]
            else:
                proj = "generic"
                prefix = None
            experts_meta = []
            fused_t = None
            for ei in range(E):
                if proj == "gate_up" and prefix is not None:
                    g = get_source_tensor(f"{prefix}{ei}.gate_proj.weight")
                    u = get_source_tensor(f"{prefix}{ei}.up_proj.weight")
                    if g is not None and u is not None:
                        w = torch.cat([g, u], dim=0).to(device="cpu", dtype=torch.float32).numpy()
                        del g, u
                    else:
                        # نسخ MoE المدمجة (Qwen4…): الخبراء في موتر 3D واحد باسم experts.gate_up_proj
                        if fused_t is None:
                            fused_t = get_source_tensor(pname)
                            if fused_t is None:
                                raise KeyError(f"Expert weight missing: {prefix}{ei}.gate_proj/up_proj and {pname}")
                        w = fused_t[ei].to(device="cpu", dtype=torch.float32).numpy()
                elif proj == "down" and prefix is not None:
                    d = get_source_tensor(f"{prefix}{ei}.down_proj.weight")
                    if d is not None:
                        w = d.to(device="cpu", dtype=torch.float32).numpy()
                        del d
                    else:
                        if fused_t is None:
                            fused_t = get_source_tensor(pname)
                            if fused_t is None:
                                raise KeyError(f"Expert weight missing: {prefix}{ei}.down_proj.weight and {pname}")
                        w = fused_t[ei].to(device="cpu", dtype=torch.float32).numpy()
                else:
                    full = get_source_tensor(pname)
                    if full is None:
                        raise KeyError(f"Expert weight missing: {pname}")
                    w = full[ei].to(device="cpu", dtype=torch.float32).numpy()
                    del full
                pck = pack_arc_layer(w, codes16=codes16, r_bits=r_bits)
                del w
                stream = np.ascontiguousarray(pck["stream"], dtype=np.uint8)
                stream_padded = np.zeros(stream.size + 128, dtype=np.uint8)
                stream_padded[: stream.size] = stream
                s_off_abs, s_size = write_blob_bytes(memoryview(stream_padded).cast("B"))
                r_max32 = np.ascontiguousarray(pck["r_max"], dtype=np.float32)
                r_off_abs, r_size = write_blob_bytes(memoryview(r_max32).cast("B"))
                experts_meta.append(
                    {
                        "expert_id": int(ei),
                        "layer_id": int(layer_id),
                        "proj": proj,
                        "shape": [int(out_dim), int(in_dim)],
                        "nv": int(pck["nv"]),
                        "n": int(pck["n"]),
                        "pad": int(pck["pad"]),
                        "stream_off": int(s_off_abs - expert_region_start),
                        "stream_size": int(s_size),
                        "rmax_off": int(r_off_abs - expert_region_start),
                        "rmax_size": int(r_size),
                        "code_bits": int(pck["code_bits"]),
                        "r_bits": int(r_bits),
                    }
                )
                n_expert_mats += 1
            del fused_t
            expert_entries[pname] = {
                "num_experts": int(E),
                "shape": [int(E), int(out_dim), int(in_dim)],
                "out_dim": int(out_dim),
                "in_dim": int(in_dim),
                "layer_id": int(layer_id),
                "proj": proj,
                "experts": experts_meta,
            }
            if verbose and ((pi + 1) % 2 == 0 or pi + 1 == len(expert_params)):
                print(
                    f"  packed experts {pi + 1}/{len(expert_params)} params "
                    f"({n_expert_mats} matrices, {time.perf_counter() - t_exp:.1f}s, "
                    f"total {payload_off / (1 << 20):.1f} MiB)",
                    flush=True,
                )
        t_expert_pack = time.perf_counter() - t_exp
        expert_compressed_bytes = payload_off - expert_region_start
        raw_stream_total = payload_off

        # الأوزان غير المضغوطة (embed/norm/bias + المخزنات غير الدائمة)
        nonlinear = {}
        buffer_keys_set = set(buffer_keys)
        for key in model.state_dict().keys():
            if key in compressed_keys or key not in canonical_keys:
                continue
            if key in embed_keys:
                continue  # يُخزَّن مضغوطاً Q8 في قسم quant_embed
            if key in expert_keys:
                continue  # مصفوفات الخبراء تُضغط في قسم expert_params
            if key in lookup_keys:
                continue  # جداول lookup تُخزَّن في قسم lookup_tables
            if key == "lm_head.weight" and getattr(cfg, "tie_word_embeddings", False):
                continue  # مربوط بـ embed_tokens ويُستعاد عند التحميل عبر tie_weights
            # MoE fused expert weights: reconstruct from individual expert weights in safetensors
            if "experts.gate_up_proj" in key:
                layer_prefix = key.rsplit(".experts.", 1)[0] + ".experts."
                num_experts = getattr(cfg, "num_experts", None)
                if num_experts is None:
                    num_experts = model.get_submodule(key.rsplit(".", 1)[0]).num_experts
                gate_up = []
                for ei in range(num_experts):
                    g = get_source_tensor(f"{layer_prefix}{ei}.gate_proj.weight")
                    u = get_source_tensor(f"{layer_prefix}{ei}.up_proj.weight")
                    gate_up.append(torch.cat([g, u], dim=0))
                t = torch.stack(gate_up)
            elif "experts.down_proj" in key:
                layer_prefix = key.rsplit(".experts.", 1)[0] + ".experts."
                num_experts = getattr(cfg, "num_experts", None)
                if num_experts is None:
                    num_experts = model.get_submodule(key.rsplit(".", 1)[0]).num_experts
                downs = []
                for ei in range(num_experts):
                    d = get_source_tensor(f"{layer_prefix}{ei}.down_proj.weight")
                    downs.append(d)
                t = torch.stack(downs)
            else:
                try:
                    t = get_any_tensor(key)
                except Exception:
                    continue  # skip derived/computed tensors not present in safetensors
            if key in buffer_keys_set:
                # المخزنات (مثل inv_freq) تبقى بدقتها الأصلية (float32) لتفادي فقدان دقة الزوايا
                tc = t.detach().to(device="cpu").contiguous()
                dt_name = str(tc.dtype).replace("torch.", "")
            else:
                tc = t.detach().to(device="cpu", dtype=torch.float16).contiguous()
                dt_name = "float16"
            arr = tc.numpy()
            off, size = write_blob_bytes(memoryview(arr).cast("B"))
            nonlinear[key] = {
                "shape": list(tc.shape),
                "dtype": dt_name,
                "off": off,
                "size": size,
            }
            del t, tc, arr

        for key in buffer_keys:
            if key in nonlinear:
                continue
            try:
                # يشمل المخزنات غير الدائمة (مثل rotary_emb.inv_freq) عبر إعادة بنائها من الإعدادات
                b = get_any_tensor(key).detach().to(device="cpu").contiguous()
            except Exception as e:
                print(f"  warning: skip buffer {key}: {e}", flush=True)
                continue
            dt_name = str(b.dtype).replace("torch.", "")
            arr = b.numpy()
            off, size = write_blob_bytes(memoryview(arr).cast("B"))
            nonlinear[key] = {
                "shape": list(b.shape),
                "dtype": dt_name,
                "off": off,
                "size": size,
            }
            del b, arr

        # جداول Embedding مضغوطة Q8 (per-row symmetric: int8 + scale fp32 لكل صف)
        quant_embed = {}
        for name, mod in embed_mods:
            key = name + ".weight"
            t = get_any_tensor(key).detach().to(device="cpu")
            num_emb, emb_dim = (int(v) for v in t.shape)
            q = torch.empty((num_emb, emb_dim), dtype=torch.int8)
            scales = torch.empty(num_emb, dtype=torch.float32)
            step = 8192
            for r0 in range(0, num_emb, step):
                r1 = min(r0 + step, num_emb)
                w = t[r0:r1].float()
                sc = w.abs().amax(dim=1).clamp_min(1e-12) / 127.0
                q[r0:r1] = torch.round(w / sc[:, None]).clamp(-127.0, 127.0).to(torch.int8)
                scales[r0:r1] = sc
            q_arr = q.numpy()
            q_off, q_size = write_blob_bytes(memoryview(q_arr).cast("B"))
            s_arr = scales.numpy()
            s_off, s_size = write_blob_bytes(memoryview(s_arr).cast("B"))
            quant_embed[key] = {
                "shape": [num_emb, emb_dim],
                "scheme": "q8_row",
                "q_off": q_off,
                "q_size": q_size,
                "s_off": s_off,
                "s_size": s_size,
            }
            del t, q, scales, q_arr, s_arr

        # جداول lookup ضخمة (PLE/n-gram embeddings): Q8 لكل صف في قسم مستقل
        # (تبقى في رام الجهاز أو mmap على SSD وقت التشغيل، وتُقرأ منها الصفوف المطلوبة فقط)
        lookup_tables = {}
        for name, mod in lookup_mods:
            key = name + ".weight"
            shard_keys = [] if key in tensor_to_shard else _lookup_shard_keys(tensor_to_shard, key)
            if shard_keys:
                sources = shard_keys
            elif key in tensor_to_shard:
                sources = [key]
            else:
                raise KeyError(f"Lookup table weight missing from safetensors: {key}")
            pad = (-payload_off) % 8
            if pad:
                fh_p.write(b"\x00" * pad)
                payload_off += pad
            q_off = payload_off
            total_rows = 0
            dim = 0
            scale_chunks = []
            step = 8192
            for sk in sources:
                t = get_any_tensor(sk)
                if t is None:
                    raise KeyError(f"Lookup shard missing: {sk}")
                rows, d = int(t.shape[0]), int(t.shape[1])
                dim = d
                for r0 in range(0, rows, step):
                    r1 = min(r0 + step, rows)
                    w = t[r0:r1].float()
                    sc = w.abs().amax(dim=1).clamp_min(1e-12) / 127.0
                    q = torch.round(w / sc[:, None]).clamp(-127.0, 127.0).to(torch.int8)
                    qb = q.numpy().tobytes()
                    fh_p.write(qb)
                    payload_off += len(qb)
                    scale_chunks.append(sc.numpy())
                total_rows += rows
                del t
            q_size = payload_off - q_off
            pad = (-payload_off) % 8
            if pad:
                fh_p.write(b"\x00" * pad)
                payload_off += pad
            s_off = payload_off
            scales_np = np.concatenate(scale_chunks) if len(scale_chunks) > 1 else scale_chunks[0]
            sb = np.ascontiguousarray(scales_np, dtype=np.float32).tobytes()
            fh_p.write(sb)
            payload_off += len(sb)
            lookup_tables[key] = {
                "shape": [int(total_rows), int(dim)],
                "scheme": "q8_row",
                "q_off": int(q_off),
                "q_size": int(q_size),
                "s_off": int(s_off),
                "s_size": int(len(sb)),
                "n_shards": int(len(sources)),
            }
            if verbose:
                print(f"  packed lookup table {name}: {total_rows} x {dim} Q8 "
                      f"({q_size / (1 << 30):.2f} GiB q, {len(sb) / (1 << 20):.0f} MiB scales)",
                      flush=True)
            del scale_chunks, scales_np, sb

        # ملفات الـtokenizer
        tok_manifest = {}
        tok_id = None
        if with_tokenizer:
            tok = tokenizer
            if tok is None:
                try:
                    tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True,
                                                        trust_remote_code=True)
                except TypeError:
                    tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
            tmpdir = tempfile.mkdtemp(prefix="arc_tok_")
            try:
                tok.save_pretrained(tmpdir)
                for root, _dirs, _files in os.walk(tmpdir):
                    for fn in sorted(_files):
                        fp = os.path.join(root, fn)
                        rel = os.path.relpath(fp, tmpdir).replace(os.sep, "/")
                        data = Path(fp).read_bytes()
                        off, size = write_blob_bytes(memoryview(data).cast("B"))
                        tok_manifest[rel] = {"off": off, "size": size}
                        if rel == "tokenizer.json":
                            tok_id = hashlib.sha1(data).hexdigest()
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
            if tok_id is None:
                tok_id = hashlib.sha1(json.dumps(tok_manifest, sort_keys=True).encode()).hexdigest()

        cfg_dict = cfg.to_dict()
        header = {
            "format": "arc_t5r5",
            "version": FORMAT_VERSION,
            "model_id": model_id_str,
            "config": cfg_dict,
            "architectures": list(getattr(cfg, "architectures", None) or []),
            "arc_params": {"n_theta": N_THETA, "r_groups": ARC_R_GROUPS, "r_bits": int(r_bits)},
            "layers": layers,
            "nonlinear": nonlinear,
            "quant_embed": quant_embed,
            "lookup_tables": lookup_tables,
            "tokenizer_files": tok_manifest,
            "tokenizer_id": tok_id,
            "compressed_bytes": compressed_bytes,
            "payload_bytes": payload_off,
        }
        if v5:
            header["format"] = _v5.V5_FORMAT
            header["version"] = _v5.V5_VERSION
            header["arc_params"] = {
                "v5": True,
                "r_groups": _v5.V5_R_GROUPS,
                "target_bits": float(v5_target_bits),
                "avg_bits_per_weight": float(v5_avg_bits),
                "low_mode": v5_low_mode,
                "high_mode": v5_high_mode,
                "force_mode": v5_force_mode,
                "modes": {m: sum(1 for x in v5_modes.values() if x == m)
                          for m in sorted(set(v5_modes.values()))},
                "specs": {k: list(v) for k, v in _v5.H4_MODES.items()},
            }
        gen_file = src / "generation_config.json"
        if gen_file.exists():
            try:
                header["generation_config"] = GenerationConfig.from_pretrained(
                    str(src), local_files_only=True
                ).to_dict()
            except Exception:
                pass

        fh_p.close()
        for h in shard_handles.values():
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        shard_handles.clear()

        # ضغط تيارات الأكواد (المنطقة الخام كاملة) بإطار Zstd واحد
        raw_total = int(compressed_bytes) + int(expert_compressed_bytes)
        zstd_size = 0
        frame_path = None
        if zstd_compress and raw_total > 0:
            import zstandard as _zstd
            frame_path = path.with_suffix(path.suffix + ".zst.tmp")
            _tz = time.perf_counter()
            cctx = _zstd.ZstdCompressor(level=int(zstd_level))
            with open(payload_path, "rb") as pf, open(frame_path, "wb") as ff:
                cobj = cctx.compressobj()
                rem = raw_total
                while rem > 0:
                    chunk = pf.read(min(16 * 1024 * 1024, rem))
                    if not chunk:
                        raise IOError("payload truncated while zstd-compressing")
                    rem -= len(chunk)
                    outb = cobj.compress(chunk)
                    if outb:
                        ff.write(outb)
                tailb = cobj.flush()
                if tailb:
                    ff.write(tailb)
            zstd_size = frame_path.stat().st_size
            stats_zstd_s = time.perf_counter() - _tz
        header["zstd"] = bool(zstd_compress and raw_total > 0)
        header["zstd_size"] = int(zstd_size)
        header["zstd_level"] = int(zstd_level) if zstd_compress else 0
        header["compressed_bytes"] = int(compressed_bytes)
        header["expert_compressed_bytes"] = int(expert_compressed_bytes)
        header["raw_stream_total"] = int(raw_total)
        header["expert_params"] = expert_entries
        header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        try:
            with open(tmp_path, "wb") as out_f:
                out_f.write(MAGIC)
                out_f.write(struct.pack("<Q", len(header_bytes)))
                out_f.write(header_bytes)
                if frame_path is not None:
                    with open(frame_path, "rb") as ff:
                        shutil.copyfileobj(ff, out_f, length=16 * 1024 * 1024)
                    with open(payload_path, "rb") as pf:
                        pf.seek(raw_total)
                        shutil.copyfileobj(pf, out_f, length=16 * 1024 * 1024)
                else:
                    with open(payload_path, "rb") as pf:
                        shutil.copyfileobj(pf, out_f, length=16 * 1024 * 1024)
            os.replace(tmp_path, path)
        finally:
            if frame_path is not None:
                try:
                    frame_path.unlink()
                except OSError:
                    pass
    finally:
        try:
            fh_p.close()
        except Exception:
            pass
        for h in shard_handles.values():
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        try:
            payload_path.unlink()
        except OSError:
            pass
        if _stream_repo is not None:
            shutil.rmtree(_shards_dir, ignore_errors=True)

    file_size = path.stat().st_size
    stats = {
        "path": str(path),
        "file_bytes": file_size,
        "payload_bytes": payload_off,
        "compressed_bytes": compressed_bytes,
        "expert_compressed_bytes": int(expert_compressed_bytes),
        "zstd_size": int(zstd_size),
        "n_layers": len(layers),
        "n_expert_params": len(expert_entries),
        "n_lookup_tables": len(lookup_tables),
        "lookup_bytes": int(sum(int(m["q_size"]) + int(m["s_size"]) for m in lookup_tables.values())),
        "t_pack": t_pack,
        "t_expert_pack": float(t_expert_pack) if expert_params else 0.0,
        "t_zstd": float(stats_zstd_s),
        "t_total": time.perf_counter() - t_start,
        "streaming": True,
    }
    if verbose:
        print(
            f"Saved {path} (streaming) | {file_size / (1 << 20):.2f} MiB total "
            f"({compressed_bytes / (1 << 20):.2f} MiB compressed linear weights) "
            f"in {stats['t_total']:.1f}s",
            flush=True,
        )
    return stats


# =========================================================================
# التحميل
# =========================================================================

def _model_cls_for(cfg, architectures=None):
    """يختار صنف النموذج المناسب (نصي أو متعدد الوسائط) من الإعدادات."""
    arch = (architectures or getattr(cfg, "architectures", None) or [None])[0]
    if getattr(cfg, "model_type", None) == "qwen2":
        return Qwen2ForCausalLM
    if arch:
        cls = getattr(transformers, arch, None)
        if cls is not None:
            return cls
    if hasattr(cfg, "vision_config") or hasattr(cfg, "text_config"):
        cls = getattr(transformers, "AutoModelForMultimodalLM", None)
        if cls is not None:
            return cls
    return AutoModelForCausalLM


def _instantiate_model(model_cls, cfg, dtype=torch.float16):
    if hasattr(model_cls, "_from_config"):
        return model_cls._from_config(cfg, dtype=dtype)
    try:
        return model_cls.from_config(cfg, dtype=dtype)
    except TypeError:
        return model_cls.from_config(cfg)


_FLA_FALLBACK_MODULES = (
    "transformers.models.qwen3_5.modeling_qwen3_5",
    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
    "transformers.models.qwen3_next.modeling_qwen3_next",
)
_FLA_FALLBACK_FUNCS = (
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
    "causal_conv1d_fn",
    "causal_conv1d_update",
)


def _cpu_disable_fla_kernels(module_names=None):
    """استبدال مسارات fla التريتونية بالتطبيق المرجعي (PyTorch) عند التشغيل على CPU.

    طبقات الانتباه الخطي (GatedDeltaNet) في Qwen3.5/Qwen3Next تختار تلقائياً دوال
    flash-linear-attention إن كانت مثبتة، حتى مع تنسورات CPU، فتفشل بـ
    ``Pointer argument cannot be accessed from Triton (cpu tensor?)``.
    نعيد ربط الأسماء في وحدة transformers إلى دوال ``torch_function`` الأصلية.
    """
    for modname in (module_names or _FLA_FALLBACK_MODULES):
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        for name in _FLA_FALLBACK_FUNCS:
            fn = getattr(mod, name, None)
            if fn is None:
                continue
            try:
                raw = inspect.getclosurevars(fn).nonlocals.get("torch_function")
            except Exception:
                raw = None
            if raw is not None and raw is not fn:
                setattr(mod, name, raw)


def _model_classes(header):
    cfg_dict = header["config"]
    model_type = cfg_dict.get("model_type")
    arch = (header.get("architectures") or [None])[0]
    if model_type == "qwen2":
        cfg = Qwen2Config.from_dict(dict(cfg_dict))
        model_cls = Qwen2ForCausalLM
    else:
        try:
            cfg = AutoConfig.for_model(**dict(cfg_dict))
        except Exception:
            cfg = PretrainedConfig.from_dict(dict(cfg_dict))
        model_cls = _model_cls_for(cfg, header.get("architectures"))
    return cfg, model_cls


def _read_exact(fh, file_offset, arr):
    """يقرأ bytes من الملف في مصفوفة numpy متصلة (1D uint8)."""
    fh.seek(file_offset)
    mv = memoryview(arr)
    total = mv.nbytes
    off = 0
    while off < total:
        n = fh.readinto(mv[off:])
        if not n:
            raise IOError("Unexpected end of .arc payload")
        off += n


def _stream_region_to_gpu(fh, payload_start, region_start, n_total, gpu_dst, device,
                          chunk=64 * 1024 * 1024):
    """ينقل منطقة من الملف إلى ذاكرة الـGPU بذاكرة مثبتة ومخزنين مؤقتين (قراءة/نقل متداخلان).

    على CPU (device غير cuda) يقرأ مباشرة في الوجهة بدون تثبيت ذاكرة أو أحداث CUDA.
    """
    if n_total <= 0:
        return
    if torch.device(device).type != "cuda":
        dst_np = gpu_dst.view(torch.uint8).numpy().reshape(-1)
        fh.seek(payload_start + region_start)
        got = 0
        while got < n_total:
            n = min(chunk, n_total - got)
            r = fh.readinto(memoryview(dst_np[got:got + n]))
            if not r:
                raise IOError("Unexpected end of .arc payload")
            got += r
        return
    csize = min(chunk, n_total)
    pin = [torch.empty(csize, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    arrs = [p.numpy() for p in pin]
    evs = [torch.cuda.Event() for _ in range(2)]
    cur = torch.cuda.current_stream(device)
    fh.seek(payload_start + region_start)
    off = 0
    idx = 0
    while off < n_total:
        n = min(chunk, n_total - off)
        b = idx & 1
        if idx >= 2:
            evs[b].synchronize()
        mv = memoryview(arrs[b])
        got = 0
        while got < n:
            r = fh.readinto(mv[got:n])
            if not r:
                raise IOError("Unexpected end of .arc payload")
            got += r
        gpu_dst[off:off + n].copy_(pin[b][:n], non_blocking=True)
        evs[b].record(cur)
        off += n
        idx += 1
    for j in range(min(idx, 2)):
        evs[j].synchronize()


def _load_tokenizer(header, fh, payload_start, stats):
    tok_manifest = header.get("tokenizer_files") or {}
    if not tok_manifest:
        return None
    tok_id = header.get("tokenizer_id") or "default"
    tok_dir = Path(tempfile.gettempdir()) / f"arc_tok_{tok_id[:16]}"
    marker = tok_dir / ".complete"
    if not marker.exists():
        tok_dir.mkdir(parents=True, exist_ok=True)
        for fn, meta in tok_manifest.items():
            off, size = meta["off"], meta["size"]
            fh.seek(payload_start + off)
            data = fh.read(size)
            if len(data) != size:
                raise IOError("Unexpected end of .arc tokenizer data")
            dst = tok_dir / fn
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        marker.write_text("ok")
    t0 = time.perf_counter()
    try:
        tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True,
                                            trust_remote_code=True)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    stats["tokenizer_s"] = time.perf_counter() - t0
    return tok


def _load_quant_embed(model, header, fh, payload_start, device):
    """يستبدل وحدات nn.Embedding المضغوطة Q8 بـ Q8Embedding (q int8 + scales fp32 على الجهاز)."""
    qe = header.get("quant_embed") or {}
    if not qe:
        return
    for key, meta in qe.items():
        mod_name = key.rsplit(".", 1)[0]
        parent_name, _, child = mod_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        old = getattr(parent, child)
        num_emb, emb_dim = int(meta["shape"][0]), int(meta["shape"][1])
        qemb = Q8Embedding(num_emb, emb_dim, device=device)
        _pin = torch.device(device).type == "cuda"
        buf = torch.empty(int(meta["q_size"]), dtype=torch.uint8, pin_memory=_pin)
        _read_exact(fh, payload_start + int(meta["q_off"]), buf.numpy())
        qemb.q.copy_(buf.view(torch.int8).view(num_emb, emb_dim))
        sbuf = torch.empty(int(meta["s_size"]), dtype=torch.uint8, pin_memory=_pin)
        _read_exact(fh, payload_start + int(meta["s_off"]), sbuf.numpy())
        qemb.scales.copy_(sbuf.view(torch.float32))
        setattr(parent, child, qemb)
        del old, buf, sbuf


def _payload_bias(payload_start, header):
    """إزاحة بداية الحمولة المنطقية (مع خصم فرق حجم مقدمة zstd إن وجدت)."""
    if header.get("zstd"):
        raw_total = int(header["compressed_bytes"]) + int(header.get("expert_compressed_bytes", 0))
        return payload_start + int(header.get("zstd_size", 0)) - raw_total
    return payload_start


def _scatter_stream_bytes(arr, pos, comp_bytes, device, gpu_comp, cpu_comp):
    """يوزع بايتات تيارات الأكواد: [0, comp_bytes) → GPU، [comp_bytes, ...) → CPU."""
    n = int(arr.size)
    if n == 0:
        return
    t_cpu = torch.from_numpy(arr)
    o = 0
    if pos < comp_bytes:
        take = min(n, comp_bytes - pos)
        gpu_comp[pos:pos + take].copy_(t_cpu[o:o + take])
        o += take
        pos += take
    if o < n and cpu_comp is not None:
        rel = pos - comp_bytes
        take = n - o
        cpu_comp[rel:rel + take].copy_(t_cpu[o:o + take])


def _zstd_streams_to_buffers(fh, payload_start, header, device):
    """يفك إطار zstd متدفقاً: الطبقات الخطية → GPU، مصفوفات الخبراء → RAM."""
    import zstandard as _zstd
    comp_bytes = int(header["compressed_bytes"])
    exp_bytes = int(header.get("expert_compressed_bytes", 0))
    raw_total = comp_bytes + exp_bytes
    zstd_size = int(header["zstd_size"])
    gpu_comp = torch.zeros(comp_bytes + 128, dtype=torch.uint8, device=device)
    cpu_comp = torch.empty(exp_bytes, dtype=torch.uint8) if exp_bytes > 0 else None
    fh.seek(payload_start)
    dctx = _zstd.ZstdDecompressor()
    dobj = dctx.decompressobj()
    remaining = zstd_size
    out_pos = 0
    pending = bytearray()
    CH = 16 * 1024 * 1024

    def flush():
        nonlocal out_pos, pending
        if pending:
            arr = np.frombuffer(pending, dtype=np.uint8)
            _scatter_stream_bytes(arr, out_pos, comp_bytes, device, gpu_comp, cpu_comp)
            out_pos += len(pending)
            pending = bytearray()

    while remaining > 0:
        chunk = fh.read(min(CH, remaining))
        if not chunk:
            raise IOError("Unexpected end of zstd frame in .arc")
        remaining -= len(chunk)
        out = dobj.decompress(chunk)
        if out:
            pending.extend(out)
        if len(pending) >= CH:
            flush()
    tail = dobj.flush()
    if tail:
        pending.extend(tail)
    flush()
    if out_pos != raw_total:
        raise IOError(f"Zstd payload size mismatch: got {out_pos}, expected {raw_total}")
    return gpu_comp, cpu_comp


def _load_comp_streams(fh, payload_start, header, device, load_experts=True):
    """يعيد (gpu_comp, cpu_comp, payload_bias) لمنطقة تيارات الأكواد المضغوطة."""
    comp_bytes = int(header["compressed_bytes"])
    exp_bytes = int(header.get("expert_compressed_bytes", 0))
    if header.get("zstd"):
        gpu_comp, cpu_comp = _zstd_streams_to_buffers(fh, payload_start, header, device)
    else:
        gpu_comp = torch.zeros(comp_bytes + 128, dtype=torch.uint8, device=device)
        _stream_region_to_gpu(fh, payload_start, 0, comp_bytes, gpu_comp[:comp_bytes], device)
        cpu_comp = None
        if exp_bytes > 0 and load_experts:
            # تيارات الخبراء (غير مضغوطة بـ zstd) كانت تُتجاهل سابقاً؛ تُحمَّل الآن إلى RAM
            cpu_comp = torch.empty(exp_bytes, dtype=torch.uint8)
            _read_exact(fh, payload_start + comp_bytes, cpu_comp.numpy())
    return gpu_comp, cpu_comp, _payload_bias(payload_start, header)


class ArcMoEExperts(torch.nn.Module):
    """خبراء MoE ثلاثيو الأبعاد مضغوطون بـ ARC v4: فك الخبراء النشطين فقط (Top-K).

    تيارات الأكواد كلها في ذاكرة CPU (cpu_comp)؛ عند تفعيل خبير يُنقل تياره فقط
    إلى GPU وتفكه نواة Triton مباشرة إلى Scratchpad fp16 ثم يُنفذ الضرب.
    """

    def __init__(self, num_experts, hidden_dim, intermediate_dim, act_fn, ops, device):
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        if isinstance(act_fn, type):
            act_fn = act_fn()
        self.act_fn = act_fn
        self.ops = ops
        self.device = torch.device(device)
        self.gate_up_meta = None
        self.down_meta = None
        self.cpu_comp = None
        self._mm = None          # mmap لملف .arc (وضع ARC_EXPERT_STORE=disk)
        self._file_base = 0      # إزاحة بداية منطقة الخبراء داخل الملف
        self._stream_buf = None
        self._rmax_buf = None
        self._scratch = None
        self.stats = {"calls": 0, "expert_decodes": 0}

    def set_expert_meta(self, gate_up=None, down=None):
        self.gate_up_meta = gate_up
        self.down_meta = down

    def _alloc_buffers(self):
        max_stream = 0
        max_rmax = 0
        max_elems = 0
        for metas in (self.gate_up_meta, self.down_meta):
            if not metas:
                continue
            for m in metas:
                max_stream = max(max_stream, int(m["stream_size"]))
                max_rmax = max(max_rmax, int(m["rmax_size"]) // 4)
                max_elems = max(max_elems, int(m["shape"][0]) * int(m["shape"][1]))
        if max_stream > 0:
            self._stream_buf = torch.zeros(max_stream + 16, dtype=torch.uint8, device=self.device)
            self._rmax_buf = torch.empty(max_rmax + 16, dtype=torch.float32, device=self.device)
            self._scratch = torch.empty(max_elems, dtype=torch.float16, device=self.device)

    def set_streams(self, cpu_comp):
        self.cpu_comp = cpu_comp
        self._mm = None
        self._alloc_buffers()

    def set_disk_streams(self, mm, file_base):
        """الخبراء يبقون على القرص (mmap لملف .arc) — تُقرأ مصفوفة الخبير النشط فقط."""
        self._mm = mm
        self._file_base = int(file_base)
        self.cpu_comp = None
        self._alloc_buffers()

    def _unpack(self, meta):
        s_off, s_size = int(meta["stream_off"]), int(meta["stream_size"])
        r_off, r_size = int(meta["rmax_off"]), int(meta["rmax_size"])
        sb = self._stream_buf[:s_size]
        rb = self._rmax_buf[: r_size // 4]
        if self._mm is not None:
            base = self._file_base
            s_np = np.frombuffer(self._mm, dtype=np.uint8, count=s_size, offset=base + s_off)
            r_np = np.frombuffer(self._mm, dtype=np.uint8, count=r_size, offset=base + r_off)
            sb.copy_(torch.from_numpy(s_np.copy()))
            rb.copy_(torch.from_numpy(r_np.copy()).view(torch.float32))
        else:
            sb.copy_(self.cpu_comp[s_off:s_off + s_size])
            rb.copy_(self.cpu_comp[r_off:r_off + r_size].view(torch.float32))
        out_dim, in_dim = int(meta["shape"][0]), int(meta["shape"][1])
        w = self._scratch[: out_dim * in_dim].view(out_dim, in_dim)
        self.ops.unpacker.unpack_into_f16_tile(
            sb, rb, w, out_dim, 0, code_bits=int(meta.get("code_bits", 16))
        )
        self.stats["expert_decodes"] += 1
        return w

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        self.stats["calls"] += 1
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            ei = int(expert_idx.item())
            top_k_pos, token_idx = torch.where(expert_mask[ei])
            current_state = hidden_states[token_idx]
            w_gu = self._unpack(self.gate_up_meta[ei])
            gate, up = torch.nn.functional.linear(current_state, w_gu).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            w_d = self._unpack(self.down_meta[ei])
            current_hidden_states = torch.nn.functional.linear(current_hidden_states, w_d)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


class ArcLookupEmbedding(torch.nn.Module):
    """جدول lookup ضخم Q8 (مثل PLE/n-gram embeddings في Qwen4) في رام الجهاز أو mmap على SSD.

    - `self.weight` موتر وهمي صغير على الجهاز المطلوب حتى يُبقي كود النموذج (Qwen4) الـids على
      الـGPU (هو يفحص `ngram_embedding.weight.device`).
    - forward(ids) يجلب الصفوف المطلوبة فقط ويفك Q8 إلى fp16 على نفس جهاز ids.
    """

    def __init__(self, num_embeddings, embedding_dim, device, store="ram"):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.store = store
        self.weight = torch.empty(0, 0, dtype=torch.float16, device=device)
        self._q_cpu = None
        self._s_cpu = None
        self._mm = None
        self._np_q = None
        self._np_s = None

    def set_ram(self, q_int8_cpu, scales_cpu):
        self._q_cpu = q_int8_cpu
        self._s_cpu = scales_cpu

    def set_mmap(self, mm, q_off, s_off):
        self._mm = mm
        n = self.num_embeddings
        d = self.embedding_dim
        self._np_q = np.frombuffer(mm, dtype=np.int8, count=n * d, offset=int(q_off)).reshape(n, d)
        self._np_s = np.frombuffer(mm, dtype=np.float32, count=n, offset=int(s_off))

    def forward(self, ids):
        dev = ids.device
        flat = ids.reshape(-1)
        if self._q_cpu is not None:
            idx = flat.to("cpu", dtype=torch.long)
            q = self._q_cpu.index_select(0, idx)
            sc = self._s_cpu.index_select(0, idx)
            q_gpu = q.to(device=dev, dtype=torch.float32)
            s_gpu = sc.to(device=dev, dtype=torch.float32)
        else:
            idx_np = flat.detach().to("cpu").numpy().astype(np.int64, copy=False)
            q_np = self._np_q[idx_np]
            s_np = self._np_s[idx_np]
            q_gpu = torch.from_numpy(np.ascontiguousarray(q_np)).to(device=dev, dtype=torch.float32)
            s_gpu = torch.from_numpy(np.ascontiguousarray(s_np)).to(device=dev, dtype=torch.float32)
        out = (q_gpu * s_gpu.unsqueeze(-1)).to(dtype=torch.float16)
        return out.reshape(*ids.shape, self.embedding_dim)


def load_arc(path, device="cuda", with_tokenizer=True, verbose=False, return_stats=False):
    """يحمل ملف .arc ويبني النموذج fp16 على الـGPU جاهزاً للاستخدام.

    يعيد (model, tokenizer) أو (model, tokenizer, stats) إذا return_stats=True.
    """
    t_start = time.perf_counter()
    stats = {}
    path = Path(path)
    device = torch.device(device) if isinstance(device, str) else device
    if device.type != "cuda":
        _cpu_disable_fla_kernels()

    fh = open(path, "rb")
    try:
        # 1) قراءة الترويسة
        magic = fh.read(8)
        if magic != MAGIC:
            raise ValueError(f"Not an .arc file: bad magic {magic!r}")
        (header_len,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(header_len).decode("utf-8"))
        if header.get("version") not in (FORMAT_VERSION, _v5.V5_VERSION):
            raise ValueError(f"Unsupported .arc version: {header.get('version')}")
        payload_start = fh.tell()
        payload_bias = _payload_bias(payload_start, header)

        # 2) بناء هيكل النموذج فارغاً على الـGPU
        t0 = time.perf_counter()
        cfg, model_cls = _model_classes(header)
        with torch.device("meta"):
            model = _instantiate_model(model_cls, cfg, dtype=torch.float16)
        model.to_empty(device=device)
        _lm_head_compressed = any(l["name"] == "lm_head" for l in header["layers"])
        _has_qembed = bool(header.get("quant_embed"))
        if getattr(cfg, "tie_word_embeddings", False) and not _lm_head_compressed and not _has_qembed:
            model.tie_weights()
        _load_quant_embed(model, header, fh, payload_bias, device)
        gen_cfg = header.get("generation_config")
        if gen_cfg:
            try:
                model.generation_config = GenerationConfig.from_dict(gen_cfg)
            except Exception:
                pass
        model.eval()
        stats["model_create_s"] = time.perf_counter() - t0

        # 3) نقل منطقة الأوزان المضغوطة إلىGPU بقراءة/نقل متداخلين
        t0 = time.perf_counter()
        comp_bytes = header["compressed_bytes"]
        if header.get("expert_params"):
            raise RuntimeError("load_arc (legacy) does not support 3D expert params; use load_arc_fused")
        is_v5 = header.get("format") == _v5.V5_FORMAT
        mods = dict(model.named_modules())
        if is_v5:
            gpu_comp = None
            with torch.no_grad():
                for layer in header["layers"]:
                    out = mods[layer["name"]].weight
                    rows = int(layer["shape"][0])
                    s_buf = torch.empty(int(layer["stream_size"]), dtype=torch.uint8)
                    _read_exact(fh, payload_bias + int(layer["stream_off"]), s_buf.numpy())
                    r_buf = torch.empty(int(layer["rmax_size"]), dtype=torch.uint8)
                    _read_exact(fh, payload_bias + int(layer["rmax_off"]), r_buf.numpy())
                    rmax_t = r_buf.view(torch.float16).to(torch.float32).to(device)
                    if int(layer.get("hi_size", 0)) > 0:
                        h_buf = torch.empty(int(layer["hi_size"]), dtype=torch.uint8)
                        _read_exact(fh, payload_bias + int(layer["hi_off"]), h_buf.numpy())
                        hi_t = h_buf.to(device)
                    else:
                        hi_t = None
                    if layer["v5_mode"] in _v5.H4_MODES:
                        stream_t = s_buf.to(device).view(torch.int16)
                        _v5.unpack_h4_torch(out, stream_t, hi_t, rmax_t,
                                            layer["v5_mode"], rows, 0)
                    else:
                        pd = {
                            "mode": layer["v5_mode"],
                            "stream": s_buf.numpy(),
                            "rmax": r_buf.view(torch.float16).numpy(),
                            "nv": int(layer["nv"]), "n": int(layer["n"]),
                            "shape": tuple(layer["shape"]),
                            "code_bits": int(layer.get("code_bits", 16)),
                            "qbits": int(layer.get("code_bits", 16)) // 4,
                        }
                        rec = _v5.unpack_d4_layer(pd)
                        out.copy_(torch.from_numpy(np.ascontiguousarray(rec)).to(device))
        else:
            gpu_comp, _cpu_comp, _pb = _load_comp_streams(fh, payload_start, header, device)
        stats["comp_stream_s"] = time.perf_counter() - t0

        # 4) فك كل طبقة داخل وزن النموذج fp16، وبالتوازي نسخ الأوزان غير المضغوطة
        t0 = time.perf_counter()
        arc_r_bits = int(header.get("arc_params", {}).get("r_bits", 5))
        layers = header["layers"]
        if not is_v5:
            # ArcGpuUnpacker (numba) يعرف فقط صيغة v3 القديمة (15-بت، r_bits=5) وعلى CUDA فقط
            use_numba = (
                device.type == "cuda"
                and numba_cuda_ok()
                and arc_r_bits == 5
                and all(int(l.get("code_bits", 15)) == 15 for l in layers)
            )
            if use_numba:
                unpacker = ArcGpuUnpacker(DIR_TABLE, device=device)
            else:
                unpacker = make_unpacker(DIR_TABLE, device=device)
            with torch.no_grad():
                for layer in layers:
                    s_off, s_size = layer["stream_off"], layer["stream_size"]
                    r_off, r_size = layer["rmax_off"], layer["rmax_size"]
                    stream_t = gpu_comp[s_off:s_off + s_size]
                    rmax_t = gpu_comp[r_off:r_off + r_size].view(torch.float32)
                    out = mods[layer["name"]].weight
                    cb = int(layer.get("code_bits", 15))
                    rb = int(layer.get("r_bits", arc_r_bits))
                    unpacker.r_bits = rb
                    if hasattr(unpacker, "inv_r"):
                        unpacker.inv_r = 1.0 / float((1 << rb) - 1)
                    if use_numba:
                        unpacker.unpack_into_f16(stream_t, rmax_t, out)
                    else:
                        unpacker.unpack_into_f16(stream_t, rmax_t, out, code_bits=cb)

        nonlinear = header["nonlinear"]
        pin_nl = None
        if nonlinear:
            params = dict(model.named_parameters())
            buffers = dict(model.named_buffers())
            dtype_map = {
                "float16": torch.float16,
                "float32": torch.float32,
                "bfloat16": torch.bfloat16,
                "int64": torch.int64,
                "int32": torch.int32,
                "uint8": torch.uint8,
                "bool": torch.bool,
            }
            nl_start = min(e["off"] for e in nonlinear.values())
            nl_end = max(e["off"] + e["size"] for e in nonlinear.values())
            _is_cuda = device.type == "cuda"
            pin_nl = torch.empty(nl_end - nl_start, dtype=torch.uint8, pin_memory=_is_cuda)
            _read_exact(fh, payload_bias + nl_start, pin_nl.numpy())

            def _copy_nonlinear(non_blocking):
                with torch.no_grad():
                    for key, meta in nonlinear.items():
                        size = meta["size"]
                        rel = meta["off"] - nl_start
                        dt = dtype_map[meta.get("dtype", "float16")]
                        src = pin_nl[rel:rel + size].view(dt).view(meta["shape"])
                        dst = params.get(key)
                        if dst is None:
                            dst = buffers.get(key)
                        if dst is None:
                            raise KeyError(f"Tensor in .arc not found in model: {key}")
                        dst.copy_(src, non_blocking=non_blocking)

            if _is_cuda:
                side = torch.cuda.Stream(device=device)
                with torch.cuda.stream(side):
                    _copy_nonlinear(True)
            else:
                _copy_nonlinear(False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        stats["unpack_s"] = time.perf_counter() - t0
        t_model_done = time.perf_counter()

        # 5) الـtokenizer من الملف (إن وجد)
        tok = None
        if with_tokenizer:
            t0 = time.perf_counter()
            tok = _load_tokenizer(header, fh, payload_bias, stats)
            if tok is None:
                stats.pop("tokenizer_s", None)
            else:
                stats["tokenizer_total_s"] = time.perf_counter() - t0
    finally:
        fh.close()

    # تحرير المخزن المضغوط والذاكرة المثبتة
    gpu_comp = None
    del gpu_comp
    if pin_nl is not None:
        del pin_nl

    stats["model_only_s"] = t_model_done - t_start
    stats["total_s"] = time.perf_counter() - t_start
    if verbose:
        print(
            f"Loaded {path.name} in {stats['model_only_s']:.3f}s model-only "
            f"(create {stats['model_create_s']:.3f}s, stream {stats['comp_stream_s']:.3f}s, "
            f"unpack+weights {stats['unpack_s']:.3f}s)"
            + (f", tokenizer {stats.get('tokenizer_s', 0):.3f}s" if with_tokenizer else ""),
            flush=True,
        )
    if return_stats:
        return model, tok, stats
    return model, tok


def load_arc_fused(path, device="cuda", with_tokenizer=True, verbose=False, return_stats=False,
                   cpu_modules=None, expert_store=None, lookup_store=None):
    """يحمل ملف .arc بنواة Fused Arc-MatMul: لا تُخصص أوزان fp16 خطية في VRAM.

    الطبقات الخطية تُستبدل بوحدات ArcLinear تحمل views من المنطقة المضغوطة في ذاكرة
    الـGPU، والفك يحدث على الطاير داخل الذاكرة المشتركة أثناء الضرب.
    expert_store: "ram" (افتراضي) تيارات الخبراء المضغوطة في رام الجهاز، أو "disk"
        (أو ARC_EXPERT_STORE=disk) لقراءتها من ملف .arc بـ mmap — للـMoE الضخمة على رام صغيرة.
    lookup_store: "auto" | "ram" | "disk" (أو ARC_LOOKUP_STORE) لجداول lookup (PLE/n-gram).
    يعيد (model, tokenizer, stats) أو (model, tokenizer) أو مع return_stats.
    """
    if expert_store is None:
        expert_store = os.environ.get("ARC_EXPERT_STORE", "ram")
    if lookup_store is None:
        lookup_store = os.environ.get("ARC_LOOKUP_STORE", "auto")
    if numba_cuda_ok():
        from .fused_gpu import ArcFusedOps, ArcLinear
        LMHeadLinear = ArcLinear
    else:
        ArcFusedOps, ArcLinear = TorchArcFusedOps, TorchArcLinear
        LMHeadLinear = ChunkedArcLinear

    t_start = time.perf_counter()
    stats = {}
    path = Path(path)
    device = torch.device(device) if isinstance(device, str) else device
    if device.type != "cuda":
        _cpu_disable_fla_kernels()

    fh = open(path, "rb")
    try:
        magic = fh.read(8)
        if magic != MAGIC:
            raise ValueError(f"Not an .arc file: bad magic {magic!r}")
        (header_len,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(header_len).decode("utf-8"))
        if header.get("version") not in (FORMAT_VERSION, _v5.V5_VERSION):
            raise ValueError(f"Unsupported .arc version: {header.get('version')}")
        payload_start = fh.tell()
        payload_bias = _payload_bias(payload_start, header)
        if header.get("format") == _v5.V5_FORMAT:
            from .v5_runtime import load_arc_v5_fused
            return load_arc_v5_fused(
                fh, header, payload_start, path, device,
                with_tokenizer=with_tokenizer, verbose=verbose,
                return_stats=return_stats, cpu_modules=cpu_modules,
            )
        _mm_holder = {"mm": None}

        def _get_mm():
            if _mm_holder["mm"] is None:
                _mm_holder["mm"] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            return _mm_holder["mm"]

        # 1) بناء هيكل النموذج على meta ثم استبدال الطبقات الخطية قبل تخصيص ذاكرة GPU
        t0 = time.perf_counter()
        cfg, model_cls = _model_classes(header)
        with torch.device("meta"):
            model = _instantiate_model(model_cls, cfg, dtype=torch.float16)
        stats["instantiate_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        max_elems = max(
            layer["shape"][0] * layer["shape"][1]
            for layer in header["layers"] if layer["name"] != "lm_head"
        )
        ops = ArcFusedOps(DIR_TABLE, device=device, scratch_elems=max_elems)
        ops.unpacker.r_bits = int(header.get("arc_params", {}).get("r_bits", 5))
        if hasattr(ops.unpacker, "inv_r"):
            ops.unpacker.inv_r = 1.0 / float((1 << ops.unpacker.r_bits) - 1)
        stats["scratch_bytes"] = max_elems * 2
        arc_mods = {}
        for layer in header["layers"]:
            name = layer["name"]
            out_dim, in_dim = layer["shape"]
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            old = getattr(parent, child)
            if name == "lm_head":
                new = LMHeadLinear(out_dim, in_dim, bias=(old.bias is not None), ops=ops)
            else:
                new = ArcLinear(out_dim, in_dim, bias=(old.bias is not None), ops=ops)
            if hasattr(new, "code_bits"):
                new.code_bits = int(layer.get("code_bits", 15))
            if hasattr(new, "r_bits"):
                new.r_bits = int(layer.get("r_bits", header.get("arc_params", {}).get("r_bits", 5)))
            setattr(parent, child, new)
            arc_mods[name] = new
        # استبدال وحدات الخبراء (3D Parameters) بنسخة ARC مضغوطة لكل خبير (Layer_ID, Expert_ID)
        expert_entries = header.get("expert_params") or {}
        arc_expert_mods = []
        if expert_entries:
            try:
                from transformers.activations import ACT2FN
            except Exception:
                ACT2FN = {}
            by_parent = {}
            for pname, meta in expert_entries.items():
                parent_mod, _, attr = pname.rpartition(".")
                by_parent.setdefault(parent_mod, {})[attr] = meta
            for parent_mod, attrs in by_parent.items():
                hidden_dim = int(getattr(cfg, "hidden_size", 0))
                intermediate_dim = int(getattr(cfg, "moe_intermediate_size", 0))
                num_experts = int(getattr(cfg, "num_experts", 0))
                if "gate_up_proj" in attrs:
                    m = attrs["gate_up_proj"]
                    num_experts = int(m["num_experts"])
                    hidden_dim = int(m["in_dim"])
                    intermediate_dim = int(m["out_dim"]) // 2
                elif "down_proj" in attrs:
                    m = attrs["down_proj"]
                    num_experts = int(m["num_experts"])
                    hidden_dim = int(m["out_dim"])
                    intermediate_dim = int(m["in_dim"])
                try:
                    act_fn = ACT2FN[getattr(cfg, "hidden_act", "silu")]
                except Exception:
                    act_fn = None
                if isinstance(act_fn, type):
                    act_fn = act_fn()
                new_exp = ArcMoEExperts(
                    num_experts, hidden_dim, intermediate_dim, act_fn, ops, device
                )
                new_exp.set_expert_meta(
                    gate_up=attrs["gate_up_proj"]["experts"] if "gate_up_proj" in attrs else None,
                    down=attrs["down_proj"]["experts"] if "down_proj" in attrs else None,
                )
                holder_name, _, child = parent_mod.rpartition(".")
                holder = model.get_submodule(holder_name) if holder_name else model
                setattr(holder, child, new_exp)
                arc_expert_mods.append(new_exp)
            stats["n_expert_modules"] = len(arc_expert_mods)
        stats["replace_s"] = time.perf_counter() - t0
        # وحدات Q8Embedding تُنشأ لاحقاً؛ استبدال مؤقت بـ Identity يمنع تخصيص جدول fp16 كامل (2GB لـ9B)
        qe_hdr = header.get("quant_embed") or {}
        for key in qe_hdr:
            mod_name = key.rsplit(".", 1)[0]
            pname, _, ch = mod_name.rpartition(".")
            parent = model.get_submodule(pname) if pname else model
            setattr(parent, ch, torch.nn.Identity())
        # جداول lookup (PLE/n-gram) تُستبدل قبل to_empty لمنع تخصيص جدول fp16 ضخم (41GB لـQwen4)
        lt_hdr = header.get("lookup_tables") or {}
        lookup_mods = []
        if lt_hdr:
            _lt_total = sum(int(m["q_size"]) + int(m["s_size"]) for m in lt_hdr.values())
            for key, meta in lt_hdr.items():
                mod_name = key.rsplit(".", 1)[0]
                pname, _, ch = mod_name.rpartition(".")
                parent = model.get_submodule(pname) if pname else model
                store = lookup_store
                if store == "auto":
                    store = "ram" if _lt_total <= 4 * (1 << 30) else "disk"
                new_lt = ArcLookupEmbedding(int(meta["shape"][0]), int(meta["shape"][1]),
                                            device, store=store)
                setattr(parent, ch, new_lt)
                lookup_mods.append((key, new_lt, meta, store))
        t0 = time.perf_counter()
        model.to_empty(device=device)
        stats["to_empty_s"] = time.perf_counter() - t0
        _lm_head_compressed = any(l["name"] == "lm_head" for l in header["layers"])
        _has_qembed = bool(header.get("quant_embed"))
        if getattr(cfg, "tie_word_embeddings", False) and not _lm_head_compressed and not _has_qembed:
            model.tie_weights()
        t0 = time.perf_counter()
        _load_quant_embed(model, header, fh, payload_bias, device)
        stats["qembed_s"] = time.perf_counter() - t0
        for key, mod_lt, meta, store in lookup_mods:
            if store == "ram":
                n, d = int(meta["shape"][0]), int(meta["shape"][1])
                q_t = torch.empty((n, d), dtype=torch.int8)
                _read_exact(fh, payload_bias + int(meta["q_off"]), q_t.numpy().view(np.uint8))
                s_t = torch.empty(n, dtype=torch.float32)
                _read_exact(fh, payload_bias + int(meta["s_off"]), s_t.numpy().view(np.uint8))
                mod_lt.set_ram(q_t, s_t)
                del q_t, s_t
            else:
                mod_lt.set_mmap(_get_mm(), payload_bias + int(meta["q_off"]),
                                payload_bias + int(meta["s_off"]))
        if lookup_mods:
            stats["lookup_tables"] = len(lookup_mods)
            stats["lookup_store"] = lookup_mods[0][3]
        if cpu_modules:
            # إبقاء وحدات ثقيلة (مثل embed_tokens/lm_head في 9B) على الـCPU لتوفير VRAM
            all_mods = dict(model.named_modules())
            for mname in cpu_modules:
                all_mods[mname].to("cpu")
            torch.cuda.empty_cache()
        gen_cfg = header.get("generation_config")
        if gen_cfg:
            try:
                model.generation_config = GenerationConfig.from_dict(gen_cfg)
            except Exception:
                pass
        model.eval()
        stats["model_create_s"] = time.perf_counter() - t0

        # 2) نقل/فك تيارات الأكواد المضغوطة (Zstd → GPU للطبقات الخطية، RAM لمصفوفات الخبراء)
        t0 = time.perf_counter()
        comp_bytes = header["compressed_bytes"]
        disk_experts = (expert_store == "disk") and bool(arc_expert_mods)
        if disk_experts and header.get("zstd"):
            raise ValueError("ARC_EXPERT_STORE=disk requires a .arc packed without --zstd")
        gpu_comp, cpu_comp, _pb = _load_comp_streams(
            fh, payload_start, header, device, load_experts=not disk_experts
        )
        for layer in header["layers"]:
            s_off, s_size = layer["stream_off"], layer["stream_size"]
            r_off, r_size = layer["rmax_off"], layer["rmax_size"]
            arc_mods[layer["name"]].set_compressed(
                gpu_comp[s_off:s_off + s_size],
                gpu_comp[r_off:r_off + r_size].view(torch.float32),
            )
        if disk_experts:
            _expert_file_base = _pb + int(comp_bytes)
            _mm = _get_mm()
            for m in arc_expert_mods:
                m.set_disk_streams(_mm, _expert_file_base)
            cpu_comp = None
        else:
            for m in arc_expert_mods:
                m.set_streams(cpu_comp)
        stats["comp_stream_s"] = time.perf_counter() - t0
        stats["expert_cpu_bytes"] = int(cpu_comp.numel()) if cpu_comp is not None else 0
        stats["expert_store"] = "disk" if disk_experts else "ram"

        # 3) نسخ الأوزان غير المضغوطة فقط (embed/norm/bias + rotary buffers)
        t0 = time.perf_counter()
        nonlinear = header["nonlinear"]
        pin_nl = None
        if nonlinear:
            params = dict(model.named_parameters())
            buffers = dict(model.named_buffers())
            dtype_map = {
                "float16": torch.float16,
                "float32": torch.float32,
                "bfloat16": torch.bfloat16,
                "int64": torch.int64,
                "int32": torch.int32,
                "uint8": torch.uint8,
                "bool": torch.bool,
            }
            nl_start = min(e["off"] for e in nonlinear.values())
            nl_end = max(e["off"] + e["size"] for e in nonlinear.values())
            pin_nl = torch.empty(nl_end - nl_start, dtype=torch.uint8, pin_memory=True)
            _read_exact(fh, payload_bias + nl_start, pin_nl.numpy())
            with torch.no_grad():
                for key, meta in nonlinear.items():
                    size = meta["size"]
                    rel = meta["off"] - nl_start
                    dt = dtype_map[meta.get("dtype", "float16")]
                    src = pin_nl[rel:rel + size].view(dt).view(meta["shape"])
                    dst = params.get(key)
                    if dst is None:
                        dst = buffers.get(key)
                    if dst is None:
                        raise KeyError(f"Tensor in .arc not found in model: {key}")
                    dst.copy_(src)
        torch.cuda.synchronize(device)
        stats["nonlinear_s"] = time.perf_counter() - t0
        t_model_done = time.perf_counter()

        # 4) الـtokenizer من الملف (إن وجد)
        tok = None
        if with_tokenizer:
            t0 = time.perf_counter()
            tok = _load_tokenizer(header, fh, payload_bias, stats)
            if tok is None:
                stats.pop("tokenizer_s", None)
            else:
                stats["tokenizer_total_s"] = time.perf_counter() - t0
    finally:
        fh.close()

    if pin_nl is not None:
        del pin_nl
    stats["model_only_s"] = t_model_done - t_start
    stats["total_s"] = time.perf_counter() - t_start
    stats["compressed_vram_bytes"] = comp_bytes
    if verbose:
        print(
            f"Loaded (fused) {path.name} in {stats['model_only_s']:.3f}s model-only "
            f"(create {stats['model_create_s']:.3f}s, stream {stats['comp_stream_s']:.3f}s, "
            f"nonlinear {stats['nonlinear_s']:.3f}s)"
            + (f", tokenizer {stats.get('tokenizer_s', 0):.3f}s" if with_tokenizer else ""),
            flush=True,
        )
    if return_stats:
        return model, tok, stats
    return model, tok


# =========================================================================
# واجهة سطر الأوامر
# =========================================================================

def _chat_once(model, tokenizer, prompt, max_new_tokens=65, device="cuda"):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(
        out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
    ).strip()


def main():
    parser = argparse.ArgumentParser(description="ARC compressed model format (.arc)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Compress a model and save .arc")
    p_pack.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p_pack.add_argument("--out", required=True)
    p_pack.add_argument("--no-tokenizer", action="store_true")
    p_pack.add_argument("--no-streaming", action="store_true",
                        help="Load the full model in RAM instead of streaming safetensors")
    p_pack.add_argument("--local-files-only", action="store_true",
                        help="Use only locally cached model files (streaming mode)")
    p_pack.add_argument("--compress-lm-head", action="store_true",
                        help="Also ARC-compress lm_head as a Linear layer (streaming mode)")
    p_pack.add_argument("--quant-embed", action="store_true",
                        help="Store nn.Embedding tables as per-row Q8 (streaming mode)")
    p_pack.add_argument("--codes16", action="store_true",
                        help="With --r-bits 5: store 15-bit codes as uint16 (faster GPU decode, +6.7%% size); "
                             "v4 always stores uint16")
    p_pack.add_argument("--r-bits", type=int, default=6, choices=[5, 6],
                        help="Radius bits: 6 = ARC v4 full 16-bit code 5+5+6 (default); "
                             "5 = legacy ARC v3 15-bit arc_t5r5 (smaller files; mainly for CPU/legacy)")
    p_pack.add_argument("--v3", action="store_true",
                        help="Legacy ARC v3: 15-bit packed codes (same as --r-bits 5; smaller, CPU/legacy)")
    p_pack.add_argument("--no-experts", action="store_true",
                        help="Do not compress 3D expert params (streaming mode)")
    p_pack.add_argument("--zstd", action="store_true",
                        help="Compress code streams with Zstd (streaming mode)")
    p_pack.add_argument("--zstd-level", type=int, default=3)
    p_pack.add_argument("--stream-shards", action="store_true",
                        help="Download safetensors shards from HF on demand and delete each after "
                             "packing (for huge checkpoints, e.g. Qwen4-35B-A3B ~113GB BF16)")
    p_pack.add_argument("--v5", action="store_true",
                        help="ARC v5: 4D hyperspherical codes + analytical mixed precision "
                             "(target ~4.5 bits/weight, dense models)")
    p_pack.add_argument("--v5-target-bits", type=float, default=4.5,
                        help="V5 average bits/weight target for analytical mixed precision (default 4.5)")
    p_pack.add_argument("--v5-mode", default=None, choices=[None, "h4_16", "h4_19", "h4_20", "d4_16"],
                        help="V5 force a single codec for all layers (disables mixed precision)")
    p_pack.add_argument("--v5-low-mode", default="h4_16", choices=["h4_16", "h4_19", "h4_20", "d4_16"])
    p_pack.add_argument("--v5-high-mode", default="h4_19", choices=["h4_16", "h4_19", "h4_20", "d4_16"])

    p_chat = sub.add_parser("chat", help="Load .arc and chat")
    p_chat.add_argument("--arc", required=True)
    p_chat.add_argument("--prompt", default=None, help="One-shot prompt (default: interactive loop)")
    p_chat.add_argument("--max-new-tokens", type=int, default=65)
    p_chat.add_argument("--device", default="cuda")
    p_chat.add_argument("--legacy-unpack", action="store_true",
                        help="Use fp16 weight unpacking instead of fused Arc-MatMul")

    p_serve = sub.add_parser("serve", help="Run the OpenAI-compatible HTTP server (arc_sq.server)")
    p_serve.add_argument("--arc", required=True)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--served-model-name", default=None)
    p_serve.add_argument("--max-new-tokens", default="auto")
    p_serve.add_argument("--idle-timeout", type=float, default=180.0)
    p_serve.add_argument("--embed-cpu", action="store_true")
    p_serve.add_argument("--thinking", action="store_true")
    p_serve.add_argument("--no-graph", action="store_true")
    p_serve.add_argument("--no-warmup", action="store_true")
    p_serve.add_argument("--quiet", action="store_true")

    p_pull = sub.add_parser("pull", help="Download a .arc model from Hugging Face Hub")
    p_pull.add_argument("repo", help="Hugging Face repo id, e.g. el3ashe2/Qwen3.5-9B-arc")
    p_pull.add_argument("--file", default=None, help="File name inside the repo (default: first *.arc)")
    p_pull.add_argument("--out-dir", default=None,
                        help="Destination directory (default: ~/.cache/arc-sq/models)")

    args = parser.parse_args()
    if args.cmd == "pack":
        pack_r_bits = 5 if args.v3 else args.r_bits
        if args.v5 and args.no_streaming:
            raise SystemExit("--v5 requires streaming mode (do not pass --no-streaming)")
        if not args.no_streaming:
            save_arc_streaming(
                args.model,
                args.out,
                with_tokenizer=not args.no_tokenizer,
                local_files_only=args.local_files_only,
                compress_lm_head=args.compress_lm_head,
                quant_embed=args.quant_embed,
                codes16=args.codes16,
                r_bits=pack_r_bits,
                compress_experts=not args.no_experts,
                zstd_compress=args.zstd,
                zstd_level=args.zstd_level,
                stream_shards=args.stream_shards,
                v5=args.v5,
                v5_target_bits=args.v5_target_bits,
                v5_force_mode=args.v5_mode,
                v5_low_mode=args.v5_low_mode,
                v5_high_mode=args.v5_high_mode,
            )
        else:
            print(f"Loading {args.model} (fp32 CPU) ...")
            _cfg = AutoConfig.from_pretrained(args.model)
            if (getattr(_cfg, "quantization_config", None)
                    and os.environ.get("ARC_ALLOW_NON_16BIT") != "1"):
                raise SystemExit(
                    "Refusing --no-streaming on a quantized checkpoint "
                    f"(config.json has quantization_config={_cfg.quantization_config}). "
                    "ARC-SQ packs only original FP16/BF16 safetensors weights."
                )
            tokenizer = AutoTokenizer.from_pretrained(args.model)
            model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
            model.eval()
            save_arc(model, args.out, tokenizer=None if args.no_tokenizer else tokenizer,
                     model_id=args.model, codes16=args.codes16, r_bits=pack_r_bits)
    elif args.cmd == "chat":
        t_load = time.perf_counter()
        if args.legacy_unpack or str(args.device) == "cpu":
            model, tokenizer, stats = load_arc(
                args.arc, device=args.device, with_tokenizer=True, verbose=True, return_stats=True
            )
        else:
            model, tokenizer, stats = load_arc_fused(
                args.arc, device=args.device, with_tokenizer=True, verbose=True, return_stats=True
            )
        print(f"Ready to chat in {time.perf_counter() - t_load:.3f}s (with tokenizer)")
        if args.prompt is not None:
            print(_chat_once(model, tokenizer, args.prompt, args.max_new_tokens, args.device))
            return
        print("Type a message, or 'exit' to quit.")
        while True:
            try:
                prompt = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not prompt or prompt.lower() in ("exit", "quit"):
                break
            reply = _chat_once(model, tokenizer, prompt, args.max_new_tokens, args.device)
            print(f"Arc> {reply}\n")
    elif args.cmd == "serve":
        argv = ["arc-server", "--arc", args.arc, "--host", args.host, "--port", str(args.port),
                "--max-new-tokens", str(args.max_new_tokens), "--idle-timeout", str(args.idle_timeout)]
        if args.served_model_name:
            argv += ["--served-model-name", args.served_model_name]
        for flag in ("embed_cpu", "thinking", "no_graph", "no_warmup", "quiet"):
            if getattr(args, flag):
                argv.append("--" + flag.replace("_", "-"))
        from . import server as arc_server
        sys.argv = argv
        arc_server.main()
    elif args.cmd == "pull":
        try:
            from huggingface_hub import HfApi, hf_hub_download
        except ImportError:
            raise SystemExit("pip install huggingface_hub  # required for 'arc pull'")
        fname = args.file
        if not fname:
            files = HfApi().list_repo_files(args.repo)
            arcs = sorted((f for f in files if f.endswith(".arc")), key=lambda x: (len(x), x))
            if not arcs:
                raise SystemExit(f"no .arc file found in Hugging Face repo {args.repo!r}")
            fname = arcs[0]
        out_dir = args.out_dir or os.path.join(os.path.expanduser("~"), ".cache", "arc-sq", "models")
        os.makedirs(out_dir, exist_ok=True)
        path = hf_hub_download(repo_id=args.repo, filename=fname, local_dir=out_dir)
        print(path)


if __name__ == "__main__":
    main()
