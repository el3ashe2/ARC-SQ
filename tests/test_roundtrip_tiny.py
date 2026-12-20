"""End-to-end pack -> load_arc(device="cpu") round-trip on a tiny random Qwen2 model.

Runs on CPU with torch + transformers (no GPU, no network): verifies that ARC v4
(default, 16-bit 5+5+6) and legacy ARC v3 (15-bit) both survive conversion and
that the legacy/CPU loader honours the per-layer ``code_bits`` / ``r_bits``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from arc_sq.header import read_arc_header  # noqa: E402


@pytest.fixture(scope="module")
def tiny_hf(tmp_path_factory):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    d = tmp_path_factory.mktemp("tiny_hf")
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg).to(torch.float16)
    model.save_pretrained(str(d), safe_serialization=True)
    return d


@pytest.fixture(scope="module")
def orig_sd(tiny_hf):
    from transformers import Qwen2ForCausalLM

    m = Qwen2ForCausalLM.from_pretrained(str(tiny_hf), dtype=torch.float16)
    return {k: v.float().clone() for k, v in m.state_dict().items()}


def _worst_rel_err(orig_sd, loaded_sd):
    worst, worst_k = 0.0, None
    for k, w in orig_sd.items():
        if k not in loaded_sd or loaded_sd[k].shape != w.shape or w.numel() == 0:
            continue
        denom = max(float(torch.linalg.norm(w)), 1e-12)
        err = float(torch.linalg.norm(loaded_sd[k].float() - w) / denom)
        if err > worst:
            worst, worst_k = err, k
    assert worst_k is not None, "no weights were compared"
    return worst, worst_k


@pytest.mark.parametrize(
    "tag,kwargs,expect_code_bits,expect_r_bits",
    [
        ("v4", dict(r_bits=6, codes16=True), 16, 6),
        ("v3_15bit", dict(r_bits=5, codes16=False), 15, 5),
        ("v3_codes16", dict(r_bits=5, codes16=True), 16, 5),
    ],
)
def test_convert_and_load_arc_cpu(tiny_hf, orig_sd, tmp_path, tag, kwargs, expect_code_bits, expect_r_bits):
    import arc_sq
    from arc_sq.format import load_arc

    arc = tmp_path / f"tiny_{tag}.arc"
    info = arc_sq.convert(str(tiny_hf), str(arc), with_tokenizer=False, verbose=False, **kwargs)
    assert info["n_layers"] > 0

    header, _ = read_arc_header(arc)
    assert int(header["arc_params"]["r_bits"]) == expect_r_bits
    assert all(int(l["code_bits"]) == expect_code_bits for l in header["layers"])

    model, _ = load_arc(str(arc), device="cpu", with_tokenizer=False)
    sd = model.state_dict()
    worst, worst_k = _worst_rel_err(orig_sd, sd)
    assert worst < 0.12, f"[{tag}] worst weight error {worst:.4f} at {worst_k}"


def test_pack_cli_defaults_to_v4_and_v3_flag(tiny_hf, tmp_path, monkeypatch):
    import arc_sq.format as fmt

    out_v4 = tmp_path / "cli_v4.arc"
    monkeypatch.setattr(sys, "argv", [
        "arc", "pack", "--model", str(tiny_hf), "--out", str(out_v4),
        "--no-tokenizer", "--compress-lm-head", "--quant-embed",
    ])
    fmt.main()
    hdr, _ = read_arc_header(out_v4)
    assert int(hdr["arc_params"]["r_bits"]) == 6
    assert all(int(l["code_bits"]) == 16 for l in hdr["layers"])

    out_v3 = tmp_path / "cli_v3.arc"
    monkeypatch.setattr(sys, "argv", [
        "arc", "pack", "--model", str(tiny_hf), "--out", str(out_v3),
        "--no-tokenizer", "--compress-lm-head", "--quant-embed", "--v3",
    ])
    fmt.main()
    hdr3, _ = read_arc_header(out_v3)
    assert int(hdr3["arc_params"]["r_bits"]) == 5
    assert all(int(l["code_bits"]) == 15 for l in hdr3["layers"])
    # 15-bit packed codes are ~6% smaller than 16-bit v4 for the same compressed layers
    assert int(hdr3["compressed_bytes"]) < int(hdr["compressed_bytes"])
    assert out_v3.stat().st_size < out_v4.stat().st_size


def test_convert_defaults_are_v4():
    import inspect

    import arc_sq.api
    import arc_sq.format

    assert inspect.signature(arc_sq.api.convert).parameters["r_bits"].default == 6
    assert inspect.signature(arc_sq.format.save_arc_streaming).parameters["r_bits"].default == 6
    assert inspect.signature(arc_sq.format.save_arc).parameters["r_bits"].default == 6


def test_cpu_disable_fla_kernels_restores_reference_impl():
    """On CPU the transformers fla fallback wrapper must be replaced by the torch function."""
    import types

    import arc_sq.format as fmt

    mod = types.ModuleType("_fake_qwen_mod")

    def reference(x):
        return ("ref", x)

    def make_wrapper(torch_function):
        implementation = lambda *a, **k: ("fla", a, k)  # noqa: E731
        is_new_implementation = implementation is not torch_function

        def wrapped(*args, **kwargs):
            if not is_new_implementation and not False:
                return torch_function(*args, **kwargs)
            return implementation(*args, **kwargs)

        return wrapped

    mod.torch_chunk_gated_delta_rule = make_wrapper(reference)
    mod.torch_recurrent_gated_delta_rule = make_wrapper(reference)
    sys.modules[mod.__name__] = mod
    try:
        assert mod.torch_chunk_gated_delta_rule(1) == ("fla", (1,), {})
        fmt._cpu_disable_fla_kernels([mod.__name__])
        assert mod.torch_chunk_gated_delta_rule is reference
        assert mod.torch_recurrent_gated_delta_rule is reference
    finally:
        sys.modules.pop(mod.__name__, None)
