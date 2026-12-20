"""تقييم ARC على مقاييس معيارية: WikiText-2 PPL + مهام lm-eval-harness.

الاستخدام:
  python -m arc_sq.eval --arc qwen3.5-0.8b-v3.arc --tasks arc_easy,arc_challenge,winogrande,piqa --limit 50 --out eval.json
  python -m arc_sq.eval --hf models/Qwen3.5-0.8B --tasks arc_easy,arc_challenge --limit 50 --out base.json
  python -m arc_sq.eval --arc qwen3.5-9b-v3.arc --ppl-file wikitext2_test.txt --ppl-window 512 --out ppl9b.json
"""
import argparse
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

from lm_eval.api.model import LM
import lm_eval


def _mib(b):
    return b / (1 << 20)


def _model_class_for(cfg):
    arch = (getattr(cfg, "architectures", None) or [None])[0]
    if arch:
        cls = getattr(__import__("transformers"), arch, None)
        if cls is not None:
            return cls
    from transformers import AutoModelForImageTextToText
    return AutoModelForImageTextToText


def load_any(arc_path=None, hf_path=None, device="cuda", dtype=torch.float16):
    from transformers import AutoTokenizer, AutoConfig
    dev = torch.device(device)
    if arc_path:
        from .format import load_arc_fused
        model, tok, _ = load_arc_fused(arc_path, device=dev, with_tokenizer=True, verbose=False, return_stats=True)
        model.eval()
        return model, tok
    cfg = AutoConfig.from_pretrained(hf_path)
    cls = _model_class_for(cfg)
    tok = AutoTokenizer.from_pretrained(hf_path)
    model = cls.from_pretrained(hf_path, dtype=dtype).to(dev).eval()
    return model, tok


class ArcLM(LM):
    def __init__(self, model, tokenizer, device="cuda", batch_requests=8, max_seq=4096):
        super().__init__()
        self.model = model
        self.tok = tokenizer
        self._device = torch.device(device)
        self.batch_requests = int(batch_requests)
        self.max_seq = int(max_seq)
        self.eos_ids = set()
        e = getattr(tokenizer, "eos_token_id", None)
        if e is not None:
            self.eos_ids.update(int(x) for x in (e if isinstance(e, (list, tuple, set)) else [e]))
        gc = getattr(model, "generation_config", None)
        ev = getattr(gc, "eos_token_id", None) if gc is not None else None
        if ev is not None:
            self.eos_ids.update(int(x) for x in (ev if isinstance(ev, (list, tuple, set)) else [ev]))
        try:
            im = tok_im = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if im is not None and int(im) >= 0:
                self.eos_ids.add(int(im))
        except Exception:
            pass

    @property
    def eot_token_id(self):
        return min(self.eos_ids) if self.eos_ids else 0

    @property
    def max_length(self):
        return self.max_seq

    @property
    def max_gen_toks(self):
        return 256

    @property
    def batch_size(self):
        return 1

    @property
    def device(self):
        return self._device

    def _encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _encode_pair(self, context, continuation):
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]
        whole = self._encode(context + continuation)
        ctx = self._encode(context)
        return ctx, whole[len(ctx):]

    def _hidden_last(self, ids):
        """hidden states لآخر طبقة قبل lm_head: [L, H] fp16."""
        lm = self.model.model.language_model
        out = lm(input_ids=ids, use_cache=False).last_hidden_state
        return out[0]

    def _hidden_batch(self, seqs):
        """يشغّل عدة تسلسلات في forward واحد مع حشو يمين (آخر التوكنات الحقيقية غير متأثرة)."""
        lm = self.model.model.language_model
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        if pad_id is None:
            pad_id = 0
        maxlen = max(len(s) for s in seqs)
        B = len(seqs)
        ids = torch.full((B, maxlen), int(pad_id), dtype=torch.long, device=self._device)
        mask = torch.zeros((B, maxlen), dtype=torch.long, device=self._device)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=self._device)
            mask[i, :len(s)] = 1
        out = lm(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return out, mask

    def _score_hidden(self, hs, targets):
        """log P(targets[i] | hs[i]) مع argmax لكل صف، على شرائح vocab."""
        head = self.model.lm_head
        n = hs.shape[0]
        lse = torch.full((n,), float("-inf"), device=hs.device, dtype=torch.float32)
        tgt = torch.zeros(n, device=hs.device, dtype=torch.float32)
        greedy = torch.ones(n, device=hs.device, dtype=torch.bool)
        chunk = 8192
        if head is None:
            raise RuntimeError("lm_head is None")
        if hasattr(head, "stream") and head.stream is not None:
            out_dim, in_dim = int(head.out_dim), int(head.in_dim)
            code_bits = int(getattr(head, "code_bits", 15))
            for o0 in range(0, out_dim, chunk):
                rows = min(chunk, out_dim - o0)
                w = head.ops.get_scratch(rows, in_dim)
                head.ops.unpacker.unpack_into_f16_tile(
                    head.stream, head.r_max, w[:rows], out_dim, o0, code_bits=code_bits,
                )
                lg = F.linear(hs, w[:rows]).float()
                lse = torch.logaddexp(lse, torch.logsumexp(lg, dim=-1))
                m = (targets >= o0) & (targets < o0 + rows)
                if m.any():
                    idx = torch.nonzero(m, as_tuple=False).squeeze(1)
                    tgt[idx] = lg[idx, targets[idx] - o0]
                    best = lg.argmax(dim=-1)
                    greedy[idx] &= (best[idx] == (targets[idx] - o0))
                del lg
        else:
            wfull = head.weight
            out_dim = int(wfull.shape[0])
            for o0 in range(0, out_dim, chunk):
                rows = min(chunk, out_dim - o0)
                lg = F.linear(hs, wfull[o0:o0 + rows]).float()
                lse = torch.logaddexp(lse, torch.logsumexp(lg, dim=-1))
                m = (targets >= o0) & (targets < o0 + rows)
                if m.any():
                    idx = torch.nonzero(m, as_tuple=False).squeeze(1)
                    tgt[idx] = lg[idx, targets[idx] - o0]
                    best = lg.argmax(dim=-1)
                    greedy[idx] &= (best[idx] == (targets[idx] - o0))
                del lg
        return tgt - lse, greedy

    def loglikelihood(self, requests):
        results = []
        batch = []
        with torch.no_grad():
            for req in requests:
                context, continuation = req.args
                ctx, cont = self._encode_pair(context, continuation)
                if len(cont) == 0:
                    results.append((0.0, True))
                    continue
                if len(ctx) + len(cont) > self.max_seq:
                    keep = max(0, self.max_seq - len(cont))
                    ctx = ctx[len(ctx) - keep:] if keep else []
                batch.append((ctx, cont))
                if len(batch) >= self.batch_requests:
                    results.extend(self._run_batch(batch))
                    batch = []
            if batch:
                results.extend(self._run_batch(batch))
        return results

    def _run_batch(self, batch):
        seqs = [c + k for c, k in batch]
        hidden, _ = self._hidden_batch(seqs)
        hs_list, tg_list = [], []
        for i, (ctx, cont) in enumerate(batch):
            start = len(ctx) - 1
            hs_list.append(hidden[i, start:start + len(cont)].contiguous())
            tg_list.append(torch.tensor(cont, dtype=torch.long, device=self._device))
        return self._flush(list(zip(hs_list, tg_list)))

    def _flush(self, batch):
        hs_all = torch.cat([b[0] for b in batch], dim=0)
        tg_all = torch.cat([b[1] for b in batch], dim=0)
        lp, greedy = self._score_hidden(hs_all, tg_all)
        out = []
        pos = 0
        for hs, _ in batch:
            n = hs.shape[0]
            out.append((float(lp[pos:pos + n].sum().item()), bool(greedy[pos:pos + n].all().item())))
            pos += n
        return out

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("use --ppl-file for WikiText-2 PPL")

    def generate_until(self, requests):
        from .generate import graph_generate
        gen_kwargs_list = [r.args[1] for r in requests]
        out = []
        with torch.no_grad():
            for req in requests:
                context, gk = req.args
                ids_list = self._encode(context)
                ids = torch.tensor([ids_list], dtype=torch.long)
                max_new = int(gk.get("max_gen_toks", 256))
                eos_id = min(self.eos_ids) if self.eos_ids else None
                if hasattr(self.model, "lm_head") and hasattr(self.model.lm_head, "stream"):
                    gen, _ = graph_generate(
                        self.model, ids, max_new_tokens=max_new, eos_token_id=eos_id,
                        device=self._device, use_graph=True,
                    )
                    toks = gen.tolist()
                else:
                    input_ids = ids.to(self._device)
                    o = self.model.generate(
                        input_ids=input_ids, max_new_tokens=max_new, do_sample=False,
                        eos_token_id=eos_id, pad_token_id=self.tok.pad_token_id or eos_id,
                    )
                    toks = o[0][input_ids.shape[1]:].tolist()
                cut = len(toks)
                for i, t in enumerate(toks):
                    if t in self.eos_ids:
                        cut = i
                        break
                text = self.tok.decode(toks[:cut], skip_special_tokens=True)
                for stop in gk.get("until") or []:
                    j = text.find(stop)
                    if j >= 0:
                        text = text[:j]
                out.append(text)
        return out


def calc_perplexity_full(model, tok, text, device, window=512, max_tokens=0, verbose=True):
    ids_all = tok(text, add_special_tokens=False)["input_ids"]
    if max_tokens and max_tokens > 0:
        ids_all = ids_all[:max_tokens]
    n = (len(ids_all) // window) * window
    if n == 0:
        raise RuntimeError("text shorter than window")
    ids_all = ids_all[:n]
    lm = model.model.language_model
    head = model.lm_head
    nll, n_tok = 0.0, 0
    t0 = time.perf_counter()
    steps = n // window
    with torch.no_grad():
        for wi in range(steps):
            ids = torch.tensor([ids_all[wi * window:(wi + 1) * window]], dtype=torch.long, device=device)
            h = lm(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]
            targets = ids[0, 1:]
            chunk = 8192
            lse = torch.full((window - 1,), float("-inf"), device=device, dtype=torch.float32)
            tgt = torch.zeros(window - 1, device=device, dtype=torch.float32)
            if head is not None and hasattr(head, "stream") and head.stream is not None:
                out_dim, in_dim = int(head.out_dim), int(head.in_dim)
                cb = int(getattr(head, "code_bits", 15))
                for o0 in range(0, out_dim, chunk):
                    rows = min(chunk, out_dim - o0)
                    w = head.ops.get_scratch(rows, in_dim)
                    head.ops.unpacker.unpack_into_f16_tile(head.stream, head.r_max, w[:rows], out_dim, o0, code_bits=cb)
                    lg = F.linear(h, w[:rows]).float()
                    lse = torch.logaddexp(lse, torch.logsumexp(lg, dim=-1))
                    m = (targets >= o0) & (targets < o0 + rows)
                    if m.any():
                        idx = torch.nonzero(m, as_tuple=False).squeeze(1)
                        tgt[idx] = lg[idx, targets[idx] - o0]
                    del lg
            else:
                wfull = head.weight
                out_dim = int(wfull.shape[0])
                for o0 in range(0, out_dim, chunk):
                    rows = min(chunk, out_dim - o0)
                    lg = F.linear(h, wfull[o0:o0 + rows]).float()
                    lse = torch.logaddexp(lse, torch.logsumexp(lg, dim=-1))
                    m = (targets >= o0) & (targets < o0 + rows)
                    if m.any():
                        idx = torch.nonzero(m, as_tuple=False).squeeze(1)
                        tgt[idx] = lg[idx, targets[idx] - o0]
                    del lg
            nll += float((lse - tgt).sum().item())
            n_tok += int(targets.numel())
            if verbose and ((wi + 1) % 50 == 0 or wi + 1 == steps):
                dt = time.perf_counter() - t0
                print(f"  window {wi+1}/{steps} | ppl={np.exp(nll/n_tok):.4f} | {n_tok/dt:.0f} tok/s", flush=True)
    return float(np.exp(nll / n_tok)), int(n_tok), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc", default=None)
    ap.add_argument("--hf", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--tasks", default=None, help="comma-separated lm_eval task names")
    ap.add_argument("--limit", default=None, help="per-task sample limit (int or fraction)")
    ap.add_argument("--num-fewshot", type=int, default=None)
    ap.add_argument("--batch-requests", type=int, default=16)
    ap.add_argument("--ppl-file", default=None)
    ap.add_argument("--ppl-window", type=int, default=512)
    ap.add_argument("--ppl-max-tokens", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    if bool(args.arc) == bool(args.hf):
        raise SystemExit("give exactly one of --arc or --hf")
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    t0 = time.perf_counter()
    model, tok = load_any(arc_path=args.arc, hf_path=args.hf, device=device, dtype=dtype)
    torch.cuda.synchronize()
    res = {
        "label": args.label or (args.arc or args.hf),
        "arc": args.arc,
        "hf": args.hf,
        "load_s": time.perf_counter() - t0,
        "vram_mib": _mib(torch.cuda.mem_get_info(device)[1] - torch.cuda.mem_get_info(device)[0]),
    }
    print(f"[{res['label']}] loaded in {res['load_s']:.2f}s | VRAM {res['vram_mib']:.0f} MiB", flush=True)
    if args.ppl_file:
        from pathlib import Path
        text = Path(args.ppl_file).read_text(encoding="utf-8")
        # تسخين النوى (codes16/Triton) بنافذة غير محسوبة
        calc_perplexity_full(model, tok, text, device, window=args.ppl_window, max_tokens=args.ppl_window, verbose=False)
        ppl, ntok, dt = calc_perplexity_full(
            model, tok, text, device, window=args.ppl_window, max_tokens=args.ppl_max_tokens, verbose=True,
        )
        res["wikitext2"] = {
            "ppl": ppl, "tokens": ntok, "window": args.ppl_window, "time_s": dt,
            "tokens_per_s": ntok / max(1e-9, dt),
        }
        print(f"[{res['label']}] WikiText-2 PPL = {ppl:.6f} | {ntok} tok | {dt:.1f}s | {ntok/dt:.0f} tok/s", flush=True)
    if args.tasks:
        adapter = ArcLM(model, tok, device=device, batch_requests=args.batch_requests)
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        limit = args.limit
        if limit is not None:
            try:
                limit = int(limit)
            except ValueError:
                limit = float(limit)
        t1 = time.perf_counter()
        out = lm_eval.simple_evaluate(
            model=adapter, tasks=tasks, limit=limit, num_fewshot=args.num_fewshot,
            batch_size=1, log_samples=False, verbosity="WARNING",
        )
        res["lm_eval_time_s"] = time.perf_counter() - t1
        res["tasks"] = {}
        results = out.get("results", {})
        for t in tasks:
            m = results.get(t, {})
            res["tasks"][t] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in m.items()}
            print(f"[{res['label']}] {t}: {json.dumps(res['tasks'][t])}", flush=True)
        res["fewshot"] = out.get("config", {}).get("num_fewshot")
    if args.out:
        from pathlib import Path
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved {args.out}", flush=True)
    print(f"[{res['label']}] total {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
