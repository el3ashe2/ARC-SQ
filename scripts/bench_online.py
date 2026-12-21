#!/usr/bin/env python3
"""Online question benchmarks for ARC-SQ v5.

Multiple-choice tasks (ARC-Easy, ARC-Challenge, MMLU, HellaSwag, TruthfulQA):
  zero-shot prompt with options listed and "Answer:"; the model's answer is
  argmax over the logits of the option letters at the final prompt position.
  This is a single-forward-per-question (letter-logit) protocol; every
  question, choices, gold answer, predicted answer and letter probabilities
  are written to the JSON/Markdown report.

GSM8K: greedy generation with generation-style prompt; numeric answer parsed
  from the generated text and compared with the gold number.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASK_FILES = {
    "arc_easy": "arc_easy.jsonl",
    "arc_challenge": "arc_challenge.jsonl",
    "mmlu": "mmlu.jsonl",
    "hellaswag": "hellaswag.jsonl",
    "truthfulqa": "truthfulqa.jsonl",
    "gsm8k": "gsm8k.jsonl",
}


def load_rows(data_dir: Path, task: str, limit: int = 0):
    p = data_dir / TASK_FILES[task]
    rows = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


MC_PROMPT = "Question: {q}\n{opts}\nAnswer:"


def mc_prompt(row):
    opts = "\n".join(f"{lab}. {txt}" for lab, txt in zip(row["labels"], row["choices"]))
    return MC_PROMPT.format(q=row["question"].strip(), opts=opts)


def get_lm(model):
    m = model
    if hasattr(m, "model"):
        m = m.model
        if hasattr(m, "language_model"):
            m = m.language_model
        elif hasattr(m, "model") and hasattr(m.model, "language_model"):
            m = m.model.language_model
    return m


def letter_ids(tokenizer, labels):
    ids = []
    for lab in labels:
        toks = tokenizer.encode(" " + lab, add_special_tokens=False)
        if len(toks) != 1:
            toks = tokenizer.encode(lab, add_special_tokens=False)
        ids.append(toks[-1])
    return ids


@torch.no_grad()
def run_mc(model, tokenizer, rows, task, device, model_name, batch_size=1):
    lm = get_lm(model)
    old_pad = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    results = []
    t0 = time.time()
    total_tokens = 0
    max_len = 0
    order = sorted(range(len(rows)), key=lambda i: len(mc_prompt(rows[i])))
    pending = [(order[s:s + batch_size],) for s in range(0, len(rows), batch_size)]
    pending = [(list(t[0]), [rows[i] for i in t[0]]) for t in pending]
    done_chunks = 0
    while pending:
        tos, batch = pending.pop(0)
        prompts = [mc_prompt(r) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=2048)
        ids = enc.input_ids.to(device)
        attn = enc.attention_mask.to(device)
        B, S = ids.shape
        try:
            # right padding: real tokens sit at 0..len-1; pad tokens come after them
            pos = (attn.cumsum(-1) - 1).clamp(min=0).to(device)
            out = lm(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=False)
            last = attn.sum(-1) - 1
            hid = out.last_hidden_state[torch.arange(B, device=device), last]
            logits = model.lm_head(hid).float()
            del out, hid
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or len(batch) == 1:
                raise
            if device == "cuda":
                torch.cuda.empty_cache()
            mid = len(batch) // 2
            pending.insert(0, (tos[mid:], batch[mid:]))
            pending.insert(0, (tos[:mid], batch[:mid]))
            print(f"[{model_name}/{task}] OOM: splitting batch of {len(batch)} into {mid}+{len(batch)-mid}", flush=True)
            continue
        total_tokens += int(attn.sum().item())
        max_len = max(max_len, S)
        for i, r in enumerate(batch):
            lids = letter_ids(tokenizer, r["labels"])
            lg = logits[i, lids]
            probs = torch.softmax(lg, dim=-1)
            pred_idx = int(torch.argmax(lg).item())
            pred = r["labels"][pred_idx]
            gold_idx = r["labels"].index(r["answer"])
            rec = {
                "_idx": tos[i],
                "id": r.get("id"),
                "question": r["question"],
                "choices": [f"{lab}. {txt}" for lab, txt in zip(r["labels"], r["choices"])],
                "gold": r["answer"],
                "pred": pred,
                "correct": pred == r["answer"],
                "gold_letter_prob": round(float(probs[gold_idx].item()), 6),
                "letter_probs": {lab: round(float(p), 6) for lab, p in zip(r["labels"], probs.tolist())},
            }
            if "subject" in r:
                rec["subject"] = r["subject"]
            results.append(rec)
        done_chunks += 1
        if done_chunks % 200 == 0:
            done = len(results)
            el = time.time() - t0
            acc = sum(x["correct"] for x in results) / done
            print(f"[{model_name}/{task}] {done}/{len(rows)} acc={acc:.3f} tok/s={total_tokens/el:.0f} elapsed={el:.0f}s", flush=True)
    tokenizer.padding_side = old_pad
    results.sort(key=lambda x: x.pop("_idx"))
    el = time.time() - t0
    acc = sum(x["correct"] for x in results) / max(1, len(results))
    by_subject = {}
    if results and "subject" in results[0]:
        subj = {}
        for x in results:
            subj.setdefault(x["subject"], []).append(x["correct"])
        by_subject = {k: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(subj.items())}
    summary = {
        "model": model_name, "task": task,
        "protocol": "zero-shot letter logit at final prompt position (single forward, prompt ends 'Answer:')",
        "n": len(results), "correct": sum(x["correct"] for x in results),
        "accuracy": round(acc, 4), "elapsed_s": round(el, 1),
        "tokens_scored": total_tokens, "tokens_per_s": round(total_tokens / max(el, 1e-6), 1),
        "max_prompt_tokens": max_len, "by_subject": by_subject,
    }
    return summary, results


NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_number(text):
    # prefer the last number in the final line / after ####
    if "####" in text:
        m = NUM_RE.search(text.split("####")[-1])
        if m:
            return m.group(0).replace(",", "")
    lines = [l for l in text.strip().splitlines() if l.strip()]
    for line in reversed(lines):
        m = NUM_RE.search(line)
        if m:
            return m.group(0).replace(",", "")
    m = NUM_RE.search(text)
    return m.group(0).replace(",", "") if m else ""


@torch.no_grad()
def run_gsm8k(model, tokenizer, rows, device, model_name, max_new_tokens=256, limit=0):
    lm = get_lm(model)
    old_pad = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    results = []
    t0 = time.time()
    total_new = 0
    for idx, r in enumerate(rows):
        prompt = (
            "Solve the following math problem step by step. Give the final numeric answer "
            "on its own line.\n\nQuestion: " + r["question"].strip() + "\nAnswer:"
        )
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        generated = ids
        pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
        past = None
        new_ids = []
        t1 = time.time()
        # simple incremental greedy loop with DynamicCache for linear-attention model
        from transformers import DynamicCache
        cache = DynamicCache(config=model.config)
        out = lm(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True)
        nxt = int(torch.argmax(model.lm_head(out.last_hidden_state[:, -1:]).float()).item())
        cur_pos = ids.shape[1]
        for step in range(max_new_tokens):
            if nxt == tokenizer.eos_token_id:
                break
            new_ids.append(nxt)
            if step == max_new_tokens - 1:
                break
            inp = torch.tensor([[nxt]], device=device)
            pos = torch.tensor([[cur_pos]], device=device)
            out = lm(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True)
            nxt = int(torch.argmax(model.lm_head(out.last_hidden_state[:, -1:]).float()).item())
            cur_pos += 1
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        pred = extract_number(text)
        correct = pred == r["answer"]
        dt = time.time() - t1
        total_new += len(new_ids)
        results.append({
            "id": r.get("id"), "question": r["question"], "gold": r["answer"],
            "pred": pred, "correct": correct, "generated": text,
            "new_tokens": len(new_ids), "elapsed_s": round(dt, 2),
            "tok_per_s": round(len(new_ids) / max(dt, 1e-6), 1),
        })
        if (idx + 1) % 25 == 0:
            el = time.time() - t0
            acc = sum(x["correct"] for x in results) / len(results)
            print(f"[{model_name}/gsm8k] {len(results)}/{len(rows)} acc={acc:.3f} tok/s={total_new/el:.1f} elapsed={el:.0f}s", flush=True)
        if limit and len(results) >= limit:
            break
    el = time.time() - t0
    acc = sum(x["correct"] for x in results) / max(1, len(results))
    summary = {
        "model": model_name, "task": "gsm8k", "protocol": "greedy generation, max_new_tokens",
        "max_new_tokens": max_new_tokens, "n": len(results),
        "correct": sum(x["correct"] for x in results), "accuracy": round(acc, 4),
        "elapsed_s": round(el, 1), "new_tokens": total_new,
        "tokens_per_s": round(total_new / max(el, 1e-6), 1),
    }
    return summary, results


def load_model(kind, arc_path, model_dir, device):
    if kind == "v5":
        from arc_sq.format import load_arc_fused
        model, tok = load_arc_fused(arc_path, device=device, with_tokenizer=True)
    elif kind == "v4":
        from arc_sq.format import load_arc_fused
        model, tok = load_arc_fused(arc_path, device=device, with_tokenizer=True)
    elif kind == "orig":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16,
                                                     local_files_only=True, low_cpu_mem_usage=True)
        model = model.to(device)
    else:
        raise ValueError(kind)
    model.eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["v5", "v4", "orig"], required=True)
    ap.add_argument("--arc", default="")
    ap.add_argument("--model-dir", default="/home/pc/ARC_V4_DEMO_WORK/models/Qwen3.5-0.8B")
    ap.add_argument("--data-dir", default="/home/pc/ARC_V5_WORK/bench_data")
    ap.add_argument("--tasks", default="arc_easy,arc_challenge,mmlu,hellaswag,truthfulqa")
    ap.add_argument("--out-dir", default="/home/pc/ARC_V5_WORK/bench_results")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = args.kind if args.kind != "v4" else "v4"
    t0 = time.time()
    model, tok = load_model(args.kind, args.arc, args.model_dir, args.device)
    print(f"loaded {label} in {time.time()-t0:.1f}s", flush=True)
    all_summary = {}
    for task in args.tasks.split(","):
        task = task.strip()
        if not task:
            continue
        rows = load_rows(Path(args.data_dir), task, limit=args.limit)
        print(f"running {label}/{task}: {len(rows)} questions", flush=True)
        if task == "gsm8k":
            summ, res = run_gsm8k(model, tok, rows, args.device, label,
                                  max_new_tokens=args.max_new_tokens, limit=args.limit)
        else:
            summ, res = run_mc(model, tok, rows, task, args.device, label,
                               batch_size=args.batch_size)
        all_summary[task] = summ
        (out_dir / f"{label}_{task}.json").write_text(
            json.dumps({"summary": summ, "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"DONE {label}/{task}: acc={summ['accuracy']*100:.2f}% n={summ['n']} tok/s={summ['tokens_per_s']}", flush=True)
    sp = out_dir / f"{label}_summary.json"
    merged = {}
    if sp.exists():
        try:
            merged = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            merged = {}
    merged.update(all_summary)
    sp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
