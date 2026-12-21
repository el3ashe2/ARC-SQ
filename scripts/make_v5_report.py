#!/usr/bin/env python3
"""Build the ARC-SQ v5 online-benchmark report (Markdown) from bench_results JSONs."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

TASKS = ["arc_easy", "arc_challenge", "mmlu", "hellaswag", "truthfulqa", "gsm8k"]
TASK_TITLES = {
    "arc_easy": "AI2 ARC-Easy (test)",
    "arc_challenge": "AI2 ARC-Challenge (test)",
    "mmlu": "MMLU (test, 57 subjects)",
    "hellaswag": "HellaSwag (validation)",
    "truthfulqa": "TruthfulQA MC1 (validation)",
    "gsm8k": "GSM8K (test, greedy generation)",
}


def esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ").strip()


def load_summary(res_dir: Path, label: str):
    p = res_dir / f"{label}_summary.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def load_task(res_dir: Path, label: str, task: str):
    p = res_dir / f"{label}_{task}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def summary_table(res_dir, labels):
    lines = ["| Task | N | " + " | ".join(f"{l.upper()} acc (correct/N)" for l in labels) + " | Δ V5−Orig |",
             "| :--- | ---: | " + " | ".join("---:" for _ in labels) + " | ---: |"]
    sums = {l: load_summary(res_dir, l) for l in labels}
    for task in TASKS:
        if not any(task in sums[l] for l in labels):
            continue
        cells = []
        accs = {}
        for l in labels:
            s = sums[l].get(task)
            if s:
                cells.append(f"{s['accuracy']*100:.2f}% ({s['correct']}/{s['n']})")
                accs[l] = s["accuracy"]
            else:
                cells.append("—")
        delta = "—"
        if "v5" in accs and "orig" in accs:
            delta = f"{(accs['v5']-accs['orig'])*100:+.2f} pp"
        lines.append(f"| {TASK_TITLES.get(task, task)} | " + (str(sums[labels[0]][task]["n"]) if sums[labels[0]].get(task) else "—") + " | " + " | ".join(cells) + f" | {delta} |")
    return "\n".join(lines)


def speed_table(res_dir, labels):
    lines = ["| Task | " + " | ".join(f"{l.upper()} tok/s (time)" for l in labels) + " |", "| :--- | " + " | ".join("---:" for _ in labels) + " |"]
    sums = {l: load_summary(res_dir, l) for l in labels}
    for task in TASKS:
        if not any(task in sums[l] for l in labels):
            continue
        cells = []
        for l in labels:
            s = sums[l].get(task)
            if s:
                cells.append(f"{s['tokens_per_s']:.0f} ({s['elapsed_s']:.0f}s)")
            else:
                cells.append("—")
        lines.append(f"| {TASK_TITLES.get(task, task)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def appendix(model_label: str, res_dir: Path):
    sums = load_summary(res_dir, model_label)
    out = [f"# Full question-by-question results — {model_label.upper()}", ""]
    for task in TASKS:
        if task not in sums:
            continue
        data = load_task(res_dir, model_label, task)
        if not data:
            continue
        s = data["summary"]
        out.append(f"## {TASK_TITLES.get(task, task)} — {s['n']} questions, accuracy {s['accuracy']*100:.2f}% "
                   f"({s['correct']}/{s['n']}), {s['tokens_per_s']:.0f} tok/s, {s['elapsed_s']:.0f}s")
        out.append("")
        if task == "gsm8k":
            out.append("| # | Question | Gold | Pred | Correct | Generated answer |")
            out.append("| ---: | :--- | :--- | :--- | :---: | :--- |")
            for i, r in enumerate(data["results"], 1):
                out.append(f"| {i} | {esc(r['question'])} | {esc(r['gold'])} | {esc(r['pred'])} | "
                           f"{'✅' if r['correct'] else '❌'} | {esc(r['generated'])} |")
        else:
            out.append("| # | Question | Choices | Gold | Pred | P(gold) | Correct |")
            out.append("| ---: | :--- | :--- | :---: | :---: | ---: | :---: |")
            for i, r in enumerate(data["results"], 1):
                ch = " / ".join(esc(c) for c in r["choices"])
                out.append(f"| {i} | {esc(r['question'])} | {ch} | {esc(r['gold'])} | {esc(r['pred'])} | "
                           f"{r['gold_letter_prob']:.4f} | {'✅' if r['correct'] else '❌'} |")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="/home/pc/ARC_V5_WORK/bench_results")
    ap.add_argument("--out-dir", default="/home/pc/ARC_V5_WORK/report")
    ap.add_argument("--eval-json", default="/home/pc/ARC_V5_WORK/eval_v5_0.8b.json")
    ap.add_argument("--models", default="v5,orig,v4")
    args = ap.parse_args()
    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [l for l in args.models.split(",") if (res_dir / f"{l}_summary.json").exists()]
    if "v5" not in labels:
        raise SystemExit("no v5_summary.json found")

    lines = ["# ARC-SQ v5 — Full Online Benchmark Report (Qwen3.5-0.8B)", ""]
    lines.append("Hardware: NVIDIA RTX 2070 8 GB (experiments run on `10.0.0.78` / `arc-gpu`), "
                 "Intel Xeon W3565 host, Python 3.10, torch 2.14, transformers 5.x, Triton 3.8.")
    task_desc = {
        "arc_easy": "AI2 ARC-Easy test (2,376)", "arc_challenge": "AI2 ARC-Challenge test (1,172)",
        "mmlu": "MMLU test (14,042, 57 subjects)", "hellaswag": "HellaSwag validation (10,042)",
        "truthfulqa": "TruthfulQA MC1 validation (817)", "gsm8k": "GSM8K test (1,319, greedy generation)",
    }
    present_tasks = [t for t in TASKS if load_summary(res_dir, "v5").get(t)]
    lines += ["", "## 1. Evaluation protocol", "",
              "- **Tasks**: " + "; ".join(task_desc[t] for t in present_tasks) + ".",
              "- **Multiple-choice protocol**: zero-shot prompt `Question: ...\\nA. ...\\nB. ...\\nAnswer:`; the answer is "
              "`argmax` over the logits of the option letters (` A`, ` B`, ...) at the final prompt position. "
              "One forward per question (no few-shot examples, no likelihood normalisation). This is a letter-logit "
              "zero-shot protocol, not the lm-eval loglikelihood harness.",
              "  TruthfulQA MC1 lists the true statement first in the dataset, so its choices were deterministically shuffled (seed 0, up to 13 choices, labels A--M) before scoring.",
              "- **Batching**: questions sorted by prompt length, right-padded, batch size 32. "
              "Qwen linear-attention layers skip padding interference because right-padded tokens come after the "
              "real tokens and the last real hidden state is selected; batch predictions were checked to match batch 1.",
              *(["- **GSM8K**: greedy generation, max 256 new tokens; the last number in the generated text is compared "
                 "with the gold number (comma-normalised)."] if "gsm8k" in present_tasks else []),
              "- **Models**: ARC-SQ v5 (`--v5 --v5-target-bits 4.5`, 4.501 bits/w), the original FP16 checkpoint, "
              "and ARC-SQ v4 (r_bits=6) where available.", ""]
    lines += ["## 2. Summary accuracy", "", summary_table(res_dir, labels), ""]
    lines += ["## 3. Summary speed (questions/sec throughput as tokens/s scored)", "", speed_table(res_dir, labels), ""]

    # MMLU subject breakdown for V5
    mmlu = load_task(res_dir, "v5", "mmlu")
    if mmlu and mmlu["summary"].get("by_subject"):
        lines += ["## 4. V5 MMLU by subject", "", "| Subject | N | Accuracy |", "| :--- | ---: | ---: |"]
        for subj, st in mmlu["summary"]["by_subject"].items():
            lines.append(f"| {esc(subj)} | {st['n']} | {st['acc']*100:.2f}% |")
        lines.append("")

    # build/eval metrics
    if Path(args.eval_json).exists():
        ev = json.loads(Path(args.eval_json).read_text())
        lines += ["## 5. ARC-SQ v5 model metrics (Qwen3.5-0.8B, RTX 2070 8 GB)", "",
                  "| Metric | Value |", "| :--- | :--- |",
                  f"| `.arc` file size | {ev.get('file_mib', 0):.2f} MiB |",
                  f"| Avg compressed bits/weight | {ev.get('bits_per_weight', 0):.3f} |",
                  f"| Load time | {ev.get('load_s', 0):.2f} s |",
                  f"| VRAM allocated after load | {ev.get('vram_mib', 0):.1f} MiB |",
                  f"| Weight Err% (all compressed layers) | {ev.get('weight_err_pct', 0):.3f}% |",
                  f"| WikiText-2 PPL (4096 tokens) | {ev.get('ppl', 0):.4f} |",
                  f"| PPL throughput | {ev.get('ppl_tokens_per_s', 0):.0f} tok/s |"]
        d = ev.get("decode", {})
        if d:
            lines.append(f"| Decode (CUDA Graph fastgen, 96 new tokens) | {d.get('decode_tok_s', 0):.2f} tok/s |")
        pf = ev.get("prefill", {})
        if pf:
            for k, v in pf.items():
                if "tokens_per_s" in v:
                    lines.append(f"| Prefill {k} (lm + full lm_head) | {v['tokens_per_s']:.1f} tok/s |")
        lines.append("")

    lines += ["## 6. Full question-by-question results (ARC-SQ v5)", ""]
    other = [l for l in labels if l != "v5"]
    if other:
        link_list = ", ".join(f"[`APPENDIX_{l.upper()}.md.gz`](APPENDIX_{l.upper()}.md.gz)" for l in other)
        lines += ["Full per-question appendices for the comparison models: " + link_list +
                  f" (gzip-compressed Markdown; `gzip -dc APPENDIX_{other[0].upper()}.md.gz | less`).", ""]
    v5_app = appendix("v5", res_dir)
    # drop the H1 of the appendix, keep its sections inline
    v5_body = v5_app.split("\n", 1)[1] if "\n" in v5_app else v5_app
    lines.append(v5_body)
    (out_dir / "BENCHMARK_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    for l in labels:
        if l == "v5":
            continue
        app = appendix(l, res_dir)
        p = out_dir / f"APPENDIX_{l.upper()}.md.gz"
        with gzip.open(p, "wt", encoding="utf-8", compresslevel=6) as gf:
            gf.write(app)
        print("wrote", p, p.stat().st_size, "bytes")
    # copy summary JSONs
    for l in labels:
        for task in TASKS:
            p = res_dir / f"{l}_{task}.json"
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                (out_dir / f"{l}_{task}_summary.json").write_text(
                    json.dumps(d["summary"], ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_dir / "BENCHMARK_REPORT.md", (out_dir / "BENCHMARK_REPORT.md").stat().st_size, "bytes")
    print("labels:", labels)


if __name__ == "__main__":
    main()
