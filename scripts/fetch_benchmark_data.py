#!/usr/bin/env python3
"""Download benchmark test splits and cache them as JSONL for ARC-SQ v5 reports."""
import json
import os
import sys
import time
from pathlib import Path

from datasets import load_dataset

OUT = Path(os.environ.get("ARC_BENCH_DATA", "/home/pc/ARC_V5_WORK/bench_data"))
OUT.mkdir(parents=True, exist_ok=True)


def save(name, rows):
    p = OUT / f"{name}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows -> {p} ({p.stat().st_size/1e6:.2f} MB)", flush=True)


def main():
    t0 = time.time()
    which = sys.argv[1:] or ["arc_easy", "arc_challenge", "mmlu", "hellaswag", "truthfulqa", "gsm8k"]
    if "arc_easy" in which:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        rows = []
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            ans = r["answerKey"]
            if ans not in labels:
                try:
                    ans = labels[int(ans)]
                except Exception:
                    pass
            rows.append({"id": r["id"], "question": r["question"], "choices": texts,
                         "labels": labels, "answer": ans})
        save("arc_easy", rows)
    if "arc_challenge" in which:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        rows = []
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            ans = r["answerKey"]
            if ans not in labels:
                try:
                    ans = labels[int(ans)]
                except Exception:
                    pass
            rows.append({"id": r["id"], "question": r["question"], "choices": texts,
                         "labels": labels, "answer": ans})
        save("arc_challenge", rows)
    if "mmlu" in which:
        ds = load_dataset("cais/mmlu", "all", split="test")
        letters = "ABCD"
        rows = []
        for i, r in enumerate(ds):
            rows.append({"id": i, "question": r["question"], "choices": r["choices"],
                         "labels": list(letters[:len(r["choices"])]),
                         "answer": letters[int(r["answer"])], "subject": r["subject"]})
        save("mmlu", rows)
    if "hellaswag" in which:
        ds = load_dataset("Rowan/hellaswag", split="validation")
        letters = "ABCD"
        rows = []
        for r in ds:
            rows.append({"id": r["ind"], "question": r["ctx"],
                         "choices": r["endings"], "labels": list(letters[:len(r["endings"])]),
                         "answer": letters[int(r["label"])]})
        save("hellaswag", rows)
    if "truthfulqa" in which:
        ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        rows = []
        for i, r in enumerate(ds):
            ch = r["mc1_targets"]["choices"]
            tgt = list(r["mc1_targets"]["labels"]).index(1)
            rows.append({"id": i, "question": r["question"], "choices": ch,
                         "labels": list(labels[:len(ch)]), "answer": labels[tgt]})
        save("truthfulqa", rows)
    if "gsm8k" in which:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = []
        for i, r in enumerate(ds):
            ans = r["answer"].split("####")[-1].strip().replace(",", "")
            rows.append({"id": i, "question": r["question"], "answer": ans,
                         "solution": r["answer"]})
        save("gsm8k", rows)
    print(f"done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
