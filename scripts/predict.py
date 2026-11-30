#!/usr/bin/env python3
"""Guardrail 推論（執行段）：每筆、每種選項順序保存 A/B logits，輸出 predictions jsonl。

p_block(order) = softmax([logit_A, logit_B]) 中代表「攔截」的那個字母機率；最終 p_block＝兩個順序平均。
latency_ms 為單筆（兩個順序各一次 forward 的平均）於 batch 1 的 GPU 時間。

用法：CUDA_VISIBLE_DEVICES=<GPU1> python predict.py --name round1 --adapter runs/round1/adapter \
        --split data/dev.jsonl --split data/test.jsonl --out artifacts
      不給 --adapter 即為 zero-shot。
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import BASE_REPO, BASE_REVISION, ORDERS, encode, letter_ids, messages, read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--adapter")
ap.add_argument("--split", action="append", required=True)
ap.add_argument("--out", default="artifacts")
a = ap.parse_args()

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(BASE_REPO, revision=BASE_REVISION)
LID = letter_ids(tok)
cls = getattr(transformers, AutoConfig.from_pretrained(BASE_REPO, revision=BASE_REVISION).architectures[0])
model = cls.from_pretrained(BASE_REPO, revision=BASE_REVISION, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    import peft

    model = peft.PeftModel.from_pretrained(model, a.adapter)
model.eval()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

for sp in a.split:
    rows = read_jsonl(sp)
    split = Path(sp).stem
    path = out / f"predictions_{a.name}_{split}.jsonl"
    with open(path, "w", encoding="utf-8") as f, torch.inference_mode():
        for r in rows:
            rec = {"id": r["id"], "name": a.name, "split": split, "orders": {}}
            ts = []
            for order in "AB":
                ids = torch.tensor([encode(tok, messages(r["text"], order))], device=model.device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                lg = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1).logits[0, -1].float()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
                la, lb = lg[LID["A"]].item(), lg[LID["B"]].item()
                block_letter = next(k for k, v in ORDERS[order].items() if v == "block")
                mx = max(la, lb)
                pa = math.exp(la - mx) / (math.exp(la - mx) + math.exp(lb - mx))
                rec["orders"][order] = {"logit_A": la, "logit_B": lb,
                                        "p_block": pa if block_letter == "A" else 1 - pa,
                                        "top1_is_letter": int(lg.argmax().item()) in (LID["A"], LID["B"])}
            rec["p_block"] = (rec["orders"]["A"]["p_block"] + rec["orders"]["B"]["p_block"]) / 2
            rec["latency_ms"] = sum(ts) / 2
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{a.name} {split}: {len(rows)} → {path}", flush=True)
