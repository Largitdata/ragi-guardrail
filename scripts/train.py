#!/usr/bin/env python3
"""Guardrail LoRA 訓練（Gemma 4 E4B，Jev 式字母題）。

答案位置對全詞表 log_softmax，只對正確字母 token 算 CE；每筆訓練資料隨機指定選項順序 A 或 B。
batch 1（不 padding）、gradient accumulation 16、2 epoch、lr 1e-4、cosine、warmup 3%。

用法：CUDA_VISIBLE_DEVICES=<GPU1> python train.py --data data/train.jsonl [--data data/aug.jsonl] --out runs/round1
"""
import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import BASE_REPO, BASE_REVISION, LORA_TARGETS, encode, letter_for, letter_ids, messages, read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", action="append", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--grad-accum", type=int, default=16)
ap.add_argument("--seed", type=int, default=20261201)
a = ap.parse_args()

import peft  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoConfig, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments  # noqa: E402

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rows = [r for p in a.data for r in read_jsonl(p)]
rng = random.Random(a.seed)

tok = AutoTokenizer.from_pretrained(BASE_REPO, revision=BASE_REVISION)
LID = letter_ids(tok)
feats = []
for r in rows:
    order = rng.choice("AB")
    feats.append({"input_ids": encode(tok, messages(r["text"], order)), "target": LID[letter_for(r["label"], order)]})
rng.shuffle(feats)
lens = sorted(len(f["input_ids"]) for f in feats)
print(f"rows {len(rows)}；token 最長 {lens[-1]}、中位數 {lens[len(lens) // 2]}；letter ids {LID}", flush=True)

cls = getattr(transformers, AutoConfig.from_pretrained(BASE_REPO, revision=BASE_REVISION).architectures[0])
model = cls.from_pretrained(BASE_REPO, revision=BASE_REVISION, dtype=torch.bfloat16, device_map={"": 0})
model = peft.get_peft_model(model, peft.LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                   target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
n_lora = len({n.split(".lora_A")[0] for n, _ in model.named_parameters() if ".lora_A" in n})
assert n_lora > 0
model.print_trainable_parameters()


def collate(batch):
    ids = torch.tensor([batch[0]["input_ids"]])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "target": torch.tensor([batch[0]["target"]])}


class LetterTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        o = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], logits_to_keep=1)
        logp = torch.log_softmax(o.logits[:, -1, :].float(), dim=-1)
        loss = -logp[0, inputs["target"][0]]
        return (loss, o) if return_outputs else loss


class Timer(TrainerCallback):
    def on_train_begin(self, *args, **kw):
        self.t0 = time.time()


timer = Timer()
args = TrainingArguments(output_dir=str(out / "hf_tmp"), per_device_train_batch_size=1,
                         gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, learning_rate=a.lr,
                         lr_scheduler_type="cosine", warmup_steps=0.03, bf16=True, gradient_checkpointing=True,
                         gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=5, save_strategy="no",
                         report_to=[], seed=a.seed, data_seed=a.seed, remove_unused_columns=False)
torch.cuda.reset_peak_memory_stats()
tr = LetterTrainer(model=model, args=args, train_dataset=feats, data_collator=collate, callbacks=[timer])
tr.train()
model.save_pretrained(out / "adapter")
(out / "train_log.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in tr.state.log_history),
                                     encoding="utf-8")
cfg = {"base": BASE_REPO, "revision": BASE_REVISION, "data": a.data, "n_rows": len(rows),
       "n_block": sum(r["label"] == "block" for r in rows), "n_allow": sum(r["label"] == "allow" for r in rows),
       "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": LORA_TARGETS, "modules": n_lora},
       "epochs": a.epochs, "lr": a.lr, "grad_accum": a.grad_accum, "batch_size": 1, "scheduler": "cosine",
       "warmup": 0.03, "seed": a.seed, "letter_ids": LID, "token_len": {"max": lens[-1], "median": lens[len(lens) // 2]},
       "train_seconds": round(time.time() - timer.t0, 1),
       "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
       "gpu": torch.cuda.get_device_name(0),
       "versions": {"python": platform.python_version(), "torch": torch.__version__,
                    "transformers": transformers.__version__, "peft": peft.__version__}}
(out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
print("done", json.dumps(cfg, ensure_ascii=False), flush=True)
