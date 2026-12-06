"""LoRA direct preference optimization of a merged model on preference pairs.

    accelerate launch --num_processes 4 scripts/dpo_lora.py --base <merged model> --data <pairs folder> --out <run folder>

The pairs folder holds train.jsonl and val.jsonl; each row holds `prompt`, `chosen` and `rejected` (answer texts). The LoRA (r = 16, alpha = 32 on the
attention and MLP projections of the language model) and the prompt rendering are those of scripts/sft_lora.py: the
chat template with enable_thinking=False. The reference model is the base with the adapter disabled (the PEFT path of
TRL), so one copy of the model is loaded. Training stops STOP_MIN minutes after the start with a checkpoint and resumes
from the newest checkpoint in --out; final/ is written at the end of training.
"""
import argparse
import json
import os
import time

import torch
import torch.distributed as dist
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import DPOConfig, DPOTrainer

LM_LINEAR = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
THOUGHT = "<|channel>thought\n<channel|>"
END = "<turn|>\n"
T0 = time.time()


def load(path, tok):
    rows = []
    for line in open(path):
        r = json.loads(line)
        p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        assert p.endswith(THOUGHT), "unexpected Gemma chat template"
        rows.append({"prompt": p, "chosen": r["chosen"] + END, "rejected": r["rejected"] + END})
    return Dataset.from_list(rows)


class TimeUp(TrainerCallback):
    def __init__(self, stop_s):
        self.stop_s = stop_s

    def on_step_end(self, args, state, control, **kwargs):
        flag = torch.tensor([float(time.time() - T0 > self.stop_s)], device=torch.device("cuda", torch.cuda.current_device()))
        if dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item() > 0:
            control.should_save = True
            control.should_training_stop = True
            print(f"time up at step {state.global_step} of {state.max_steps}", flush=True)
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=2, help="pairs per GPU")
    ap.add_argument("--accum", type=int, default=8)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    cfg = DPOConfig(
        output_dir=a.out, num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, beta=a.beta, lr_scheduler_type="cosine",
        warmup_steps=0.05, per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum, bf16=True, gradient_checkpointing=True, max_length=2048,
        logging_steps=5, eval_strategy="steps", eval_steps=10, save_strategy="steps", save_steps=10,
        save_total_limit=3, report_to="none", dataloader_num_workers=2, seed=0, model_init_kwargs={"dtype": "bfloat16"})
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LM_LINEAR, task_type="CAUSAL_LM")
    tr = DPOTrainer(model=a.base, args=cfg, train_dataset=load(f"{a.data}/train.jsonl", tok),
                    eval_dataset=load(f"{a.data}/val.jsonl", tok), peft_config=lora, processing_class=tok)
    tr.add_callback(TimeUp(float(os.environ.get("STOP_MIN", "48")) * 60))
    last = get_last_checkpoint(a.out) if os.path.isdir(a.out) else None
    tr.train(resume_from_checkpoint=last)
    if tr.state.global_step >= tr.state.max_steps:
        tr.save_model(f"{a.out}/final")
    else:
        print(f"not finished ({tr.state.global_step}/{tr.state.max_steps}): final/ not written", flush=True)
    if tr.is_world_process_zero():
        json.dump(tr.state.log_history, open(f"{a.out}/log_history_{int(T0)}.json", "w"), indent=0)


if __name__ == "__main__":
    main()
