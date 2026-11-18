"""Full LoRA fine-tuning run of the paper (the `finetune_lora` notebook at full scale): Gemma 4 12B-it on the rows of the `mp_training_data` notebook.

    accelerate launch --num_processes 4 --mixed_precision bf16 scripts/sft_lora.py --base <gemma-4-12B-it> --data results/01_training_data --out runs/sft

4 GPUs x batch 4 x accumulation 4 = 64 rows per step; the paper's run stopped after 5,940 steps (1.72 epochs).
A rerun with the same --out resumes from the newest checkpoint.
"""
import argparse
import json
import os

from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

LM_LINEAR = r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
THOUGHT = "<|channel>thought\n<channel|>"


def load(path, tok):
    """Prompt = the exact inference prompt (ends in an empty thought block); completion = answer + end of turn."""
    rows = []
    for line in open(path):
        m = json.loads(line)["messages"]
        p = tok.apply_chat_template([m[0]], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pc = tok.apply_chat_template(m[:2], tokenize=False, enable_thinking=False)
        assert p.endswith(THOUGHT) and pc.startswith(p[: -len(THOUGHT)]), "unexpected Gemma chat template"
        rows.append({"prompt": p, "completion": pc[len(p) - len(THOUGHT):]})
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", default="results/01_training_data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    cfg = SFTConfig(
        output_dir=a.out, num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=2e-4,
        lr_scheduler_type="cosine", warmup_steps=0.02, per_device_train_batch_size=4, per_device_eval_batch_size=4,
        gradient_accumulation_steps=4, bf16=True, gradient_checkpointing=True, max_length=2048, logging_steps=10,
        eval_strategy="steps", eval_steps=500, save_strategy="steps", save_steps=200, save_total_limit=4,
        report_to="none", dataloader_num_workers=4, seed=0, model_init_kwargs={"dtype": "bfloat16"})
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LM_LINEAR, task_type="CAUSAL_LM")
    val = load(f"{a.data}/val.jsonl", tok).shuffle(seed=0).select(range(1000))
    tr = SFTTrainer(model=a.base, args=cfg, train_dataset=load(f"{a.data}/train.jsonl", tok), eval_dataset=val,
                    peft_config=lora, processing_class=tok)
    last = get_last_checkpoint(a.out) if os.path.isdir(a.out) else None
    tr.train(resume_from_checkpoint=last)
    tr.save_model(f"{a.out}/final")
    if tr.is_world_process_zero():
        json.dump(tr.state.log_history, open(f"{a.out}/log_history.json", "w"), indent=0)


if __name__ == "__main__":
    main()
