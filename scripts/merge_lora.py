"""Merge a Gemma LoRA checkpoint into its base and save a plain model directory that vLLM can serve.

    python scripts/merge_lora.py --base <model> --lora <adapter folder> --out <merged model>

The base is loaded with the Auto class TRL used for training. The adapter's
module names (model.language_model.layers.*) match those of the base. Every non-weight file of the base (config, tokenizer, chat template,
processor) is copied next to the merged weights.
"""
import argparse
import os
import shutil

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map="cuda:0")
    print("base class", type(model).__name__, flush=True)
    model = PeftModel.from_pretrained(model, a.lora).merge_and_unload()
    model.save_pretrained(a.out, max_shard_size="5GB")
    for f in os.listdir(a.base):
        if not f.endswith((".safetensors", ".safetensors.index.json", ".bin")) and not os.path.exists(f"{a.out}/{f}") \
                and os.path.isfile(f"{a.base}/{f}"):
            shutil.copy2(f"{a.base}/{f}", f"{a.out}/{f}")
    print("merged ->", a.out, sorted(os.listdir(a.out)), flush=True)


if __name__ == "__main__":
    main()
