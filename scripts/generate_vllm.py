"""Sample answers from a merged model with vLLM, one record per prompt row.

    python scripts/generate_vllm.py --model <merged model> --prompts <prompts.jsonl> --out <folder> --temperature 1.0

Each prompt row holds `prompt` and `seed`. Prompts are rendered as in training: chat template, add_generation_prompt,
enable_thinking=False. Writes <out>/raw.jsonl (prompt row, text and finish_reason) and <out>/generation.json.
"""
import argparse
import json
import os
import time

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--tp", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    rows = [json.loads(l) for l in open(a.prompts)]
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=2048, seed=0,
              limit_mm_per_prompt={"image": 0, "audio": 0})
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) for r in rows]
    params = [SamplingParams(temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, seed=int(r["seed"]))
              for r in rows]
    t0 = time.time()
    outs = llm.generate(texts, params)
    with open(f"{a.out}/raw.jsonl", "w") as f:
        for r, o in zip(rows, outs):
            f.write(json.dumps({**r, "text": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason}) + "\n")
    json.dump({"model": a.model, "prompts": a.prompts, "temperature": a.temperature, "top_p": a.top_p,
               "max_tokens": a.max_tokens, "attempts": len(rows), "seconds": round(time.time() - t0)},
              open(f"{a.out}/generation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
