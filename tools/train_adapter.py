#!/usr/bin/env python3
"""Train a corrective LoRA on membrama's c1f pass/fail dataset, gated by a held-out eval.

The dataset (`membrama serve --loop-dataset`) is JSONL: {messages, call:{name,arguments},
result, pass}. We keep the PASSING examples, split train/eval, train a LoRA (PEFT on MPS),
and PROMOTE it only if its held-out loss beats the base model's by `MARGIN`. Promotion saves
the adapter, converts it to GGUF-LoRA (llama.cpp), and atomically installs it at TARGET —
which membrama watches and hot-swaps between steps. The prior adapter is kept at
`TARGET + ".prev.gguf"` for rollback.

Rollback: copy `TARGET.prev.gguf` over `TARGET` (membrama hot-swaps it back).

Run with the training venv's python (torch + peft + transformers + a working converter).

Env (with defaults):
  DATASET   ~/projects/membrane/.membrane/membrama-dataset.jsonl
  MODEL     ~/models/qwen2.5-7b            (the HF base membrama runs — must match its arch)
  CONVERTER ~/projects/ollama-membrane/build/_deps/llama_cpp-src/convert_lora_to_gguf.py
  OUTDIR    ~/models/membrama-lora-gated
  TARGET    ~/projects/membrane/.membrane/membrama-adapter.gguf
  STEPS 60  SEQ 320  LR 2e-4  EVAL_FRAC 0.2  MARGIN 0.0  SEED 1
"""
import os, json, sys, subprocess, shutil, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model


def env(k, d):
    return os.environ.get(k, d)


DATASET   = os.path.expanduser(env("DATASET", "~/projects/membrane/.membrane/membrama-dataset.jsonl"))
MODEL     = os.path.expanduser(env("MODEL", "~/models/qwen2.5-7b"))
CONVERTER = os.path.expanduser(env("CONVERTER", "~/projects/ollama-membrane/build/_deps/llama_cpp-src/convert_lora_to_gguf.py"))
OUTDIR    = os.path.expanduser(env("OUTDIR", "~/models/membrama-lora-gated"))
TARGET    = os.path.expanduser(env("TARGET", "~/projects/membrane/.membrane/membrama-adapter.gguf"))
PREV      = TARGET + ".prev.gguf"
STEPS     = int(env("STEPS", "60"))
SEQ       = int(env("SEQ", "320"))
LR        = float(env("LR", "2e-4"))
EVAL_FRAC = float(env("EVAL_FRAC", "0.2"))
MARGIN    = float(env("MARGIN", "0.0"))
SEED      = int(env("SEED", "1"))
PY        = env("PY", sys.executable)


def load_pairs():
    out = []
    for line in open(DATASET):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if not r.get("pass"):
            continue
        call = r.get("call") or {}
        if call.get("name") not in ("read", "run_cliff") or call.get("arguments") is None:
            continue
        msgs = [{"role": m.get("role"), "content": m.get("content") or ""} for m in r.get("messages", []) if m.get("role") in ("system", "user")]
        if msgs:
            out.append((msgs, call))
    return out


def to_ids(tok, msgs, call):
    tgt = "<tool_call>\n" + json.dumps({"name": call["name"], "arguments": call["arguments"]}, ensure_ascii=False) + "\n</tool_call>"
    text = tok.apply_chat_template(msgs + [{"role": "assistant", "content": tgt}], tokenize=False)
    ids = tok(text, return_tensors="pt").input_ids.to("mps")
    return ids[:, :SEQ] if ids.shape[1] > SEQ else ids


def main():
    pairs = load_pairs()
    if len(pairs) < 5:
        sys.exit(f"not enough passing pairs ({len(pairs)}); need >= 5")
    random.Random(SEED).shuffle(pairs)
    n_eval = min(max(1, int(len(pairs) * EVAL_FRAC)), len(pairs) - 1)
    ev, tr = pairs[:n_eval], pairs[n_eval:]
    print(f"pairs={len(pairs)} train={len(tr)} eval={len(ev)} model={os.path.basename(MODEL)}")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True).to("mps")
    ids_tr = [to_ids(tok, m, c) for (m, c) in tr]
    ids_ev = [to_ids(tok, m, c) for (m, c) in ev]

    def eval_loss():
        model.eval()
        total = 0.0
        with torch.no_grad():
            for ids in ids_ev:
                total += float(model(input_ids=ids, labels=ids).loss)
        return total / len(ids_ev)

    base = eval_loss()  # the base model, before any adapter
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    model.train()
    for step in range(STEPS):
        ids = ids_tr[step % len(ids_tr)]
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 10 == 0:
            print("step", step, "loss", float(loss))
    adapted = eval_loss()
    print(f"held-out loss base={base:.4f} adapted={adapted:.4f} margin={MARGIN}")
    if not (adapted < base - MARGIN):
        print("HELD: the adapter does not beat the base on held-out loss; keeping the current adapter")
        return

    os.makedirs(OUTDIR, exist_ok=True)
    model.save_pretrained(OUTDIR)
    tok.save_pretrained(OUTDIR)
    tmp = TARGET + ".new.gguf"
    r = subprocess.run([PY, CONVERTER, OUTDIR, "--base", MODEL, "--outfile", tmp, "--outtype", "f16"])
    if r.returncode != 0 or not os.path.exists(tmp):
        sys.exit("conversion failed; nothing installed")
    if os.path.exists(TARGET):
        shutil.copy2(TARGET, PREV)  # keep the previous adapter for rollback
    os.replace(tmp, TARGET)         # atomic: membrama sees one change and hot-swaps
    print(f"PROMOTED: installed {TARGET} (previous kept at {PREV}); membrama will hot-swap it")


main()
