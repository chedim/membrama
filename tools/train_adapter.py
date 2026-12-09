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
PASSRATE_MARGIN = float(env("PASSRATE_MARGIN", "0.0"))   # promote only if adapted pass-rate > base + this
EVAL_N    = int(env("EVAL_N", "8"))
EVAL_MAXNEW = int(env("EVAL_MAXNEW", "200"))
EVAL_PORT = int(env("EVAL_PORT", "4113"))
SEED      = int(env("SEED", "1"))
PY        = env("PY", sys.executable)


def is_junk(call, result):
    """A $ref (a node reference run as "code") or an all-null read is not real work; keep it out of training/eval."""
    name = call.get("name"); t = (result or "").strip()
    if name == "run_cliff":
        return t.startswith("{") and '"$ref"' in t
    if name == "read":
        if t == "null":
            return True
        try:
            o = json.loads(t)
            if isinstance(o, dict) and o and all(v is None for v in o.values()):
                return True
        except Exception:
            pass
    return False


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
        if is_junk(call, r.get("result")):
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


def eval_pass_rate():
    """Run tools/eval_pass_rate.py (base vs this adapter, on a scratch seat); return (base, adapted)."""
    import re
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_pass_rate.py")
    if not os.path.exists(script):
        return None, None
    e = os.environ.copy()
    e.update({"ADAPTER": OUTDIR, "MODEL": MODEL, "DATASET": DATASET, "N": str(EVAL_N), "MAXNEW": str(EVAL_MAXNEW), "PORT": str(EVAL_PORT)})
    r = subprocess.run([PY, script], capture_output=True, text=True, env=e)
    base = adapt = None
    for line in (r.stdout or "").splitlines():
        m = re.search(r"pass-rate base=([0-9.]+) adapted=([0-9.]+)", line)
        if m:
            base, adapt = float(m.group(1)), float(m.group(2))
    if base is None:
        print((r.stdout or "")[-400:]); print((r.stderr or "")[-400:])
    return base, adapt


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
    print(f"held-out loss base={base:.4f} adapted={adapted:.4f} (info only; the gate is pass-rate)")
    # save the candidate so the pass-rate eval can load it, then FREE this model (the eval loads its own; 32 GB)
    os.makedirs(OUTDIR, exist_ok=True)
    model.save_pretrained(OUTDIR)
    tok.save_pretrained(OUTDIR)
    del model
    import gc; gc.collect()
    try: torch.mps.empty_cache()
    except Exception: pass
    base_r, adapt_r = eval_pass_rate()
    if base_r is None:
        print("HELD: the pass-rate eval could not run; keeping the current adapter")
        return
    print(f"pass-rate base={base_r:.2f} adapted={adapt_r:.2f} margin={PASSRATE_MARGIN}")
    if not (adapt_r > base_r + PASSRATE_MARGIN):
        print("HELD: the adapter does not raise the executable-c1f pass-rate; keeping the current adapter")
        return
    tmp = TARGET + ".new.gguf"
    r = subprocess.run([PY, CONVERTER, OUTDIR, "--base", MODEL, "--outfile", tmp, "--outtype", "f16"])
    if r.returncode != 0 or not os.path.exists(tmp):
        sys.exit("conversion failed; nothing installed")
    if os.path.exists(TARGET):
        shutil.copy2(TARGET, PREV)  # keep the previous adapter for rollback
    os.replace(tmp, TARGET)         # atomic: membrama sees one change and hot-swaps
    print(f"PROMOTED: installed {TARGET} (previous kept at {PREV}); membrama will hot-swap it")


main()
