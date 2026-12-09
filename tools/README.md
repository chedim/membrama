# tools/train_adapter.py — the corrective LoRA pipeline (gated)

Trains a small LoRA on membrana's recorded c1f pass/fail pairs and **promotes it only if it
beats the base model on a held-out split**, then installs it where membrana hot-swaps it.

## Flow
```
membrama --loop-dataset  →  .membrane/membrama-dataset.jsonl   (prompt, c1f call, result, pass)
        tools/train_adapter.py  →  LoRA (PEFT/MPS) on the passing pairs
                               →  pass-rate eval on a scratch seat: adapter vs base
                               →  PROMOTE only if adapter < base − MARGIN
                               →  convert to GGUF-LoRA, install .membrane/membrama-adapter.gguf (keep .prev)
membrama --lora <that file>  →  hot-swaps between steps (no restart)
```

## Run
Needs a Python env with `torch`, `transformers`, `peft` (the training venv), the HF base model
that membrana runs (`MODEL`), and llama.cpp's `convert_lora_to_gguf.py` (`CONVERTER`).

```sh
STEPS=200 SEQ=320 <venv>/bin/python tools/train_adapter.py
```

Env: `DATASET MODEL CONVERTER OUTDIR TARGET STEPS SEQ LR EVAL_FRAC MARGIN SEED` (see the script header).

## Promote vs hold
- **PROMOTED** — the adapter's executable-c1f pass-rate beats the base (on a scratch seat); it is installed at `TARGET` and membrana
  hot-swaps it. The prior adapter is kept at `TARGET.prev.gguf`.
- **HELD** — no improvement; the current adapter stays (nothing installed). This is the gate doing its job.

## Rollback
```sh
cp .membrane/membrama-adapter.prev.gguf  .membrane/membrama-adapter.gguf   # membrana hot-swaps it back
```

## Notes
- The base (`MODEL`) must be the model membrana actually runs (its GGUF arch); a qwen3 adapter on a
  qwen2.5 base is refused by llama.cpp ("model arch and LoRA arch mismatch").
- Data is what limits quality: the recorder captures every `run_cliff`/`read` with its exact c1f and
  the seat's result. More (and more varied) passing c1f → a better adapter. Mostly `read` so far.

## Pass-rate eval (`tools/eval_pass_rate.py`)
Generates a `read`/`run_cliff` call for held-out prompts with the base model and with the
adapter, executes each on a **scratch** `cliffvm` seat (never the live one), and prints the
pass-rate of each: the real "does it emit c1f that runs" gate.

```sh
N=8 MAXNEW=200 <venv>/bin/python tools/eval_pass_rate.py
```

Measured 2026-12-09 on the then-current data (46 pairs, mostly `read`, a 20-step adapter):
**base = adapter = 0.00** — the model answered these prompts with prose, not an executable
c1f, and the thin adapter did not change that. The harness works (the scratch seat executes:
`1+1`→`2`); what limits it is data and training, not the metric. To make pass-rate move:
render with the same tool set membrana uses (done), feed it many more `run_cliff` (real c1f)
pairs, train longer, and gate promotions on this pass-rate (stricter than held-out loss).
