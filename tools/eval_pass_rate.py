#!/usr/bin/env python3
"""Pass-rate eval: does the adapter make the model emit c1f that RUNS more often than the base?

For each held-out prompt it asks the model (base, then with the adapter) for ONE tool call
(`read` or `run_cliff`), executes that c1f on a SCRATCH cliffvm seat (never the live one),
and counts a pass when the seat runs it without an error. Prints base vs adapter pass-rate.

Run with the training venv (torch + peft + transformers). Env (defaults):
  CLIFF ~/projects/membrane/dist/seat-memo-flat/bin/cliffvm
  ROOT  ~/projects/membrane/dist/seat-memo-flat
  DATASET ~/projects/membrane/.membrane/membrama-dataset.jsonl
  MODEL ~/models/qwen2.5-7b
  ADAPTER ~/models/membrama-lora-gated        (the PEFT adapter dir the trainer saved)
  N 8   MAXNEW 96   PORT 4111
"""
import os, sys, json, time, socket, subprocess, tempfile, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def env(k, d): return os.path.expanduser(os.environ.get(k, d))
CLIFF = env("CLIFF", "~/projects/membrane/dist/seat-memo-flat/bin/cliffvm")
ROOT = env("ROOT", "~/projects/membrane/dist/seat-memo-flat")
DATASET = env("DATASET", "~/projects/membrane/.membrane/membrama-dataset.jsonl")
MODEL = env("MODEL", "~/models/qwen2.5-7b")
ADAPTER = env("ADAPTER", "~/models/membrama-lora-gated")
N = int(os.environ.get("N", "8")); MAXNEW = int(os.environ.get("MAXNEW", "200")); PORT = int(os.environ.get("PORT", "4111"))

TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read properties of an entity (a c1f clifflet).", "parameters": {"type": "object", "properties": {"id": {"type": "string"}, "props": {"type": "array", "items": {"type": "string"}}}, "required": ["id", "props"]}}},
    {"type": "function", "function": {"name": "run_cliff", "description": "Run a cliffhanger (c1f) program and get its value or error.", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
]


def scratch_seat():
    d = tempfile.mkdtemp(prefix="membrama-eval-")
    p = subprocess.Popen([CLIFF, "serve", "--port", str(PORT), "--data-dir", d, "--root", ROOT, "--fact", "field_derivation=true"],
                         stdout=open(os.path.join(d, "seat.log"), "w"), stderr=subprocess.STDOUT, start_new_session=True)
    tokf = os.path.join(d, "admin.token")
    for _ in range(120):
        time.sleep(0.5)
        if os.path.exists(tokf):
            try:
                socket.create_connection(("127.0.0.1", PORT)).close()
                if open(tokf).read().strip(): return p, d, open(tokf).read().strip()
            except OSError: pass
    p.kill(); sys.exit("scratch seat did not start")


def rpc(token, name, args, timeout=30):
    b = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}).encode()
    s = socket.create_connection(("127.0.0.1", PORT)); s.settimeout(timeout)
    s.sendall(f"POST /mcp HTTP/1.1\r\nHost: t\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {len(b)}\r\nConnection: close\r\n\r\n".encode() + b)
    o = b""
    while True:
        x = s.recv(65536)
        if not x: break
        o += x
    return json.loads(o.split(b"\r\n\r\n", 1)[1]).get("result", {}).get("content", [{}])[0].get("text", "")


def parse_call(text):
    i = text.find("<tool_call>"); j = text.find("</tool_call>", i + 1)
    if i < 0 or j < 0: return None
    try: return json.loads(text[i + len("<tool_call>"):j].strip())
    except Exception: return None


def to_code(call):
    name = call.get("name"); a = call.get("arguments") or {}
    if name == "run_cliff": return a.get("code")
    if name == "read":
        eid = a.get("id"); props = a.get("props") or []
        if not eid or not props: return None
        return "{" + ", ".join(f"'{p}': prop('{eid}', '{p}')" for p in props) + "}"
    return None


def is_pass(res):
    t = res.strip(); tl = t.lower()
    if t == "" or tl.startswith(("error", "refused", "not run")): return False
    if t.startswith("{") and '"$ref"' in t: return False   # a node reference run as "code", not a program
    if t == "null": return False                            # nothing happened
    return True


def rate(model, tok, tasks, token):
    model.eval(); ok = 0
    with torch.no_grad():
        for msgs in tasks:
            text = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").input_ids.to("mps")
            out = model.generate(ids, max_new_tokens=MAXNEW, do_sample=False)
            gen = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=False)
            if os.environ.get("DEBUG") and not getattr(rate, "shown", False):
                rate.shown = True; print("GEN:", repr(gen[:300]))
            call = parse_call(gen); code = to_code(call) if call else None
            if not code: continue
            ok += 1 if is_pass(rpc(token, "run_cliff", {"code": code})) else 0
    return ok / len(tasks)


def main():
    recs = [json.loads(l) for l in open(DATASET) if l.strip()]
    tasks = [[{"role": m.get("role"), "content": m.get("content") or ""} for m in r.get("messages", []) if m.get("role") in ("system", "user")] for r in recs]
    tasks = [t for t in tasks if t]
    random.Random(1).shuffle(tasks); tasks = tasks[:N]
    print(f"tasks={len(tasks)} model={os.path.basename(MODEL)} adapter={os.path.basename(ADAPTER)}")
    seat, d, token = scratch_seat()
    try:
        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, low_cpu_mem_usage=True).to("mps")
        base = rate(model, tok, tasks, token)
        model = PeftModel.from_pretrained(model, ADAPTER).to("mps")
        adapted = rate(model, tok, tasks, token)
        print(f"pass-rate base={base:.2f} adapted={adapted:.2f}")
    finally:
        seat.kill()


main()
