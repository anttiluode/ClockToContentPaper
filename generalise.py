"""Does the clock-head repair generalise across models and to ordinary text? Predictions in PREDICTIONS.md.
python generalise.py MODEL [--pilot]   MODEL in qwen | smol | pythia   -> results_MODEL.json
float32, eager attention. Device: CUDA if free (planned CPU; changed 28 Dec, TF32 off, no effect on method).
"""
import json, os, sys, time
from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {"qwen": "Qwen/Qwen3-1.7B", "smol": "HuggingFaceTB/SmolLM2-1.7B", "pythia": "EleutherAI/pythia-1b-deduped"}
# WikiText-103 raw validation, Salesforce/wikitext revision b08601e04326c79dfdd32d625aee71d232d685c3
WIKI = os.environ.get("WIKITEXT_PARQUET") or hf_hub_download(
    "Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet", repo_type="dataset",
    revision="b08601e04326c79dfdd32d625aee71d232d685c3")
NSEQ, LREP, NPAS, LPAS, BATCH = 48, 50, 32, 128, 8
SCALES = [0.5, 0.67]
torch.set_grad_enabled(False)
torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = "cuda" if torch.cuda.is_available() else "cpu"

key = sys.argv[1]; pilot = "--pilot" in sys.argv
name = MODELS[key]
m = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.float32, attn_implementation="eager")
m.to(DEV).eval(); cfg = m.config
NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads
HD = getattr(cfg, "head_dim", None) or cfg.hidden_size // NH
if key == "pythia":
    layers, rot = m.gpt_neox.layers, m.gpt_neox.rotary_emb
    outproj = lambda L: L.attention.dense
else:
    layers, rot = m.model.layers, m.model.rotary_emb
    outproj = lambda L: L.self_attn.o_proj
BASE_INV = rot.inv_freq.clone()
STATE = {"mode": None, "store": {}, "patch": set()}


def make_hook(i):
    def hook(mod, args):
        x = args[0]
        if STATE["mode"] == "record":
            STATE["store"][i] = x.detach().clone()
        elif STATE["mode"] == "patch":
            hs = [h for (l, h) in STATE["patch"] if l == i]
            if hs:
                x = x.clone(); clean = STATE["store"][i]
                for h in hs:
                    x[..., h * HD:(h + 1) * HD] = clean[..., h * HD:(h + 1) * HD]
                return (x,) + tuple(args[1:])
    return hook


for i, L in enumerate(layers):
    outproj(L).register_forward_pre_hook(make_hook(i))


def set_scale(s):
    rot.inv_freq.copy_(BASE_INV * s)


def run(x, mode, patch=frozenset()):
    STATE["mode"], STATE["patch"] = mode, set(patch)
    return m(x).logits


def ind_score(logits, x):   # number correct in the second copy
    t = torch.arange(LREP, 2 * LREP - 1, device=x.device)
    return float((logits[:, t].argmax(-1) == x[:, t + 1]).sum())


def nll_score(logits, x):   # summed NLL over positions 16..LPAS-1
    lp = torch.log_softmax(logits[:, 15:-1], -1)
    return float(-lp.gather(-1, x[:, 16:, None]).sum())


def data():
    rng = np.random.default_rng(1)
    base = rng.integers(1000, 30000, size=(NSEQ, LREP))
    seqs = torch.tensor(np.concatenate([base, base], 1))
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    text = "\n".join(t for t in pq.read_table(WIKI).column("text").to_pylist() if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[0]
    starts = np.random.default_rng(7).choice(len(ids) - LPAS, size=NPAS, replace=False)
    pas = torch.stack([ids[s:s + LPAS] for s in sorted(starts)])
    return seqs, pas


def main():
    seqs, pas = data()
    if pilot: seqs, pas = seqs[:4], pas[:4]
    seqs, pas = seqs.to(DEV), pas.to(DEV)
    set_scale(1.0); STATE["mode"] = None
    A = torch.stack(m(seqs[:8, :LREP], output_attentions=True).attentions, 1)
    q = torch.arange(10, LREP, device=DEV)
    off1 = A[..., q, q - 1].mean((0, -1)); del A
    order = sorted(((float(off1[l, h]), l, h) for l in range(NL) for h in range(NH)), reverse=True)
    clock = [(l, h) for _, l, h in order[:6]]
    family = {(l, h) for l in range(NL) for h in range(NH) if off1[l, h] > 0.2} | set(clock)
    rng = np.random.default_rng(2)
    draws = []
    for d in range(5):
        dr = []
        for l, _ in clock:
            pool = [h for h in range(NH) if (l, h) not in family and (l, h) not in dr]
            if pool: dr.append((l, int(rng.choice(pool))))
        draws.append(dr)
    allh = frozenset((l, h) for l in range(NL) for h in range(NH))
    arms = {"B": frozenset(), "C": frozenset(clock), "H": frozenset(family),
            **{f"D{d}": frozenset(dr) for d, dr in enumerate(draws)}}
    if pilot: arms["ALL"] = allh
    print(name, "clock", clock, "family", len(family), flush=True)
    res = {"model": name, "pilot": pilot, "clock_heads": clock, "clock_scores": [round(o[0], 3) for o in order[:6]],
           "family": sorted(family), "random_draws": draws, "n_heads": NL * NH, "s": {}}
    t0 = time.time()
    for s in SCALES:
        out = {}
        for task, X, score in (("induction", seqs, ind_score), ("text", pas, nll_score)):
            tot = {"A": 0.0, **{k: 0.0 for k in arms}}
            for b in range(0, X.shape[0], BATCH):
                x = X[b:b + BATCH]
                set_scale(1.0); tot["A"] += score(run(x, "record"), x)
                set_scale(s)
                for k, p in arms.items():
                    tot[k] += score(run(x, "patch", p), x)
                print(f"s={s} {task} batch {b // BATCH} {time.time() - t0:.0f}s", flush=True)
            n = X.shape[0] * ((LREP - 1) if task == "induction" else (LPAS - 16))
            v = {k: t / n for k, t in tot.items()}
            drop = v["B"] - v["A"]   # induction: negative (accuracy falls); text: positive (NLL rises)
            rep = lambda k: (v[k] - v["B"]) / (v["A"] - v["B"]) if drop else float("nan")
            out[task] = {"score": v, "repair": {k: rep(k) for k in arms if k != "B"},
                         "D_mean_repair": float(np.mean([rep(f"D{d}") for d in range(5)]))}
            print(task, json.dumps(out[task]), flush=True)
        res["s"][str(s)] = out
    json.dump(res, open(f"results_{key}{'_pilot' if pilot else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
