"""Gate 2 training, text output. Frame t: input = embed(token[t]) + P_user(z_user[t]); target = token[t+1].

    python pipeline/train.py --pack data/pack --mode tiny      # stage 1: tiny random Inkling, plain PyTorch
    python pipeline/train.py --pack /kaggle/input/... --mode unsloth --smoke   # stage 2: real model, QLoRA
Numpy + torch only on the data side. Real model: Unsloth (see Unsloth's Inkling fine-tuning page).
"""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W_PAD, W_EOP, W_WORD = 0.3, 3.0, 1.0      # loss weights per target class (my assumption, not tuned)


class UserProj(nn.Module):
    """64 latent numbers -> model hidden size. Starts small (rms about 0.3), as token embeddings have rms about 1."""
    def __init__(self, d_lat, hidden):
        super().__init__()
        self.fc1, self.norm, self.fc2 = nn.Linear(d_lat, hidden), nn.RMSNorm(hidden, eps=1e-6), nn.Linear(hidden, hidden)
        nn.init.normal_(self.fc2.weight, std=0.3 / math.sqrt(hidden)); nn.init.zeros_(self.fc2.bias)

    def forward(self, z):
        return self.fc2(self.norm(self.fc1(z)))


class Extras(nn.Module):
    """Everything new: user projector, PAD/EOP input shift, and a 2-way head that adds to the PAD/EOP logits."""
    def __init__(self, hidden, d_lat=64):
        super().__init__()
        self.proj = UserProj(d_lat, hidden)
        self.in_delta = nn.Parameter(torch.zeros(2, hidden))
        self.stream = nn.Linear(hidden, 2); nn.init.zeros_(self.stream.weight); nn.init.zeros_(self.stream.bias)


class Pack:
    def __init__(self, root, keys):
        self.d = {}
        for k in keys:
            z = np.load(Path(root) / f"{k}.npz")
            self.d[k] = {n: z[n] for n in ("za", "zb", "ta", "tb")}
        self.keys, self.w = list(self.d), [len(v["ta"]) for v in self.d.values()]

    def window(self, k, role, o, L):
        c = self.d[k]; m, u = ("a", "b") if role == 0 else ("b", "a")
        return c[f"t{m}"][o:o + L + 1], c[f"z{u}"][o:o + L]

    def sample(self, L, B, rng):
        out = []
        for _ in range(B):
            k = rng.choices(self.keys, self.w)[0]; n = len(self.d[k]["ta"])
            out.append(self.window(k, rng.randint(0, 1), rng.randint(0, n - L - 2), L))
        return out

    def eval_windows(self, L):
        return [self.window(k, r, o, L) for k in self.keys for r in (0, 1) for o in range(0, len(self.d[k]["ta"]) - L - 1, L)]


def parts(model):
    """(text model, lm_head) for CausalLM, ConditionalGeneration, and PEFT/Unsloth wrappers of either."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = m.model
    return (inner.language_model if hasattr(inner, "language_model") else inner), m.lm_head, m.logit_softcap


def build_vocab(pack, pad, eop):
    ids = {pad, eop}
    for v in pack.d.values(): ids |= set(np.unique(v["ta"]).tolist()) | set(np.unique(v["tb"]).tolist())
    subset = np.array(sorted(ids)); lut = np.full(int(subset.max()) + 1, -1, dtype=np.int64); lut[subset] = np.arange(len(subset))
    return subset, lut


def forward_loss(model, extras, batch, ctx, train=True):
    lm, head, cap = parts(model)
    dev = ctx["dev"]; pad, eop, lut, subset = ctx["pad"], ctx["eop"], ctx["lut"], ctx["subset_t"]
    toks = torch.from_numpy(np.stack([b[0] for b in batch]).astype(np.int64)).to(dev)
    z = torch.from_numpy(np.stack([b[1] for b in batch]).astype(np.float32)).to(dev)
    z = (z - ctx["z_mean"]) / ctx["z_std"]
    inp, tgt = toks[:, :-1], toks[:, 1:]
    emb = lm.embed_tokens(inp)
    delta = torch.where((inp == pad)[..., None], extras.in_delta[0], torch.where((inp == eop)[..., None], extras.in_delta[1], 0.0))
    emb = emb + (delta + extras.proj(z)).to(emb.dtype)
    h = lm(inputs_embeds=emb, use_cache=False).last_hidden_state.to(extras.stream.weight.device).float()
    W = head.weight[subset.to(head.weight.device)].to(h.device).float()
    logits = cap(F.linear(h, W)).to(h.device)                      # restricted vocabulary (memory); cap may sit on another GPU
    s = extras.stream(h)
    logits = logits.clone(); logits[..., ctx["i_pad"]] += s[..., 0]; logits[..., ctx["i_eop"]] += s[..., 1]
    y = torch.from_numpy(ctx["lut"][tgt.cpu().numpy()]).to(h.device)
    w = torch.where(y == ctx["i_pad"], W_PAD, torch.where(y == ctx["i_eop"], W_EOP, W_WORD)).to(h.dtype)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").reshape(y.shape)
    loss = (ce * w).sum() / w.sum()
    with torch.no_grad():
        pred = logits.argmax(-1); speak_t, speak_p = y != ctx["i_pad"], pred != ctx["i_pad"]
        m = {"ce": ce.mean().item(), "silent_acc": (speak_t == speak_p).float().mean().item(),
             "eop_tp": ((pred == ctx["i_eop"]) & (y == ctx["i_eop"])).sum().item(), "eop_true": (y == ctx["i_eop"]).sum().item(),
             "eop_pred": (pred == ctx["i_eop"]).sum().item(), "pad_share": (y == ctx["i_pad"]).float().mean().item()}
        if not train:      # per frame, for audio_test
            m["raw"] = [t.float().cpu().numpy() for t in (ce, logits[..., ctx["i_eop"]] - logits[..., ctx["i_pad"]], y == ctx["i_pad"], y == ctx["i_eop"], inp == pad)]
    return loss, m


def evaluate(model, extras, pack, ctx, L, max_windows=60):
    ws = pack.eval_windows(L); random.Random(0).shuffle(ws); ws = ws[:max_windows]
    agg = {"ce": [], "silent_acc": [], "tp": 0, "true": 0, "pred": 0, "pad": []}
    model.eval() if hasattr(model, "eval") else None
    with torch.no_grad():
        for i in range(0, len(ws), 2):
            _, m = forward_loss(model, extras, ws[i:i + 2], ctx, train=False)
            agg["ce"].append(m["ce"]); agg["silent_acc"].append(m["silent_acc"]); agg["pad"].append(m["pad_share"])
            agg["tp"] += m["eop_tp"]; agg["true"] += m["eop_true"]; agg["pred"] += m["eop_pred"]
    p, r = agg["tp"] / max(1, agg["pred"]), agg["tp"] / max(1, agg["true"])
    return {"ce": round(float(np.mean(agg["ce"])), 4), "silent_acc": round(float(np.mean(agg["silent_acc"])), 4),
            "always_pad_acc": round(float(np.mean(agg["pad"])), 4), "eop_precision": round(p, 3), "eop_recall": round(r, 3)}


def auc(score, true):
    r = np.empty(len(score)); r[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1); n1 = true.sum()
    return float((r[true].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(true) - n1)))


def audio_test(model, extras, pack, ctx, L):
    """Does the model use the user's audio? Unseen conversations: rank "start now" (EOP against PAD) on frames where the
    model side was silent for 4 frames, with the real user audio and with audio from another conversation."""
    ws = [(k, *pack.window(k, r, o, L)) for k in pack.keys for r in (0, 1) for o in range(0, len(pack.d[k]["ta"]) - L - 1, L)]
    rng = random.Random(1); swap = [rng.choice([w[2] for w in ws if w[0] != k]) for k, _, _ in ws]
    model.eval(); res, out = {}, {}
    for cond in ("real", "swapped"):
        raw = []
        with torch.no_grad():
            for i in range(0, len(ws), 2):
                batch = [(w[1], w[2] if cond == "real" else z) for w, z in zip(ws[i:i + 2], swap[i:i + 2])]
                raw.append(forward_loss(model, extras, batch, ctx, train=False)[1]["raw"])
        ce, q, is_pad, is_eop, silent = [np.concatenate(x) for x in zip(*raw)]
        is_pad, is_eop, silent = is_pad > 0, is_eop > 0, silent > 0
        run = silent.copy()
        for j in (1, 2, 3): run[:, j:] &= silent[:, :-j]
        run[:, :3] = False
        res[cond] = [(q[w][m], is_eop[w][m]) for w in range(len(ws)) for m in [run[w] & (is_pad[w] | is_eop[w])]]
        out[cond] = {"ce": ce.mean(), "ce_pad": ce[is_pad].mean(), "ce_eop": ce[is_eop].mean(), "ce_word": ce[~is_pad & ~is_eop].mean()}
    def score(cond, idx): return auc(np.concatenate([res[cond][i][0] for i in idx]), np.concatenate([res[cond][i][1] for i in idx]))
    every, g = range(len(ws)), np.random.default_rng(0)
    for cond in res: out[cond]["auc"] = score(cond, every)
    boot = [score("real", ix) - score("swapped", ix) for ix in (g.integers(0, len(ws), len(ws)) for _ in range(300))]
    gap, (lo, hi) = out["real"]["auc"] - out["swapped"]["auc"], np.percentile(boot, [2.5, 97.5])
    out = {c: {k: round(float(v), 4) for k, v in d.items()} for c, d in out.items()}
    return {**out, "gap": round(gap, 4), "gap_95": [round(float(lo), 4), round(float(hi), 4)], "windows": len(ws), "pass": bool(gap >= 0.05 and lo > 0)}


def tiny_model(device):
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    real = json.load(open(Path(__file__).resolve().parent.parent / "models/inkling-hf/config.json"))["text_config"]
    real.update(hidden_size=64, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16, swa_head_dim=16,
                swa_num_attention_heads=4, swa_num_key_value_heads=2, intermediate_size=32, n_routed_experts=8, num_experts_per_tok=2,
                local_layer_ids=[0, 1, 3, 4], n_layers_per_attn_res_block=2, rel_extent=64, sliding_window_size=64,
                loop_config={"core_start": 2, "core_end": 4, "num_passes": 2, "gate_rank": 8, "is_varloop": False})
    real.pop("model_type", None)
    return Inkling2LoopForCausalLM(Inkling2LoopTextConfig(**real)).to(device).float()


def unsloth_model(L, rank):
    from unsloth import FastModel
    model, _ = FastModel.from_pretrained(model_name="unsloth/Inkling-2-Mini", max_seq_length=L, load_in_4bit=True, full_finetuning=False)
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True,
                                     finetune_mlp_modules=False, r=rank, lora_alpha=rank, lora_dropout=0, bias="none",
                                     use_gradient_checkpointing="unsloth", random_state=3407)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="data/pack"); ap.add_argument("--mode", choices=["tiny", "unsloth"], default="tiny")
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--seq", type=int, default=256); ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=1); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lr_lora", type=float, default=2e-4); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--smoke", action="store_true", help="10 steps, print memory and step time, no eval"); ap.add_argument("--overfit", type=int, default=0,
                    help="train and test on the first N train conversations (pipeline check)")
    ap.add_argument("--out", default="out"); ap.add_argument("--eval_every", type=int, default=50)
    a = ap.parse_args()
    split = json.load(open(Path(a.pack) / "split.json")); pad, eop = split["pad"], split["eop"]
    train_keys = split["train"][: a.overfit] if a.overfit else split["train"]
    held_keys = train_keys if a.overfit else split["held_out"]
    tr, ho = Pack(a.pack, train_keys), Pack(a.pack, held_keys)
    subset, lut = build_vocab(Pack(a.pack, split["train"] + split["held_out"]), pad, eop)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = tiny_model(dev) if a.mode == "tiny" else unsloth_model(a.seq, a.rank)
    lm, _, _ = parts(model); H = lm.embed_tokens.weight.shape[1]
    allz = np.concatenate([v["za"][::50].astype(np.float32) for v in tr.d.values()])
    edev = lm.embed_tokens.weight.device
    extras = Extras(H).to(edev)
    ctx = dict(dev=edev, pad=pad, eop=eop, lut=lut, subset_t=torch.from_numpy(subset), i_pad=int(lut[pad]), i_eop=int(lut[eop]),
               z_mean=torch.tensor(float(allz.mean()), device=edev), z_std=torch.tensor(float(allz.std()), device=edev))
    base = list(model.parameters()) if a.mode == "tiny" else [p for p in model.parameters() if p.requires_grad]
    params = list(extras.parameters()) + base
    opt = torch.optim.AdamW([{"params": list(extras.parameters()), "lr": a.lr}, {"params": base, "lr": a.lr if a.mode == "tiny" else a.lr_lora}], weight_decay=0.0)
    print(f"mode={a.mode} hidden={H} train_convs={len(train_keys)} vocab_subset={len(subset)} trainable={sum(p.numel() for p in params)/1e6:.2f}M", flush=True)
    rng = random.Random(0); steps = 10 if a.smoke else a.steps; t0 = time.time()
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1.0 - k / steps)   # linear decay to 0
    model.train()
    fixed = tr.eval_windows(a.seq) if a.overfit else None     # overfit: the same windows every pass (eval sees these too)
    seen = 0
    for step in range(1, steps + 1):
        st = time.time(); tot = ce = 0.0
        for _ in range(a.accum):
            if fixed: batch = [fixed[(seen + i) % len(fixed)] for i in range(a.batch)]; seen += a.batch
            else: batch = tr.sample(a.seq, a.batch, rng)
            loss, m = forward_loss(model, extras, batch, ctx)
            (loss / a.accum).backward(); tot += loss.item() / a.accum; ce += m["ce"] / a.accum
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        mem = max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30 if torch.cuda.is_available() else 0
        if step % (1 if a.smoke else 10) == 0 or step == 1:
            print(f"step {step} loss {tot:.4f} ce {ce:.3f} pad_share {m['pad_share']:.2f} step_s {time.time()-st:.2f} peak_gpu_gib {mem:.2f}", flush=True)
        if step == steps:      # save before the last test, so that a failed test does not lose the weights
            Path(a.out).mkdir(exist_ok=True)
            torch.save({"extras": extras.state_dict(), "subset": subset, "z_mean": ctx["z_mean"].item(), "z_std": ctx["z_std"].item(), "pad": pad, "eop": eop}, Path(a.out) / "extras.pt")
            if a.mode != "tiny": model.save_pretrained(str(Path(a.out) / "lora"))
        if not a.smoke and (step % a.eval_every == 0 or step == steps):
            test = evaluate if a.overfit else audio_test
            print("EVAL", json.dumps(test(model, extras, ho, ctx, a.seq)), flush=True); model.train()
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
