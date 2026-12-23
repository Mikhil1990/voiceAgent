"""Turn-taking scorer (OFFLINE, for tests only; the product has no VAD). Same numbers for a human, Haru-4B and baselines."""
import json, sys, time
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import yap

def clean(segs, min_len=0.2, join=0.3):
    out = []
    for s, e in segs:
        if out and s - out[-1][1] < join: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return [tuple(x) for x in out if x[1] - x[0] >= min_len]

def metrics(user, model, total_s):
    """user, model: lists of (start, end) speech spans in seconds."""
    turns = [(s, e) for (s, e), nxt in zip(user, user[1:] + [(1e9, 1e9)]) if e - s >= 1.5 and nxt[0] - e >= 0.7]
    lat, missed = [], 0
    for s, e in turns:
        on = [m[0] for m in model if e - 0.5 <= m[0] <= e + 5.0]
        if on: lat.append(on[0] - e)
        else: missed += 1
    inside = [(m, u) for m in model for u in user if u[0] + 0.3 < m[0] < u[1]]
    back = sum(1 for (m, _) in inside if m[1] - m[0] <= 1.2)
    barge = sum(1 for (m, _) in inside if m[1] - m[0] > 1.2)
    mins = total_s / 60
    return {"user_turns": len(turns), "answered_%": round(100 * (1 - missed / max(1, len(turns)))),
            "latency_p50_s": round(float(np.median(lat)), 2) if lat else None,
            "latency_p90_s": round(float(np.percentile(lat, 90)), 2) if lat else None,
            "backchannels_per_min": round(back / mins, 2), "long_overlaps_per_min": round(barge / mins, 2),
            "model_talk_%": round(100 * sum(e - s for s, e in model) / total_s)}

def rule_baseline(user, total_s):
    """Respond 2 s after the user is silent for 0.7 s. No overlap, no backchannel."""
    return [(e + 0.7, e + 2.7) for (s, e), nxt in zip(user, user[1:] + [(1e9, 1e9)]) if e - s >= 1.5 and nxt[0] - e >= 0.7]

def run_haru(model, conv, n_frames, seed=0):
    """Play the user channel (b) to Haru-4B. Returns speech spans of Haru, from its decoded audio energy."""
    from haru.session import DuplexConfig, DuplexSession
    rng = np.random.default_rng(0)
    ref = (0.01 * rng.standard_normal(30 * yap.SR)).astype(np.float32)   # no real voice: only timing is scored
    cfg = DuplexConfig(max_frames=n_frames + 1, seed=seed)
    sess = DuplexSession(model, "Haru is having a relaxed chat with a friend.", ref, cfg)
    user = conv["b"][: n_frames * yap.FRAME]
    frames = [sess.start()]
    for i in range(n_frames - 1):
        frames.append(sess.step(user[i * yap.FRAME:(i + 1) * yap.FRAME]))
    rms = np.array([float(np.sqrt(np.mean(f.audio ** 2))) for f in frames])
    thr = max(0.005, 3 * np.percentile(rms, 10))
    act = rms > thr
    segs, s = [], None
    for i, a in enumerate(act):
        if a and s is None: s = i
        if not a and s is not None: segs.append((s / yap.FPS, i / yap.FPS)); s = None
    if s is not None: segs.append((s / yap.FPS, len(act) / yap.FPS))
    toks = sum(1 for f in frames if f.text.strip())
    return segs, {"frames_with_text": toks, "ms_per_frame_p50": round(1000 * float(np.median([f.seconds for f in frames[1:]])), 1)}

if __name__ == "__main__":
    minutes, offset = float(sys.argv[1]), float(sys.argv[2])
    from haru.models import load_model
    model = load_model(str(yap.TAR.parents[2] / "models/haru-4b"), device="cuda:0")
    _, held = yap.split()
    rows = []
    for key in held[:3]:
        conv = yap.load(key, offset, minutes * 60)
        n = len(conv["b"]) // yap.FRAME; total = n / yap.FPS
        user = clean(yap.spans(conv["words"]["b"]))
        human = clean(yap.spans(conv["words"]["a"]))
        t0 = time.time(); hs, info = run_haru(model, conv, n)
        res = {"conv": key, "seconds": round(total), "human (speaker a)": metrics(user, human, total),
               "Haru-4B": metrics(user, clean(hs), total), "always silent": metrics(user, [], total),
               "rule (reply 0.7 s after pause)": metrics(user, rule_baseline(user, total), total), "haru_info": info}
        rows.append(res); print(json.dumps(res, indent=1), flush=True)
    json.dump(rows, open(yap.TAR.parents[2] / "pipeline/haru_baseline.json", "w"), indent=1)
