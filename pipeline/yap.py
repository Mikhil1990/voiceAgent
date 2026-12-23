"""Open Yap 1K sample: load two-channel conversations and build the per-frame streams (frame = 133.33 ms)."""
import io, json, tarfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TAR = Path(__file__).resolve().parent.parent / "data/open-yap-sample/sample.tar"
SR, FRAME = 24000, 3200          # codec rate and samples per frame
FPS = SR / FRAME                 # 7.5 frames per second


def keys():
    with tarfile.open(TAR) as t:
        return sorted(m.name[:-5] for m in t.getmembers() if m.name.endswith(".json"))


def split(held_out=4):
    k = keys()
    return k[:-held_out], k[-held_out:]


def words(key):
    """Word lists of both speakers, without decoding audio."""
    with tarfile.open(TAR) as t:
        d = json.load(t.extractfile(f"{key}.json"))["transcripts"]
    return {ch: [w for w in d[ch]["words"] if w.get("type") == "word"] for ch in "ab"}


def load(key, start_s=0.0, seconds=None):
    """-> {'a': audio24k, 'b': audio24k, 'words': {'a': [...], 'b': [...]}} for the window (times start at 0)."""
    with tarfile.open(TAR) as t:
        meta = json.load(t.extractfile(f"{key}.json"))
        out = {"words": {}}
        for ch in "ab":
            x, sr = sf.read(io.BytesIO(t.extractfile(f"{key}.{ch}.flac").read()), dtype="float32")
            x = resample_poly(x, SR // 1000, sr // 1000).astype(np.float32)  # 48 kHz -> 24 kHz
            a = int(start_s * SR); b = len(x) if seconds is None else a + int(seconds * SR)
            out[ch] = x[a:b]
            end = start_s + (len(out[ch]) / SR)
            out["words"][ch] = [dict(w, start=w["start"] - start_s, end=w["end"] - start_s)
                                for w in meta["transcripts"][ch]["words"]
                                if w.get("type") == "word" and start_s <= w["start"] < end]
    return out


def spans(words, gap=0.3):
    """Merge words closer than `gap` seconds into speech spans [(start, end)]."""
    out = []
    for w in words:
        if out and w["start"] - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], w["end"])
        else:
            out.append([w["start"], w["end"]])
    return [tuple(s) for s in out]


def token_stream(words, tokenizer, pad, eop, n_frames, segment_gap=0.5):
    """Text stream of one speaker: PAD = silent, EOP = start speaking, else a word piece.

    A new segment starts when the gap to the previous word is over `segment_gap` s. EOP sits in the
    frame before the first word. Word pieces fill consecutive frames from the frame of the word start
    (pushed later when the previous word is still being written). Returns (tokens, stats).
    """
    tokens = np.full(n_frames, pad, dtype=np.int64)
    free, late, prev_end, placed = 0, [], None, 0
    for w in words:
        f = int(w["start"] * FPS)
        ids = tokenizer.encode(" " + w["word"].strip(), add_special_tokens=False).ids
        new_segment = prev_end is None or w["start"] - prev_end > segment_gap
        if new_segment and 0 < f < n_frames and free <= f - 1:
            tokens[f - 1] = eop; free = f
        at = max(f, free)
        for i in ids:
            if at >= n_frames: break
            tokens[at] = i; at += 1; placed += 1
        late.append(max(f, free) - f); free = at; prev_end = w["end"]
    return tokens, {"words": len(words), "pieces": placed, "median_delay_frames": float(np.median(late)) if late else 0.0,
                    "p95_delay_frames": float(np.percentile(late, 95)) if late else 0.0}


def encode_latents(model, audio):
    """Haru's codec, frame by frame -> [n_frames, 64] latent means (scaled space not applied)."""
    import torch
    from haru.models.vibevoice_codec import open_stream
    n = len(audio) // FRAME
    s = open_stream(model.codec, 1, "auto"); out = []
    with torch.no_grad():
        for i in range(n):
            out.append(s.encode(torch.from_numpy(audio[i * FRAME:(i + 1) * FRAME])[None].to(model.device)).float().cpu()[0, 0])
    return torch.stack(out).numpy()
