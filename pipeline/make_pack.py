"""Pack latents + Inkling text streams into data/pack/ (numpy only), plus the train/held-out split."""
import json, sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import yap
PAD, EOP = 200007, 200009
tok = Tokenizer.from_file(str(ROOT / "models/inkling-hf/tokenizer.json"))
out = ROOT / "data/pack"; out.mkdir(exist_ok=True)
train, held = yap.split()
for key in yap.keys():
    z = np.load(ROOT / f"data/latents/{key}.npz"); n = len(z["a"]); w = yap.words(key)
    ta, sa = yap.token_stream(w["a"], tok, PAD, EOP, n); tb, sb = yap.token_stream(w["b"], tok, PAD, EOP, n)
    np.savez(out / f"{key}.npz", za=z["a"], zb=z["b"], ta=ta.astype(np.int32), tb=tb.astype(np.int32))
    print(key, n, "frames; late p95 frames", sa["p95_delay_frames"], sb["p95_delay_frames"], flush=True)
json.dump({"train": train, "held_out": held, "pad": PAD, "eop": EOP}, open(out / "split.json", "w"))
