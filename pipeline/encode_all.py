"""Encode both channels of every Open Yap sample conversation with Haru's codec -> data/latents/<key>.npz (float16 [frames,64])."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yap
from haru.models import load_model
model = load_model(str(Path(__file__).resolve().parent.parent / "models/haru-4b"), device="cuda:0")
out = Path(__file__).resolve().parent.parent / "data/latents"
for key in yap.keys():
    f = out / f"{key}.npz"
    if f.exists(): continue
    t = time.time(); c = yap.load(key)
    n = min(len(c["a"]), len(c["b"])) // yap.FRAME
    np.savez(f, a=yap.encode_latents(model, c["a"][: n * yap.FRAME]).astype(np.float16),
             b=yap.encode_latents(model, c["b"][: n * yap.FRAME]).astype(np.float16))
    print(key, n, "frames", round(time.time() - t), "s", flush=True)
print("done", flush=True)
