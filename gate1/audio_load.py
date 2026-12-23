"""Run Haru's audio parts (codec in, two MLPs, head, codec out) at 7.5 Hz as a stand-in for Inkling's audio side."""
import sys, time, torch, numpy as np
from pathlib import Path
from haru.models import load_model
from haru.models.vibevoice_codec import open_stream
frames = int(sys.argv[1])
m = load_model(str(Path(__file__).resolve().parent.parent / "models/haru-4b"), device="cuda:0")
m.lm = None; torch.cuda.empty_cache()   # only the audio side is wanted here (the LM runs in llama.cpp)
cfg = m.config; dev = "cuda"
s = open_stream(m.codec, 1, "auto")
hid = torch.randn(1, cfg.hidden_size, device=dev, dtype=m.dtype)
noise = torch.randn(1, cfg.latent_dim, device=dev, dtype=m.dtype)
aud = torch.randn(1, cfg.frame_samples, device=dev) * 0.05
print("audio side ready; gpu alloc MiB", torch.cuda.memory_allocated() / 2**20, flush=True)
period = 1 / cfg.frame_rate; xs = []; start = time.perf_counter()
with torch.no_grad():
    for t in range(frames):
        time.sleep(max(0, start + t * period - time.perf_counter()))
        a = time.perf_counter()
        ul = m.codec.sample(s.encode(aud)).float()
        e = m.user_audio_proj(m.scale_latents(ul).to(m.dtype)) + m.model_audio_proj(m.scale_latents(ul).to(m.dtype))
        lat = m.unscale_latents(m.head.sample(hid, noise, 1.0))
        out = s.decode(lat[None]).float().cpu()
        torch.cuda.synchronize(); xs.append((time.perf_counter() - a) * 1000)
xs = np.array(xs)
print(f"audio side: p50={np.median(xs):.1f} p95={np.percentile(xs,95):.1f} p99={np.percentile(xs,99):.1f} max={xs.max():.1f} ms; peak torch MiB={torch.cuda.max_memory_allocated()/2**20:.0f}", flush=True)
