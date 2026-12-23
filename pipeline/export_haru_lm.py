"""Write Haru-4B's language model as a plain Qwen3.5 text checkpoint, for convert_hf_to_gguf."""
import json
import shutil
import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
lm = json.loads((src / "config.json").read_text())["lm"]
lm["architectures"] = ["Qwen3_5ForCausalLM"]
lm["torch_dtype"] = "bfloat16"
(dst / "config.json").write_text(json.dumps(lm, indent=1))
for name in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy(src / name, dst / name)

state = {}
with safe_open(str(src / "model.safetensors"), "pt") as f:
    for key in f.keys():
        if key.startswith("lm."):
            state["model." + key[3:]] = f.get_tensor(key)
save_file(state, str(dst / "model.safetensors"), metadata={"format": "pt"})
print(len(state), "tensors")
