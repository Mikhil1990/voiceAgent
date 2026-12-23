"""Stage 2 smoke test on Kaggle (2 x T4): install as in Unsloth's Kaggle notebook, then the audio-use test (EXPERIMENT_PLAN.md, section 11b)."""
import subprocess, sys

def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("df -h /kaggle/working /tmp | cat")
sh("pip install --upgrade -qqq uv")
import numpy, PIL, torch, torchvision
_np, _pil = f"numpy=={numpy.__version__}", f"pillow=={PIL.__version__}"
_t, _tv = f'torch=={torch.__version__.split("+")[0]}', f'torchvision=={torchvision.__version__.split("+")[0]}'
sh(f"uv pip install -qqq {_np} {_pil} {_t} {_tv} bitsandbytes xformers unsloth")
sh('uv pip install -qqq triton "huggingface_hub>=0.34.0" "datasets>=4.7.0,<5.0.0"')
sh('uv pip install -qqq --no-deps --upgrade "torchao>=0.16.0"')
sh("uv pip install -qqq transformers==5.24.0")
sh("uv pip install -qqq --no-deps trl==1.15.0")
sh('uv pip install -qqq --no-deps --force-reinstall "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo" "unsloth @ git+https://github.com/unslothai/unsloth"')
import glob, os
sh("find /kaggle/input -maxdepth 5 | head -30")
train = glob.glob("/kaggle/input/**/train.py", recursive=True)[0]
pack = os.path.join(os.path.dirname(train), "pack")
C = f"python {train} --pack {pack} --mode unsloth --seq 1024 --batch 1"
sh(f"{C} --steps 350 --accum 2 --lr 1e-4 --lr_lora 3e-5 --eval_every 175 --out /kaggle/working/out_audio")
