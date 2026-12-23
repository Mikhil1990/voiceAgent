"""haru-llama-server with a smaller llama.cpp batch and a silent listening start.

HARU_BATCH: llama.cpp batch (the server has no option for it).
HARU_LISTEN_FRAMES: silent frames added after the prompt, so the model starts in
"listening" state instead of right after the voice clip's EOP (0 turns it off).
"""
import os
import sys

import torch

from haru import prompt as haru_prompt
from haru import session as haru_session
from haru_llama import engine
from haru_llama.server import main

defaults = list(engine.LlamaEngine.__init__.__defaults__)  # threads, context, batch, gpu_expert_layers, library
defaults[2] = int(os.environ.get("HARU_BATCH", "64"))
engine.LlamaEngine.__init__.__defaults__ = tuple(defaults)

LISTEN_FRAMES = int(os.environ.get("HARU_LISTEN_FRAMES", "8"))
_build_prompt = haru_prompt.build_prompt


def build_prompt_listening(config, codec, tokenizer, system_prompt="", reference=None, speak_first=False, generator=None):
    p = _build_prompt(config, codec, tokenizer, system_prompt, reference, speak_first, generator)
    if speak_first or LISTEN_FRAMES <= 0:
        return p
    ref_latents = p.model_latents[p.model_mask] if bool(p.model_mask.any()) else None
    model_tone = haru_prompt._room_tone(codec, reference, ref_latents)
    user_tone = haru_prompt.silence_latent(codec)
    k, dev = LISTEN_FRAMES, p.tokens.device
    return haru_prompt.Prompt(
        tokens=torch.cat([p.tokens, torch.full((k,), config.pad_token_id, dtype=p.tokens.dtype, device=dev)]),
        model_latents=torch.cat([p.model_latents, model_tone.expand(k, -1)]),
        user_latents=torch.cat([p.user_latents, user_tone.expand(k, -1)]),
        model_mask=torch.cat([p.model_mask, torch.ones(k, dtype=torch.bool, device=dev)]),
        user_mask=torch.cat([p.user_mask, torch.ones(k, dtype=torch.bool, device=dev)]),
    )


haru_session.build_prompt = build_prompt_listening

main(sys.argv[1:])
