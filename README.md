# voiceAgent

An experiment: teach **Inkling 2 Mini** (a mixture-of-experts language model with no audio input) to listen and speak at the same time. There is no voice activity detector, no turn detector and no speech-to-text step.

Every 133 ms, the user's audio is added to the model's text input. The model then predicts one token: stay silent (`PAD`), start to speak (`EOP`), or a word piece. The design follows [Haru](https://github.com/higurashi-ai/Haru).

**Status: research, not a working voice agent.** The speed test passed on one RTX 5060 Ti 16 GB. In a first training test (run 8), the model used the user's audio on conversations it had never seen: real audio beat swapped audio by 0.117 (95% interval 0.100 to 0.138, pass line 0.05). Good turn-taking is not shown yet.

## Start here

- [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md): the design, the gates, the measurements and the open questions
- [docs/fusion.html](docs/fusion.html): how the audio joins the model, with pictures. Download it and open it in a browser
- [Research brief](native_audio_voice_agent_research_brief_claude_code.md): the background and the choice of models

## Code

| Path | What it does |
|---|---|
| `pipeline/yap.py` | Reads two-channel conversations and builds the token stream, one token per frame |
| `pipeline/encode_all.py`, `pipeline/make_pack.py` | Encode the audio with Haru's codec and pack the training data |
| `pipeline/train.py` | Trains a tiny local model, or the real model with QLoRA. Tests if the model uses the audio |
| `pipeline/score.py` | Scores turn-taking offline |
| `pipeline/run_haru_small.py`, `pipeline/export_haru_lm.py` | Run Haru-4B on a 16 GB GPU |
| `gate1/` | Speed test: one model step per 133 ms frame |
| `checks/` | Compares spoken questions with typed questions |
| `kaggle_kernel/` | Runs the training on free Kaggle GPUs. Change the Kaggle names to your own |

## What you must add

The data, the model weights and the third-party code are not in this repository.

- `data/open-yap-sample/sample.tar`: the [Open Yap 1K](https://huggingface.co/datasets/mrfakename/open-yap-1k) sample
- `models/haru-4b/`: [Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B)
- `models/inkling-hf/`: `config.json` and the tokenizer files of [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- `models/inkling/`: the `UD-Q4_K_M` file from [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), for `gate1/` and `checks/`. These also need a llama.cpp build that supports Inkling 2

With the first three in place, and the `haru` package installed:

```bash
python pipeline/encode_all.py
python pipeline/make_pack.py
python pipeline/train.py --mode tiny --seq 1024 --batch 1 --accum 2 --steps 350 --lr 2e-3 --eval_every 175
```

## Credits

`docs/fusion.html` contains a short transcript excerpt from the Open Yap 1K sample (CC-BY-4.0, The Agentic Data Company). Do not try to identify the speakers or clone their voices.

## License

[PolyForm Noncommercial 1.0.0](LICENSE.md). Noncommercial use only; commercial use needs written permission. Third-party code, data and models keep their own licenses.
