# Experiment plan: no-VAD, full-duplex voice model on Inkling 2 Mini

Date: 21 December 2026. Replaces the old `EXPERIMENT_PLAN.md` outline in section 9 of the brief.
Status: **PLAN ONLY. Nothing here is approved for spending.** No GPU rental, no large download, no training until you say so.

Labels used in this file:
- **MEASURED** = measured on this PC (RTX 5060 Ti 16 GB, 32 GB RAM) in this project.
- **CLAIM** = said by the model authors or a web page. Not checked here.
- **ESTIMATE** = my calculation. It can be wrong. The assumptions are shown.
- **UNVERIFIED** = I did not check it.

---

## 1. Decisions and assumptions

Decided by you:
- No VAD, no turn detector, no push-to-talk in the product. The model decides on every frame: stay silent or speak.
- Moshi-style: user audio, own audio and own text run as parallel streams, one step per frame.
- Backbone: Inkling 2 Mini (a MoE model). `UD-Q4_K_M` is the run format, not the training format.
- No speech-to-text step in the product. Audio goes directly into the model.
- Local use on the RTX 5060 Ti 16 GB. English first, with Indian English.
- Haru-4B is too small as the final model. It is the reference.
- Test everything possible locally first. Then train with the **minimum** GPU spend to validate the idea.

You did not answer these yet, so I **assumed** them. Tell me if one is wrong:

| # | Question | Assumed answer | What changes if wrong |
|---|---|---|---|
| 2 | Budget and deadline | **Staged: $0 first (free Kaggle), then a hard cap of $5 for the first paid test.** Stop and ask before any more money | A bigger budget allows more data, more runs and Gate 3 sooner |
| 3 | Commercial use | No. Personal/research for now | Commercial use removes LDC data, NC data and the VibeVoice codec until the licence is clear (see section 6 and 9) |
| 4 | Topics and tools | General chat, no tools, no facts needed | Tools need function-call text in the text stream. It is a later stage |
| 5 | Speech output first? | No. Text output first (Gate 2), speech in Gate 3 | Speech from the start means one bigger, harder run |

---

## 2. What we know now

| Fact | Label |
|---|---|
| Haru-4B does no-VAD full duplex on this PC. It yielded to interruption with headphones (Gate 0 passed, your own test) | MEASURED |
| Haru-4B step time 36-40 ms per frame on this GPU, with slow fallback kernels. Server log: 207 ms audio delay, 260 ms of audio missed in 34 s | MEASURED |
| Haru audio parts alone: codec encode 5.0 ms (2.5 with Triton), decode 3.9 ms (2.3), head 2.1 ms. Weights: codec 1.3 GB, head 0.7 GB, two MLPs 0.03 GB | MEASURED |
| Inkling `UD-Q4_K_M` accepts **embeddings as input** in the patched llama.cpp. One step per frame, 4,500 steps, no crash | MEASURED |
| Inkling alone: 26 ms/step (4 CPU expert layers), 34.5 ms (8). Both p50 | MEASURED |
| **Combined test** (Inkling with 12 CPU expert layers + Haru audio parts, both at 7.5 Hz, 10 min): Inkling p50 69.8 / p95 73.6 / p99 77.9 ms; audio parts p50 7.4 / p95 12.8 ms; 99.98% of Inkling steps under 133 ms; no drift (68.0 to 68.9 ms); 12.9 GB GPU in use | MEASURED |
| One step of each part was very slow (766 ms and 2,618 ms). Cause not checked. Probably start-up | MEASURED, cause UNVERIFIED |
| The 12-layer step (70 ms) was slower than my 42 ms guess. Likely GPU/CPU sharing between the two programs | cause UNVERIFIED |
| A 64-token batch needs a 3.5 GB buffer at 12 CPU layers and did not fit next to the audio parts. Use `n_batch = 1` in the live loop | MEASURED |
| Inkling does **not** normalize raw embeddings. It applies `tok_norm` to text tokens only (`inkling2.cpp`) | MEASURED (read from source) |
| KV cache: 720 MiB for 4,608 positions, so about 0.16 MiB per frame. A 30-minute session (13,500 frames) is about 2.2 GB | ESTIMATE from one log line |
| Inkling: 26.4B parameters, 3.4B active, 24 layers, middle 12 run 3 times (48 passes), hidden 2304. Text and images in, no audio | CLAIM (model card) |
| Unsloth QLoRA: 22 GB minimum; 25.7 GiB at 1,024 tokens and 29.4 GiB at 2,048 tokens on an A100 80 GB, LoRA r=16 on attention and routed experts | CLAIM ([Unsloth docs](https://unsloth.ai/docs/models/inkling-2-mini/fine-tuning)) |
| Hugging Face's Inkling code (`inkling2_loop` in the installed `transformers`) **accepts `inputs_embeds`**. Its `embed_norm` is inside `embed_tokens`, so `train.py` already gets normalized text embeddings. In llama.cpp we must apply `tok_norm` ourselves (corrected 23 Dec) | MEASURED (read from source) |
| Unsloth on Kaggle: 2 x T4 works (layers split over both cards). About 27 s per step at 1,024 tokens, batch 1 x 4, so roughly 150 positions per second. 24 GB cards peak at 21.1 GB at 1,024 tokens. L4: 5.0 s per step. Weights load from the 16-bit checkpoint (about 53 GB) and are quantized on load to 14.5 GiB | CLAIM ([Unsloth docs](https://unsloth.ai/docs/models/inkling-2-mini/fine-tuning)) |
| Unsloth's own wrapper with our custom embeddings is not tested. Plain HF accepts them, Unsloth may patch the forward pass | UNVERIFIED |
| Haru-4B: Qwen3.5-4B backbone, 40M hours of speech, 13M hours two-channel, 256 B200 GPUs for about 8 days | CLAIM ([Haru blog](https://blog.higurashi.ai/melte/haru4b/)) |
| Haru-122B uses the MoE version of Qwen3.5 with the same recipe | MEASURED (read in `haru/models/haru.py`) |
| H100 rental: about $2-6 per GPU-hour. B200: about $4-9 | CLAIM (several price pages, late November 2026, mixed quality) |
| I did **not** find the unofficial `yoospeech/haru_self` project in a web search. It may not exist or may be private | UNVERIFIED |

Verdict on Gate 0 and Gate 1: both **pass**. The idea is not blocked by speed or memory. The open risk is training.

---

## 3. Frame layout (one frame = one position = 133.33 ms)

Copied from how Haru works (code read, `haru/models/haru.py`, `session.py`, `prompt.py`).

```
At frame t (3200 samples at 24 kHz):

 user mic audio  --codec encode--> z_user[t]  (64 numbers) --P_user--> \
 own audio (last frame) ---------> z_own[t]   (64 numbers) --P_own---->  + --> x[t] --> Inkling --> h[t]
 own text token (last frame) --embed--> tok_norm ------------------------> /                         |
                                                                                text logits <--------+  predicts tok[t+1]
                                                                                head(h[t]) -> z_own[t+1] -> codec decode -> speaker
```

- **Sum, not interleave.** The three streams add up in one position. Context is 7.5 positions per second.
- **Text stream values:** `PAD` = stay silent. `EOP` = "start speaking now". Any other token = a word piece being spoken. (Haru ids: PAD 248076, EOP 248071. Inkling needs its own two ids, chosen from unused special tokens, so the vocabulary does not change.)
- **Haru's prompt order:** system prompt tokens, then the voice-reference frames (text stream `PAD ... PAD EOP`), then the live frames.
- **Output at frame t predicts frame t+1.** The text token comes from the output embedding. The audio latent comes from the head.
- **Inkling change (new):** raw embeddings skip `tok_norm`. So `x[t] = tok_norm(E[tok]) + P_user(z_user) + P_own(z_own)` is built **outside** llama.cpp (in Python) and sent as an embedding. We need `token_embd` and `tok_norm` weights from the GGUF. `haru_llama/gguf_tensors.py` already reads GGUF tensors the same way.
- **Gate 2 (text only):** `P_own` and the head are not used. Own-audio input is zero. Output is the text stream only.
- **First-step detail:** Haru's bridge needed a patch (`hidden_states_only.patch`) to return the hidden state. I have **not** checked which hidden state Inkling's `llama_get_embeddings_ith` returns (before or after the output norm). This must match training. It is the first test in step 1 of section 12.

### How it fits Inkling's loop and cache
- Embedding goes in before layer 0 ("pre-loop injection", alternative 1 in the old brief). Why: it is the same as Haru, which is proven, and it needs no change to the loop.
- The 3 passes of the middle 12 layers run inside one `llama_decode` call. One frame = one call = one position. Nothing in the live loop knows about the passes.
- Cache: one KV entry per frame, about 0.16 MiB per frame (ESTIMATE). A session longer than about 30 minutes needs KV quantization or a window. This is a product limit, not a Gate limit.
- Fallback if Gate 2 fails and the cause is "audio gets lost before the loop": try the old alternatives (per-loop memory, residual adapter). Do not start with them.

---

## 4. What to freeze and what to train

| Part | Gate 2 (text) | Gate 3 (speech) | Why |
|---|---|---|---|
| Codec (Haru's VibeVoice) | frozen | frozen | Already trained. Licence open (section 9) |
| `P_user` MLP (64 to 2304) | **train** | train | New. Must learn Inkling's embedding space |
| `P_own` MLP | not used | **train** | New |
| PAD / EOP embeddings | **train** | train | New meaning for 2 existing tokens |
| Inkling attention LoRA (r=16) | **train** | train | Needed to read audio-shaped input. Cheapest LoRA |
| Inkling expert LoRA | off (ablation only) | maybe | Costs more memory. Unsloth benchmarked attention + experts, so it is possible |
| Inkling base weights | frozen (4-bit) | frozen | QLoRA keeps memory low |
| Text output embedding | frozen | frozen | Keeps old knowledge |
| MeanFlow head (2304 in) | not used | **train** (flow matching, then 1-step distill) | New. Haru's head is sized for 2560, so it cannot be reused as is |

Text-only rehearsal data (plain text, no audio) is mixed in at about 10-20% to protect Inkling's reasoning. This is what Haru did (CLAIM). The ratio is my ESTIMATE.

**Inkling's "reasoning does not turn off" problem:** the live stream has no chat template and no hidden thinking pause. Plan: train targets contain no think tags, and the sampler bans any think/special tokens at run time. The model still has 3 loop passes per frame as its only "thinking". Risk: low-medium. Check in Gate 2 that no think tokens appear.

---

## 5. Gates (cheapest first)

Old Gates 0-1 are done. Gate 2 is split so that you pay only after the cheap local steps work.

| Gate | Question | Where | Cost | Pass | Stop / change |
|---|---|---|---|---|---|
| 0 | Does Haru-4B feel right live? | local | $0 | **PASSED** (your test) | - |
| 1 | Can Inkling + audio parts run one frame per 133 ms? | local | $0 | **PASSED** (section 2) | - |
| 1b | Can Inkling understand speech at all? (audio-bridge check, turn-based, not duplex) | local | $0 | Spoken answers match typed answers on `checks/questions.tsv` clearly better than chance | Not a blocker. Only a sign. Waiting for your recordings |
| 2-local | Does the **whole data + scoring pipeline** work, scored on Haru-4B first? **MOSTLY DONE (section 11a): token stream, scorer, codec latents, Inkling ids. Parity test still open** | local | $0 | Haru-4B gets sensible numbers on the metrics of section 11. These numbers become the target for Inkling | Fix the metrics before paying for anything |
| 2-parity | Do llama.cpp and the training code give the same hidden state for the same embedding input? | local + one download | $0 + disk | Max difference small (set after seeing quantization noise) | If not equal, training will not transfer to the Q4 file. Stop and fix |
| 2a | Can the pipeline **overfit** a few short conversations (about 3-5, 1,024-position chunks, about 100 steps = about 45 min on Kaggle)? | free Kaggle (2 x T4) if it fits, else the paid card | $0 (or about $1-2) | Loss near zero; model repeats the training turn-taking exactly | Pipeline bug. Do not scale. If Kaggle cannot load the model, go to 2b-paid |
| 2b-free | Does it **generalize**? Train on about 12 of the 16 Open Yap sample conversations (about 6.7 h), test on 4 unseen ones. Text output | free Kaggle (2 x T4) | $0 (about 1-2 h of GPU if the 150 positions per second CLAIM holds: 6.7 h x 27,000 frames x 3 passes = 0.54M positions) | Beats both baselines on the held-out 4 | If it fails, check the list below before paying |
| 2b-paid | Same, with more data (Open Yap full on request, or otoSpeech 280 h), 20-50 h | 1 rented 48 GB card (80 GB if Unsloth fails), about 3-5 h | **hard cap $5** | On unseen conversations beats both baselines (section 11) | At the cap: stop, report, decide. See "if Gate 2b fails" |
| 3 | Can it speak with its own voice? Train head on frozen codec | 1-4 rented GPUs, days | about $100-700 | Clear speech (scored offline) and yields when interrupted | Fall back to a TTS stopgap only for demos. It adds a turn boundary |
| 4 | Is full-scale training worth it? | decision | see section 7 | Decide from 2b and 3 | - |

Gate 2b metric thresholds are **my proposal**. Change them after Gate 2-local shows what Haru-4B reaches.

**If Gate 2b fails**, check in this order (cheap to expensive):
1. Parity (`tok_norm`, hidden state choice). A wrong scale makes the audio look like noise to Inkling.
2. Data alignment (text vs audio offset by a frame or two).
3. Too little data: try 2x data before changing the design.
4. Audio gets lost before the loop: try per-loop memory.
5. Then reconsider the backbone (Haru-4B fine-tune, or a different MoE).

---

## 6. Data (two-channel conversation)

Need per conversation: separate audio for each speaker, plus word text with times for each speaker (to build the PAD/EOP/word stream).
Word times come from forced alignment **offline, only to make labels**. No speech-to-text runs in the product. (This is a training aid. It does not break your "no STT step" rule, but you should know it is used.)

| Source | Size | Channels | Licence | Status |
|---|---|---|---|---|
| Fisher English (LDC) | about 2,000 h (CLAIM, survey paper) | 2 (telephone, 8 kHz) | LDC User Agreement for Non-Members ([LDC](https://catalog.ldc.upenn.edu/LDC2005S13)). Paid | VERIFIED page. Price not checked |
| Switchboard-1 (LDC) | about 260 h | 2 (telephone) | Same LDC terms ([LDC](https://catalog.ldc.upenn.edu/LDC97S62)). Paid | VERIFIED page. Price not checked |
| AMI meeting corpus | about 100 h | headset per speaker, but multi-party | **Sources disagree:** CC BY 4.0 on the Hugging Face card and voxkitchen; CC BY-NC-SA on OpenSLR. Check the licence file in the download ([AMI](https://groups.inf.ed.ac.uk/ami/download)) | CONFLICT |
| CANDOR | about 850 h video calls (CLAIM, survey) | 2 | Not found | UNVERIFIED |
| Seamless Interaction | large | 2 | I recall non-commercial | UNVERIFIED |
| Open dual-track set ([arXiv 2509.04093](https://arxiv.org/html/2509.04093v1)) | 35 conversations in total, **only 8 English** (about 14 speakers) | 2 | CC BY 4.0 (CLAIM, from the paper) | Hosted on ScienceDB. I could not confirm the link. Too small for 2b. Fine for the 2a overfit test |
| **Open Yap 1K sample** ([card](https://huggingface.co/datasets/mrfakename/open-yap-1k)) | **8.92 h, 16 conversations** (MEASURED from the files) | 2 separate mono FLAC files, 48 kHz, **word-level start/end times per speaker** (MEASURED) | CC-BY-4.0, not gated (MEASURED from card and `LICENSE.txt`) | **Downloaded** to `data/open-yap-sample/` (1.9 GB). Speakers: US, GB, and a few other countries, **no Indian English** (MEASURED). Rider: do not identify speakers and do not clone their voices. Matters in Gate 3 |
| Open Yap 1K full | 1,000 h, 1,602 conversations (CLAIM, card) | 2, 48 kHz | Free incl. commercial, "on request" under a data use agreement (CLAIM) | Not requested. Need your OK to send the request |
| otoSpeech full-duplex 280 h ([HF](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h)) | about 280 h (CLAIM) | 2 (stereo FLAC, 48 kHz) | CC BY 4.0 (CLAIM, from the API), gated with automatic approval | Card text is locked, so word times are UNVERIFIED |
| Indian English two-channel | none known | - | - | **GAP**. Needs own recordings or synthetic data later |

Notes:
- Telephone data is 8 kHz. The codec runs at 24 kHz. Quality is lower. Fine for turn-taking tests, not good for Gate 3 speech quality.
- For Gate 2 (text only), 100-300 hours is enough to test. This is about 2.7-8 million frames per pass (ESTIMATE: 100 h x 3,600 s x 7.5 = 2.7M).
- **No dataset is downloaded.** I need your OK per dataset, especially paid ones.

---

## 7. Cost (ESTIMATE, assumptions shown)

Assumptions: H100 80 GB at $2-6 per GPU-hour. Training speed for 4-bit QLoRA on Inkling at 1,000-3,000 positions per second (my guess; Unsloth did not publish tokens per second in what I read). Three passes over the data. Debug runs add 3-5x.

| Stage | Data | GPU-hours | Cost |
|---|---|---|---|
| 2a overfit | 20 conversations | 1-2 (free Kaggle, or paid) | $0-2 |
| 2b-free generalize | 6.7 h train, 3 passes, about 0.54M positions | about 1-2 on Kaggle | $0 |
| 2b-paid generalize | 20-50 h, 3 passes, about 1.6M-4M positions | 1-3 per run, 3-5 with setup and one failed run | **$5 cap** ($3-12 if uncapped) |
| 3 speech head | 300-1,000 h | 40-120 | $80-720 |
| Mid-scale (not planned) | 10,000-20,000 h on 8 GPUs for 7 days | about 1,350 | about $2,700-8,100 |
| Haru-scale (not planned) | 40M h | about 49,000 B200-hours (256 x 8 days x 24 h) | about $200k-440k at $4-9 |

- **The first stage costs $0-5.** It covers Gate 2a and a small Gate 2b. It does not cover Gate 3 or scale-up.
- **Budget rules:** (1) prepare and test everything on this PC first, with a Haru-4B dry run, so rented time is only for training. (2) 48 GB card first. Check in the first hour that Unsloth accepts our embedding input. If not, stop and tell you before renting an 80 GB card. (3) Download the model on the rented machine, not through this PC. (4) Count time from the first minute of rent. Stop at the cap, even in the middle of a run. (5) Save checkpoints and logs before shutting down.
- **Kaggle (CLAIM):** Unsloth's docs say Inkling QLoRA fits two T4 cards at about 27 s per step (about 150 positions per second). That is only enough for the tiny overfit test, not for 20-50 hours (about 7 h per pass at that speed). Kaggle gives about 30 free GPU-hours a week (not checked). The notebook loads the 16-bit checkpoint (about 53 GB) and quantizes on load. Whether Kaggle's disk handles it is not checked, but Unsloth ships a working Kaggle notebook.
- **Data is now free and downloaded for the first test.** Only the paid 20-50 h stage needs more data, which is free but needs a request or a login.
- **What $5 cannot show:** whether turn-taking generalizes well. A 20-50 hour result is a rough sign only.
- Data cost is not included. LDC fees are not checked.
- PersonaPlex's 3,500 hours worked only because it started from Moshi, which already did full duplex. Do not use it as proof for Inkling.
- Real risk: the 1,000-3,000 positions/s guess is wrong by 3x either way. Gate 2a measures the real speed in the first hour. Then I redo this table before you spend more.

---

## 8. Haru-4B as helper

| Use | How | Value | Risk |
|---|---|---|---|
| **Scorer calibration** | Run the Gate 2 metrics on Haru-4B first | Tells us what "good" looks like. Sets thresholds. Free, local | Haru-4B is only a base model |
| **Timing teacher** | Feed user-channel audio to Haru-4B, record its PAD/EOP timeline | Cheap turn-taking labels for any single-channel speech | Copies Haru's mistakes. Its text is weak |
| **Synthetic data maker** | Haru-4B talks to recorded user speech. Save both channels | Unlimited two-channel data, including Indian English users | Quality limited. Needs the voice-reference rules. Use only voices you may use |
| **Codec** | Use Haru's VibeVoice codec | Saves months | Licence question open ([issue 19](https://github.com/higurashi-ai/Haru/issues/19)) |
| **Local fine-tune test** | LoRA on Haru-4B fits 16 GB (ESTIMATE) | Tests the training code and scorer on a model that works, before renting | Not Inkling. Does not prove Inkling will learn |

Rule: teacher text must not become Inkling's knowledge. Use Haru for **timing** (when to speak), and use real transcripts or Inkling's own text for **content**.

---

## 9. Licences (if this ever becomes a product)

| Part | Status |
|---|---|
| Inkling 2 Mini | GGUF repo says Apache-2.0. Upstream terms not checked (UNVERIFIED) |
| Haru code and weights | Apache-2.0 (CLAIM, model card) |
| VibeVoice codec inside Haru | Open question about research-only terms. UNVERIFIED |
| LDC data | Paid user agreement. Commercial terms not checked |
| Seamless, CANDOR | Not checked |
| Moshi Mimi codec (CC-BY, my recollection) | A possible licence-clean codec. UNVERIFIED. It is 12.5 Hz, not 7.5 Hz, so it costs more steps per second |

For research now: fine. Before any product: replace what is open.

---

## 10. Stop the bot hearing itself

| Stage | How |
|---|---|
| Now | **Headphones.** Your Haru test showed the model reacts to its own voice without them |
| Next | Browser echo cancellation on the live path (WebRTC path of the Haru server has it as an option; not tested) |
| Later | Train with **echo augmentation**: add a delayed, filtered copy of the model's audio into the user channel. The model learns to ignore it. Do this in Gate 3 data |
| Never | A VAD to gate the mic. It breaks the no-VAD rule |

---

## 11. Measuring turn-taking without VAD in the product

Scoring is done **offline**, after the session. An offline tool may use word times from the dataset. The product never uses it.

| Behaviour | Measure | Source of truth |
|---|---|---|
| Turn start | Delay from the end of a user turn to the model's first word. Compare with the human gap in the data. Also: share of user turns the model never answered in 3 s | Dataset word times |
| False start | Model speaks while the user has the floor and there is no overlap in the original | Dataset word times |
| Interruption | Play a recorded user sentence over the model's speaking. Time until the model's text stream goes to PAD. Target under 400 ms (my proposal) | Synthetic test, scripted |
| Backchannel | Rate of short words ("mm-hm", "yeah") placed inside user speech, against the rate in the data | Dataset word times |
| Silence | Share of frames with PAD when the user is talking and the original model channel was silent | Dataset |
| Baselines | (a) always silent, (b) a simple energy-threshold rule. Used **only** as comparison for scoring | - |
| Reference | Haru-4B on the same set | Gate 2-local |
| Speech quality (Gate 3) | An offline speech-to-text on the output gives word error rate. Scoring only | Offline |
| Time | p50 / p95 / p99 frame time and share of late frames, from the Gate 1 tool | Measured live |

Known weakness: the scorer uses an energy or word-time reference to judge the model. That is fine for a test, but it can be wrong in overlapping speech. A short human listening check (you, 20 clips) stays in every gate.

---


### 11a. Gate 2-local result so far (MEASURED, 21 Dec 2026)

Code: `pipeline/yap.py` (load, spans, text stream, codec latents) and `pipeline/score.py` (scorer). Results: `pipeline/haru_baseline.json`.
- **Text stream** (Haru's tokenizer, 4-minute clip): 340 words became 467 word pieces. 73% PAD, 26 EOP markers, 95% of words within 1 frame of their true start. My own convention (EOP the frame before a segment of speech; word pieces from the word's frame onward). Haru's exact training convention is not public, but its output uses a different layout (section 11b, review).
- **Split:** 12 train, 4 held-out conversations (sorted by key). Held-out use only for scoring.
- **Scorer on Haru-4B** (3 held-out conversations, 4 minutes each, user = channel b, 35.7 ms per frame). Haru played the user channel; "human" is the real speaker a in the same clip:

| Per clip | human | Haru-4B | rule baseline | silent |
|---|---|---|---|---|
| Questions answered | 14-79% | 53-88% | 100% | 0% |
| Reply delay p50 | 0.6-2.2 s | 0.6-1.3 s | 0.7 s | - |
| Short words inside user speech, per min | 1.0-1.5 | 1.0-8.0 | 0 | 0 |
| Long overlaps per min | 0.3-3.0 | 2.5-9.0 | 0 | 0 |
| Talk share | 4-47% | 56-66% | 12-16% | 0% |

- **Reading:** Haru-4B's reply delay looks human-like, but in two of three clips it talks over the user more and talks more than the human did. The rule baseline never overlaps and never makes short words, so "beating the baseline" must include those two numbers, not only the answer rate.
- **Weak points (not checked):**
  - Only 3 clips of 4 minutes. Too few for firm numbers.
  - The human in a clip may just be listening (talk share 4%), so "answered" is not an exact target.
  - Haru's speech is found from audio energy with a fixed rule, and I did not check it by listening. Haru used a noise clip as its voice, not a real voice, so its audio may be odd.
  - Haru is an assistant-style model, the data is friends chatting. Roles differ.
- **Codec latents done:** all 16 conversations, both channels, `data/latents/*.npz` (59 MB). 240,895 frames per channel = 8.92 h. Raw latent rms is 3.2-4.8, so the input MLP needs scaling (Haru has `latent_scale` and `latent_bias` for this). Script: `pipeline/encode_all.py`. Encoding the whole set took about 25 minutes.
- **Inkling ids chosen:** `PAD` = 200007 and `EOP` = 200009 (both `<|unused_...|>` in `tokenizer.json`, 45 unused tokens exist). Ban `<|content_thinking|>` (200008) and other message tokens at run time. Tokenizer saved in `models/inkling-hf/`.
- **Hidden state (MEASURED, read from `inkling2.cpp`):** `llama_get_embeddings` returns the state **after `output_norm`**, the same as Haru's bridge. Logits come from a separate, untied `output.weight` (Q8_0, 469 MiB), so llama.cpp can give both text logits and the head input. No patch needed.
- **Embedding scale (MEASURED from the GGUF):** token embeddings have rms about 1.0, and after `tok_norm` about 0.9-1.4. So the audio projector output should start at a similar or smaller scale. `token_embd` (Q8_0) and `token_embd_norm` (F32) are readable with the `gguf` package. The `tok_norm` epsilon is my assumption.
- **Still open for Gate 2-parity:** compare llama.cpp against the Hugging Face model on the same embedding input. This needs the Hugging Face checkpoint (about 53 GB). Not downloaded.
- **Thresholds for Gate 2b** are still my proposal. Use these numbers only as a rough range.

### 11b. Gate 2 stage 1 and stage 2 results (MEASURED, 21 Dec 2026)

Code: `pipeline/train.py` (training), `pipeline/make_pack.py` (packs latents and Inkling text streams into `data/pack/`), `kaggle_kernel/` (Kaggle script). The Kaggle login and CLI come from the Gemma repo (see memory note `reference-kaggle-cli`).
- **Stage 1 (local, tiny random Inkling, plain PyTorch): passed.** Overfit on one conversation: held-out-on-itself cross-entropy 0.046, silent/speak accuracy 99.3% (always-PAD gives 76%), EOP recall 100%, precision 75%. Caveat: a tiny model can also memorize from the text history alone, so this proves the loop trains, not that the audio helps.
- **Stage 2 smoke on Kaggle (2 x T4, real Inkling via Unsloth QLoRA): passed.** After two small fixes (dataset path, device mix-up between the two cards):
  - Unsloth loads Inkling and **accepts our custom embeddings** (`inputs_embeds` through its patched model). This was the biggest unknown.
  - Load took about 2 minutes. Model placed on both cards (7.3 and 6.9 GiB).
  - 10 steps at 1,024 positions, batch 1: **about 7.5-8 s per step** (about 130 positions per second), **peak 10.6 GiB per card** of about 14.5. So 2,048 positions probably fits. Not tested.
  - Trainable: 14.2M (LoRA on attention, user projector, PAD/EOP shifts and head). Experts not trained.
  - The 10 loss values are noise (lr 1e-3, no meaning).
- **Gate 2a overfit, run 6 (22 Dec 2026, lr 3e-4/1e-4): FAIL, but better than run 5.** Same setup as run 5, lower learning rates. EVAL ce 1.109 (step 50), 0.731 (step 100), 1.289 (step 150). EOP precision/recall 0.052/0.589, 0.144/0.507, 0.073/0.986. silent_acc 0.777, 0.828, 0.654 (baseline 0.773). The model now learns EOP (run 5 never did) and ce reached 0.73 at step 100, but then it got worse: at step 150 it says EOP too often and silent_acc fell below the baseline. Train loss 0.30 to 1.57 in the last 20 steps (**corrected 23 Dec:** these are different windows, not noise. All 7 window pairs ended lower than they started, but one rose again at step 150). No crash, no NaN. 16.4 s/step, peak 10.65 GiB, 2558 s total. Reading: lower LR helps, but training is still unstable. Output: `data/kaggle_out/run6/`.
- **Gate 2a overfit, run 7 (22 Dec 2026, lr 1e-4/3e-5 + linear decay): PARTIAL.** Same setup, lower learning rates, learning rate falls linearly to 0 (new in `train.py`). EVAL ce 1.071 (step 50), 0.879 (step 100), 0.834 (step 150): falls at every check, stable (run 6 ended at 1.289). EOP precision/recall 0.124/0.151, 0.299/0.452, 0.277/0.719. silent_acc 0.814, 0.826, 0.826 (baseline 0.773). Still far from the pass line (ce 0.1, EOP P/R 0.8, silent 0.98), and the train loss is 0.34 to 1.64 in the last 20 steps (**corrected 23 Dec:** different windows, not noise. All 7 pairs improve each time). No crash, no NaN. 16.0 s/step, peak 10.65 GiB, 2493 s total. Reading: the training is now stable and learning, but 150 steps at this small rate is too few to overfit one conversation. Output: `data/kaggle_out/run7/`.
- **Gate 2a overfit, run 5 (22 Dec 2026): FAIL.** Kaggle 2 x T4, kernel version 5, 1 conversation, 14 fixed windows, 150 steps, lr 3e-3 / lr_lora 1e-3. EVAL cross-entropy 1.693 (step 50), 1.958 (step 100), 1.718 (step 150): flat, not falling. EOP precision/recall 0.4/0.014, then 0/0, then 0/0. silent_acc 0.774 vs always-pad baseline 0.773, so the model learned nothing beyond "stay silent". Train loss jumped between 0.6 and 4.5 with no trend. No crash, no NaN. Step time 14.8 s, peak GPU 10.65 GiB, 2350 s total. **Corrected 23 Dec:** the tiny model result does not show that the labels are fine, because it also passes with no audio. The learning rate was too high. The loss jumps are mostly different windows, not noise. Output: `data/kaggle_out/run5/`.
- **Next:** see "Review of runs 5 to 7" below. It replaces the earlier plan (3-conversation overfit, then 12 conversations).
- **Known compromises:** loss uses a restricted vocabulary of 5,988 tokens (memory), loss weights PAD 0.3 / EOP 3 / word 1 are my guess, and LoRA is on attention only.

#### Review of runs 5 to 7 (23 Dec 2026)

Page with pictures: `docs/fusion.html`. "Tiny" = the small random-weight Inkling from `train.py --mode tiny`, run on this PC with the real fusion code. All its weights train at lr 2e-3, so it tests the code and the gate, not the skill of the real model.

**Verdict: a combination of cause 4 (the test) and cause 1 (the settings, mainly too few steps).** The fusion design is correct. Whether the real Inkling uses the audio is **not proven**.

| Possible cause | Result | Evidence |
|---|---|---|
| 1. Training settings | **Supported** | MEASURED: only the learning rates (and the decay in run 7) differ, and run 5 is flat, run 6 ends unstable, run 7 improves on all 7 window pairs. The tiny model also fails at step 150 (ce 0.96) and is under 0.1 at step 400. How many steps the real model needs is UNVERIFIED |
| 2. Fusion wrong | **Design fault ruled out. Real model not proven** | MEASURED: same scale, projector, sum and timing as Haru. On 4 unseen conversations the tiny model uses the audio (table below) |
| 3. Labels or data wrong | **Misalignment ruled out** | MEASURED on `conv_04692967d40e`: speech energy starts 1-2 frames after `EOP`, as designed. Word times and energy correlate best at lag 0 (0.83 / 0.88). Codec latents match the energy of the same frame. No sign of one speaker leaking into the other channel. The label layout is a risk (below) |
| 4. Test or pass line wrong | **Supported, strongest evidence** | MEASURED: the tiny model with the audio **removed** passes every Gate 2a line (ce 0.007, silent_acc 0.998, EOP 0.84 / 0.99 at step 1,600). At step 150 it scores 1.07, 0.838, 0.23 / 0.72. Run 7 scored 0.83, 0.826, 0.28 / 0.72 |
| 5. Something else | **Unknown** | The 4-bit base with float16 on the T4 was not tested. Almost no LoRA value is exactly 0, so gradients do arrive |

**Does a model use the user's audio?** Test: 4 held-out conversations. On frames where the model side is silent, rank "start now" (`EOP` score minus `PAD` score). 0.5 = guess, 1.0 = perfect (AUC). Then swap in the user audio of another window. MEASURED:

| Model | Real | Swapped | Gap |
|---|---|---|---|
| Haru-4B, 46 windows | 0.841 | 0.743 | 0.098 |
| Tiny, 350 updates x 2 windows of 1,024, 3 seeds | 0.714-0.716 | 0.582-0.592 | 0.123-0.132 |
| Tiny, same but trained on swapped audio | 0.658 | 0.658 | 0.001 |
| Real Inkling | not tested | not tested | - |

**The 9 leads:**
1. Noise in the train loss: confirmed. The log lines compare different windows. Run 7 improves on every pair, run 5 does not.
2. Too short: supported, see cause 1.
3. Audio drowned the text in run 5: weaker than thought. Audio was 5-12 times the text, but in Haru it is 44-125 times the `PAD` embedding and works. Haru trained all layers at that size (CLAIM), our base is frozen, so it stays a risk.
4. Parts that hardly moved: confirmed (`in_delta` rms 0.0017). Harm not proven. LoRA covers q, k, v, o and gate in all 24 layers, 120 of 120 pairs moved. Layers 6-17 use the same LoRA in all three passes.
5. Constant part of the projector output: confirmed, but not a fault. Haru has it too (2.2 of 3.5, and 7.4 of 9.9).
6. Loss weights: confirmed as a bias, not as the main cause. With 0.3 / 3.0 the best choice is `EOP` as soon as its real chance is above about 9%. This lowers precision by design. On the tiny model, equal weights did not improve the audio gap (0.107-0.118).
7. Pass line tests memory: confirmed, see cause 4.
8. Mixed `ce`: from the two logged losses, `PAD` still costs 0.7-1.5 on the last pair of run 7, and words at most 2.5 (ESTIMATE, bounds). 25% of all frames are `PAD` inside the model's own turn, which depends only on speaking speed.
9. First ce 19.4: confirmed. `PAD` alone costs 24-26 at step 1, words 2-8 (ESTIMATE, bounds). The model had never learned to output `PAD`.

**New finding, label layout (MEASURED):** in 6 minutes of Haru output, 0 of 601 word pieces came directly after a `PAD`. Haru writes a phrase in one run after `EOP`, then `PAD` while the voice finishes. Our labels put `PAD` between words (187 times in the same clips). This makes `silent_acc` >= 0.98 a test of speaking speed. Decide on the layout before the full training. It does not block the next experiment.

**Next experiment (approved by you on 23 Dec 2026. Done as Kaggle version 8, "run 8". It passed, see the result below):**
- Changes: train on the 12 train conversations with random windows, 350 updates x 2 windows of 1,024. Keep the learning rates of run 7 (1e-4 / 3e-5, decay to 0), the loss weights and the fusion. Add the real / swapped audio test above on the 4 held-out conversations, and log ce per class.
- Time: about 2 hours on free Kaggle (ESTIMATE: 350 x 16 s, two tests of about 10 minutes, loading).
- **Pass:** gap >= 0.05, and the 95% interval over windows is above 0. The text of unseen conversations cannot be memorized, so only the audio can make this gap.
- Gap passes: the real model uses the audio. Continue to Gate 2b.
- Gap near 0 but ce falls: the model learns text and ignores the audio. Work on the projector and its learning rate.
- Gap near 0 and ce does not fall: the settings or the 4-bit float16 base are the problem.

**Not checked:** the real Inkling with swapped audio, llama.cpp against training with numbers, float16 effects, listening by ear, label timing in the other 15 conversations. Haru's layout was seen in its output, its training labels are not public.

**Run 8 result (MEASURED, collected 24 Dec 2026): PASS.** Held-out conversations, 136 windows, step 350: gap 0.117 (95% 0.100 to 0.138). ce real 1.153, swapped 1.200. AUC real 0.670, swapped 0.553. Halfway test: gap 0.129. Adapter: `data/kaggle_out/run8/out_audio/`. By the rule above the next gate is 2b; no further run is approved.

## 12. Order of work

1. **Now, local, $0** (needs no approval beyond what you gave):
   - Finish Gate 1b: you record `checks/run.py record`, I run the test.
   - Build the scorer and run it on Haru-4B (Gate 2-local).
   - Read which hidden state `llama_get_embeddings_ith` returns. Read `tok_norm` and `token_embd` from the GGUF in Python.
2. **Needs your OK (disk, no money):**
   - Download the Inkling training checkpoint (about 53 GB bf16, ESTIMATE: 26.4B x 2 bytes) for the parity test. Confirm the model supports `inputs_embeds` in Hugging Face code and in Unsloth. UNVERIFIED. This is the biggest unknown in the training path.
   - Download one small free two-channel set for Gate 2a.
3. **Needs your OK (money):** Gate 2a on free Kaggle first. Then Gate 2b with the **$5 cap**. I redo the cost table after the first hour of real training speed.
4. Gate 3 and Gate 4 only after 2b passes.

## 13. What I did not check

- Whether Hugging Face's Inkling code and Unsloth accept `inputs_embeds` plus a custom module before layer 0. If not, the plan needs a small patch.
- Which hidden state llama.cpp returns, and parity with training.
- Licences of AMI, CANDOR, Seamless, the open 5 h sets, VibeVoice, Mimi, and the real LDC price.
- Training speed. All GPU-hour numbers rest on a guess.
- Whether the slow first steps (766 ms, 2,618 ms) come from start-up.
- Real microphone and speaker timing around the model, and Python glue time between llama.cpp and PyTorch.
- Whether the Haru codec works for Indian English and for 8 kHz telephone speech.
- Whether the audio-bridge file works at all (never run).
- The `yoospeech/haru_self` project.
