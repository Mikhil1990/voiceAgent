# Local Native-Audio Voice Agent --- Research Brief for Claude Code

> **STATUS, 21 December 2026.** This brief was updated to match `NEXT_SESSION_PROMPT.md` and the work since.
> Decisions now: **no VAD anywhere** (no turn detector, no push-to-talk); **Moshi-style parallel streams**, one step per frame;
> **no speech-to-text step**; backbone **Inkling 2 Mini**, trained for this. Parts marked **REPLACED** no longer apply.
> The plan, gates and results are in `EXPERIMENT_PLAN.md`. Sections 4-7 are kept as background research.

**Date:** 20 December 2026 (updated 21 December 2026)\
**Purpose:** Continue research and build experiments in a separate
Claude Code session.\
**Target hardware:** NVIDIA RTX 5060 Ti 16GB VRAM, approximately 32GB
system RAM, desktop/laptop-class Linux machine.\
**Primary objective:** A natural, low-latency conversational agent that
accepts audio directly. It must never depend on speech-to-text
transcripts as the primary representation of user input.

------------------------------------------------------------------------

## 1. Non-negotiable product direction

We are exploring a **native-audio-input conversational system**. The
input from the user must be audio.

The model may produce either: - **Text output** --- useful for
debugging, structured responses, tools, captions, and applications that
do not need spoken output. - **Audio output** --- required for spoken
conversation and natural voice interaction.

The system must not turn the user's audio into an ASR transcript and
then treat that transcript as the canonical input to a text LLM. Do not
propose a conventional VAD → ASR → LLM → TTS cascade as the core
architecture.

A model may internally expose text, tool calls, or auxiliary
transcripts, but the primary perception path must consume audio
directly. Text may be an output or an auxiliary alignment channel; it
must not replace audio as the input modality.

### Desired conversational behaviour

1.  Low-latency streaming audio input.
2.  Streaming response generation; do not wait unnecessarily for a long
    utterance to finish.
3.  Strong turn-taking and interruption handling (barge-in).
4.  Ability to listen while speaking where the architecture supports
    full-duplex operation.
5.  Handle incomplete sentences, corrections, hesitations, backchannels,
    and overlapping speech.
6.  Retain conversational context over multiple turns.
7.  Reason about constraints, names, numbers, and basic mathematics.
8.  English first, with Indian English accents included in evaluation.
9.  Local inference is preferred; cloud APIs can be used as reference
    baselines, not as the intended deployment.
10. A clear distinction must be maintained between **native full-duplex
    speech-to-speech** and **audio-in/text-out reasoning followed by a
    separate TTS model**. Both are worth testing, but they are not
    equivalent.

------------------------------------------------------------------------

## 2. Hardware and memory budget

Assume: - GPU: RTX 5060 Ti, 16GB VRAM. - System RAM: approximately
32GB. - Desktop/laptop-class machine; mobile deployment is out of scope.

A working planning budget discussed so far is approximately: - Up to
**12GB VRAM for model weights / model-resident components**. -
Approximately **4GB reserved for context, KV cache, runtime and CUDA
overhead**.

This is a planning constraint, not a guaranteed allocation. Audio
encoders, codecs, output heads, CUDA graphs, kernel workspaces, KV cache
and runtime allocations also consume memory. Measure actual peak VRAM,
not just checkpoint file size.

For MoE models, **active parameters are not the same as resident
parameters**. A 35B-A3B model activates around 3B parameters per token,
but its full expert weights still need to be stored in GPU memory or
offloaded to host RAM. Offloading can make a model load, but does not
guarantee real-time audio performance. With 32GB RAM, very large MoE
models are not a comfortable target.

Do not assume a quantization format is supported by every inference
backend. Verify: - Which modules are quantized (language backbone, audio
encoder, codec, audio head, embeddings, norms). - Whether audio-specific
modules remain BF16/FP16. - Runtime VRAM after loading, context
allocation and audio streaming. - Real-time factor and sustained latency
under continuous conversation. - Audio quality and multimodal alignment
after quantization.

------------------------------------------------------------------------

## 3. Important distinction: three architecture classes

### A. Native full-duplex audio-to-audio

The model consumes incoming audio frames and generates its own audio
frames continuously, potentially while the user is still speaking. Text
may be generated as an aligned auxiliary stream.

This is the preferred architecture for the most natural phone-call-like
experience.

Examples to investigate: - Haru-4B. - NVIDIA PersonaPlex. - Moshi.

### B. Direct audio-in / text-out reasoning, then streaming speech generation

**REPLACED (21 Dec 2026): not pursued.** It needs a separate turn controller, which the no-VAD decision excludes. Kept as background.

The reasoning model consumes raw audio through a causal audio encoder.
It does not require an intermediate ASR transcript. It emits text or
tool calls, and a separate streaming speech model speaks the response.

This is acceptable as an experimental path because input remains
audio-native. It may be easier to combine with a stronger reasoning
model, but it is not equivalent to a single native audio-to-audio model.
Turn-taking, cancellation and timing must be coordinated across
components.

Example: - Fish Audio Realtime1-Mini open-weight self-hosted stack.

### C. Hosted full-duplex audio service

A cloud model receives and returns audio over a persistent realtime
connection. This is useful as a quality/latency reference, but does not
satisfy the local-model objective.

Example: - Qwen Audio 3.1 Realtime API.

------------------------------------------------------------------------

## 4. Models and projects identified so far

### 4.1 Haru-4B --- strongest local native-duplex starting point

**Project:** https://github.com/higurashi-ai/Haru\
**Model:** https://huggingface.co/higurashi-ai/Haru-4B\
**Architecture:** Native full-duplex speech-to-speech.

Key facts from the project documentation: - Processes user audio and
generates assistant audio and text in a continuous loop. - Operates at
7.5Hz: one frame every 133ms. - User audio, assistant audio and
assistant text are combined into one language-model sequence position. -
Uses a causal VibeVoice acoustic tokenizer and a one-step MeanFlow audio
head. - Supports English, Spanish, Portuguese, German, French, Chinese,
Japanese, Russian and Korean. - Accepts a short reference voice clip;
only use voices with appropriate permission. - The project provides
PyTorch inference, a local web server, and vLLM-Omni integration. - The
model is a research pretrained base model. The authors explicitly warn
that it is not a reliable factual source and does not follow
instructions like a polished assistant.

**Quantization lead:** - Community W8A16/INT8 checkpoint:
https://huggingface.co/afanasjev/Haru-4B-W8A16-Marlin - The reported
approach quantizes language-model linear layers while leaving
audio-related modules and selected parameters in BF16. - The checkpoint
is around 7GB. Published performance numbers were not measured on our
RTX 5060 Ti; reproduce locally. - Prefer testing weight-only INT8 before
aggressive FP8/4-bit quantization. Audio embeddings and multimodal
alignment can be sensitive to quantization.

**Why it matters:** It is the most direct local experiment for the
desired native full-duplex behaviour and is far more realistic for 16GB
VRAM than Haru's large MoE variant.

**Initial experiment:** Run the official BF16 implementation if it fits,
then compare the community W8A16 checkpoint. Measure sustained real-time
performance, not just a short generation.

### 4.2 Haru-122B-A10B-Preview --- native duplex MoE, too large for current machine

**Model:** https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview\
**Project:** https://github.com/higurashi-ai/Haru\
**Architecture:** Native full-duplex audio-to-audio MoE.

Key facts: - 122B total parameters, approximately 10B active per
token. - The model listens and speaks concurrently using the Haru frame
architecture. - Released in BF16, NVFP4 and GGUF variants. - The
repository documents GGUF expert offloading to host RAM, with roughly
14GiB GPU memory and 48GB host RAM for its smallest IQ2_S--IQ4_XS
configuration. - The documented test setup used an RTX 4090 and 64GB
RAM. - BF16 requires approximately 250GB GPU memory. - The NVFP4 build
targets Blackwell-class GPUs and is not a sensible assumption for an RTX
5060 Ti.

**Conclusion:** Important proof that a full-duplex MoE architecture
exists, but not a practical deployment target with 16GB VRAM and 32GB
RAM. Do not confuse 10B active parameters with 10B of total weight
storage.

### 4.3 Fish Audio Realtime1-Mini --- 35B-A3B raw-audio reasoning model

**Blog / technical overview:**
https://fish.audio/blog/fish-audio-realtime1-mini/\
**GitHub:** https://github.com/fishaudio/fish-realtime\
**Thinker model:**
https://huggingface.co/fishaudio/realtime1-mini-thinker\
**Architecture:** Direct raw-audio input, text/tool-call output, with a
separate speech-output layer in the self-hosted open-weight setup.

Key facts from Fish Audio's December 2026 release: - Thinker is a
35B-A3B MoE based on Qwen3.5-35B-A3B. - It consumes raw caller audio
through a causal streaming audio encoder; no intermediate ASR transcript
is required. - It reasons over audio and emits speakable text or
structured tool calls. - Uses 256 routed experts, top-8 active plus a
shared expert, according to the technical description. - Fish's
open-weight self-hosted path pairs the Thinker with streaming TTS (for
example Fish Speech/S3 Pro). - Fish's hosted service uses Fish Audio
Live 3 as the full-duplex voice interaction layer. That hosted
architecture is not the same as the self-hosted open-weight stack. -
Fish Audio ATD is a separate streaming turn-control model. It is not
conventional VAD; it uses audio and playback state to reason about turn
boundaries, interruptions, backchannels and when to resume. - The
published production benchmark numbers are for Fish's hosted system, not
a guarantee of local Thinker + TTS performance.

**Hardware concern:** - 35B total weights are the problem even though
only 3B are active per token. - A quantized checkpoint may reduce
storage, but the full model plus audio encoder and runtime must fit or
be offloaded. - Do not assume this can run in 12GB VRAM. Test the actual
published checkpoint and backend before investing time. - Host-RAM
offloading on a 32GB system is likely restrictive and may not achieve
real-time performance.

**Why it matters:** This is a compelling alternative when audio-native
reasoning and text/tool output are acceptable, and spoken output can be
a separate streaming component. It is not a strict native audio-to-audio
local model.

### 4.4 NVIDIA PersonaPlex-7B --- native full-duplex candidate

**Model:** https://huggingface.co/nvidia/personaplex-7b-v1\
**Architecture:** Native full-duplex speech-to-speech, based on Moshi.

Key facts: - 7B model. - Parallel incoming and outgoing audio streams,
with text/audio token generation. - Supports interruption and
overlapping speech. - English input/output. - NVIDIA Open Model
License. - Community INT8 checkpoint:
https://huggingface.co/nookwright/personaplex-7b-v1-int8 - Community
quantization reports approximately 13GB VRAM on a 16GB GPU, but this is
not an official NVIDIA quantization and should be independently
validated. - Community offline benchmarks do not prove stable real-time
performance on our GPU.

**Why it matters:** A second native duplex model to compare against
Haru. Test quantized and official checkpoints, but treat community
quantization claims as experimental.

### 4.5 Kyutai Moshi --- foundational full-duplex architecture

**GitHub:** https://github.com/kyutai-labs/moshi\
**Architecture:** Native full-duplex speech-to-speech.

Key facts: - Parallel user and assistant audio streams, with aligned
text and internal representation. - Approximately 7B temporal
transformer plus a smaller depth transformer and Mimi audio codec. -
Reported theoretical latency around 160ms and practical latency around
200ms on an NVIDIA L4 in the project documentation. - Official PyTorch
version does not provide the same quantization support as the Apple MLX
implementation. - MLX supports int4/int8 on Apple Silicon, which is not
directly usable on our NVIDIA GPU.

**Why it matters:** Important baseline and architecture reference, but
likely less convenient than Haru for our specific GPU experiment.

### 4.6 Qwen Audio 3.1 Realtime --- cloud reference, not yet a local candidate

**Documentation:**
https://docs.qwencloud.com/developer-guides/speech/qwen-audio-realtime

The Qwen Audio Realtime service supports: - Streaming audio input and
audio/text output. - Persistent full-duplex WebSocket connections. -
Semantic turn detection (`smart_turn`) as well as acoustic VAD and
manual modes. - Function calling and conversation context management. -
Expressive and cloned voice output.

Important distinction: - The documented service is a cloud API. - Do not
assume a downloadable local Qwen Audio 3.1 Realtime checkpoint exists
just because the API exists. - Investigate official model weights and
local inference support separately. - Qwen3.5-9B is **not** an
audio-input model. Do not use it as the audio perception model. It may
be used as a separate text reasoning model only if an explicit
audio-native component supplies the input representation, but that is
not the preferred direction.

------------------------------------------------------------------------

## 5. Current shortlist by objective

  ---------------------------------------------------------------------------------
  Candidate        Audio input Output      Full duplex   MoE         Local fit
                   directly                                          outlook
  ---------------- ----------- ----------- ------------- ----------- --------------
  Haru-4B          Yes         Audio +     Yes           No          Best first
                               text                                  experiment

  Haru-122B-A10B   Yes         Audio +     Yes           Yes,        Too large
                               text                      122B/10B    

  Fish             Yes, raw    Text/tool   Turn control  Yes, 35B/3B Memory
  Realtime1-Mini   audio       calls       in complete               challenging
  Thinker                                  stack;                    
                                           self-hosted               
                                           speech output             
                                           is separate               

  PersonaPlex-7B   Yes         Audio +     Yes           No          Worth testing
                               text                                  with INT8

  Moshi            Yes         Audio +     Yes           No          Worth
                               text                                  benchmarking

  Qwen Audio 3.1   Yes         Audio +     Yes           Not         Cloud
  Realtime API                 text                      disclosed   reference only
                                                         as local    
                                                         model       
  ---------------------------------------------------------------------------------

**Current practical priority:** 1. Haru-4B W8A16 / INT8. 2.
PersonaPlex-7B INT8. 3. Fish Realtime1-Mini Thinker as an
audio-in/text-out reasoning experiment, only if a realistic memory and
latency path is demonstrated. 4. Qwen Audio 3.1 Realtime as a hosted
comparison baseline. 5. Haru-122B-A10B as research reference, not a
local target.

------------------------------------------------------------------------

## 6. What we should build and measure

Do not start by building a large application. First create a
reproducible model-evaluation harness.

### Phase 1 --- Verify models and hardware

For each candidate, record: - Official model repository and exact
revision. - License and commercial-use constraints. - Checkpoint size
and parameter count. - Quantization type and which modules are
quantized. - Inference backend and supported GPU kernels. - VRAM after
loading, after context allocation, and during sustained streaming. -
Host RAM use. - Whether the model accepts raw audio directly. - Whether
output is audio, text, or both. - Whether it supports actual
simultaneous listening and speaking. - Whether it supports
interruption/cancellation natively or through a separate controller.

### Phase 2 --- Build a minimal audio interaction harness

The harness should: - Stream microphone audio in the model's expected
frame/chunk format. - Receive streaming text and/or audio output. - Play
audio with minimal buffering. - Record input, output, timestamps, model
events and memory usage. - Support interruption: when the user starts
speaking, measure how quickly generated audio stops or yields. -
Preserve session state across turns. - Allow repeatable scripted tests
and recorded test audio.

Do not insert ASR as a required stage. If transcripts are captured for
debugging, they must not become the model's canonical input.

### Phase 3 --- Benchmark conversation quality

Create a test set containing: 1. Short questions and direct answers. 2.
Long utterances with pauses. 3. Mid-sentence corrections: "Book it for
Tuesday---actually, make that Thursday." 4. Incomplete thoughts and
self-repairs. 5. Backchannels: "yeah", "hmm", "right". 6. User
interruption while the assistant is speaking. 7. Background speech and
noisy audio. 8. Indian English pronunciation, varied speaking rates and
names. 9. Numbers, dates, prices and basic arithmetic. 10. Multi-turn
references: "Use the second option", "change that to 15", "what was the
earlier number?"

Score: - Audio understanding accuracy. - Conversational coherence. -
Interruption response time. - Time to first text/audio. - End-of-turn
precision and recall. - Resume behaviour after interruption. - Audio
naturalness and prosody. - Real-time factor (must sustain at least 1.0x
real time). - Peak and steady-state VRAM/RAM. - Failure/recovery rate
during long sessions.

### Phase 4 --- Compare two different paths

**Path A: Native full-duplex** - Haru-4B. - PersonaPlex-7B. - Moshi if
feasible.

**Path B: Audio-native reasoning with a separate speech output model** — **REPLACED: not pursued (needs a turn controller; no-VAD decision).** -
Fish Realtime1-Mini Thinker + a streaming speech generator. - Keep raw
audio as the input modality. - Use Fish ATD or equivalent semantic turn
control only as an interaction controller, not as a replacement for
audio understanding. - Compare latency and interruption quality against
Path A.

Do not declare Path B equivalent to Path A merely because it supports
streaming audio input and output at the system level.

------------------------------------------------------------------------

## 7. Research questions for Claude Code

Investigate these questions using official repositories, model cards,
technical reports and runnable code. Avoid relying on marketing claims
alone.

1.  Are there any newly released **native full-duplex audio-to-audio MoE
    models** in the 8B--35B total parameter range, especially 2B--5B
    active?
2.  Are there quantized Haru-like architectures that preserve the audio
    encoder, codec and audio head in BF16 while quantizing only the
    language backbone?
3.  Can Haru-4B W8A16 run with stable streaming on an RTX 5060 Ti 16GB?
    What is the true peak VRAM?
4.  Can PersonaPlex INT8 sustain real-time audio generation on this GPU?
5.  Is there a local downloadable checkpoint for Qwen Audio 3.1
    Realtime, or is the current realtime offering cloud-only?
6.  Can Fish Realtime1-Mini Thinker run with expert offloading on 32GB
    RAM while sustaining real-time audio input? What is the measured
    real-time factor?
7.  Are there smaller causal audio encoders that can be paired with an
    MoE language backbone without converting the input into an ASR
    transcript?
8.  Which inference runtimes support each architecture reliably:
    official PyTorch, vLLM-Omni, SGLang, llama.cpp, speech.cpp or
    another implementation?
9.  What are the licensing implications for commercial deployment of
    each model and voice component?
10. What is the best approach for fine-tuning conversational behaviour
    while retaining the native audio interaction architecture?

### Search discipline

Prioritize: - Official GitHub repositories. - Official Hugging Face
model cards. - Technical reports and papers. - Runtime implementation
and issues. - Reproducible benchmarks on similar NVIDIA GPUs.

For every candidate, separate: - Verified official capability. -
Community implementation. - Theoretical memory estimate. - Actual
benchmark on our hardware.

Do not claim a model fits based only on active MoE parameters or
quantized file size.

------------------------------------------------------------------------

## 8. Decisions already made

-   User input is always audio. Do not recommend speech-to-text as the
    core input pipeline.
-   Output may be text or audio.
-   Native full-duplex audio-to-audio is the preferred target, but
    audio-native input with text output is also worth exploring.
-   Local inference is the goal.
-   RTX 5060 Ti 16GB and approximately 32GB system RAM are the target
    machine.
-   Aim for approximately 12GB model allocation plus 4GB context/runtime
    headroom, subject to real measurements.
-   A 35B-A3B MoE is attractive architecturally but not automatically
    feasible on this hardware.
-   Haru-4B quantized is the first practical native-duplex experiment.
-   PersonaPlex-7B INT8 is a second native-duplex comparison.
-   Fish Realtime1-Mini is worth investigating for raw-audio reasoning
    and tool use, but its open-weight self-hosted voice output path is
    not the same as its hosted full-duplex service.
-   Qwen3.5-9B is not an audio input model and must not be proposed as
    one.
-   Qwen Audio 3.1 Realtime should currently be treated as a cloud
    reference until local weights and runtime are verified.

------------------------------------------------------------------------

## 9. Expected output from the Claude Code research session

Produce: 1. `MODEL_COMPARISON.md` --- verified model and architecture
comparison with source links. 2. `HARDWARE_FEASIBILITY.md` --- VRAM/RAM
estimates and actual measurements for 16GB GPU. 3. `EXPERIMENT_PLAN.md`
--- installation commands, inference backends, test matrix and
benchmarks. 4. A minimal runnable prototype for the best-fitting
candidate, only after verifying the official implementation. 5. A clear
recommendation distinguishing the best native full-duplex model from the
best audio-input/text-output reasoning model.

**Do not begin by implementing an ASR → LLM → TTS system. The experiment
must preserve audio as the model's input modality.**

------------------------------------------------------------------------

## 10. Selected experimental backbone: Inkling 2 Mini (Unsloth GGUF UD-Q4_K_M)

**Decision:** Use the Unsloth GGUF quantization `UD-Q4_K_M` of Inkling 2 Mini as the selected inference/deployment checkpoint for the next experiment. Do not substitute another quantization unless a later benchmark justifies changing this decision.

- **Base model:** Thinking Machines Lab, Inkling 2 Mini.
- **GGUF repository:** https://huggingface.co/unsloth/Inkling-2-Mini-GGUF
- **Selected variant:** `UD-Q4_K_M`
- **Exact file:** `Inkling-2-Mini-UD-Q4_K_M.gguf`
- **File listing / reported size:** approximately 16.61 GB (Hugging Face reports 16.6 GB; verify exact downloaded file size).
- **Model architecture:** `inkling2_loop`.
- **License shown by the GGUF repository:** Apache-2.0; independently verify the upstream model licence and any applicable acceptable-use terms before redistribution or commercial use.
- **Suggested initial runtime:** current compatible `llama.cpp` build, following the Unsloth model-card instructions. Pin the llama.cpp commit/build and record the GGUF repository revision for reproducibility.

Official references:
- https://huggingface.co/unsloth/Inkling-2-Mini-GGUF
- https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-UD-Q4_K_M.gguf
- https://huggingface.co/thinkingmachines/Inkling-2-Mini

### 10.1 Hardware implications for RTX 5060 Ti 16GB

The selected GGUF is reported at about 16.61 GB. This is close to the physical capacity of a 16GB-class GPU and must not be treated as proof that the complete model will fit in VRAM. Actual allocation also depends on how GGUF tensors are mapped, CUDA/runtime buffers, compute workspace, context/KV cache, batch size, and any multimodal projector. Benchmark the exact build.

- Start with partial GPU offload and measure the maximum stable layer/tensor offload.
- Keep enough VRAM headroom for context and runtime; do not target 100% VRAM occupancy.
- Record GPU and CPU offload split, context length, prompt processing speed, generation speed, peak VRAM, peak system RAM, and thermal/power behaviour.
- The GGUF repository also lists separate image projector files. They are for the model's image capability and are not an audio encoder or audio adapter.
- The 16.61 GB checkpoint is a deployment/inference artifact, not the preferred source format for modifying the architecture or doing full fine-tuning.

### 10.2 Audio injection location: DECIDED (replaces the earlier "undecided" text)

**Pre-loop, as a per-frame sum.** One frame is one position of 133.33 ms. Its input is:
`x[t] = tok_norm(E[text token]) + P_user(z_user[t]) + P_own(z_own[t])`, sent to llama.cpp as an embedding before layer 0.
The text stream uses `PAD` (stay silent), `EOP` (start speaking) and word tokens. The output at frame t predicts frame t+1.

- Why: it is the same as Haru (proven), and it needs no change inside Inkling's loop. The three loop passes run inside one decode call.
- Inkling does **not** normalize raw embeddings (only text tokens get `tok_norm`), so the sum is built outside llama.cpp. Measured by reading `inkling2.cpp`.
- Per-loop audio memory, residual-stream adapters and the hybrid are **fallbacks only**, used if Gate 2 fails because audio is lost before the loop.
- Measured: embedding input works in the patched llama.cpp (one step per frame, 4,500 steps). See `EXPERIMENT_PLAN.md`, sections 2 and 3.

### 10.3 Audio components: DECIDED where marked (replaces the earlier list)

- **Codec:** Haru's causal VibeVoice codec (64 numbers per frame at 7.5 Hz), frozen. Licence is an open question (Haru issue 19). Measured here: encode 5.0 ms, decode 3.9 ms, 1.3 GB.
- **Input projector `P_user` and own-audio projector `P_own`:** two small MLPs from 64 to 2304 numbers. New and trained. Haru's MLPs are sized for 2560, so they cannot be reused.
- **Text stream tokens:** `PAD` and `EOP` use two unused special tokens of Inkling, so the vocabulary does not change.
- **Audio head (Gate 3):** a one-step MeanFlow head sized for 2304, trained with flow matching, then distilled to one step. Haru's own head is 0.7 GB and takes 2.1 ms (measured).
- **Scheduler:** none. A fixed 133 ms loop. There is **no** turn logic outside the model. **REPLACED:** the old "streaming scheduler with cancellation and barge-in" is the model's own job now.
- Keep audio parts in BF16 at first. Measured together with Inkling at 12 CPU expert layers: Inkling p50 69.8 ms, audio parts p50 7.4 ms, 12.9 GB GPU.

### 10.4 Training and deployment format separation (kept; training detail is in `EXPERIMENT_PLAN.md`)

Do not assume that the selected GGUF is directly suitable for full fine-tuning or architecture surgery. Use the upstream model's supported training checkpoint/format for model modifications, and treat `UD-Q4_K_M` as the chosen quantized inference artifact/baseline. Confirm whether the upstream release and training framework expose all required weights, loop architecture and model code. After training/adaptation, export and quantize a new GGUF, then compare it against the original selected `UD-Q4_K_M` baseline.

### 10.5 Order of work (REPLACED)

The old order built audio-in with text output first, and speech and full duplex last. The new order starts from full duplex and gates the spend:

1. Gate 0: Haru-4B live on this PC. **Passed.**
2. Gate 1: Inkling `UD-Q4_K_M` at one step per frame with embedding input and the audio parts. **Passed** (12 CPU expert layers).
3. Gate 1b: audio-bridge understanding check (turn-based, only a sign). Waiting for recordings.
4. Gate 2-local: build the data and scoring pipeline and score Haru-4B first. No cost.
5. Gate 2-parity: llama.cpp against the training code on the same embedding input.
6. Gate 2a/2b: small rented-GPU training, text output only. Learn when to stay silent and when to speak.
7. Gate 3: audio output (head on the frozen codec), and yielding when interrupted.
8. Gate 4: decide on scale-up.

Record exact source revisions, scripts, quantization settings and results at every gate. Details, costs and pass rules: `EXPERIMENT_PLAN.md`.

### 10.6 Decision record (updated 21 December 2026)

- Selected backbone: **Inkling 2 Mini**, trained for no-VAD full duplex. Haru-4B is the reference and a helper, not the target.
- Run format: **Unsloth GGUF `UD-Q4_K_M`**. Training uses the upstream checkpoint with QLoRA (not the GGUF).
- Architecture: **Moshi-style parallel streams (user audio, own audio, own text), one position per 133 ms frame.**
- Audio injection point: **pre-loop, per-frame sum of embeddings** (section 10.2).
- Turn-taking: **learned by the model** with `PAD` and `EOP` tokens. **No VAD, turn detector, end-of-turn model or push-to-talk.**
- Input: **raw audio only. No speech-to-text step in the product.** (Offline alignment may be used to make training labels. This is not in the product.)
- Local run: RTX 5060 Ti 16 GB, about 12 CPU expert layers (measured, with the audio parts).
- First milestone: **text output with correct turn-taking (Gate 2).** Speech output is Gate 3.
- Assumed, not yet confirmed by the user: budget staged: $0 on free Kaggle first, then a hard cap of $5 for the first paid test; personal/research use; general chat without tools.
- Non-negotiable: **no VAD, and no ASR to text LLM pipeline.**
