"""Checks 1 and 2: Inkling speed, and spoken against typed questions. No transcript step.

  python checks/run.py record    # read each question aloud (does not use the GPU)
  python checks/run.py test      # run both checks, write checks/results.json
"""
import base64, csv, json, math, random, re, statistics, struct, subprocess, sys, time, urllib.request, wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLIPS = HERE / "clips"
SERVER = ROOT / "third_party/llama.cpp-inkling/build/bin/llama-server"
MODEL = ROOT / "models/inkling/Inkling-2-Mini-UD-Q4_K_M.mainline.gguf"
BRIDGE = ROOT / "models/inkling/audio-bridge.gguf"
URL = "http://127.0.0.1:8099"
SYSTEM = "You are a voice assistant. Answer the user in one short sentence. If you hear no speech, say: I did not hear anything."

with open(HERE / "questions.tsv", encoding="utf-8") as f:
    QUESTIONS = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def record():
    CLIPS.mkdir(exist_ok=True)
    for n, (key, text, _) in enumerate(QUESTIONS, 1):
        path = CLIPS / f"{key}.wav"
        if path.exists():
            continue
        while True:
            input(f"\n[{n}/{len(QUESTIONS)}] {text}\n  Enter = start ")
            p = subprocess.Popen(["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", str(path)])
            input("  Recording. Enter = stop ")
            p.terminate()
            p.wait()
            if input("  Enter = keep, r = record again ") != "r":
                break


def no_speech_clips():
    CLIPS.mkdir(exist_ok=True)
    rng = random.Random(0)
    makers = {
        "silence": lambda i: 0,
        "quiet_noise": lambda i: rng.gauss(0, 100),
        "loud_noise": lambda i: rng.gauss(0, 2500),
        "hum": lambda i: 4000 * math.sin(2 * math.pi * 50 * i / 16000),
        "clicks": lambda i: 12000 if i % 8000 < 40 else 0,
    }
    for name, sample in makers.items():
        with wave.open(str(CLIPS / f"_{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"".join(struct.pack("<h", max(-32768, min(32767, int(sample(i))))) for i in range(48000)))
    return [CLIPS / f"_{name}.wav" for name in makers]


def gpu_users():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def ask(content, max_tokens=80):
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            "stream": True, "temperature": 0, "max_tokens": max_tokens, "reasoning_effort": "none", "cache_prompt": False}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, text, thought, timings = time.perf_counter(), None, "", "", {}
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if "error" in d:
                raise RuntimeError(d["error"])
            timings = d.get("timings") or timings
            delta = d["choices"][0]["delta"] if d.get("choices") else {}
            thought += delta.get("reasoning_content") or ""
            if delta.get("content"):
                first = first or time.perf_counter() - start
                text += delta["content"]
    return {"answer": text.strip(), "thought": thought, "first_s": first, "tok_s": timings.get("predicted_per_second")}


def spoken(path):
    return [{"type": "input_audio", "input_audio": {"data": base64.b64encode(path.read_bytes()).decode(), "format": "wav"}}]


def test():
    busy = gpu_users()
    if busy:
        sys.exit("GPU is in use by another program. Not starting:\n" + "\n".join(busy))
    missing = [q[0] for q in QUESTIONS if not (CLIPS / f"{q[0]}.wav").exists()]
    if missing:
        sys.exit(f"{len(missing)} clips are missing. Run: python checks/run.py record")
    log = open(HERE / "server.log", "w")
    server = subprocess.Popen([str(SERVER), "-m", str(MODEL), "--mmproj", str(BRIDGE), "-c", "4096", "-np", "1", "--jinja",
                               "--host", "127.0.0.1", "--port", "8099"], stdout=log, stderr=log)
    try:
        while True:
            if server.poll() is not None:
                sys.exit("Server stopped while loading. See checks/server.log")
            try:
                urllib.request.urlopen(URL + "/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        ask("Hello")                                  # warm up both paths
        ask(spoken(CLIPS / f"{QUESTIONS[0][0]}.wav"))
        speed = ask("Explain how a bicycle stays upright, in 200 words.", 256)
        rows = []
        for key, text, want in QUESTIONS:
            row = {"key": key, "text": ask(text), "audio": ask(spoken(CLIPS / f"{key}.wav"))}
            for side in ("text", "audio"):
                row[side]["ok"] = bool(re.search(want, row[side]["answer"], re.I | re.S))
            rows.append(row)
            print(f"{key:8} text={row['text']['ok']!s:5} audio={row['audio']['ok']!s:5} {row['audio']['answer'][:90]}")
        silent = {p.stem: ask(spoken(p))["answer"] for p in no_speech_clips()}
        memory = gpu_users()
    finally:
        server.terminate()
        server.wait()
        log.close()
    good = {s: sum(r[s]["ok"] for r in rows) for s in ("text", "audio")}
    firsts = [r["audio"]["first_s"] for r in rows if r["audio"]["first_s"]]
    summary = {"tok_s": speed["tok_s"], "audio_first_word_s_median": statistics.median(firsts) if firsts else None,
               "audio_first_word_s_worst": max(firsts, default=None), "text_correct": good["text"], "audio_correct": good["audio"],
               "audio_vs_text": good["audio"] / max(1, good["text"]), "questions": len(rows), "gpu": memory}
    (HERE / "results.json").write_text(json.dumps({"summary": summary, "no_speech": silent, "rows": rows}, indent=1, ensure_ascii=False))
    print(json.dumps({"summary": summary, "no_speech": silent}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"record": record, "test": test}[sys.argv[1]]()
