// Gate 1: feed N embedding frames (one position each) into Inkling and time every step.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: gate1 model.gguf n_steps cpu_expert_layers\n"); return 1; }
    const int steps = atoi(argv[2]), ncpu = atoi(argv[3]);
    const double pace = argc > 4 ? atof(argv[4]) : 0.0;  // ms per frame; 0 = run flat out
    llama_backend_init();
    std::string re = "^blk\\.(";
    for (int i = 0; i < ncpu; ++i) re += (i ? "|" : "") + std::to_string(i);
    re += ")\\.ffn_(up|down|gate|gate_up)_exps";
    llama_model_tensor_buft_override ov[] = {{re.c_str(), ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    if (ncpu > 0) mp.tensor_buft_overrides = ov;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    const int n_embd = llama_model_n_embd_inp(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = steps + 64; cp.n_batch = cp.n_ubatch = 1; cp.n_seq_max = 1;
    cp.embeddings = true; cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    printf("n_embd_inp=%d steps=%d cpu_expert_layers=%d\n", n_embd, steps, ncpu);

    std::mt19937 rng(1); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(n_embd);
    std::vector<double> ms; ms.reserve(steps);
    auto start = std::chrono::steady_clock::now();
    for (int t = 0; t < steps; ++t) {
        if (pace > 0) std::this_thread::sleep_until(start + std::chrono::microseconds(long(t * pace * 1000)));
        for (auto & v : x) v = nd(rng);
        llama_pos pos = t; int32_t nseq = 1; llama_seq_id seq = 0; llama_seq_id * sp = &seq; int8_t out = 1;
        llama_batch b{}; b.n_tokens = 1; b.embd = x.data(); b.pos = &pos; b.n_seq_id = &nseq; b.seq_id = &sp; b.logits = &out;
        auto t0 = std::chrono::steady_clock::now();
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at step %d\n", t); return 4; }
        const float * h = llama_get_embeddings_ith(ctx, 0);
        if (!h) { fprintf(stderr, "no hidden state at step %d\n", t); return 5; }
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        if (t % 500 == 0) printf("step %d  %.1f ms  h[0]=%.3f\n", t, ms.back(), h[0]);
    }
    std::vector<double> s = ms; std::sort(s.begin(), s.end());
    auto pc = [&](double p) { return s[std::min<size_t>(s.size() - 1, size_t(p * s.size()))]; };
    int under = 0; for (double m : ms) under += m < 133.0;
    double first = 0, last = 0; int q = steps / 5;
    for (int i = 0; i < q; ++i) { first += ms[i]; last += ms[steps - 1 - i]; }
    printf("p50=%.1f p95=%.1f p99=%.1f max=%.1f ms | under133=%.2f%% | mean first20%%=%.1f last20%%=%.1f ms\n",
           pc(.5), pc(.95), pc(.99), s.back(), 100.0 * under / steps, first / q, last / q);
    system("nvidia-smi --query-gpu=memory.used --format=csv,noheader");
    llama_free(ctx); llama_model_free(model);
    return 0;
}
