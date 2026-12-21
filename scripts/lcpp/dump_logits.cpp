// Minimal llama.cpp harness: load a GGUF, evaluate a fixed token sequence, dump the logits of every
// prompt position, then greedy-decode N tokens and dump their logits too. Used to compare a
// physically pruned GGUF against the masked full GGUF bit for bit (CPU backend, fixed threads).
//
// Build (against a pinned llama.cpp build dir; static libs):
//   g++ -O2 -std=c++17 -I$LCPP/include -I$LCPP/ggml/include dump_logits.cpp \
//       $BUILD/src/libllama.a $BUILD/ggml/src/libggml.a $BUILD/ggml/src/libggml-cpu.a \
//       $BUILD/ggml/src/libggml-base.a -fopenmp -lpthread -ldl -o dump_logits
// Usage (env DUMP_REF=ref.bin compares online; DUMP_SHARDS=x.gguf,... adds GGUF shards):
//   dump_logits MODEL.gguf OUT.bin "t0,t1,..." N_GEN N_THREADS [N_UBATCH]
// Output file: int32 n_rows, int32 n_vocab, int32 n_prompt, then n_rows x n_vocab float32, then
// n_rows int32 argmax ids. stdout: one line "gen: id id id ...".
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static std::vector<llama_token> parse_ids(const char * s) {
    std::vector<llama_token> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back((llama_token) std::atoi(tok.c_str()));
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s MODEL OUT \"ids\" N_GEN N_THREADS [N_UBATCH]\n", argv[0]);
        return 64;
    }
    const char * model_path = argv[1];
    const char * out_path   = argv[2];
    std::vector<llama_token> prompt = parse_ids(argv[3]);
    const int n_gen     = std::atoi(argv[4]);
    const int n_threads = std::atoi(argv[5]);
    const int n_ubatch  = argc > 6 ? std::atoi(argv[6]) : 512;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    // DUMP_SHARDS="a.gguf,b.gguf": extra GGUF shards, e.g. an Engram table written with --ple-only
    std::vector<std::string> shard_names;
    if (const char * sh = getenv("DUMP_SHARDS")) {
        std::stringstream ss(sh);
        std::string item;
        while (std::getline(ss, item, ',')) if (!item.empty()) shard_names.push_back(item);
    }
    llama_model * model = nullptr;
    if (shard_names.empty()) {
        model = llama_model_load_from_file(model_path, mp);
    } else {
        std::vector<const char *> paths = { model_path };
        for (const auto & s : shard_names) paths.push_back(s.c_str());
        model = llama_model_load_from_splits(paths.data(), paths.size(), mp);
    }
    if (!model) { fprintf(stderr, "LOAD_FAILED\n"); return 2; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "CTX_FAILED\n"); return 3; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<float> rows;
    std::vector<int32_t> argmax;
    auto take = [&](int i) {
        const float * lg = llama_get_logits_ith(ctx, i);
        rows.insert(rows.end(), lg, lg + n_vocab);
        int best = 0;
        for (int v = 1; v < n_vocab; ++v) if (lg[v] > lg[best]) best = v;  // lowest id on ties
        argmax.push_back(best);
        return best;
    };

    llama_batch b = llama_batch_init((int32_t) prompt.size(), 0, 1);
    b.n_tokens = (int32_t) prompt.size();
    for (size_t i = 0; i < prompt.size(); ++i) {
        b.token[i] = prompt[i];
        b.pos[i] = (llama_pos) i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "DECODE_FAILED\n"); return 4; }
    int next = 0;
    for (size_t i = 0; i < prompt.size(); ++i) next = take((int) i);
    llama_batch_free(b);

    printf("gen:");
    llama_pos pos = (llama_pos) prompt.size();
    for (int g = 0; g < n_gen; ++g) {
        printf(" %d", next);
        llama_batch one = llama_batch_init(1, 0, 1);
        one.n_tokens = 1;
        one.token[0] = next; one.pos[0] = pos++; one.n_seq_id[0] = 1; one.seq_id[0][0] = 0; one.logits[0] = 1;
        if (llama_decode(ctx, one) != 0) { fprintf(stderr, "DECODE_FAILED gen %d\n", g); return 5; }
        next = take(0);
        llama_batch_free(one);
    }
    printf("\n");

    // FNV-1a over the raw float bytes of all rows: equal hashes <=> (practically) bit-identical logits
    uint64_t h = 1469598103934665603ULL;
    const unsigned char * p = (const unsigned char *) rows.data();
    for (size_t i = 0; i < rows.size() * sizeof(float); ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    printf("n_rows=%zu logits_fnv64=%016llx\n", argmax.size(), (unsigned long long) h);

    const char * ref_path = getenv("DUMP_REF");  // compare online against a reference dump
    if (ref_path && *ref_path) {
        FILE * r = fopen(ref_path, "rb");
        int32_t rh[3] = {0, 0, 0};
        if (!r || fread(rh, sizeof(int32_t), 3, r) != 3 || rh[0] != (int32_t) argmax.size() || rh[1] != n_vocab) {
            printf("ref: unusable\n");
        } else {
            std::vector<float> ref((size_t) rh[0] * rh[1]);
            std::vector<int32_t> ref_arg(rh[0]);
            size_t got = fread(ref.data(), sizeof(float), ref.size(), r);
            got += fread(ref_arg.data(), sizeof(int32_t), ref_arg.size(), r);
            double max_abs = 0.0;
            int rows_equal = 0, arg_equal = 0, first_diff = -1;
            for (int i = 0; i < rh[0]; ++i) {
                bool eq = std::memcmp(&ref[(size_t) i * n_vocab], &rows[(size_t) i * n_vocab], sizeof(float) * n_vocab) == 0;
                rows_equal += eq;
                if (!eq && first_diff < 0) first_diff = i;
                arg_equal += ref_arg[i] == argmax[i];
                for (int v = 0; v < n_vocab; ++v) {
                    double d = std::fabs((double) ref[(size_t) i * n_vocab + v] - rows[(size_t) i * n_vocab + v]);
                    if (d > max_abs) max_abs = d;
                }
            }
            printf("ref: rows_bit_identical=%d/%d argmax_equal=%d/%d first_diff_row=%d max_abs_diff=%.6g\n",
                   rows_equal, rh[0], arg_equal, rh[0], first_diff, max_abs);
        }
        if (r) fclose(r);
    }

    if (std::strcmp(out_path, "-") != 0) {
        FILE * f = fopen(out_path, "wb");
        const int32_t hdr[3] = { (int32_t) argmax.size(), n_vocab, (int32_t) prompt.size() };
        fwrite(hdr, sizeof(int32_t), 3, f);
        fwrite(rows.data(), sizeof(float), rows.size(), f);
        fwrite(argmax.data(), sizeof(int32_t), argmax.size(), f);
        fclose(f);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
