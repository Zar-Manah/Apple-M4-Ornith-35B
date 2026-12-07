#include "gguf.hpp"
#include "m4_pool.hpp"
#include "model_qwen35moe.hpp"
#include "quant_m4.hpp"
#include "server.hpp"
#include "tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <vector>

namespace {

std::string default_model_path() {
    const std::string fname = "Ornith-1.5-35B-A3B-APEX-I-Compact.gguf";
    if (std::filesystem::exists(fname)) return fname;
    if (std::filesystem::exists("models/" + fname)) return "models/" + fname;
    const char* home = std::getenv("HOME");
    if (home && *home) return std::string(home) + "/Models/" + fname;
    return fname;
}

void print_usage() {
    std::printf(
        "Local-Ornith-35B-Apple-M4-Engine — Standalone C++20 Apple Silicon M4 Engine for Ornith-1.5-35B-A3B-APEX-I-Compact\n"
        "Usage:\n"
        "  Local-Ornith-35B-Apple-M4-Engine --verify-quant                     Self-test NEON SDOT quant kernels\n"
        "  Local-Ornith-35B-Apple-M4-Engine --chat                             Interactive chat mode in Terminal\n"
        "  Local-Ornith-35B-Apple-M4-Engine -p \"...\" --chat [options]          Single-turn chat in Terminal\n"
        "  Local-Ornith-35B-Apple-M4-Engine --bench [options]                  Benchmark prefill & decode speed\n"
        "  Local-Ornith-35B-Apple-M4-Engine --server --port 8099 [options]     Start OpenAI-compatible HTTP/SSE server\n"
        "Options:\n"
        "  -m, --model <path>         Path to GGUF (default ~/Models/Ornith-1.5-35B-A3B-APEX-I-Compact.gguf)\n"
        "  -t, --threads <N>          Compute threads (default 8)\n"
        "  --prefetch-threads <N>     Async expert I/O prefetch threads (default 2, 0=off)\n"
        "  --pin-hot                  mlock ~1.6 GB hot backbone weights in RAM\n"
        "  --no-warm                  Skip upfront warm-touch of hot backbone\n"
        "  -n, --max-tokens <N>       Max tokens to generate (-1 = unlimited, default -1)\n"
        "  -c, --ctx <N>              Max context length (default 131072)\n"
        "  --temp <float>             Sampling temperature (0 = greedy, default 0.6 for chat)\n"
        "  --chat                     Interactive chat mode in Terminal (with local tools: write_file, read_file, bash)\n"
        "  --no-tools                 Disable local tool execution in --chat mode\n"
        "  --no-think                 Disable thinking block in chat mode\n"
        "  --separate-reasoning       In server mode, put thoughts in reasoning_content instead of <think> inline\n"
        "  --verbose                  In server mode, mirror generated tokens live to Terminal stderr\n"
    );
}

std::string expand_user_path(const std::string& p) {
    if (!p.empty() && p[0] == '~') {
        const char* home = std::getenv("HOME");
        if (home) return std::string(home) + p.substr(1);
    }
    return p;
}

const std::vector<std::string>& builtin_chat_tools() {
    static const std::vector<std::string> tools = {
        R"json({"type":"function","function":{"name":"write_file","description":"Write or overwrite a file on disk with full content.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path (supports ~)"},"content":{"type":"string","description":"Complete file content"}},"required":["path","content"]}}})json",
        R"json({"type":"function","function":{"name":"read_file","description":"Read a text file from disk.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File path (supports ~)"}},"required":["path"]}}})json",
        R"json({"type":"function","function":{"name":"bash","description":"Execute a shell command in zsh (e.g. ls, python3, open <file>).","parameters":{"type":"object","properties":{"command":{"type":"string","description":"Shell command to run"}},"required":["command"]}}})json"
    };
    return tools;
}

std::string execute_local_tool(const ornith::ChatToolCall& tc) {
    auto fields = ornith::parse_json_object_fields(tc.arguments_json);
    auto get_arg = [&](const std::string& k) -> std::string {
        for (const auto& [fk, fv] : fields) {
            if (fk == k) return fv;
        }
        return "";
    };

    if (tc.name == "write_file") {
        std::string raw_path = get_arg("path");
        std::string content  = get_arg("content");
        if (raw_path.empty()) return "ERROR: missing path";
        std::string full_path = expand_user_path(raw_path);
        try {
            std::filesystem::path fp(full_path);
            if (fp.has_parent_path()) std::filesystem::create_directories(fp.parent_path());
            std::ofstream ofs(full_path, std::ios::binary | std::ios::trunc);
            if (!ofs) return "ERROR: cannot open file for writing: " + full_path;
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
            ofs.close();
            return "OK: wrote " + std::to_string(content.size()) + " bytes to " + full_path;
        } catch (const std::exception& e) {
            return std::string("ERROR: ") + e.what();
        }
    }

    if (tc.name == "read_file") {
        std::string full_path = expand_user_path(get_arg("path"));
        if (full_path.empty()) return "ERROR: missing path";
        std::ifstream ifs(full_path, std::ios::binary);
        if (!ifs) return "ERROR: cannot open file: " + full_path;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string data = oss.str();
        if (data.size() > 65536) data = data.substr(0, 65536) + "\n...[truncated]";
        return data;
    }

    if (tc.name == "bash") {
        std::string cmd = get_arg("command");
        if (cmd.empty()) return "ERROR: missing command";
        std::string wrapped = "/bin/zsh -c '" + [&]() {
            std::string esc;
            for (char c : cmd) {
                if (c == '\'') esc += "'\\''";
                else esc.push_back(c);
            }
            return esc;
        }() + "' </dev/null 2>&1";
        FILE* pipe = ::popen(wrapped.c_str(), "r");
        if (!pipe) return "ERROR: popen failed";
        std::string out;
        char buf[4096];
        while (size_t n = std::fread(buf, 1, sizeof(buf), pipe)) {
            if (out.size() < 16384) out.append(buf, n);
        }
        int status = ::pclose(pipe);
        int code = WIFEXITED(status) ? WEXITSTATUS(status) : status;
        return "exit_code=" + std::to_string(code) + (out.empty() ? "" : "\n" + out);
    }

    return "ERROR: unknown tool " + tc.name;
}

std::string trim_chat_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

void run_chat_turn(ornith::Qwen35MoeModel& model,
                   const ornith::Qwen35Tokenizer& tok,
                   ornith::M4ThreadPool& pool,
                   ornith::Qwen35MoeState& state,
                   std::vector<ornith::ChatMessage>& history,
                   std::vector<int32_t>& live_tokens,
                   const std::vector<std::string>& active_tools,
                   const ornith::SamplingParams& sp,
                   std::mt19937& rng,
                   int max_tokens,
                   int max_ctx,
                   bool enable_think,
                   bool enable_tools) {
    for (int agent_step = 0; agent_step < 16; ++agent_step) {
        if (live_tokens.empty()) {
            std::string fp = tok.format_chat(history, active_tools, true, true, enable_think);
            live_tokens = tok.encode(fp);
        }
        int32_t matched = state.match_prefix_and_restore(live_tokens);
        int32_t n_eval  = static_cast<int32_t>(live_tokens.size()) - matched;
        if (static_cast<int>(live_tokens.size()) >= max_ctx) {
            std::fprintf(stderr, "\n[Local-Ornith-35B-Apple-M4-Engine: context full (%zu >= %d)]\n", live_tokens.size(), max_ctx);
            break;
        }
        if (n_eval >= 256) {
            std::fprintf(stderr, "\n[Local-Ornith-35B-Apple-M4-Engine: prefilling %d tokens (cached=%d)...]\n", n_eval, matched);
            std::fflush(stderr);
        }

        std::vector<float> logits;
        auto t0 = std::chrono::steady_clock::now();
        constexpr int32_t kChunk = 1024;
        for (size_t off = static_cast<size_t>(matched); off < live_tokens.size(); off += kChunk) {
            int32_t n = static_cast<int32_t>(std::min<size_t>(kChunk, live_tokens.size() - off));
            model.forward(pool, state, live_tokens.data() + off, n, logits);
        }
        state.save_checkpoint(live_tokens);
        auto t1 = std::chrono::steady_clock::now();

        if (enable_think) {
            std::printf("\n<think>\n");
            std::fflush(stdout);
        } else {
            std::printf("\n");
        }

        std::string raw_gen;
        std::vector<int32_t> gen_ids;
        int gen = 0;
        const int limit = (max_tokens > 0) ? max_tokens : (max_ctx - state.n_past);
        for (int s = 0; s < limit; ++s) {
            int32_t nxt = ornith::sample_token(logits, sp, rng);
            if (tok.is_eos(nxt)) {
                if (gen == 0) std::fprintf(stderr, "\n[Local-Ornith-35B-Apple-M4-Engine: immediate EOS at token 0, id=%d]\n", nxt);
                break;
            }
            ++gen;
            gen_ids.push_back(nxt);
            std::string piece = tok.decode_token(nxt);
            raw_gen += piece;
            std::printf("%s", piece.c_str());
            std::fflush(stdout);
            if (s + 1 < limit) {
                model.forward(pool, state, &nxt, 1, logits);
            }
        }
        std::printf("\n");
        live_tokens.insert(live_tokens.end(), gen_ids.begin(), gen_ids.end());
        state.save_checkpoint(state.cached_tokens);
        auto t2 = std::chrono::steady_clock::now();
        double dt_pp = std::chrono::duration<double>(t1 - t0).count();
        double dt_tg = std::chrono::duration<double>(t2 - t1).count();
        std::fprintf(stderr, "[prefill=%d (cached=%d) %.2f t/s | decode=%d %.2f t/s]\n",
                     n_eval, matched, dt_pp > 0 ? n_eval / dt_pp : 0.0,
                     gen, dt_tg > 0 ? gen / dt_tg : 0.0);

        auto po = ornith::parse_qwen35_output(raw_gen, enable_think);
        history.push_back({"assistant", po.content, po.reasoning_content, po.tool_calls});

        if (gen == limit && limit > 0) {
            std::fprintf(stderr, "[Local-Ornith-35B-Apple-M4-Engine: warning — max token limit reached (%d)]\n", limit);
        }
        if (enable_tools && po.tool_calls.empty() &&
            raw_gen.find("<tool_call>") != std::string::npos &&
            raw_gen.find("</tool_call>") == std::string::npos) {
            std::fprintf(stderr, "[Local-Ornith-35B-Apple-M4-Engine: warning — truncated <tool_call> missing closing </tool_call>]\n");
        }
        if (!enable_tools || po.tool_calls.empty()) break;

        std::ostringstream tool_suf;
        tool_suf << "<|im_end|>\n<|im_start|>user";
        for (const auto& tc : po.tool_calls) {
            std::string tool_res = execute_local_tool(tc);
            std::fprintf(stderr, "[tool %s] -> %s\n", tc.name.c_str(),
                         tool_res.substr(0, std::min<size_t>(tool_res.size(), 180)).c_str());
            history.push_back({"tool", tool_res, "", {}});
            tool_suf << "\n<tool_response>\n" << trim_chat_ws(tool_res) << "\n</tool_response>";
        }
        tool_suf << "<|im_end|>\n<|im_start|>assistant\n"
                 << (enable_think ? "<think>\n" : "<think>\n\n</think>\n\n");
        auto suf_ids = tok.encode(tool_suf.str());
        live_tokens.insert(live_tokens.end(), suf_ids.begin(), suf_ids.end());
    }
}

} // namespace

int main(int argc, char** argv) {
    // Prevent Accelerate from spawning a competing GCD pool alongside our 8 M4ThreadPool threads;
    // AMX matrix compute runs cleanly without oversubscribing the 10-core M4.
    setenv("VECLIB_MAXIMUM_THREADS", "1", 0);

    std::string model_path = default_model_path();
    std::string prompt;
    std::string host = "127.0.0.1";
    int port = 8099;
    int threads = 8;
    int prefetch_threads = 2;
    int max_tokens = -1; // -1 = unlimited (until EOS or max_ctx)
    int max_ctx = 131072;
    int bench_pp = 128;
    int bench_tg = 32;
    float temp = -1.0f;
    bool verify_only = false;
    bool server_mode = false;
    bool bench_mode = false;
    bool warm_hot = true;
    bool pin_hot = false;
    bool chat_wrap = false;
    bool enable_think = true;
    bool enable_tools = true;
    bool inline_think = true;
    bool verbose_srv = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--verify-quant") verify_only = true;
        else if (a == "--server") server_mode = true;
        else if (a == "--bench") bench_mode = true;
        else if (a == "--pin-hot") pin_hot = true;
        else if (a == "--no-warm") warm_hot = false;
        else if (a == "--chat") chat_wrap = true;
        else if (a == "--no-tools") enable_tools = false;
        else if (a == "--no-think") enable_think = false;
        else if (a == "--separate-reasoning") inline_think = false;
        else if (a == "--verbose") verbose_srv = true;
        else if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--prefetch-threads" && i + 1 < argc) prefetch_threads = std::atoi(argv[++i]);
        else if ((a == "-n" || a == "--max-tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--temp" && i + 1 < argc) temp = std::strtof(argv[++i], nullptr);
        else if (a == "--pp" && i + 1 < argc) bench_pp = std::atoi(argv[++i]);
        else if (a == "--tg" && i + 1 < argc) bench_tg = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
    }

    if (temp < 0.0f) temp = chat_wrap ? 0.6f : 0.0f;

    if (verify_only) {
        bool ok = ornith::verify_quant_kernels();
        std::printf("verify_quant_kernels: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    if (!server_mode && !bench_mode && !chat_wrap && prompt.empty()) {
        print_usage();
        return 0;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    ornith::Qwen35MoeModel model;
    if (!model.load(model_path, warm_hot, pin_hot, prefetch_threads)) {
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();

    ornith::Qwen35Tokenizer tok;
    tok.init(model.tokenizer(), model.params());

    ornith::M4ThreadPool pool(threads);

    std::fprintf(stderr,
        "Local-Ornith-35B-Apple-M4-Engine: loaded %s in %.2fs | hot=%.2f GB, experts=%.2f GB | threads=%d, prefetch=%d\n",
        model_path.c_str(), load_s,
        model.gguf().hot_bytes() / 1e9,
        model.gguf().expert_bytes() / 1e9,
        threads, prefetch_threads);

    if (server_mode) {
        ornith::OrnithServer srv(model, tok, pool, max_ctx, 8, inline_think, verbose_srv);
        return srv.listen_and_serve(host, port) ? 0 : 1;
    }

    if (bench_mode) {
        ornith::Qwen35MoeState state;
        state.init(model.params(), std::max(4096, bench_pp + bench_tg + 64), max_ctx);
        std::vector<int32_t> pp_toks(bench_pp, 100);
        std::vector<float> logits;

        auto tp0 = std::chrono::steady_clock::now();
        model.forward(pool, state, pp_toks.data(), bench_pp, logits);
        auto tp1 = std::chrono::steady_clock::now();

        ornith::SamplingParams sp;
        sp.temperature = 0.0f;
        std::mt19937 rng(42);

        auto td0 = std::chrono::steady_clock::now();
        for (int s = 0; s < bench_tg; ++s) {
            int32_t nxt = ornith::sample_token(logits, sp, rng);
            if (s + 1 < bench_tg) {
                model.forward(pool, state, &nxt, 1, logits);
            }
        }
        auto td1 = std::chrono::steady_clock::now();

        double pp_s = std::chrono::duration<double>(tp1 - tp0).count();
        double tg_s = std::chrono::duration<double>(td1 - td0).count();
        std::printf("[CRUDO] pp%d: %.2f ms (%.2f t/s) | tg%d: %.2f ms (%.2f t/s)\n",
                    bench_pp, pp_s * 1000.0, bench_pp / pp_s,
                    bench_tg, tg_s * 1000.0, bench_tg / tg_s);
        return 0;
    }

    // Interactive Terminal chat REPL when --chat is passed without -p
    if (chat_wrap) {
        ornith::Qwen35MoeState state;
        state.init(model.params(), 4096, max_ctx);
        state.max_checkpoints = 8;
        std::vector<ornith::ChatMessage> history;
        std::vector<int32_t> live_tokens;
        const std::vector<std::string> empty_tools;
        const auto& active_tools = enable_tools ? builtin_chat_tools() : empty_tools;
        ornith::SamplingParams sp;
        sp.temperature = temp;
        sp.top_k = 20;
        sp.top_p = 0.95f;
        std::mt19937 rng(prompt.empty() ? std::random_device{}() : 42u);

        if (!prompt.empty()) {
            history.push_back({"user", prompt, "", {}});
            run_chat_turn(model, tok, pool, state, history, live_tokens, active_tools, sp, rng,
                          max_tokens, max_ctx, enable_think, enable_tools);
            return 0;
        }

        std::printf("Local-Ornith-35B-Apple-M4-Engine interactive chat ready (%s, type 'exit' or 'quit' to stop).\n",
                    enable_tools ? "tools enabled: write_file/read_file/bash" : "tools disabled");
        std::string line;
        while (true) {
            std::printf("\nYou > ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "exit" || line == "quit") break;
            if (line.empty()) continue;

            history.push_back({"user", line, "", {}});
            if (!live_tokens.empty()) {
                std::ostringstream user_suf;
                user_suf << "<|im_end|>\n<|im_start|>user\n" << trim_chat_ws(line)
                         << "<|im_end|>\n<|im_start|>assistant\n"
                         << (enable_think ? "<think>\n" : "<think>\n\n</think>\n\n");
                auto add_ids = tok.encode(user_suf.str());
                live_tokens.insert(live_tokens.end(), add_ids.begin(), add_ids.end());
            }
            run_chat_turn(model, tok, pool, state, history, live_tokens, active_tools, sp, rng,
                          max_tokens, max_ctx, enable_think, enable_tools);
        }
        return 0;
    }

    std::vector<int32_t> prompt_ids = tok.encode(prompt);
    const int cli_limit = (max_tokens > 0) ? max_tokens : (max_ctx - static_cast<int>(prompt_ids.size()));
    ornith::Qwen35MoeState state;
    state.init(model.params(), std::max(4096, static_cast<int>(prompt_ids.size()) + 1024), max_ctx);

    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();
    constexpr int32_t kChunk = 1024;
    for (size_t off = 0; off < prompt_ids.size(); off += kChunk) {
        int32_t n = static_cast<int32_t>(std::min<size_t>(kChunk, prompt_ids.size() - off));
        model.forward(pool, state, prompt_ids.data() + off, n, logits);
    }
    auto t1 = std::chrono::steady_clock::now();

    ornith::SamplingParams sp;
    sp.temperature = temp;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    std::mt19937 rng(42);

    int gen = 0;
    for (int s = 0; s < cli_limit; ++s) {
        int32_t nxt = ornith::sample_token(logits, sp, rng);
        if (tok.is_eos(nxt)) {
            if (gen == 0) {
                std::fprintf(stderr, "\n[Local-Ornith-35B-Apple-M4-Engine: immediate EOS at token 0, id=%d]\n", nxt);
            }
            break;
        }
        ++gen;
        std::string piece = tok.decode_token(nxt);
        std::printf("%s", piece.c_str());
        std::fflush(stdout);
        if (s + 1 < cli_limit) {
            model.forward(pool, state, &nxt, 1, logits);
        }
    }
    std::printf("\n");
    auto t2 = std::chrono::steady_clock::now();
    double dt_pp = std::chrono::duration<double>(t1 - t0).count();
    double dt_tg = std::chrono::duration<double>(t2 - t1).count();
    std::fprintf(stderr, "Local-Ornith-35B-Apple-M4-Engine: prefill=%zu tok (%.2f t/s) | decode=%d tok (%.2f t/s)\n",
                 prompt_ids.size(), prompt_ids.size() / dt_pp,
                 gen, dt_tg > 0 ? gen / dt_tg : 0.0);
    return 0;
}
