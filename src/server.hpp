#pragma once

#include "m4_pool.hpp"
#include "model_qwen35moe.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ornith {

struct SamplingParams {
    float temperature = 1.0f;
    float top_p = 0.95f;
    int32_t top_k = 20;
    int32_t max_tokens = -1; // -1 = unlimited (until EOS or max_ctx)
    uint32_t seed = 0; // 0 -> random
};

int32_t sample_token(const std::vector<float>& logits,
                     const SamplingParams& sp,
                     std::mt19937& rng);

struct ParsedOutput {
    std::string reasoning_content;
    std::string content;
    std::vector<ChatToolCall> tool_calls;
};

ParsedOutput parse_qwen35_output(const std::string& raw, bool started_in_think);

// Extracts flat key->string/json-primitive pairs from a JSON object using the built-in parser.
std::vector<std::pair<std::string, std::string>> parse_json_object_fields(const std::string& json_str);

class OrnithServer {
public:
    OrnithServer(Qwen35MoeModel& model,
                 const Qwen35Tokenizer& tok,
                 M4ThreadPool& pool,
                 int32_t max_ctx = 131072,
                 int32_t max_checkpoints = 8,
                 bool inline_think = true,
                 bool verbose_tokens = false);

    bool listen_and_serve(const std::string& host, int port);

private:
    void handle_client(int client_fd);

    Qwen35MoeModel& model_;
    const Qwen35Tokenizer& tok_;
    M4ThreadPool& pool_;
    Qwen35MoeState state_;
    bool inline_think_ = true;
    bool verbose_tokens_ = false;
};

} // namespace ornith
