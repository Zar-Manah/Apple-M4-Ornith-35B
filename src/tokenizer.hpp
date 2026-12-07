#pragma once

#include "gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ornith {

struct ChatToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ChatMessage {
    std::string role; // system, user, assistant, tool
    std::string content;
    std::string reasoning_content;
    std::vector<ChatToolCall> tool_calls;
};

class Qwen35Tokenizer {
public:
    void init(const TokenizerData& data, const ModelParams& params);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    bool is_eos(int32_t id) const;

    // Exact Qwen3.5 ChatML formatter matching Ornith's GGUF tokenizer.chat_template
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            const std::vector<std::string>& tools_raw_json,
                            bool add_generation_prompt,
                            bool preserve_thinking,
                            bool enable_thinking) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }

private:
    std::vector<std::string> pretokenize(const std::string& text) const;
    std::vector<int32_t> bpe_encode_piece(const std::string& piece) const;

    std::vector<std::string> id_to_token_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    std::string byte_to_gpt2_[256];
    std::unordered_map<std::string, uint8_t> gpt2_to_byte_;

    int32_t eos_id_ = 248046;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_ = 248046;
    int32_t think_start_id_ = 248068;
    int32_t think_end_id_ = 248069;
};

} // namespace ornith
