#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <sstream>

namespace ornith {

namespace {

std::string encode_utf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

uint32_t decode_utf8_at(const std::string& s, size_t pos, size_t& next_pos) {
    const uint8_t c = static_cast<uint8_t>(s[pos]);
    if (c < 0x80) {
        next_pos = pos + 1;
        return c;
    } else if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        next_pos = pos + 2;
        return ((c & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
    } else if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        next_pos = pos + 3;
        return ((c & 0x0F) << 12) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6) |
               (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
    } else if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        next_pos = pos + 4;
        return ((c & 0x07) << 18) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12) |
               ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6) |
               (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
    }
    next_pos = pos + 1;
    return c;
}

bool is_unicode_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0;
}

bool is_unicode_digit(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

bool is_unicode_letter_or_mark(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    if (cp >= 0xC0 && cp <= 0x2AF && cp != 0xD7 && cp != 0xF7) return true; // Latin-1/Extended (Spanish, etc.)
    if (cp >= 0x300 && cp <= 0x36F) return true; // Combining diacritical marks
    if (cp >= 0x370 && cp <= 0x1FFF) return true; // Greek, Cyrillic, etc.
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK
    if (cp >= 0x3040 && cp <= 0x30FF) return true; // Hiragana/Katakana
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    return false;
}

std::string trim_str(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

} // namespace

void Qwen35Tokenizer::init(const TokenizerData& data, const ModelParams& params) {
    id_to_token_ = data.tokens;
    token_types_ = data.token_types;
    eos_id_ = params.eos_token_id;

    // Standard GPT-2 bytes_to_unicode mapping
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(extra++);
        byte_to_gpt2_[b] = encode_utf8(cp);
        gpt2_to_byte_[byte_to_gpt2_[b]] = static_cast<uint8_t>(b);
    }

    token_to_id_.clear();
    token_to_id_.reserve(id_to_token_.size());
    special_tokens_.clear();

    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        const auto& tk = id_to_token_[i];
        token_to_id_[tk] = static_cast<int32_t>(i);
        const int32_t tt = (i < token_types_.size()) ? token_types_[i] : 1;
        if (tt == 3 || tt == 4) {
            special_tokens_.emplace_back(tk, static_cast<int32_t>(i));
        }
        if (tk == "<|im_start|>") im_start_id_ = static_cast<int32_t>(i);
        else if (tk == "<|im_end|>") im_end_id_ = static_cast<int32_t>(i);
        else if (tk == "<think>") think_start_id_ = static_cast<int32_t>(i);
        else if (tk == "</think>") think_end_id_ = static_cast<int32_t>(i);
    }

    // Longest special token first for greedy match
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    merge_ranks_.reserve(data.merges.size());
    for (size_t i = 0; i < data.merges.size(); ++i) {
        merge_ranks_[data.merges[i]] = static_cast<int32_t>(i);
    }
}

std::vector<std::string> Qwen35Tokenizer::pretokenize(const std::string& text) const {
    // Implements Qwen3.5 pre-tokenizer regex:
    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    std::vector<std::string> out;
    const size_t n = text.size();
    size_t i = 0;

    while (i < n) {
        // 1. Contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
        if (text[i] == '\'' && i + 1 < n) {
            char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 1])));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                out.push_back(text.substr(i, 2));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 2])));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    out.push_back(text.substr(i, 3));
                    i += 3;
                    continue;
                }
            }
        }

        size_t nx = i;
        uint32_t cp = decode_utf8_at(text, i, nx);

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_unicode_letter_or_mark(cp)) {
            size_t j = nx;
            while (j < n) {
                size_t jn = j;
                uint32_t cp2 = decode_utf8_at(text, j, jn);
                if (!is_unicode_letter_or_mark(cp2)) break;
                j = jn;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (cp != '\r' && cp != '\n' && !is_unicode_digit(cp) && nx < n) {
            size_t nx2 = nx;
            uint32_t cp2 = decode_utf8_at(text, nx, nx2);
            if (is_unicode_letter_or_mark(cp2)) {
                size_t j = nx2;
                while (j < n) {
                    size_t jn = j;
                    uint32_t cp3 = decode_utf8_at(text, j, jn);
                    if (!is_unicode_letter_or_mark(cp3)) break;
                    j = jn;
                }
                out.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // 3. \p{N} (single digit in Qwen)
        if (is_unicode_digit(cp)) {
            out.push_back(text.substr(i, nx - i));
            i = nx;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (cp == ' ' && nx < n) {
            size_t nx2 = nx;
            uint32_t cp2 = decode_utf8_at(text, nx, nx2);
            if (!is_unicode_ws(cp2) && !is_unicode_letter_or_mark(cp2) && !is_unicode_digit(cp2)) {
                size_t j = nx2;
                while (j < n) {
                    size_t jn = j;
                    uint32_t cp3 = decode_utf8_at(text, j, jn);
                    if (is_unicode_ws(cp3) || is_unicode_letter_or_mark(cp3) || is_unicode_digit(cp3)) break;
                    j = jn;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                out.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }
        if (!is_unicode_ws(cp) && !is_unicode_letter_or_mark(cp) && !is_unicode_digit(cp)) {
            size_t j = nx;
            while (j < n) {
                size_t jn = j;
                uint32_t cp3 = decode_utf8_at(text, j, jn);
                if (is_unicode_ws(cp3) || is_unicode_letter_or_mark(cp3) || is_unicode_digit(cp3)) break;
                j = jn;
            }
            while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 5. \s*[\r\n]+ or \s+(?!\S) or \s+
        if (is_unicode_ws(cp)) {
            size_t j = nx;
            bool saw_nl = (cp == '\r' || cp == '\n');
            while (j < n) {
                size_t jn = j;
                uint32_t cp2 = decode_utf8_at(text, j, jn);
                if (!is_unicode_ws(cp2)) break;
                if (cp2 == '\r' || cp2 == '\n') saw_nl = true;
                else if (saw_nl) break; // stop after newlines end
                j = jn;
            }
            if (!saw_nl && j < n && (j - i) > 1) {
                // \s+(?!\S) leaves the final space to attach to the next word!
                --j;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        out.push_back(text.substr(i, nx - i));
        i = nx;
    }
    return out;
}

std::vector<int32_t> Qwen35Tokenizer::bpe_encode_piece(const std::string& piece) const {
    std::vector<std::string> word;
    word.reserve(piece.size());
    for (unsigned char b : piece) {
        word.push_back(byte_to_gpt2_[b]);
    }
    if (word.empty()) return {};

    while (word.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            std::string key = word[i] + " " + word[i + 1];
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == std::numeric_limits<int32_t>::max()) break;

        const std::string first = word[best_idx];
        const std::string second = word[best_idx + 1];
        std::vector<std::string> next;
        next.reserve(word.size());
        size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
                next.push_back(first + second);
                i += 2;
            } else {
                next.push_back(std::move(word[i]));
                ++i;
            }
        }
        word = std::move(next);
    }

    std::vector<int32_t> ids;
    ids.reserve(word.size());
    for (const auto& sym : word) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        }
    }
    return ids;
}

std::vector<int32_t> Qwen35Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    size_t pos = 0;
    size_t chunk_start = 0;

    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        if (text[pos] == '<' || text[pos] == '[') {
            for (const auto& sp : special_tokens_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    matched_id = sp.second;
                    matched_len = sp.first.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > chunk_start) {
                for (const auto& piece : pretokenize(text.substr(chunk_start, pos - chunk_start))) {
                    auto ids = bpe_encode_piece(piece);
                    out.insert(out.end(), ids.begin(), ids.end());
                }
            }
            out.push_back(matched_id);
            pos += matched_len;
            chunk_start = pos;
        } else {
            ++pos;
        }
    }
    if (chunk_start < text.size()) {
        for (const auto& piece : pretokenize(text.substr(chunk_start))) {
            auto ids = bpe_encode_piece(piece);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }
    return out;
}

std::string Qwen35Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    const int32_t tt = (static_cast<size_t>(id) < token_types_.size()) ? token_types_[id] : 1;
    const std::string& tok = id_to_token_[id];
    if (tt == 3 || tt == 4) {
        return tok;
    }
    std::string bytes;
    bytes.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        size_t nx = i;
        (void)decode_utf8_at(tok, i, nx);
        std::string ch = tok.substr(i, nx - i);
        auto it = gpt2_to_byte_.find(ch);
        if (it != gpt2_to_byte_.end()) {
            bytes.push_back(static_cast<char>(it->second));
        } else {
            bytes += ch;
        }
        i = nx;
    }
    return bytes;
}

std::string Qwen35Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    for (int32_t id : ids) s += decode_token(id);
    return s;
}

bool Qwen35Tokenizer::is_eos(int32_t id) const {
    return id == eos_id_ || id == im_end_id_ || id == 248044;
}

std::string Qwen35Tokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                         const std::vector<std::string>& tools_raw_json,
                                         bool add_generation_prompt,
                                         bool preserve_thinking,
                                         bool enable_thinking) const {
    std::ostringstream oss;

    if (!tools_raw_json.empty()) {
        oss << "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const auto& tj : tools_raw_json) {
            oss << "\n" << tj;
        }
        oss << "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
               "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
               "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
               "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
               "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n"
               "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
               "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
               "</IMPORTANT>";
        if (!messages.empty() && messages[0].role == "system") {
            std::string sc = trim_str(messages[0].content);
            if (!sc.empty()) oss << "\n\n" << sc;
        }
        oss << "<|im_end|>\n";
    } else if (!messages.empty() && messages[0].role == "system") {
        oss << "<|im_start|>system\n" << trim_str(messages[0].content) << "<|im_end|>\n";
    }

    int last_query_idx = static_cast<int>(messages.size()) - 1;
    for (int i = static_cast<int>(messages.size()) - 1; i >= 0; --i) {
        if (messages[i].role == "user") {
            std::string c = trim_str(messages[i].content);
            if (!(c.rfind("<tool_response>", 0) == 0 && c.size() >= 16 &&
                  c.compare(c.size() - 16, 16, "</tool_response>") == 0)) {
                last_query_idx = i;
                break;
            }
        }
    }

    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        std::string c = trim_str(m.content);
        if (m.role == "system") {
            continue;
        } else if (m.role == "user") {
            oss << "<|im_start|>user\n" << c << "<|im_end|>\n";
        } else if (m.role == "assistant") {
            std::string rc = trim_str(m.reasoning_content);
            if (rc.empty()) {
                size_t end_th = c.find("</think>");
                if (end_th != std::string::npos) {
                    std::string before = c.substr(0, end_th);
                    size_t st_th = before.rfind("<think>");
                    rc = trim_str(st_th != std::string::npos ? before.substr(st_th + 7) : before);
                    c = trim_str(c.substr(end_th + 8));
                }
            }
            if (preserve_thinking || static_cast<int>(i) > last_query_idx) {
                oss << "<|im_start|>assistant\n<think>\n" << rc << "\n</think>\n\n" << c;
            } else {
                oss << "<|im_start|>assistant\n" << c;
            }
            if (!m.tool_calls.empty()) {
                for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                    const auto& tc = m.tool_calls[k];
                    if (k == 0) {
                        oss << (!c.empty() ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=")
                            << tc.name << ">\n";
                    } else {
                        oss << "\n<tool_call>\n<function=" << tc.name << ">\n";
                    }
                    if (!tc.arguments_json.empty()) {
                        // Emit Qwen3.5 <parameter=key>\nvalue\n</parameter> pairs from flat JSON object
                        std::string aj = trim_str(tc.arguments_json);
                        bool emitted_kv = false;
                        if (aj.size() >= 2 && aj.front() == '{' && aj.back() == '}') {
                            size_t p = 1;
                            auto skip_sp = [&]() {
                                while (p < aj.size() - 1 && (aj[p] == ' ' || aj[p] == '\t' || aj[p] == '\n' || aj[p] == '\r')) ++p;
                            };
                            while (p < aj.size() - 1) {
                                skip_sp();
                                if (aj[p] == ',') { ++p; continue; }
                                if (aj[p] != '"') break;
                                ++p;
                                auto append_json_esc = [&](std::string& dst, const std::string& src, size_t& pos) {
                                    char e = src[pos + 1];
                                    if (e == 'n') { dst.push_back('\n'); pos += 2; return; }
                                    if (e == 't') { dst.push_back('\t'); pos += 2; return; }
                                    if (e == 'r') { dst.push_back('\r'); pos += 2; return; }
                                    if (e == 'b') { dst.push_back('\b'); pos += 2; return; }
                                    if (e == 'f') { dst.push_back('\f'); pos += 2; return; }
                                    if (e == 'u' && pos + 5 < src.size()) {
                                        auto parse_hex4 = [&](size_t at, uint32_t& out) -> bool {
                                            uint32_t v = 0;
                                            for (size_t d = 0; d < 4; ++d) {
                                                char ch = src[at + d];
                                                v <<= 4;
                                                if (ch >= '0' && ch <= '9') v |= static_cast<uint32_t>(ch - '0');
                                                else if (ch >= 'a' && ch <= 'f') v |= static_cast<uint32_t>(ch - 'a' + 10);
                                                else if (ch >= 'A' && ch <= 'F') v |= static_cast<uint32_t>(ch - 'A' + 10);
                                                else return false;
                                            }
                                            out = v;
                                            return true;
                                        };
                                        uint32_t cp = 0;
                                        if (parse_hex4(pos + 2, cp)) {
                                            pos += 6;
                                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 5 < src.size() &&
                                                src[pos] == '\\' && src[pos + 1] == 'u') {
                                                uint32_t lo = 0;
                                                if (parse_hex4(pos + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                                    pos += 6;
                                                }
                                            }
                                            dst += encode_utf8(cp);
                                            return;
                                        }
                                    }
                                    dst.push_back(e);
                                    pos += 2;
                                };
                                std::string k;
                                while (p < aj.size() && aj[p] != '"') {
                                    if (aj[p] == '\\' && p + 1 < aj.size()) append_json_esc(k, aj, p);
                                    else { k.push_back(aj[p++]); }
                                }
                                if (p >= aj.size()) break;
                                ++p; // closing '"'
                                skip_sp();
                                if (p >= aj.size() || aj[p] != ':') break;
                                ++p;
                                skip_sp();
                                std::string v;
                                if (p < aj.size() && aj[p] == '"') {
                                    ++p;
                                    while (p < aj.size() && aj[p] != '"') {
                                        if (aj[p] == '\\' && p + 1 < aj.size()) append_json_esc(v, aj, p);
                                        else { v.push_back(aj[p++]); }
                                    }
                                    if (p < aj.size()) ++p;
                                } else {
                                    int depth = 0;
                                    bool in_s = false;
                                    size_t vs = p;
                                    while (p < aj.size() - 1) {
                                        char c = aj[p];
                                        if (c == '"' && (p == 0 || aj[p - 1] != '\\')) in_s = !in_s;
                                        else if (!in_s) {
                                            if (c == '{' || c == '[') ++depth;
                                            else if (c == '}' || c == ']') { if (depth == 0) break; --depth; }
                                            else if (c == ',' && depth == 0) break;
                                        }
                                        ++p;
                                    }
                                    v = trim_str(aj.substr(vs, p - vs));
                                }
                                oss << "<parameter=" << k << ">\n" << v << "\n</parameter>\n";
                                emitted_kv = true;
                            }
                        }
                        if (!emitted_kv) {
                            oss << "<parameter=arguments>\n" << aj << "\n</parameter>\n";
                        }
                    }
                    oss << "</function>\n</tool_call>";
                }
            }
            oss << "<|im_end|>\n";
        } else if (m.role == "tool") {
            const bool prev_tool = (i > 0 && messages[i - 1].role == "tool");
            const bool next_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
            if (!prev_tool) oss << "<|im_start|>user";
            oss << "\n<tool_response>\n" << c << "\n</tool_response>";
            if (!next_tool) oss << "<|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        oss << "<|im_start|>assistant\n";
        if (!enable_thinking) {
            oss << "<think>\n\n</think>\n\n";
        } else {
            oss << "<think>\n";
        }
    }

    return oss.str();
}

} // namespace ornith
