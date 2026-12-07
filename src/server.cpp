#include "server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>
#include <variant>

namespace ornith {

namespace {

// --- Minimal strict JSON parser & serializer ---
struct JsonVal;
using JsonArr = std::vector<JsonVal>;
using JsonObj = std::map<std::string, JsonVal>;

struct JsonVal {
    using Var = std::variant<std::nullptr_t, bool, double, std::string, JsonArr, JsonObj>;
    Var v{nullptr};

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool() const { return std::holds_alternative<bool>(v); }
    bool is_num()  const { return std::holds_alternative<double>(v); }
    bool is_str()  const { return std::holds_alternative<std::string>(v); }
    bool is_arr()  const { return std::holds_alternative<JsonArr>(v); }
    bool is_obj()  const { return std::holds_alternative<JsonObj>(v); }

    std::string as_str(const std::string& def = "") const {
        return is_str() ? std::get<std::string>(v) : def;
    }
    double as_num(double def = 0.0) const {
        return is_num() ? std::get<double>(v) : def;
    }
    bool as_bool(bool def = false) const {
        return is_bool() ? std::get<bool>(v) : def;
    }
    const JsonVal* get(const std::string& k) const {
        if (!is_obj()) return nullptr;
        const auto& m = std::get<JsonObj>(v);
        auto it = m.find(k);
        return it == m.end() ? nullptr : &it->second;
    }
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string json_dump(const JsonVal& jv) {
    if (jv.is_null()) return "null";
    if (jv.is_bool()) return std::get<bool>(jv.v) ? "true" : "false";
    if (jv.is_num()) {
        std::ostringstream oss;
        oss << std::get<double>(jv.v);
        return oss.str();
    }
    if (jv.is_str()) return json_escape(std::get<std::string>(jv.v));
    if (jv.is_arr()) {
        std::string s = "[";
        const auto& a = std::get<JsonArr>(jv.v);
        for (size_t i = 0; i < a.size(); ++i) {
            if (i) s += ",";
            s += json_dump(a[i]);
        }
        return s + "]";
    }
    std::string s = "{";
    const auto& o = std::get<JsonObj>(jv.v);
    bool first = true;
    for (const auto& [k, val] : o) {
        if (!first) s += ",";
        first = false;
        s += json_escape(k) + ":" + json_dump(val);
    }
    return s + "}";
}

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s), p_(0) {}

    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_val();
        skip_ws();
        return v;
    }

private:
    void skip_ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
    }

    char peek() const { return p_ < s_.size() ? s_[p_] : '\0'; }

    JsonVal parse_val() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') return JsonVal{parse_str()};
        if (c == 't' && s_.compare(p_, 4, "true") == 0)  { p_ += 4; return JsonVal{true}; }
        if (c == 'f' && s_.compare(p_, 5, "false") == 0) { p_ += 5; return JsonVal{false}; }
        if (c == 'n' && s_.compare(p_, 4, "null") == 0)  { p_ += 4; return JsonVal{nullptr}; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_num();
        throw std::runtime_error("JSON syntax error");
    }

    std::string parse_str() {
        if (s_[p_] != '"') throw std::runtime_error("Expected quote");
        ++p_;
        std::string out;
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p_ >= s_.size()) throw std::runtime_error("Bad escape");
                char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) throw std::runtime_error("Bad unicode");
                        uint32_t cp = static_cast<uint32_t>(std::stoul(s_.substr(p_, 4), nullptr, 16));
                        p_ += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 6 <= s_.size() &&
                            s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                            uint32_t lo = static_cast<uint32_t>(std::stoul(s_.substr(p_ + 2, 4), nullptr, 16));
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            p_ += 6;
                        }
                        if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
                        else if (cp <= 0x7FF) {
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
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string");
    }

    JsonVal parse_num() {
        size_t st = p_;
        if (s_[p_] == '-') ++p_;
        while (p_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[p_])) ||
               s_[p_] == '.' || s_[p_] == 'e' || s_[p_] == 'E' || s_[p_] == '+' || s_[p_] == '-')) {
            ++p_;
        }
        return JsonVal{std::stod(s_.substr(st, p_ - st))};
    }

    JsonVal parse_arr() {
        ++p_; // '['
        JsonArr a;
        skip_ws();
        if (peek() == ']') { ++p_; return JsonVal{std::move(a)}; }
        for (;;) {
            a.push_back(parse_val());
            skip_ws();
            if (peek() == ',') { ++p_; continue; }
            if (peek() == ']') { ++p_; break; }
            throw std::runtime_error("Expected , or ]");
        }
        return JsonVal{std::move(a)};
    }

    JsonVal parse_obj() {
        ++p_; // '{'
        JsonObj o;
        skip_ws();
        if (peek() == '}') { ++p_; return JsonVal{std::move(o)}; }
        for (;;) {
            skip_ws();
            std::string k = parse_str();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("Expected :");
            ++p_;
            o[std::move(k)] = parse_val();
            skip_ws();
            if (peek() == ',') { ++p_; continue; }
            if (peek() == '}') { ++p_; break; }
            throw std::runtime_error("Expected , or }");
        }
        return JsonVal{std::move(o)};
    }

    const std::string& s_;
    size_t p_;
};

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

bool send_all(int fd, const void* buf, size_t len) {
    const char* p = static_cast<const char*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_json(int fd, int status, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << (status == 200 ? " OK" : status == 404 ? " Not Found" : " Bad Request") << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

bool decode_chunked_body(const std::string& raw, size_t start, std::string& out, bool& complete) {
    out.clear();
    complete = false;
    size_t pos = start;
    while (pos < raw.size()) {
        size_t line_end = raw.find("\r\n", pos);
        if (line_end == std::string::npos) return true; // need more bytes
        std::string sz_str = raw.substr(pos, line_end - pos);
        size_t semi = sz_str.find(';');
        if (semi != std::string::npos) sz_str = sz_str.substr(0, semi);
        size_t chunk_sz = std::strtoull(sz_str.c_str(), nullptr, 16);
        pos = line_end + 2;
        if (chunk_sz == 0) {
            if (pos + 2 <= raw.size()) {
                complete = true;
            }
            return true;
        }
        if (pos + chunk_sz + 2 > raw.size()) return true; // need more bytes
        out.append(raw, pos, chunk_sz);
        pos += chunk_sz + 2;
    }
    return true;
}

} // namespace

int32_t sample_token(const std::vector<float>& logits, const SamplingParams& sp, std::mt19937& rng) {
    const int n = static_cast<int>(logits.size());
    if (sp.temperature <= 0.0f) {
        return static_cast<int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }

    int k = sp.top_k > 0 ? std::min(sp.top_k, n) : n;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(n);
    for (int i = 0; i < n; ++i) {
        cand.emplace_back(logits[i], static_cast<int32_t>(i));
    }
    if (k < n) {
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(k);
    } else {
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const float inv_t = 1.0f / sp.temperature;
    const float max_l = cand[0].first * inv_t;
    double sum_p = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first * inv_t - max_l));
        sum_p += probs[i];
    }
    for (double& p : probs) p /= sum_p;

    // Top-p cutoff
    size_t keep = probs.size();
    if (sp.top_p < 1.0f && sp.top_p > 0.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= sp.top_p) {
                keep = i + 1;
                break;
            }
        }
    }

    double renorm = 0.0;
    for (size_t i = 0; i < keep; ++i) renorm += probs[i];
    std::uniform_real_distribution<double> uni(0.0, renorm);
    double target = uni(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (acc >= target) return cand[i].second;
    }
    return cand[0].second;
}

ParsedOutput parse_qwen35_output(const std::string& raw, bool started_in_think) {
    ParsedOutput res;
    std::string body = raw;
    if (started_in_think) {
        size_t end_th = body.find("</think>");
        if (end_th != std::string::npos) {
            res.reasoning_content = trim_ws(body.substr(0, end_th));
            body = trim_ws(body.substr(end_th + 8));
        } else {
            res.reasoning_content = trim_ws(body);
            body.clear();
        }
    } else {
        size_t st_th = body.find("<think>");
        size_t end_th = body.find("</think>");
        if (st_th != std::string::npos && end_th != std::string::npos && end_th > st_th) {
            res.reasoning_content = trim_ws(body.substr(st_th + 7, end_th - (st_th + 7)));
            body = trim_ws(body.substr(end_th + 8));
        }
    }

    // Parse <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>
    std::string text_only;
    size_t pos = 0;
    int call_idx = 0;
    while (pos < body.size()) {
        size_t tc_start = body.find("<tool_call>", pos);
        if (tc_start == std::string::npos) {
            text_only += body.substr(pos);
            break;
        }
        text_only += body.substr(pos, tc_start - pos);
        size_t tc_end = body.find("</tool_call>", tc_start);
        if (tc_end == std::string::npos) {
            text_only += body.substr(tc_start);
            break;
        }
        std::string block = body.substr(tc_start + 11, tc_end - (tc_start + 11));
        size_t fn_pos = block.find("<function=");
        if (fn_pos != std::string::npos) {
            size_t fn_gt = block.find('>', fn_pos + 10);
            if (fn_gt != std::string::npos) {
                ChatToolCall tc;
                tc.id = "call_" + std::to_string(call_idx++);
                tc.name = trim_ws(block.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
                std::ostringstream args_oss;
                args_oss << "{";
                bool first_arg = true;
                size_t pcur = fn_gt + 1;
                while (pcur < block.size()) {
                    size_t ps = block.find("<parameter=", pcur);
                    if (ps == std::string::npos) break;
                    size_t pgt = block.find('>', ps + 11);
                    if (pgt == std::string::npos) break;
                    size_t pe = block.find("</parameter>", pgt + 1);
                    if (pe == std::string::npos) break;
                    std::string pname = trim_ws(block.substr(ps + 11, pgt - (ps + 11)));
                    std::string pval  = block.substr(pgt + 1, pe - (pgt + 1));
                    // Strip single leading/trailing newline placed by template
                    if (!pval.empty() && pval.front() == '\n') pval.erase(pval.begin());
                    if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                    if (!first_arg) args_oss << ",";
                    first_arg = false;
                    args_oss << json_escape(pname) << ":";
                    // Keep valid JSON primitives/objects/numbers raw if they parse cleanly, else string-escape
                    bool is_json_val = false;
                    std::string tv = trim_ws(pval);
                    if (!tv.empty()) {
                        const bool looks_num = (tv[0] == '-' || (tv[0] >= '0' && tv[0] <= '9')) &&
                            !(tv.size() > 1 && tv[0] == '0' && tv[1] >= '0' && tv[1] <= '9');
                        if (tv[0] == '{' || tv[0] == '[' || tv == "true" || tv == "false" || tv == "null" || looks_num) {
                            try {
                                JsonParser jp(tv);
                                (void)jp.parse();
                                args_oss << tv;
                                is_json_val = true;
                            } catch (...) {}
                        }
                    }
                    if (!is_json_val) args_oss << json_escape(pval);
                    pcur = pe + 12;
                }
                args_oss << "}";
                tc.arguments_json = args_oss.str();
                res.tool_calls.push_back(std::move(tc));
            }
        }
        pos = tc_end + 12;
    }

    res.content = trim_ws(text_only);
    return res;
}

std::vector<std::pair<std::string, std::string>> parse_json_object_fields(const std::string& json_str) {
    std::vector<std::pair<std::string, std::string>> out;
    try {
        JsonParser jp(json_str);
        JsonVal v = jp.parse();
        if (!v.is_obj()) return out;
        for (const auto& [k, val] : std::get<JsonObj>(v.v)) {
            if (val.is_str()) {
                out.emplace_back(k, val.as_str());
            } else {
                out.emplace_back(k, json_dump(val));
            }
        }
    } catch (...) {}
    return out;
}

OrnithServer::OrnithServer(Qwen35MoeModel& model,
                           const Qwen35Tokenizer& tok,
                           M4ThreadPool& pool,
                           int32_t max_ctx,
                           int32_t max_checkpoints,
                           bool inline_think,
                           bool verbose_tokens)
    : model_(model), tok_(tok), pool_(pool),
      inline_think_(inline_think), verbose_tokens_(verbose_tokens) {
    state_.init(model_.params(), 4096, max_ctx);
    state_.max_checkpoints = max_checkpoints;
}

bool OrnithServer::listen_and_serve(const std::string& host, int port) {
    std::signal(SIGPIPE, SIG_IGN);

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) return false;

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        ::close(srv);
        return false;
    }

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::fprintf(stderr, "Local-Ornith-35B-Apple-M4-Engine: bind %s:%d failed\n", host.c_str(), port);
        ::close(srv);
        return false;
    }
    if (::listen(srv, 16) < 0) {
        ::close(srv);
        return false;
    }

    std::fprintf(stderr, "Local-Ornith-35B-Apple-M4-Engine: HTTP/OpenAI server listening on http://%s:%d\n", host.c_str(), port);
    for (;;) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
        handle_client(cfd);
        ::close(cfd);
    }
}

void OrnithServer::handle_client(int client_fd) {
    std::string raw;
    char buf[8192];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;
    bool is_chunked = false;
    std::string body;

    while (raw.size() < 32 * 1024 * 1024) {
        ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdr = raw.substr(0, hdr_end);
                std::string hdr_lo = hdr;
                for (auto& c : hdr_lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                size_t cl = hdr_lo.find("content-length:");
                if (cl != std::string::npos) {
                    content_len = std::strtoull(hdr_lo.c_str() + cl + 15, nullptr, 10);
                }
                if (hdr_lo.find("transfer-encoding: chunked") != std::string::npos ||
                    hdr_lo.find("transfer-encoding:chunked") != std::string::npos) {
                    is_chunked = true;
                }
            }
        }
        if (hdr_end != std::string::npos) {
            if (is_chunked) {
                bool done = false;
                decode_chunked_body(raw, hdr_end + 4, body, done);
                if (done) break;
            } else if (raw.size() >= hdr_end + 4 + content_len) {
                body = raw.substr(hdr_end + 4, content_len);
                break;
            }
        }
    }

    if (hdr_end == std::string::npos) return;
    std::string req_line = raw.substr(0, raw.find("\r\n"));

    if (req_line.rfind("OPTIONS ", 0) == 0) {
        send_str(client_fd,
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Connection: close\r\n\r\n");
        return;
    }

    if (req_line.rfind("GET / ", 0) == 0 || req_line.rfind("GET /health", 0) == 0) {
        send_http_json(client_fd, 200, "{\"status\":\"ok\",\"engine\":\"Local-Ornith-35B-Apple-M4-Engine\"}");
        return;
    }
    if (req_line.rfind("GET /v1/models", 0) == 0 || req_line.rfind("GET /models", 0) == 0) {
        send_http_json(client_fd, 200,
            "{\"object\":\"list\",\"data\":[{\"id\":\"Local-Ornith-35B-Apple-M4-Engine\",\"object\":\"model\",\"owned_by\":\"Local-Ornith-35B-Apple-M4-Engine\"}]}");
        return;
    }

    const bool is_chat = req_line.rfind("POST /v1/chat/completions", 0) == 0 ||
                         req_line.rfind("POST /chat/completions", 0) == 0;
    const bool is_comp = req_line.rfind("POST /v1/completions", 0) == 0 ||
                         req_line.rfind("POST /completions", 0) == 0;
    if (!is_chat && !is_comp) {
        send_http_json(client_fd, 404, "{\"error\":\"not found\"}");
        return;
    }

    JsonVal jreq;
    try {
        JsonParser jp(body);
        jreq = jp.parse();
    } catch (...) {
        send_http_json(client_fd, 400, "{\"error\":\"invalid json\"}");
        return;
    }

    SamplingParams sp;
    if (auto* v = jreq.get("temperature")) sp.temperature = static_cast<float>(v->as_num(1.0));
    if (auto* v = jreq.get("top_p"))       sp.top_p       = static_cast<float>(v->as_num(0.95));
    if (auto* v = jreq.get("top_k"))       sp.top_k       = static_cast<int32_t>(v->as_num(20));
    if (auto* v = jreq.get("max_tokens"); v && v->is_num()) {
        sp.max_tokens = static_cast<int32_t>(v->as_num(-1));
    }
    if (auto* v = jreq.get("max_completion_tokens"); v && v->is_num()) {
        sp.max_tokens = static_cast<int32_t>(v->as_num(sp.max_tokens));
    }
    const bool stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;

    std::vector<std::string> stop_seqs;
    if (auto* stp = jreq.get("stop")) {
        if (stp->is_str() && !stp->as_str().empty()) stop_seqs.push_back(stp->as_str());
        else if (stp->is_arr()) {
            for (const auto& s : std::get<JsonArr>(stp->v)) {
                if (s.is_str() && !s.as_str().empty()) stop_seqs.push_back(s.as_str());
            }
        }
    }

    bool preserve_thinking = true;
    bool enable_thinking = true;
    bool inline_think = inline_think_;
    if (auto* kw = jreq.get("chat_template_kwargs")) {
        if (auto* pt = kw->get("preserve_thinking")) preserve_thinking = pt->as_bool(true);
        if (auto* et = kw->get("enable_thinking"))   enable_thinking   = et->as_bool(true);
        if (auto* it = kw->get("inline_think"))      inline_think      = it->as_bool(inline_think_);
    }

    std::string prompt;
    if (is_chat) {
        std::vector<ChatMessage> msgs;
        if (auto* jm = jreq.get("messages"); jm && jm->is_arr()) {
            for (const auto& item : std::get<JsonArr>(jm->v)) {
                ChatMessage cm;
                if (auto* r = item.get("role")) cm.role = r->as_str();
                if (auto* rc = item.get("reasoning_content")) cm.reasoning_content = rc->as_str();
                if (auto* c = item.get("content")) {
                    if (c->is_str()) cm.content = c->as_str();
                    else if (c->is_arr()) {
                        for (const auto& part : std::get<JsonArr>(c->v)) {
                            if (auto* txt = part.get("text")) cm.content += txt->as_str();
                        }
                    }
                }
                if (auto* tcs = item.get("tool_calls"); tcs && tcs->is_arr()) {
                    for (const auto& tc_item : std::get<JsonArr>(tcs->v)) {
                        ChatToolCall tc;
                        if (auto* id = tc_item.get("id")) tc.id = id->as_str();
                        const JsonVal* fn = tc_item.get("function") ? tc_item.get("function") : &tc_item;
                        if (auto* nm = fn->get("name")) tc.name = nm->as_str();
                        if (auto* ag = fn->get("arguments")) {
                            tc.arguments_json = ag->is_str() ? ag->as_str() : json_dump(*ag);
                        }
                        cm.tool_calls.push_back(std::move(tc));
                    }
                }
                msgs.push_back(std::move(cm));
            }
        }
        std::vector<std::string> tools_raw;
        if (auto* jt = jreq.get("tools"); jt && jt->is_arr()) {
            for (const auto& t : std::get<JsonArr>(jt->v)) {
                tools_raw.push_back(json_dump(t));
            }
        }
        prompt = tok_.format_chat(msgs, tools_raw, true, preserve_thinking, enable_thinking);
    } else {
        prompt = jreq.get("prompt") ? jreq.get("prompt")->as_str() : "";
        enable_thinking = false;
    }

    const std::vector<int32_t> prompt_tokens = tok_.encode(prompt);
    if (prompt_tokens.empty()) {
        send_http_json(client_fd, 400, "{\"error\":\"empty prompt\"}");
        return;
    }

    const int32_t matched = state_.match_prefix_and_restore(prompt_tokens);
    const int32_t n_eval  = static_cast<int32_t>(prompt_tokens.size()) - matched;

    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();
    if (n_eval > 0) {
        // Chunked prefill (<= 1024 tokens/chunk) to amortize backbone dequantization & boost expert batching
        constexpr int32_t kChunk = 1024;
        for (int32_t off = matched; off < static_cast<int32_t>(prompt_tokens.size()); off += kChunk) {
            const int32_t n = std::min(kChunk, static_cast<int32_t>(prompt_tokens.size()) - off);
            model_.forward(pool_, state_, prompt_tokens.data() + off, n, logits);
        }
    }
    state_.save_checkpoint(prompt_tokens);
    auto t1 = std::chrono::steady_clock::now();

    std::mt19937 rng(sp.seed ? sp.seed : std::random_device{}());
    const int32_t limit = (sp.max_tokens > 0) ? sp.max_tokens : std::max<int32_t>(1, state_.max_ctx - state_.n_past);

    if (stream) {
        send_str(client_fd,
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "X-Accel-Buffering: no\r\n"
            "Connection: close\r\n\r\n");

        bool in_think = (is_chat && enable_thinking);
        std::string raw_gen;
        int32_t gen_tokens = 0;

        if (is_chat && enable_thinking && inline_think) {
            send_str(client_fd,
                "data: {\"id\":\"chatcmpl-m4\",\"object\":\"chat.completion.chunk\",\"model\":\"Local-Ornith-35B-Apple-M4-Engine\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"<think>\\n\"},\"finish_reason\":null}]}\n\n");
            if (verbose_tokens_) { std::fprintf(stderr, "<think>\n"); std::fflush(stderr); }
        }

        for (int32_t step = 0; step < limit; ++step) {
            int32_t next_id = sample_token(logits, sp, rng);
            if (tok_.is_eos(next_id)) break;
            ++gen_tokens;

            std::string piece = tok_.decode_token(next_id);
            raw_gen += piece;
            if (verbose_tokens_) { std::fprintf(stderr, "%s", piece.c_str()); std::fflush(stderr); }

            bool hit_stop = false;
            for (const auto& st : stop_seqs) {
                if (raw_gen.size() >= st.size() && raw_gen.compare(raw_gen.size() - st.size(), st.size(), st) == 0) {
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) break;

            if (is_chat) {
                std::string r_delta, c_delta;
                if (inline_think) {
                    c_delta = piece;
                } else if (in_think) {
                    if (next_id == tok_.think_end_id() || piece == "</think>") {
                        in_think = false;
                    } else {
                        r_delta = piece;
                    }
                } else {
                    c_delta = piece;
                }
                if (!r_delta.empty() || !c_delta.empty()) {
                    std::ostringstream chunk;
                    chunk << "data: {\"id\":\"chatcmpl-m4\",\"object\":\"chat.completion.chunk\",\"model\":\"Local-Ornith-35B-Apple-M4-Engine\",\"choices\":[{\"index\":0,\"delta\":{";
                    bool need_c = false;
                    if (!r_delta.empty()) {
                        chunk << "\"reasoning_content\":" << json_escape(r_delta);
                        need_c = true;
                    }
                    if (!c_delta.empty()) {
                        if (need_c) chunk << ",";
                        chunk << "\"content\":" << json_escape(c_delta);
                    }
                    chunk << "},\"finish_reason\":null}]}\n\n";
                    if (!send_str(client_fd, chunk.str())) break;
                }
            } else {
                std::ostringstream chunk;
                chunk << "data: {\"id\":\"cmpl-m4\",\"object\":\"text_completion\",\"model\":\"Local-Ornith-35B-Apple-M4-Engine\",\"choices\":[{\"index\":0,\"text\":"
                      << json_escape(piece) << ",\"finish_reason\":null}]}\n\n";
                if (!send_str(client_fd, chunk.str())) break;
            }

            if (step + 1 < limit) {
                model_.forward(pool_, state_, &next_id, 1, logits);
                if (is_chat && next_id == tok_.think_end_id()) {
                    state_.save_checkpoint(state_.cached_tokens);
                }
            }
        }
        state_.save_checkpoint(state_.cached_tokens);
        if (verbose_tokens_) std::fprintf(stderr, "\n");
        if (is_chat) {
            send_str(client_fd,
                "data: {\"id\":\"chatcmpl-m4\",\"object\":\"chat.completion.chunk\",\"model\":\"Local-Ornith-35B-Apple-M4-Engine\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n");
        } else {
            send_str(client_fd,
                "data: {\"id\":\"cmpl-m4\",\"object\":\"text_completion\",\"model\":\"Local-Ornith-35B-Apple-M4-Engine\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n");
        }
        auto t2 = std::chrono::steady_clock::now();
        double dt_pre = std::chrono::duration<double>(t1 - t0).count();
        double dt_dec = std::chrono::duration<double>(t2 - t1).count();
        std::fprintf(stderr, "Local-Ornith-35B-Apple-M4-Engine: prefill=%d tok (cached=%d) %.2f t/s | decode=%d tok %.2f t/s\n",
                     n_eval, matched, dt_pre > 0 ? n_eval / dt_pre : 0.0,
                     gen_tokens, dt_dec > 0 ? gen_tokens / dt_dec : 0.0);
        return;
    }

    // Non-streaming response
    std::string raw_gen;
    int32_t gen_tokens = 0;
    if (verbose_tokens_ && is_chat && enable_thinking) {
        std::fprintf(stderr, "<think>\n");
        std::fflush(stderr);
    }
    for (int32_t step = 0; step < limit; ++step) {
        int32_t next_id = sample_token(logits, sp, rng);
        if (tok_.is_eos(next_id)) break;
        ++gen_tokens;
        std::string piece = tok_.decode_token(next_id);
        raw_gen += piece;
        if (verbose_tokens_) { std::fprintf(stderr, "%s", piece.c_str()); std::fflush(stderr); }
        bool hit_stop = false;
        for (const auto& st : stop_seqs) {
            if (raw_gen.size() >= st.size() && raw_gen.compare(raw_gen.size() - st.size(), st.size(), st) == 0) {
                raw_gen.resize(raw_gen.size() - st.size());
                hit_stop = true;
                break;
            }
        }
        if (hit_stop) break;
        if (step + 1 < limit) {
            model_.forward(pool_, state_, &next_id, 1, logits);
            if (is_chat && next_id == tok_.think_end_id()) {
                state_.save_checkpoint(state_.cached_tokens);
            }
        }
    }
    state_.save_checkpoint(state_.cached_tokens);
    if (verbose_tokens_) std::fprintf(stderr, "\n");
    auto t2 = std::chrono::steady_clock::now();
    double dt_pre = std::chrono::duration<double>(t1 - t0).count();
    double dt_dec = std::chrono::duration<double>(t2 - t1).count();
    std::fprintf(stderr, "Local-Ornith-35B-Apple-M4-Engine: prefill=%d tok (cached=%d) %.2f t/s | decode=%d tok %.2f t/s\n",
                 n_eval, matched, dt_pre > 0 ? n_eval / dt_pre : 0.0,
                 gen_tokens, dt_dec > 0 ? gen_tokens / dt_dec : 0.0);

    if (!is_chat) {
        std::ostringstream resp;
        resp << "{\"id\":\"cmpl-m4\",\"object\":\"text_completion\",\"model\":\"Local-Ornith-35B-Apple-M4-Engine\","
             << "\"choices\":[{\"index\":0,\"text\":" << json_escape(raw_gen) << ",\"finish_reason\":\"stop\"}],"
             << "\"usage\":{\"prompt_tokens\":" << prompt_tokens.size()
             << ",\"completion_tokens\":" << gen_tokens
             << ",\"total_tokens\":" << (prompt_tokens.size() + gen_tokens) << "}}";
        send_http_json(client_fd, 200, resp.str());
        return;
    }

    ParsedOutput po = parse_qwen35_output(raw_gen, enable_thinking);
    std::string final_content = po.content;
    if (inline_think && enable_thinking && !po.reasoning_content.empty()) {
        final_content = "<think>\n" + po.reasoning_content + "\n</think>" +
                        (po.content.empty() ? "" : "\n\n" + po.content);
    }
    std::ostringstream resp;
    resp << "{\"id\":\"chatcmpl-m4\",\"object\":\"chat.completion\",\"model\":\"Local-Ornith-35B-Apple-M4-Engine\","
         << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" << json_escape(final_content);
    if (!inline_think && !po.reasoning_content.empty()) {
        resp << ",\"reasoning_content\":" << json_escape(po.reasoning_content);
    }
    if (!po.tool_calls.empty()) {
        resp << ",\"tool_calls\":[";
        for (size_t i = 0; i < po.tool_calls.size(); ++i) {
            if (i) resp << ",";
            resp << "{\"id\":" << json_escape(po.tool_calls[i].id)
                 << ",\"type\":\"function\",\"function\":{\"name\":" << json_escape(po.tool_calls[i].name)
                 << ",\"arguments\":" << json_escape(po.tool_calls[i].arguments_json) << "}}";
        }
        resp << "]";
    }
    resp << "},\"finish_reason\":\"" << (po.tool_calls.empty() ? "stop" : "tool_calls") << "\"}],"
         << "\"usage\":{\"prompt_tokens\":" << prompt_tokens.size()
         << ",\"completion_tokens\":" << gen_tokens
         << ",\"total_tokens\":" << (prompt_tokens.size() + gen_tokens) << "}}";
    send_http_json(client_fd, 200, resp.str());
}

} // namespace ornith
