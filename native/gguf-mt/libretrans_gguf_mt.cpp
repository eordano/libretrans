#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define LT_EXPORT __attribute__((visibility("default")))
#else
#define LT_EXPORT
#endif

namespace {

enum class ModelFamily {
    TRANSLATEGEMMA,
    HYMT_HUNYUAN,
    CHATML_GENERIC,
};

struct CachedState {
    bool backend_initialized = false;
    std::string model_path;
    int n_threads = 4;
    ModelFamily family = ModelFamily::HYMT_HUNYUAN;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
    llama_sampler * sampler = nullptr;
};

std::mutex g_mutex;
CachedState g_state;
std::string g_last_llama_err;

void silent_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR && text != nullptr) {
        g_last_llama_err = text;
        while (!g_last_llama_err.empty() &&
               (g_last_llama_err.back() == '\n' || g_last_llama_err.back() == '\r')) {
            g_last_llama_err.pop_back();
        }
    }
}

void write_cstr(char * buf, size_t cap, const std::string & msg) {
    if (buf == nullptr || cap == 0) {
        return;
    }
    const size_t n = std::min(msg.size(), cap - 1);
    if (n > 0) {
        std::memcpy(buf, msg.data(), n);
    }
    buf[n] = '\0';
}

std::string to_lower_ascii(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::string trim_whitespace(const std::string & s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string get_meta_str(const llama_model * model, const char * key) {
    char buf[256];
    const int32_t n = llama_model_meta_val_str(model, key, buf, sizeof(buf));
    if (n <= 0) {
        return "";
    }
    const size_t len = std::min(static_cast<size_t>(n), sizeof(buf) - 1);
    return std::string(buf, len);
}

ModelFamily detect_family(const llama_model * model, const std::string & model_path) {
    const std::string arch = to_lower_ascii(get_meta_str(model, "general.architecture"));
    const std::string name = to_lower_ascii(get_meta_str(model, "general.name"));
    const std::string path = to_lower_ascii(model_path);

    if (arch.find("gemma") != std::string::npos ||
        name.find("gemma") != std::string::npos ||
        path.find("translategemma") != std::string::npos ||
        path.find("gemma") != std::string::npos) {
        return ModelFamily::TRANSLATEGEMMA;
    }
    if (arch.find("hunyuan") != std::string::npos ||
        name.find("hy-mt") != std::string::npos ||
        name.find("mt1.5") != std::string::npos ||
        path.find("hy-mt") != std::string::npos ||
        path.find("hymt") != std::string::npos ||
        path.find("hunyuan") != std::string::npos) {
        return ModelFamily::HYMT_HUNYUAN;
    }
    return ModelFamily::CHATML_GENERIC;
}

void release_model_locked() {
    if (g_state.sampler != nullptr) {
        llama_sampler_free(g_state.sampler);
        g_state.sampler = nullptr;
    }
    if (g_state.batch != nullptr) {
        llama_batch_ext_free(g_state.batch);
        g_state.batch = nullptr;
    }
    if (g_state.ctx != nullptr) {
        llama_free(g_state.ctx);
        g_state.ctx = nullptr;
    }
    if (g_state.model != nullptr) {
        llama_model_free(g_state.model);
        g_state.model = nullptr;
    }
    g_state.model_path.clear();
}

int ensure_loaded_locked(const std::string & model_path, int n_threads, char * err_buf, size_t err_cap) {
    if (model_path.empty()) {
        write_cstr(err_buf, err_cap, "model_path is empty");
        return -1;
    }
    const int eff_threads = (n_threads > 0) ? std::clamp(n_threads, 1, 16) : 4;

    if (!g_state.backend_initialized) {
        llama_log_set(silent_log_cb, nullptr);
        llama_backend_init();
        g_state.backend_initialized = true;
    }

    if (g_state.model != nullptr && g_state.ctx != nullptr && g_state.model_path == model_path) {
        if (g_state.n_threads != eff_threads) {
            llama_set_n_threads(g_state.ctx, eff_threads, eff_threads);
            g_state.n_threads = eff_threads;
        }
        return 0;
    }

    release_model_locked();
    g_last_llama_err.clear();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        std::string msg = "failed to load GGUF model: " + model_path;
        if (!g_last_llama_err.empty()) {
            msg += " (" + g_last_llama_err + ")";
        }
        write_cstr(err_buf, err_cap, msg);
        return -2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 256;
    cparams.n_ubatch = 256;
    cparams.n_seq_max = 1;
    cparams.n_threads = eff_threads;
    cparams.n_threads_batch = eff_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        std::string msg = "failed to create llama_context";
        if (!g_last_llama_err.empty()) {
            msg += " (" + g_last_llama_err + ")";
        }
        write_cstr(err_buf, err_cap, msg);
        return -3;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == nullptr) {
        llama_free(ctx);
        llama_model_free(model);
        write_cstr(err_buf, err_cap, "failed to create llama_batch_ext");
        return -4;
    }

    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * sampler = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

    g_state.model = model;
    g_state.ctx = ctx;
    g_state.batch = batch;
    g_state.sampler = sampler;
    g_state.model_path = model_path;
    g_state.n_threads = eff_threads;
    g_state.family = detect_family(model, model_path);
    return 0;
}

std::string build_prompt(
    ModelFamily family,
    const std::string & src_code,
    const std::string & src_name,
    const std::string & tgt_code,
    const std::string & tgt_name,
    const std::string & text,
    bool & out_add_special
) {
    const std::string clean_text = trim_whitespace(text);
    const std::string eff_src_name = src_name.empty() ? "source language" : src_name;
    const std::string eff_src_code = src_code.empty() ? "auto" : src_code;
    const std::string eff_tgt_name = tgt_name.empty() ? "English" : tgt_name;
    const std::string eff_tgt_code = tgt_code.empty() ? "en" : tgt_code;

    switch (family) {
        case ModelFamily::TRANSLATEGEMMA: {
            out_add_special = true;
            std::string p;
            p.reserve(clean_text.size() + 420);
            p += "<start_of_turn>user\n";
            p += "You are a professional ";
            p += eff_src_name;
            p += " (";
            p += eff_src_code;
            p += ") to ";
            p += eff_tgt_name;
            p += " (";
            p += eff_tgt_code;
            p += ") translator. Your goal is to accurately convey the meaning and nuances of the original ";
            p += eff_src_name;
            p += " text while adhering to ";
            p += eff_tgt_name;
            p += " grammar, vocabulary, and cultural sensitivities.\n";
            p += "Produce only the ";
            p += eff_tgt_name;
            p += " translation, without any additional explanations or commentary. Please translate the following ";
            p += eff_src_name;
            p += " text into ";
            p += eff_tgt_name;
            p += ":\n\n\n";
            p += clean_text;
            p += "<end_of_turn>\n<start_of_turn>model\n";
            return p;
        }
        case ModelFamily::HYMT_HUNYUAN: {
            out_add_special = false;
            std::string p;
            p.reserve(clean_text.size() + 200);
            p += "<｜hy_begin▁of▁sentence｜><｜hy_User｜>";
            if (to_lower_ascii(eff_tgt_code).rfind("zh", 0) == 0) {
                p += "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n";
            } else {
                p += "Translate the following segment into ";
                p += eff_tgt_name;
                p += ", without additional explanation.\n\n";
            }
            p += clean_text;
            p += "<｜hy_Assistant｜>";
            return p;
        }
        case ModelFamily::CHATML_GENERIC:
        default: {
            out_add_special = false;
            std::string p;
            p.reserve(clean_text.size() + 180);
            p += "<|im_start|>user\nTranslate the following segment into ";
            p += eff_tgt_name;
            p += ", without additional explanation.\n\n";
            p += clean_text;
            p += "<|im_end|>\n<|im_start|>assistant\n";
            return p;
        }
    }
}

bool has_repetition_cycle(const std::vector<llama_token> & toks) {
    const size_t n = toks.size();
    if (n >= 6 &&
        toks[n - 1] == toks[n - 2] &&
        toks[n - 2] == toks[n - 3] &&
        toks[n - 3] == toks[n - 4] &&
        toks[n - 4] == toks[n - 5] &&
        toks[n - 5] == toks[n - 6]) {
        return true;
    }
    if (n >= 8 &&
        toks[n - 1] == toks[n - 3] && toks[n - 2] == toks[n - 4] &&
        toks[n - 3] == toks[n - 5] && toks[n - 4] == toks[n - 6] &&
        toks[n - 5] == toks[n - 7] && toks[n - 6] == toks[n - 8]) {
        return true;
    }
    if (n >= 12) {
        for (size_t period = 3; period <= 4; ++period) {
            bool match = true;
            for (size_t k = 0; k < period * 2; ++k) {
                if (toks[n - 1 - k] != toks[n - 1 - k - period]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return true;
            }
        }
    }
    return false;
}

bool strip_stop_marker(std::string & out) {
    static const char * kStopMarkers[] = {
        "<end_of_turn>",
        "<start_of_turn>",
        "<|im_end|>",
        "<|im_start|>",
        "<|endoftext|>",
        "<｜hy_place▁holder▁no▁2｜>",
        "<｜hy_place▁holder▁no▁8｜>",
        "<｜hy_User｜>",
        "<｜hy_begin▁of▁sentence｜>",
        "</s>",
        "<eos>",
    };
    bool hit = false;
    for (const char * marker : kStopMarkers) {
        const size_t pos = out.find(marker);
        if (pos != std::string::npos) {
            out.erase(pos);
            hit = true;
        }
    }
    return hit;
}

std::string clean_translation_output(std::string raw, const std::string & src_text) {
    strip_stop_marker(raw);
    std::string out = trim_whitespace(raw);

    const size_t dbl_nl = out.find("\n\n");
    if (dbl_nl != std::string::npos && dbl_nl > 0) {
        out = trim_whitespace(out.substr(0, dbl_nl));
    }

    const size_t single_nl = out.find('\n');
    if (single_nl != std::string::npos && single_nl > 0) {
        const std::string first = trim_whitespace(out.substr(0, single_nl));
        const std::string rest = to_lower_ascii(trim_whitespace(out.substr(single_nl + 1)));
        if (!first.empty() &&
            (rest.rfind("note:", 0) == 0 ||
             rest.rfind("explanation:", 0) == 0 ||
             rest.rfind("literally:", 0) == 0 ||
             rest.rfind("or:", 0) == 0 ||
             rest == to_lower_ascii(first))) {
            out = first;
        }
    }

    static const char * kPrefixes[] = {
        "Translation:",
        "translation:",
        "Translated text:",
        "Output:",
    };
    for (const char * pfx : kPrefixes) {
        const size_t plen = std::strlen(pfx);
        if (out.size() > plen && out.compare(0, plen, pfx) == 0) {
            out = trim_whitespace(out.substr(plen));
        }
    }

    const std::string clean_src = trim_whitespace(src_text);
    const bool src_quoted = clean_src.size() >= 2 &&
        ((clean_src.front() == '"' && clean_src.back() == '"') ||
         (clean_src.front() == '\'' && clean_src.back() == '\''));
    if (!src_quoted && out.size() >= 2) {
        if ((out.front() == '"' && out.back() == '"') ||
            (out.front() == '\'' && out.back() == '\'')) {
            out = trim_whitespace(out.substr(1, out.size() - 2));
        }
    }

    return out;
}

void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0, bool output_last_logits) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    if (output_last_logits && n_tokens > 0) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
}

}  // namespace

extern "C" {

LT_EXPORT const char * lt_gguf_mt_version(void) {
    return "libretrans-gguf-mt-1.0";
}

LT_EXPORT int lt_gguf_mt_warmup(
    const char * model_path,
    int n_threads,
    char * err_buf,
    size_t err_cap
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    write_cstr(err_buf, err_cap, "");
    if (model_path == nullptr || model_path[0] == '\0') {
        write_cstr(err_buf, err_cap, "model_path is null or empty");
        return -1;
    }
    return ensure_loaded_locked(std::string(model_path), n_threads, err_buf, err_cap);
}

LT_EXPORT int lt_gguf_mt_translate(
    const char * model_path,
    const char * src_lang_code,
    const char * src_lang_name,
    const char * tgt_lang_code,
    const char * tgt_lang_name,
    const char * text,
    int n_threads,
    int max_tokens,
    char * out_buf,
    size_t out_cap,
    char * err_buf,
    size_t err_cap
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    write_cstr(out_buf, out_cap, "");
    write_cstr(err_buf, err_cap, "");

    if (model_path == nullptr || model_path[0] == '\0') {
        write_cstr(err_buf, err_cap, "model_path is null or empty");
        return -1;
    }
    if (text == nullptr) {
        write_cstr(err_buf, err_cap, "text is null");
        return -1;
    }
    const std::string src_text(text);
    if (trim_whitespace(src_text).empty()) {
        write_cstr(out_buf, out_cap, "");
        return 0;
    }

    const int load_rc = ensure_loaded_locked(std::string(model_path), n_threads, err_buf, err_cap);
    if (load_rc != 0) {
        return load_rc;
    }

    const std::string s_code = src_lang_code ? std::string(src_lang_code) : "";
    const std::string s_name = src_lang_name ? std::string(src_lang_name) : "";
    const std::string t_code = tgt_lang_code ? std::string(tgt_lang_code) : "";
    const std::string t_name = tgt_lang_name ? std::string(tgt_lang_name) : "";

    bool add_special = true;
    const std::string prompt = build_prompt(
        g_state.family,
        s_code,
        s_name,
        t_code,
        t_name,
        src_text,
        add_special
    );

    const llama_vocab * vocab = llama_model_get_vocab(g_state.model);
    const int32_t n_prompt_needed = -llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        nullptr,
        0,
        add_special,
        true
    );
    if (n_prompt_needed <= 0) {
        write_cstr(err_buf, err_cap, "failed to count prompt tokens");
        return -5;
    }

    std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt_needed));
    const int32_t n_prompt = llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        prompt_tokens.data(),
        static_cast<int32_t>(prompt_tokens.size()),
        add_special,
        true
    );
    if (n_prompt <= 0) {
        write_cstr(err_buf, err_cap, "failed to tokenize prompt");
        return -6;
    }
    prompt_tokens.resize(static_cast<size_t>(n_prompt));

    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(g_state.ctx));
    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(g_state.ctx));
    if (n_prompt >= n_ctx - 8) {
        write_cstr(err_buf, err_cap, "prompt exceeds context window");
        return -7;
    }

    const int32_t requested_max = (max_tokens > 0) ? max_tokens : 128;
    const int32_t eff_max_tokens = std::clamp(requested_max, 8, std::min(256, n_ctx - n_prompt - 1));

    llama_memory_clear(llama_get_memory(g_state.ctx), true);
    llama_sampler_reset(g_state.sampler);

    int32_t pos = 0;
    while (pos < n_prompt) {
        const int32_t chunk = std::min(n_batch, n_prompt - pos);
        const bool is_last_chunk = (pos + chunk == n_prompt);
        batch_set_tokens(g_state.batch, prompt_tokens.data() + pos, chunk, pos, is_last_chunk);
        const int32_t rc = llama_process(g_state.ctx, LLAMA_PROCESS_TYPE_DECODE, g_state.batch);
        if (rc != 0) {
            write_cstr(err_buf, err_cap, "llama_process failed during prompt prefill");
            return -8;
        }
        pos += chunk;
    }

    std::string generated;
    generated.reserve(static_cast<size_t>(eff_max_tokens) * 4);
    std::vector<llama_token> generated_tokens;
    generated_tokens.reserve(static_cast<size_t>(eff_max_tokens));

    char piece_buf[256];
    for (int32_t step = 0; step < eff_max_tokens; ++step) {
        const llama_token next_tok = llama_sampler_sample(g_state.sampler, g_state.ctx, -1);
        if (llama_vocab_is_eog(vocab, next_tok)) {
            break;
        }

        const int32_t n_piece = llama_token_to_piece(
            vocab,
            next_tok,
            piece_buf,
            static_cast<int32_t>(sizeof(piece_buf)),
            0,
            true
        );
        if (n_piece > 0) {
            generated.append(piece_buf, static_cast<size_t>(n_piece));
        }
        generated_tokens.push_back(next_tok);

        if (strip_stop_marker(generated)) {
            break;
        }
        if (has_repetition_cycle(generated_tokens)) {
            break;
        }
        const size_t nl_pos = generated.find('\n');
        if (nl_pos != std::string::npos && nl_pos >= 2) {
            const std::string first_line = trim_whitespace(generated.substr(0, nl_pos));
            if (!first_line.empty()) {
                const char last_ch = first_line.back();
                const bool ends_sentence = (last_ch == '.' || last_ch == '!' || last_ch == '?' ||
                                            last_ch == '\x82' || last_ch == '\x9F');
                const size_t second_nl = generated.find('\n', nl_pos + 1);
                if (second_nl != std::string::npos || (ends_sentence && generated.size() > nl_pos + 3)) {
                    break;
                }
            }
        }

        batch_set_tokens(g_state.batch, &next_tok, 1, pos, true);
        const int32_t rc = llama_process(g_state.ctx, LLAMA_PROCESS_TYPE_DECODE, g_state.batch);
        if (rc != 0) {
            write_cstr(err_buf, err_cap, "llama_process failed during decode");
            return -9;
        }
        pos += 1;
    }

    const std::string cleaned = clean_translation_output(generated, src_text);
    if (out_buf != nullptr && out_cap > 0) {
        if (cleaned.size() + 1 > out_cap) {
            write_cstr(out_buf, out_cap, cleaned);
            write_cstr(err_buf, err_cap, "output truncated to out_cap");
            return 0;
        }
        write_cstr(out_buf, out_cap, cleaned);
    }
    return 0;
}

LT_EXPORT void lt_gguf_mt_close(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_model_locked();
}

}  // extern "C"
