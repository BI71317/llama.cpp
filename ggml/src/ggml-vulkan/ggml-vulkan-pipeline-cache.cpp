#include "ggml-vulkan-pipeline-cache.h"
#include "ggml-vulkan-shader-digest.h"
#include "ggml-vulkan-types.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <process.h>
#  define ggml_getpid()    ((int) GetCurrentProcessId())
#else
#  include <unistd.h>
#  define ggml_getpid()    ((int) getpid())
#endif

namespace fs = std::filesystem;

// ----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4). Self-contained, ~80 lines, public-domain reference.
// Same code as ggml-opencl/cl-program-cache.cpp.
// ----------------------------------------------------------------------------

namespace {

struct sha256_ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buf_len;
};

const uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
};

inline uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i*4    ] << 24) |
               ((uint32_t)block[i*4 + 1] << 16) |
               ((uint32_t)block[i*4 + 2] <<  8) |
               ((uint32_t)block[i*4 + 3]      );
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2],  19) ^ (w[i-2]  >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }

    uint32_t a = state[0],b = state[1],c = state[2],d = state[3],e = state[4],f = state[5],g = state[6],h = state[7];

    for (int i = 0; i < 64; ++i) {
        uint32_t S1   = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch   = (e & f) ^ ((~e) & g);
        uint32_t t1   = h + S1 + ch + K256[i] + w[i];
        uint32_t S0   = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj  = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2   = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
    state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
}

void sha256_init(sha256_ctx & c) {
    c.state[0]=0x6a09e667; c.state[1]=0xbb67ae85; c.state[2]=0x3c6ef372; c.state[3]=0xa54ff53a;
    c.state[4]=0x510e527f; c.state[5]=0x9b05688c; c.state[6]=0x1f83d9ab; c.state[7]=0x5be0cd19;
    c.bitlen  = 0;
    c.buf_len = 0;
}

void sha256_update(sha256_ctx & c, const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *) data;
    c.bitlen += (uint64_t) len * 8;
    if (c.buf_len > 0) {
        size_t n = 64 - c.buf_len;
        if (n > len) { n = len; }
        memcpy(c.buf + c.buf_len, p, n);
        c.buf_len += n;
        p   += n;
        len -= n;
        if (c.buf_len == 64) {
            sha256_compress(c.state, c.buf);
            c.buf_len = 0;
        }
    }
    while (len >= 64) {
        sha256_compress(c.state, p);
        p   += 64;
        len -= 64;
    }
    if (len > 0) {
        memcpy(c.buf, p, len);
        c.buf_len = len;
    }
}

void sha256_final(sha256_ctx & c, uint8_t out[32]) {
    uint64_t bitlen = c.bitlen;
    c.buf[c.buf_len++] = 0x80;
    if (c.buf_len > 56) {
        while (c.buf_len < 64) { c.buf[c.buf_len++] = 0; }
        sha256_compress(c.state, c.buf);
        c.buf_len = 0;
    }
    while (c.buf_len < 56) { c.buf[c.buf_len++] = 0; }
    for (int i = 7; i >= 0; --i) { c.buf[c.buf_len++] = (uint8_t) (bitlen >> (i * 8)); }
    sha256_compress(c.state, c.buf);
    for (int i = 0; i < 8; ++i) {
        out[i*4    ] = (uint8_t) (c.state[i] >> 24);
        out[i*4 + 1] = (uint8_t) (c.state[i] >> 16);
        out[i*4 + 2] = (uint8_t) (c.state[i] >>  8);
        out[i*4 + 3] = (uint8_t) (c.state[i]      );
    }
}

std::string sha256_hex(const uint8_t digest[32]) {
    static const char hex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[i*2    ] = hex[digest[i] >> 4];
        s[i*2 + 1] = hex[digest[i] & 0xf];
    }
    return s;
}

std::string compute_spirv_key(const std::string & recipe,
                              bool                optimize,
                              const std::string & epilogue,
                              size_t              n_slots) {
    sha256_ctx c;
    sha256_init(c);

    static const uint8_t sep = 0;
    const uint8_t opt = optimize ? 1 : 0;
    const uint64_t slots = (uint64_t) n_slots;
    uint8_t slots_le[8];
    for (int i = 0; i < 8; ++i) {
        slots_le[i] = (uint8_t) (slots >> (8 * i));
    }
    static const char shader_digest[] = GGML_VK_SHADER_DIGEST;
    const std::string fmt = "fmt=" + std::to_string(VK_PIPELINE_CACHE_FORMAT_VERSION);

    sha256_update(c, recipe.data(),   recipe.size());
    sha256_update(c, &sep,            1);
    sha256_update(c, &opt,            1);
    sha256_update(c, &sep,            1);
    sha256_update(c, epilogue.data(), epilogue.size());
    sha256_update(c, &sep,            1);
    sha256_update(c, slots_le,        sizeof(slots_le));
    sha256_update(c, &sep,            1);
    sha256_update(c, shader_digest,   sizeof(shader_digest) - 1);
    sha256_update(c, &sep,            1);
    sha256_update(c, fmt.data(),      fmt.size());

    uint8_t digest[32];
    sha256_final(c, digest);
    return sha256_hex(digest);
}

std::string compute_key(const std::string & key_suffix,
                        const uint32_t *    code,
                        size_t              code_size,
                        const std::string & options) {
    sha256_ctx c;
    sha256_init(c);

    static const uint8_t sep = 0;
    sha256_update(c, code,              code_size);
    sha256_update(c, &sep,              1);
    sha256_update(c, options.data(),    options.size());
    sha256_update(c, &sep,              1);
    sha256_update(c, key_suffix.data(), key_suffix.size());

    uint8_t digest[32];
    sha256_final(c, digest);
    return sha256_hex(digest);
}

bool make_dir_recursive(const std::string & path) {
    if (path.empty()) { return false; }
    // create_directories() already creates missing parents. It returns false
    // (with ec clear) when the directory is already there, so re-check.
    const fs::path p = fs::u8path(path);
    std::error_code ec;
    if (fs::create_directories(p, ec)) { return true; }
    std::error_code ec_stat;
    return fs::is_directory(p, ec_stat);
}

std::string default_cache_dir() {
#if defined(_WIN32)
    const char * base = std::getenv("LOCALAPPDATA");
    if (!base || !*base) { base = std::getenv("APPDATA"); }
    if (!base || !*base) { base = std::getenv("TEMP"); }
    if (!base || !*base) { base = "."; }
    return std::string(base) + "\\llama.cpp\\vk-cache";
#elif defined(__APPLE__)
    const char * home = std::getenv("HOME");
    if (!home || !*home) { home = "."; }
    return std::string(home) + "/Library/Caches/llama.cpp/vk-cache";
#else
    // The throwing overload aborts the process when no usable temp directory
    // exists (e.g. Android app contexts with TMPDIR unset); an empty return
    // here just disables the cache instead.
    std::error_code ec;
    const fs::path tmp_path = fs::temp_directory_path(ec);
    if (ec || tmp_path.empty()) { return {}; }
    return tmp_path.string() + "/llama.cpp/vk-cache";
#endif
}

std::string compute_key_suffix(const VkPhysicalDeviceProperties & props) {
    static const char hex[] = "0123456789abcdef";
    std::string uuid(2 * VK_UUID_SIZE, '0');
    for (uint32_t i = 0; i < VK_UUID_SIZE; ++i) {
        uuid[i*2    ] = hex[props.pipelineCacheUUID[i] >> 4];
        uuid[i*2 + 1] = hex[props.pipelineCacheUUID[i] & 0xf];
    }

    std::string s;
    s.reserve(512);
    s += props.deviceName;                       s.push_back('\0');
    s += std::to_string(props.vendorID);         s.push_back('\0');
    s += std::to_string(props.deviceID);         s.push_back('\0');
    s += std::to_string(props.driverVersion);    s.push_back('\0');
    s += uuid;                                   s.push_back('\0');
    s += "fmt=" + std::to_string(VK_PIPELINE_CACHE_FORMAT_VERSION);
    return s;
}

const uint8_t SPV_MAGIC[8] = { 'G','G','M','L','V','K','S','P' };
const uint8_t MAGIC[8]     = { 'G','G','M','L','V','K','P','C' };

bool read_all(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream f(fs::u8path(path), std::ios::binary);
    if (!f) { return false; }
    f.seekg(0, std::ios::end);
    std::streamsize sz = f.tellg();
    if (sz < 0) { return false; }
    f.seekg(0, std::ios::beg);
    out.resize((size_t) sz);
    if (sz > 0) { f.read((char *) out.data(), sz); }
    return f.good() || f.eof();
}

bool write_atomic(const std::string & path, const uint8_t * data, size_t len) {
    const fs::path dst = fs::u8path(path);
    const fs::path tmp = fs::u8path(path + ".tmp." + std::to_string(ggml_getpid()));
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { return false; }
        f.write((const char *) data, (std::streamsize) len);
        if (!f.good()) {
            std::error_code ec_rm;
            fs::remove(tmp, ec_rm);
            return false;
        }
    }

    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {
        std::error_code ec_rm;
        fs::remove(tmp, ec_rm);
        return false;
    }
    return true;
}

// Returns the payload after a valid header, or nullptr.
const uint8_t * check_header(const std::vector<uint8_t> & file, const uint8_t magic[8]) {
    if (file.size() < 16 || std::memcmp(file.data(), magic, 8) != 0) {
        return nullptr;
    }
    uint32_t fmt =
        ((uint32_t) file[ 8]) | ((uint32_t) file[ 9] <<  8) |
        ((uint32_t) file[10] << 16) | ((uint32_t) file[11] << 24);
    if (fmt != VK_PIPELINE_CACHE_FORMAT_VERSION) {
        return nullptr;
    }
    return file.data() + 16;
}

bool write_entry(const std::string & path, const uint8_t magic[8], const uint8_t * data, size_t len) {
    std::vector<uint8_t> file;
    file.reserve(16 + len);
    file.insert(file.end(), magic, magic + 8);
    uint32_t fmt = VK_PIPELINE_CACHE_FORMAT_VERSION;
    file.push_back((uint8_t)  (fmt        & 0xff));
    file.push_back((uint8_t) ((fmt >>  8) & 0xff));
    file.push_back((uint8_t) ((fmt >> 16) & 0xff));
    file.push_back((uint8_t) ((fmt >> 24) & 0xff));
    file.push_back(0); file.push_back(0); file.push_back(0); file.push_back(0); // reserved
    file.insert(file.end(), data, data + len);
    return write_atomic(path, file.data(), file.size());
}

}  // namespace

static bool cache_debug_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char * e = std::getenv("GGML_VK_PIPELINE_CACHE_DEBUG");
        cached = (e && *e) ? 1 : 0;
    }
    return cached != 0;
}

static std::string opts_preview(const std::string & opts, size_t n = 120) {
    // a shader recipe has one macro per line
    std::string s = opts.size() <= n ? opts : opts.substr(0, n) + "...";
    std::replace(s.begin(), s.end(), '\n', ' ');
    return s;
}

// Running cache tally (diagnostic; plain ints - pipelines compile on several
// threads, so a benign race at worst miscounts by one).
static int g_cache_hits = 0, g_cache_misses = 0, g_cache_saves = 0;

// Debug trace directly to stderr
static void cache_debug_line(const char * kind, const std::string & key,
                             size_t size, const std::string & opts) {
    if (!cache_debug_enabled()) { return; }
    fprintf(stderr, "ggml_vulkan: cache %-4s [h=%d m=%d s=%d] key=%s src=%zuB opts='%s'\n",
            kind, g_cache_hits, g_cache_misses, g_cache_saves,
            key.substr(0, 16).c_str(), size, opts_preview(opts).c_str());
    fflush(stderr);
}

vk_pipeline_cache_state vk_pipeline_cache_init(const VkPhysicalDeviceProperties & props) {
    vk_pipeline_cache_state st;

    const char * env = std::getenv("GGML_VK_PIPELINE_CACHE_DIR");
    if (env && (!std::strcmp(env, "0")    || !std::strcmp(env, "off")  ||
                !std::strcmp(env, "none") || !std::strcmp(env, "disable") ||
                !std::strcmp(env, "disabled"))) {
        if (cache_debug_enabled()) {
            fprintf(stderr, "ggml_vulkan: pipeline cache disabled by GGML_VK_PIPELINE_CACHE_DIR=%s\n", env);
            fflush(stderr);
        }
        return st;
    }

    std::string dir;
    if (!env || !*env || !std::strcmp(env, "1") || !std::strcmp(env, "default")) {
        dir = default_cache_dir();
        if (dir.empty()) {
            GGML_LOG_INFO("ggml_vulkan: pipeline cache disabled (no usable default cache directory)\n");
            return st;
        }
    } else {
        dir = env;
    }

    if (!make_dir_recursive(dir)) {
        GGML_LOG_INFO("ggml_vulkan: pipeline cache disabled (cannot create directory '%s')\n", dir.c_str());
        return st;
    }

    st.dir        = dir;
    st.key_suffix = compute_key_suffix(props);
    GGML_LOG_INFO("ggml_vulkan: pipeline cache enabled at '%s'\n", st.dir.c_str());
    if (cache_debug_enabled()) {
        fprintf(stderr, "ggml_vulkan: pipeline cache enabled at '%s' "
                        "(GGML_VK_PIPELINE_CACHE_DIR=off to disable)\n", st.dir.c_str());
        fflush(stderr);
    }
    return st;
}

bool vk_pipeline_cache_try_load_spirv(
    const vk_pipeline_cache_state & state,
    const std::string &             recipe,
    bool                            optimize,
    const std::string &             epilogue,
    size_t                          n_slots,
    std::vector<uint32_t> &         spirv) {

    if (state.dir.empty()) { return false; }

    const std::string key  = compute_spirv_key(recipe, optimize, epilogue, n_slots);
    const std::string path = state.dir + "/" + key + ".spv";
    auto miss = [&](const char * kind) -> bool {
        ++g_cache_misses;
        cache_debug_line(kind, key, recipe.size(), recipe);
        return false;
    };

    std::vector<uint8_t> file;
    if (!read_all(path, file)) {
        return miss("MISS");
    }
    const uint8_t * words = check_header(file, SPV_MAGIC);
    const size_t    len   = file.size() - 16;
    if (!words || len == 0 || len % sizeof(uint32_t) != 0) {
        return miss("BADHDR");
    }

    spirv.resize(len / sizeof(uint32_t));
    memcpy(spirv.data(), words, len);
    ++g_cache_hits;
    cache_debug_line("HIT", key, recipe.size(), recipe);
    return true;
}

void vk_pipeline_cache_try_save_spirv(
    const vk_pipeline_cache_state & state,
    const std::string &             recipe,
    bool                            optimize,
    const std::string &             epilogue,
    size_t                          n_slots,
    const std::vector<uint32_t> &   spirv) {

    if (state.dir.empty() || spirv.empty()) {
        return;
    }

    const std::string key  = compute_spirv_key(recipe, optimize, epilogue, n_slots);
    const std::string path = state.dir + "/" + key + ".spv";
    if (!write_entry(path, SPV_MAGIC, (const uint8_t *) spirv.data(), spirv.size() * sizeof(uint32_t))) {
        GGML_LOG_INFO("ggml_vulkan: pipeline cache: failed to write '%s'\n", path.c_str());
    } else {
        ++g_cache_saves;
        cache_debug_line("SAVE", key, recipe.size(), recipe);
    }
}

VkPipelineCache vk_pipeline_cache_try_load(
    const vk_pipeline_cache_state & state,
    VkDevice                        device,
    const uint32_t *                code,
    size_t                          code_size,
    const std::string &             options,
    bool &                          hit) {

    hit = false;
    if (state.dir.empty() || !code) { return VK_NULL_HANDLE; }

    const std::string key  = compute_key(state.key_suffix, code, code_size, options);
    const std::string path = state.dir + "/" + key + ".vkpc";

    std::vector<uint8_t> file;
    const uint8_t * data = nullptr;
    if (!read_all(path, file)) {
        ++g_cache_misses;
        cache_debug_line("MISS", key, code_size, options);
    } else {
        data = check_header(file, MAGIC);
        if (!data) {
            ++g_cache_misses;
            cache_debug_line("BADHDR", key, code_size, options);
        }
    }

    // The driver checks the VkPipelineCacheHeaderVersionOne in the data and starts empty when it does not match.
    vk::PipelineCacheCreateInfo info;
    if (data) {
        info.initialDataSize = file.size() - 16;
        info.pInitialData    = data;
    }
    vk::PipelineCache cache;
    try {
        cache = vk::Device(device).createPipelineCache(info);
    } catch (const vk::SystemError &) {
        if (!data) {
            return VK_NULL_HANDLE;
        }
        ++g_cache_misses;
        cache_debug_line("BADBIN", key, code_size, options);
        try {
            cache = vk::Device(device).createPipelineCache(vk::PipelineCacheCreateInfo{});
        } catch (const vk::SystemError &) {
            return VK_NULL_HANDLE;
        }
        return cache;
    }

    if (data) {
        hit = true;
        ++g_cache_hits;
        cache_debug_line("HIT", key, code_size, options);
    }
    return cache;
}

void vk_pipeline_cache_try_save(
    const vk_pipeline_cache_state & state,
    VkDevice                        device,
    VkPipelineCache                 cache,
    const uint32_t *                code,
    size_t                          code_size,
    const std::string &             options) {

    if (state.dir.empty() || cache == VK_NULL_HANDLE || !code) {
        return;
    }

    std::vector<uint8_t> data;
    try {
        data = vk::Device(device).getPipelineCacheData(cache);
    } catch (const vk::SystemError &) {
        return;
    }
    if (data.empty()) {
        return;
    }

    const std::string key  = compute_key(state.key_suffix, code, code_size, options);
    const std::string path = state.dir + "/" + key + ".vkpc";
    if (!write_entry(path, MAGIC, data.data(), data.size())) {
        GGML_LOG_INFO("ggml_vulkan: pipeline cache: failed to write '%s'\n", path.c_str());
    } else {
        ++g_cache_saves;
        cache_debug_line("SAVE", key, code_size, options);
    }
}

void vk_pipeline_cache_debug_feedback(const std::string & name, const VkPipelineCreationFeedback & feedback) {
    if (!cache_debug_enabled() || !(feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT)) {
        return;
    }
    const bool hit = (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT) != 0;
    fprintf(stderr, "ggml_vulkan: cache DRV  hit=%d time=%.3fms name=%s\n",
            hit ? 1 : 0, feedback.duration / 1e6, name.c_str());
    fflush(stderr);
}
