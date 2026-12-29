// On-disk cache for the two compile steps of a Vulkan pipeline, so a fresh
// process can skip them:
//   1. Shaderc: shader recipe (GLSL + macros) -> SPIR-V           <key>.spv
//   2. Driver:  SPIR-V + pipeline options     -> VkPipelineCache  <key>.vkpc
//
// Activation: default on via GGML_VK_PIPELINE_CACHE_DIR:
//   unset / empty / "1" / "default"      : platform default cache dir
//                                          (%LOCALAPPDATA%\llama.cpp\vk-cache,
//                                          ~/Library/Caches/llama.cpp/vk-cache,
//                                          <temp dir>/llama.cpp/vk-cache elsewhere)
//   "0" / "off" / "none" / "disable(d)"  : disabled (all functions no-op)
//   any other value                      : used verbatim as the cache path
// If the chosen directory cannot be created/used, the cache silently disables
// itself for the process and falls back to a full compile.
// GGML_VK_PIPELINE_CACHE_DEBUG=1 prints a HIT/MISS/SAVE trace (with a running
// tally) straight to stderr. With VK_EXT_pipeline_creation_feedback it also
// prints a DRV line per pipeline: whether the driver reports a cache hit, and
// the driver compile time.
//
// Cache keys (SHA-256 hex):
//   .spv  : sha256(recipe || '\x00' || optimize || '\x00' || epilogue || '\x00' ||
//                  n_slots || '\x00' || GGML_VK_SHADER_DIGEST || '\x00' ||
//                  VK_PIPELINE_CACHE_FORMAT_VERSION)
//   .vkpc : sha256(spirv || '\x00' || options || '\x00' ||
//                  deviceName, vendorID, deviceID, driverVersion,
//                  pipelineCacheUUID || VK_PIPELINE_CACHE_FORMAT_VERSION)
//
// A recipe names its shader file but does not hold its text, so the .spv key
// uses GGML_VK_SHADER_DIGEST: a build-time hash of the embedded shader sources,
// the Shaderc wrapper and the Shaderc library. The .vkpc key holds the final
// SPIR-V (after the device patches) and the options string holds everything
// else passed to vkCreateComputePipelines.
//
// File layout per cache entry:
//   bytes [0..7]   : magic "GGMLVKSP" (.spv) or "GGMLVKPC" (.vkpc)
//   bytes [8..11]  : uint32_t format version (VK_PIPELINE_CACHE_FORMAT_VERSION)
//   bytes [12..15] : uint32_t reserved (0)
//   bytes [16..]   : SPIR-V words, or the data returned by vkGetPipelineCacheData
//
// Concurrency: writes go to <name>.tmp.<pid> then atomic rename. On race,
// last-writer-wins. No locks.

#pragma once

#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Bumped manually if host-side pipeline creation changes in a way that does
// not show up in the SPIR-V or the options string.
#define VK_PIPELINE_CACHE_FORMAT_VERSION 1u

struct vk_pipeline_cache_state {
    // Empty string means cache is disabled.
    std::string dir;
    // Concatenated device/driver identity + cache format version,
    // computed once at init and folded into every .vkpc key.
    std::string key_suffix;
};

vk_pipeline_cache_state vk_pipeline_cache_init(const VkPhysicalDeviceProperties & props);

bool vk_pipeline_cache_try_load_spirv(
    const vk_pipeline_cache_state & state,
    const std::string &             recipe,
    bool                            optimize,
    const std::string &             epilogue,
    size_t                          n_slots,
    std::vector<uint32_t> &         spirv);

void vk_pipeline_cache_try_save_spirv(
    const vk_pipeline_cache_state & state,
    const std::string &             recipe,
    bool                            optimize,
    const std::string &             epilogue,
    size_t                          n_slots,
    const std::vector<uint32_t> &   spirv);

// Returns VK_NULL_HANDLE when the cache is disabled. Otherwise returns a
// pipeline cache, filled from disk when hit is true, empty when it is false.
// The caller destroys it.
VkPipelineCache vk_pipeline_cache_try_load(
    const vk_pipeline_cache_state & state,
    VkDevice                        device,
    const uint32_t *                code,
    size_t                          code_size,
    const std::string &             options,
    bool &                          hit);

void vk_pipeline_cache_try_save(
    const vk_pipeline_cache_state & state,
    VkDevice                        device,
    VkPipelineCache                 cache,
    const uint32_t *                code,
    size_t                          code_size,
    const std::string &             options);

// No-op unless GGML_VK_PIPELINE_CACHE_DEBUG is set.
void vk_pipeline_cache_debug_feedback(const std::string & name, const VkPipelineCreationFeedback & feedback);
