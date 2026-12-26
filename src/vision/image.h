#pragma once
// Image decoding (PNG/JPEG/BMP/GIF/TGA/PNM via stb_image), base64/data-URI parsing,
// Qwen4/Qwen2VL smart_resize, antialiased bicubic resampling, and spatial-merge patch extraction.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vx::vision {

struct RgbImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;  // tightly packed H * W * 3 (R, G, B)
};

struct PatchBatch {
  int grid_h = 0;
  int grid_w = 0;
  int patch_size = 16;
  int merge_size = 2;
  // [grid_h * grid_w, 3 * patch_size * patch_size] in spatial-merge order (by, bx, dy, dx),
  // each patch laid out as [c][ky][kx] with kx innermost (matching GGUF v.patch_embd.weight).
  std::vector<float> patches;
};

// Strict base64 decoder (ignores ASCII whitespace, validates alphabet/padding, enforces byte cap).
std::vector<uint8_t> base64_decode(std::string_view input, size_t max_bytes = 64u << 20);

// Decodes either raw base64 (Ollama `images`) or a `data:image/...;base64,...` URI (OpenAI `image_url`).
// Rejects remote http(s):// and file:// URLs to prevent SSRF when called directly without a remote policy.
std::vector<uint8_t> decode_data_uri_or_base64(std::string_view s, size_t max_bytes = 64u << 20);

// Policy governing remote http(s):// image URL fetching over HTTP serving endpoints.
struct RemoteImagePolicy {
  bool enabled = true;        // allow http(s):// remote image fetches
  bool allow_private = false; // default false: block loopback/RFC1918/link-local/CGNAT/ULA/metadata IPs (SSRF safety)
  int timeout_ms = 10000;     // per-hop request timeout (ms)
  size_t max_bytes = 20u << 20;  // hard download byte cap (default 20 MiB)
  int max_redirects = 3;      // maximum hop-by-hop redirects (each hop re-validated for SSRF)
};

// Returns true if an IPv4 or IPv6 address literal is loopback, RFC1918 private, link-local, CGNAT, ULA,
// multicast, unspecified, or IPv4-mapped private/reserved (i.e., must be blocked for SSRF safety).
bool is_ssrf_blocked_ip(std::string_view ip_str);

// Fetches a remote http:// or https:// image URL using DNS pre-resolution + IP pinning (prevents DNS rebinding)
// and hop-by-hop redirect SSRF validation.
std::vector<uint8_t> fetch_remote_image_url(std::string_view url, const RemoteImagePolicy& policy = {});

// Unified image source loader for HTTP APIs: handles `data:image/...;base64,...`, raw base64,
// and (when `policy.enabled == true`) SSRF-validated `http://` / `https://` URLs. Always rejects `file://`.
std::vector<uint8_t> decode_image_source(std::string_view s,
                                         const RemoteImagePolicy& policy = {},
                                         size_t max_bytes = 64u << 20);

// Decodes PNG/JPEG/BMP/GIF/TGA/PSD/HDR/PIC/PNM bytes into 3-channel RGB (enforcing safe dimension caps).
RgbImage decode_image_bytes(const uint8_t* data, size_t len);

// Reads an image file from disk (UTF-8 path) and returns both raw bytes (for SHA-256) and decoded RGB.
std::pair<std::vector<uint8_t>, RgbImage> load_image_file(const std::string& path, size_t max_bytes = 64u << 20);

// Exact Qwen4 / Qwen2VL smart_resize: computes (resized_h, resized_w) divisible by `factor` (patch_size * merge_size)
// respecting [min_pixels, max_pixels] and aspect ratio <= 200.
std::pair<int, int> smart_resize(int height, int width, int factor = 32,
                                 int64_t min_pixels = 65536, int64_t max_pixels = 1003520);

// Separable antialiased bicubic (Keys a = -0.75) RGB resize matching PIL/PyTorch bicubic quality.
RgbImage resize_bicubic_rgb(const RgbImage& src, int out_w, int out_h);

// Extracts normalized patches in 2x2 (or merge_size x merge_size) spatial-merge block order.
PatchBatch extract_spatial_merge_patches(const RgbImage& resized,
                                         int patch_size,
                                         int merge_size,
                                         const float mean[3],
                                         const float stdv[3]);

// ---- Gemma 4 Native 27L SigLIP Vision Preprocessing ----
struct Gemma4PatchBatch {
  int grid_h = 0;
  int grid_w = 0;
  int patch_size = 16;
  int pooling_kernel_size = 3;
  int num_patches = 0;
  int num_merged_tokens = 0;
  int patch_dim = 768;  // 3 * patch_size * patch_size
  // Row-major [grid_h * grid_w, patch_dim] laid out (py, px, c) scaled to [-1, 1] (`2 * (x/255 - 0.5)`).
  std::vector<float> patches;
};

// Exact `Gemma4ImageProcessor.get_aspect_ratio_preserving_size`.
std::pair<int, int> aspect_ratio_preserving_size_gemma4(int height,
                                                        int width,
                                                        int patch_size = 16,
                                                        int max_patches = 2520,
                                                        int pooling_kernel_size = 3);

// Exact `Gemma4ImageProcessor._preprocess` + `Gemma4VisionPatchEmbedder` pixel scaling.
Gemma4PatchBatch preprocess_gemma4_image(const RgbImage& img,
                                         int patch_size = 16,
                                         int pooling_kernel_size = 3,
                                         int max_soft_tokens = 280);

// ---- Mistral 5 / NemoChonk Pixtral Vision Preprocessing ----
struct PixtralPatchBatch {
  int grid_h = 0;            // unmerged patch rows (multiple of spatial_merge_size)
  int grid_w = 0;            // unmerged patch cols (multiple of spatial_merge_size)
  int patch_size = 14;
  int merge_size = 2;
  int num_patches = 0;       // grid_h * grid_w
  int num_merged_tokens = 0; // (grid_h / merge_size) * (grid_w / merge_size)
  int patch_dim = 588;       // 3 * patch_size * patch_size
  // Row-major [grid_h * grid_w, patch_dim] laid out [c][ky][kx] matching `vision_encoder.patch_conv.weight`.
  std::vector<float> patches;
};

// Exact Pixtral / Mistral3 / NemoChonk resize + CLIP normalization + row-major [c][ky][kx] patch extraction.
PixtralPatchBatch preprocess_pixtral_image(const RgbImage& img,
                                           int patch_size = 14,
                                           int spatial_merge_size = 2,
                                           int longest_edge = 1540,
                                           int64_t max_pixels = 0,
                                           const float mean[3] = nullptr,
                                           const float stdv[3] = nullptr);

// Lowercase hex SHA-256 of raw image bytes (self-contained so vxhost has no dependency on vxserve).
std::string sha256_hex_bytes(const uint8_t* data, size_t len);

}  // namespace vx::vision
