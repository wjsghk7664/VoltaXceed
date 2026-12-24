#pragma once
// Host image decoding, base64/data-URI handling, Lanczos-3 resampling, and exact
// Muse-Glimmer-1.5 vision preprocessing + geometry builders (zero GPU dependencies).
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace axd::vision {

struct RgbImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;  // [height * width * 3], packed RGB uint8
};

struct PreprocessedImage {
  int grid_t = 1;
  int grid_h = 0;
  int grid_w = 0;
  int num_patches = 0;        // grid_t * grid_h * grid_w
  int num_merged_tokens = 0;  // num_patches / (merge_size * merge_size)
  int patch_dim = 0;          // temporal_patch_size * 3 * patch_size * patch_size (1176)
  // Row-major [num_patches, patch_dim], normalized to [-1, 1], laid out (t, c, py, px).
  std::vector<float> pixel_values;
};

struct VisionGridGeometry {
  int num_patches = 0;
  int num_merged_tokens = 0;
  int head_dim = 96;
  // Bilinear 4-tap position-embedding interpolation into [pos_side * pos_side] table
  std::vector<int32_t> interp_indices;  // [num_patches * 4]
  std::vector<float> interp_weights;    // [num_patches * 4]
  // Windowed attention permutation & inverse
  std::vector<int32_t> window_index;          // [num_patches]
  std::vector<int32_t> reverse_window_index;  // [num_patches]
  std::vector<int32_t> cu_full_seqlens;       // [num_images + 1]
  std::vector<int32_t> cu_window_seqlens;     // [num_windows + 1]
  // 2D Axial RoPE tables in windowed token order: [num_patches, head_dim]
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  // Pixel-shuffle gather permutation: [num_patches]
  std::vector<int32_t> pixel_shuffle_index;
};

// Decode RFC 4648 base64 string (ignores ASCII whitespace).
std::vector<uint8_t> base64_decode(std::string_view b64);

// Encode raw bytes into standard RFC 4648 base64 string.
std::string base64_encode(std::span<const uint8_t> bytes);

// Deterministic offline SSRF IP classifier: returns `true` ONLY for public global unicast IPv4/IPv6 literals
// (rejecting loopback, RFC1918, link-local / cloud metadata 169.254.0.0/16, CGNAT, multicast, reserved,
// ULA, IPv4-mapped/compatible private, NAT64, 6to4 private, Teredo, etc.).
bool is_public_unicast_ip_literal(std::string_view ip_str);

// Decode PNG / JPEG / BMP / GIF / TGA / PNM bytes into packed RGB uint8.
RgbImage decode_image_bytes(std::span<const uint8_t> bytes);

// Fetch raw image bytes over HTTP/HTTPS with zero-TOCTOU SSRF protection (IP pinning, no proxy, validated redirects).
std::vector<uint8_t> fetch_remote_image_bytes(std::string_view url, size_t max_bytes = 64ull * 1024 * 1024);

// Load an image from:
//   - "data:image/...;base64,<payload>" data URI
//   - "http://..." or "https://..." remote URL (only when `allow_remote_urls == true`; zero-TOCTOU SSRF-hardened)
//   - "file:///path/to/img.png" or local filesystem path (only when `allow_local_files == true`)
RgbImage load_image_from_source(std::string_view src,
                                bool allow_local_files = true,
                                bool allow_remote_urls = false);

// Exact port of `MuseGlimmerImageProcessor.smart_resize`.
// Returns (resized_height, resized_width) divisible by `factor = patch_size * merge_size`.
std::pair<int, int> smart_resize_muse(int height, int width, int factor = 28, int max_tokens = 4096);

// Separable 2-pass Lanczos-3 antialiased RGB resize matching PIL/torchvision LANCZOS.
// Returns [dst_h * dst_w * 3] float values in [0, 255].
std::vector<float> lanczos3_resize_rgb_f32(const RgbImage& img, int dst_h, int dst_w);

// Exact port of `MuseGlimmerImageProcessor._preprocess`:
// smart_resize -> Lanczos-3 -> rescale(1/255) + normalize(0.5, 0.5) -> (T, C, P, P) patchify.
PreprocessedImage preprocess_muse_image(const RgbImage& img,
                                        int patch_size = 14,
                                        int temporal_patch_size = 2,
                                        int merge_size = 2,
                                        int max_image_tokens = 4096);

// Exact port of `MuseGlimmerVisionModel` precomputed indices & 2D axial RoPE tables.
VisionGridGeometry build_muse_vision_geometry(int grid_h,
                                              int grid_w,
                                              int pos_side = 32,
                                              int patch_size = 14,
                                              int merge_size = 2,
                                              int head_dim = 96,
                                              float rope_theta = 10000.0f);

struct Gemma4VisionGeometry {
  int grid_h = 0;
  int grid_w = 0;
  int num_patches = 0;
  int num_merged_tokens = 0;
  int head_dim = 72;
  // Per-patch (x, y) coordinates into Gemma 4's [2, position_embedding_size, hidden_size] table.
  std::vector<int32_t> pos_x;  // [num_patches]
  std::vector<int32_t> pos_y;  // [num_patches]
  // 2D Axial RoPE tables matching `Gemma4VisionRotaryEmbedding`: [num_patches, head_dim]
  // Layout per token: [x(0..d/4-1), x(0..d/4-1), y(0..d/4-1), y(0..d/4-1)].
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  std::vector<int32_t> cu_full_seqlens;  // {0, num_patches}
};

// Exact port of `Gemma4ImageProcessor.get_aspect_ratio_preserving_size`.
// Returns (target_height, target_width) divisible by `pooling_kernel_size * patch_size`.
std::pair<int, int> aspect_ratio_preserving_size_gemma4(int height,
                                                        int width,
                                                        int patch_size = 16,
                                                        int max_patches = 2520,
                                                        int pooling_kernel_size = 3);

// Separable 2-pass antialiased Keys Catmull-Rom bicubic RGB resize matching PIL/torchvision BICUBIC.
// Returns [dst_h * dst_w * 3] float values in [0, 255].
std::vector<float> bicubic_resize_rgb_f32(const RgbImage& img, int dst_h, int dst_w);

// Exact port of `Gemma4ImageProcessor._preprocess` + `Gemma4VisionPatchEmbedder` pixel scaling:
// aspect_ratio_preserving_resize -> antialiased bicubic -> rescale(1/255) -> 2*(x - 0.5) -> (py, px, c) patchify.
PreprocessedImage preprocess_gemma4_image(const RgbImage& img,
                                          int patch_size = 16,
                                          int pooling_kernel_size = 3,
                                          int max_soft_tokens = 280);

// Exact port of `Gemma4VisionRotaryEmbedding` + (x, y) patch grid coordinates.
Gemma4VisionGeometry build_gemma4_vision_geometry(int grid_h,
                                                  int grid_w,
                                                  int pooling_kernel_size = 3,
                                                  int head_dim = 72,
                                                  float rope_theta = 100.0f);

}  // namespace axd::vision
