# Anime4K v4.0.1 Super-Resolution Presets & Guidelines

Anime4K is a real-time, open-source, anime-specialized CNN super-resolution & lineart restoration shader suite (`bloc97/Anime4K` v4.0.1). Unlike generic Real-ESRGAN (which can over-smooth painterly textures or take hours on CPU), Anime4K runs on GPU via `mpv` + `libplacebo`/Vulkan (MoltenVK on macOS Apple Silicon) at near real-time speeds while preserving authentic hand-drawn cel-shading and crisp ink linework.

## When to Use (Mandatory Ask Rule)
- **Trigger**: Only when Stage 0 profiling identifies the video as **anime / 2D cel-shaded animation** (do NOT apply to photorealistic live-action video).
- **Interaction Rule**: When optimizing an anime video and the user has not already requested super-resolution, explicitly ask:
  > "检测到该视频为动漫风格，是否需要在精修后额外使用 **Anime4K** 进行 4K 超分辨率修复（推荐 Mode A：针对 AI 生成动漫修复轻度模糊与压缩伪影并升至 4K）？"

---

## Shader Presets (Official v4.0.1 Fast / High-Quality Chains)

| Mode | Best Use Case | Official Shader Chain (in exact execution order) |
|---|---|---|
| **`A` (Recommended for AI Anime)** | AI-generated anime (Kling/Wan/etc.) with mild residual blur, waxy edges, or H.264 compression artifacts -> 4K | `Clamp_Highlights` → `Restore_CNN_M` → `Upscale_CNN_x2_M` → `AutoDownscalePre_x2` → `AutoDownscalePre_x4` → `Upscale_CNN_x2_S` |
| **`A+A` (Strong Restoration + 4K)** | Heavier blur / ringing / low-bitrate source needing two restoration passes -> 4K (slower, watch for over-sharpening) | `Clamp_Highlights` → `Restore_CNN_M` → `Upscale_CNN_x2_M` → `Restore_CNN_S` → `AutoDownscalePre_x2` → `AutoDownscalePre_x4` → `Upscale_CNN_x2_S` |
| **`B` (Balanced Denoise + Deblur)** | 720p/1080p anime with subtle aliasing & soft lines -> 4K | `Clamp_Highlights` → `Restore_CNN_Soft_M` → `Upscale_CNN_x2_M` → `AutoDownscalePre_x2` → `AutoDownscalePre_x4` → `Upscale_CNN_x2_S` |
| **`C` / `C+A` (Clean Source Upscale)** | Already razor-sharp 1080p anime lineart -> 4K with minimal alteration | `Clamp_Highlights` → `Upscale_Denoise_CNN_x2_M` → `AutoDownscalePre_x2` → `AutoDownscalePre_x4` → `Upscale_CNN_x2_S` |
| **`HQ_A` (Large CNN `VL` Variant)** | Offline maximum-quality 4K archival encode on Apple Silicon / dGPU | Uses `_VL` (`Restore_CNN_VL`, `Upscale_CNN_x2_VL`, `Upscale_CNN_x2_M`) instead of `_M/_S` |

## Quality Verification
Always inspect a **2× zoomed 1080p (bicubic upscaled to 4K) vs Anime4K 4K** comparison image via `read_file`:
- Lineart edges should become crisp, continuous, and artifact-free.
- Check high-contrast hair highlights and subtitles for haloing/ringing (if ringing appears, drop from `A+A` to `A` or `B`).
- Confirm exact frame count, `r_frame_rate`, `3840x2160` dimensions, BT.709 color tags, and intact audio stream via `ffprobe`.
