# anime-sakuga-restore

> [English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![OpenCV + FFmpeg](https://img.shields.io/badge/Stack-OpenCV%20%7C%20FFmpeg%20%7C%20Anime4K-2ea44f.svg)]()

**专为 AI 生成动漫 / 动作作画（Sakuga）视频打造的开源精修 Agent Skill 与 CLI 工具箱。**

覆盖：**运动蜡化去模糊**、**去混淆自动软焦（480p–540p）识别与 Tier-0.5 零闪烁确定性超分**、**Tier-1/2 AI 逐帧修型（作监修型 + 保留夸张透视）**、**亚像素对齐 + CIE LAB 锁色 + ShapeLock 合成**、**四条防卡顿硬门禁**、**跨镜头 `next_sharp` 串帧自动扫描与安全隔离**、**外挂独立音轨无损合流**、**Anime4K 4K 超分**与 **`9:21` 竖屏上下双方图对外展示视频渲染**。

---

## 整体流水线

```mermaid
flowchart LR
    V["input_anime.mp4 / .m4s"] --> P["Stage 0–1: profile<br/>运动/清晰度/切镜<br/>去混淆软焦检测"]
    P --> T0["Tier 0: fix_blur_frames<br/>镜头内防跨切补帧 (<=3f)"]
    P --> T05["Tier 0.5: soft_focus_refine<br/>Real-ESRGAN / Anime4K<br/>零闪烁确定性超分"]
    P --> T1["Tier 1: AI 去模糊重绘<br/>三帧条件 NB-4 / NB-2"]
    P --> T2["Tier 2: 作监修型<br/>局部框选 AN-3 / 三帧 AN-2"]
    T1 --> PP["多核后处理<br/>ECC/SIFT 对齐 + LAB 锁色<br/>+ ShapeLock 合成"]
    T2 --> PP
    PP --> Q["跨切串帧扫描<br/>安全隔离 next_sharp 串帧"]
    T0 --> SP["splice (T2 > T1 > T0.5 > T0 > 原帧)<br/>四条防卡顿硬门禁<br/>+ 外挂音轨无损合流"]
    T05 --> SP
    Q --> SP
    SP --> QA["visual_qa.py 交付门禁<br/>冻结 / 跳帧 / 单调 / 跨切"]
    QA --> UP["可选：Anime4K 4K<br/>&amp; 9:21 上下方图展示"]
```

---

## 核心能力亮点

1. **去混淆自动软焦分流（`soft_focus_detect.py`）**：自动剥离底部字幕带（`17%`）、黑边、冲击闪帧与纯色淡入淡出，仅取前景 Top-3 有效墨线区块，避免浅景深虚化误报；软焦镜头自动走 **Tier-0.5 确定性超分**，绝不用逐帧 AI 重绘导致闪烁。
2. **Tier-1/2 AI 修型与防撕边无黑边合成**：三帧条件约束 + 召回优先双模型共识（`resolve_dual_model_consensus`）+ 人物特写暗部保真与防脑补契约（`NB-4`/`NB-2`/`NB-TAR`/`AN-3`/`AN-2`）+ 低静态区（`<5%`）/大偏移（`>25px`）自动回退 `identity` 防撕边 + 轻微异宽比无黑边适配（`fit_raw_to_target`）+ 全主体模糊 `alpha` 放宽 + 前景局部锁色（`local_color_lock` `m3`/`m2b`，`ink_abs_dL ≈ 0.0`）+ `spawn` 多核防卡死。
3. **四条防卡顿硬门禁（`enforce_temporal_guards()`）**：
   - 借帧最大距离 `abs(src_idx - target_idx) <= 2` 且严禁跨镜头；
   - 镜头内单调非递减（`src_idx[i] >= src_idx[i-1]`，限持后再复核防抖动）；
   - 同一解析源帧连续最多重复 `3` 帧（第 4 帧回退原帧）；
   - 成片交付前 `visual_qa.py` 逐帧扫描，检出流水线引入的 `>=4f` 冻结（原片 `MAD >= 2.0` 且成片 `MAD < 0.5`）、越界借帧、跨切或倒跳即 `exit 1` 拦截。
4. **跨镜头 `next_sharp` 串帧自动扫描与安全隔离**：比较 AI 重绘帧与目标原帧 `MAD` 及其到邻镜头首/尾帧 `MAD`，检出高疑串帧后仅在 `splice` 阶段安全隔离回原帧（`--quarantine-frames` / `--auto-quarantine-leaks`），**绝不破坏原始生成文件**。
5. **外挂独立音轨无损合流（`--audio-source`）**：源视频为无声 `.m4s` 而音轨位于独立 `.m4a`/容器时，自动校验时长对齐，AAC 走 `-c:v copy -c:a copy -movflags +faststart -shortest`（非 AAC 自动 `-c:a aac -b:a 256k`），并用 `ffprobe` 强验音画差 `< 0.1s`。
6. **`9:21`（`1080×2520`）竖屏上下双方图展示渲染（`render_vertical_showcase.py`）**：一键导出 `1.0×` 原速有声版及 `1.0× + 1s 过渡卡 + 0.33× 精确 3 次重复慢放版`（零帧混合），自动跨平台探测中/英文字体，支持 `--shot-aware-crop` 镜头内稳态取景，严格 `BT.709` tv-range 与 `+faststart`。

---

## 一键安装为 Agent Skill

```bash
# Antigravity
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.gemini/config/skills/anime-sakuga-restore

# Claude Code
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.claude/skills/anime-sakuga-restore

# Codex CLI / Cursor
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.codex/skills/anime-sakuga-restore
```

---

## 快速使用

```bash
# 1) 全片剖析 + 去混淆自动软焦检测
python3 scripts/two_tier_pipeline.py profile --run-dir work/run --video input_anime.mp4

# 2) Tier-0.5 零闪烁确定性软焦精修（软焦连续镜头默认走确定性超分，严禁逐帧独立 AI 重绘！）
python3 scripts/two_tier_pipeline.py soft-focus-refine --run-dir work/run --video input_anime.mp4 --backend auto

# 3) 跨切串帧独立审计
python3 scripts/visual_qa.py --orig input_anime.mp4 --metrics work/run/profile/metrics.json \
  --ai-map-json work/ai_map.json --out-json work/cross_cut_leak_audit.json

# 4) 合成母版（自动加载 Tier-0.5 + 跨切串帧隔离 + 防卡顿门禁 + 外挂独立音轨无损合流）
python3 scripts/two_tier_pipeline.py splice --run-dir work/run --video input_video_silent.m4s \
  --from-soft-focus work/run/soft_focus/refined/soft_focus_refine_manifest.json \
  --from-postprocess work/run/postprocess/postprocess_manifest.json \
  --auto-quarantine-leaks --audio-source source_audio.m4a --output master_1080p.mp4

# 5) 默认 Anime4K Mode A 4K 终极超分（仅动漫视频）
python3 scripts/anime4k_upscale.py --input master_1080p.mp4 --output master_4k.mp4 \
  --mode A --target-height 2160 --compare-img work/anime4k_1080p_vs_4k_zoom.jpg

# 6) 渲染 9:21 上下方图展示视频
python3 scripts/render_vertical_showcase.py \
  --orig input_anime.mp4 --enhanced master_4k.mp4 \
  --start-sec 10 --end-sec 20 --audio source_audio.m4a \
  --out-1x showcase_1x_9x21.mp4 --out-slowmo showcase_slowmo_9x21.mp4 \
  --title "动漫精修对比 · 10s–20s" --shot-aware-crop
```

---

## 单元测试

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
```

## 开源协议

[MIT](LICENSE) © 2026 B1lli
