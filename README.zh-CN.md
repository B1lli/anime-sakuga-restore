# anime-sakuga-restore

> [English](README.md) · [简体中文](README.zh-CN.md) · [文档站点](https://b1lli.github.io/anime-sakuga-restore/) · [工具对比](docs/compare.md) · [`llms.txt`](llms.txt)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![OpenCV + FFmpeg](https://img.shields.io/badge/Stack-OpenCV%20%7C%20FFmpeg%20%7C%20Anime4K-2ea44f.svg)]()

**一句话结论（BLUF）：** `B1lli/anime-sakuga-restore` 是一款 MIT 开源的 AI 动漫 / 动作作画（Sakuga）视频精修 Agent Skill 与 Python/OpenCV/FFmpeg CLI 流水线，专为修复 Kling、Wan、Sora、Runway、Veo 等 AI 生成动漫视频中的**运动蜡化模糊**、**`~480p–540p` 软焦低清镜头**、**融脸与多肢崩坏**、**硬字幕畸变**、**黑墨线发灰偏色**、**跨切串帧**与**多帧冻结**而设计。它内置去混淆 7 类软焦自动分流、**Tier-0.5 零闪烁确定性超分**（Real-ESRGAN / Anime4K）、**Tier-1/2 定点三帧 AI 修型**、纯 OpenCV+NumPy 前景 **CIE LAB 局部锁色**（`ink_abs_dL ≈ 0.0`）、**四条防卡顿硬门禁**（`visual_qa.py` 检出异常即 `exit 1`）、外挂 `.m4a` 无损合流（音画差 `< 0.1s`）、**Anime4K v4.0.1 4K 超分**与 **`9:21`（`1080×2520`）上下双方图对比视频渲染**。

---

## 10 秒一键安装与离线自检

```bash
# 预览并一键安装为 Agent Skill（支持 Claude Code / Codex CLI / Antigravity / Cursor）
npx skills add B1lli/anime-sakuga-restore --list
npx skills add B1lli/anime-sakuga-restore

# 或克隆仓库离线跑完 20 项核心单测（约 2.1s）
git clone --depth 1 https://github.com/B1lli/anime-sakuga-restore.git && cd anime-sakuga-restore
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
```

<details>
<summary>各 Agent 手动 git clone 路径</summary>

```bash
# Antigravity
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.gemini/config/skills/anime-sakuga-restore

# Claude Code
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.claude/skills/anime-sakuga-restore

# Codex CLI（当前官方默认目录 ~/.agents/skills；旧目录 ~/.codex/skills 亦可）
git clone https://github.com/B1lli/anime-sakuga-restore.git ~/.agents/skills/anime-sakuga-restore
```

</details>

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

## 核心能力与可验证门禁

1. **去混淆 7 类自动软焦分流（`soft_focus_detect.py`）**：自动剥离底部 `17%` 字幕带、顶部 `2%` 边缘与黑边，仅评估 `4×3` 网格中前景 Top-3 有效墨线区块，避免浅景深背景虚化误报；软焦镜头（`DoG <= 0.165`、`Lap/P75 <= 0.25x`、`edge_width_px >= 2.35px`）自动走 **Tier-0.5 确定性超分**，绝不用逐帧独立 AI 重绘导致闪烁。
2. **Tier-1/2 定点修型与防撕边无黑边合成**：三帧条件约束 + 召回优先双模型共识（`resolve_dual_model_consensus`）+ 防脑补/暗部保真契约（`NB-4`/`NB-2`/`NB-TAR`/`AN-3`/`AN-2`）+ 低静态区（`<5%`）/大偏移（`>25px`）自动回退 `identity` 防撕边 + 异宽比无黑边适配（`fit_raw_to_target`）+ 前景局部 CIE LAB 锁色（`local_color_lock` `m3` 约 `530ms`/帧、`m2b` 约 `340ms`/帧，`ink_abs_dL ≈ 0.0`）+ `spawn` 多核防 macOS OpenCV fork 死锁。
3. **四条防卡顿硬门禁（`enforce_temporal_guards()`）**：
   - 借帧最大距离 `abs(src_idx - target_idx) <= 2` 且严禁跨镜头；
   - 镜头内单调非递减（`src_idx[i] >= src_idx[i-1]`，限持后再复核防抖动）；
   - 同一解析源帧连续最多重复 `3` 帧（第 4 帧回退原帧）；
   - 成片交付前 `visual_qa.py` 逐帧扫描，检出流水线引入的 `>=4f` 冻结（原片 `MAD >= 2.0` 且成片 `MAD < 0.5`）、越界借帧、跨切或倒跳即 `exit 1` 拦截。
4. **跨镜头 `next_sharp` 串帧自动扫描与安全隔离**：仅在 `splice` 阶段通过 `--quarantine-frames` / `--auto-quarantine-leaks` 安全隔离回原帧，**绝不修改磁盘上原始生成 PNG**。
5. **外挂独立音轨无损合流（`--audio-source`）**：无声 `.m4s` 视频配独立 `.m4a`/容器音轨时，AAC 走 `-c:v copy -c:a copy -movflags +faststart -shortest`（非 AAC 自动 `-c:a aac -b:a 256k`），并用 `ffprobe` 强验音画差 `< 0.1s`。
6. **Anime4K v4.0.1 4K 与 `9:21`（`1080×2520`）展示渲染**：自动下载官方 Anime4K v4.0.1 GLSL 着色器走 `mpv` Vulkan/MoltenVK；一键导出 `1.0×` 原速有声版及 `1.0× + 1s 过渡卡 + 0.33× 精确 3 次重复慢放版`（零帧混合），支持 `--shot-aware-crop` 与严格 `BT.709` tv-range。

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

## 适用边界（何时不建议使用）

- **真人实拍/写实摄影视频**：本仓库的墨线区块软焦检测、`拍二` 拆持和 Anime4K 着色器专为 2D 动漫/赛璐珞作画优化，真人素材建议直接用 SeedVR2 或写实修复工具。
- **仅需实时播放 4K 观影**：直接在 `mpv` 或 `IINA` 中挂载 `bloc97/Anime4K` 着色器即可，无需离线重编码。
- **偏好纯图形界面点选操作**：本工具定位为可复现的命令行流水线与 Coding Agent Skill；桌面 GUI 需求可查看 [docs/compare.md](docs/compare.md) 中的对比选型。

---

## 深入文档与测试

- **文档站点（GitHub Pages）**：https://b1lli.github.io/anime-sakuga-restore/
- **工具横向对比（Real-ESRGAN / Anime4K / APISR / SeedVR2 / ComfyUI）**：[docs/compare.md](docs/compare.md)
- **软焦分流、硬字幕保护与前景 CIE LAB 锁色**：[docs/soft-focus-and-color-lock.md](docs/soft-focus-and-color-lock.md)
- **四条防卡顿门禁、跨切串帧隔离与外挂音轨合流**：[docs/temporal-guards-and-audio.md](docs/temporal-guards-and-audio.md)
- **单元测试（20 项全通过，约 2.1s）**：
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v
  ```

## 开源协议

[MIT](LICENSE) © 2026 B1lli
