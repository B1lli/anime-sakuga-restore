#!/usr/bin/env python3
"""
High-concurrency GPT Image (`codex exec --enable image_generation`) batch redraw pool.
v2 upgrades:
  - Anti-pose-leak contract: NEVER insert characters/limbs from Image 1/3 absent in Image 2
  - --target-only-frames for dark whip-pan bridge frames (prevents cross-frame pose copy!)
  - --overwrite-frames to force re-generation of flagged frames (e.g. 690, 692)
  - Hard-quota circuit breaker (stops cleanly on multi-hour usage limit without losing outputs)
  - Isolated per-worker CODEX_HOME directories, generic multi-profile sharding via --acct-dirs
"""
import argparse
import concurrent.futures
import glob
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter

try:
    import cv2
except Exception:
    cv2 = None

_JPG_LOCK = threading.Lock()


def maybe_to_jpeg(png_path: str, jpg_dir: str, quality: int) -> str:
    if quality <= 0 or cv2 is None or not png_path or not os.path.exists(png_path):
        return png_path
    os.makedirs(jpg_dir, exist_ok=True)
    key = png_path.replace("/", "_").lstrip("_")
    out_jpg = os.path.join(jpg_dir, f"{key}.q{quality}.jpg")
    if os.path.exists(out_jpg) and os.path.getsize(out_jpg) > 5_000:
        return out_jpg
    with _JPG_LOCK:
        if os.path.exists(out_jpg) and os.path.getsize(out_jpg) > 5_000:
            return out_jpg
        im = cv2.imread(png_path)
        if im is None:
            return png_path
        tmp_jpg = f"{out_jpg}.{os.getpid()}.{threading.get_ident()}.tmp.jpg"
        ok = cv2.imwrite(tmp_jpg, im, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok and os.path.exists(tmp_jpg) and os.path.getsize(tmp_jpg) > 5_000:
            os.replace(tmp_jpg, out_jpg)
            return out_jpg
        try:
            os.remove(tmp_jpg)
        except OSError:
            pass
    return png_path


def make_worker_home(base_tmp: str, acct_dir: str, worker_id: int) -> str:
    h = os.path.join(base_tmp, f"ig_{worker_id}_{os.path.basename(acct_dir)}")
    os.makedirs(h, mode=0o700, exist_ok=True)
    # Copy top-level profile JSON state files (e.g., CLI credentials & model cache) with 0600 permissions
    if os.path.isdir(acct_dir):
        for entry in os.listdir(acct_dir):
            if not entry.endswith(".json"):
                continue
            src = os.path.join(acct_dir, entry)
            dst = os.path.join(h, entry)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                os.chmod(dst, 0o600)
    cfg = os.path.join(h, "config.toml")
    if not os.path.exists(cfg):
        with open(cfg, "w") as f:
            f.write('notify = []\n')
    return h


def build_prompt(job, out_path: str, target_only: bool = False) -> str:
    idx = job["frame"]
    anti_hallucination = (
        "STRICTLY FORBIDDEN: Do NOT add earrings, piercings, jewelry, accessories, extra tattoos, "
        "stray hair strands, extra sweat drops, duplicate characters/heads, or change expressions. "
        "Keep dark shadows, charred clothing, and blood/skin midtones at the EXACT same brightness "
        "and soft smoky transition as the target frame — do NOT crush dark areas into pure black chunks. "
        "Preserve burned-in subtitles verbatim if present; add NO subtitle if absent. "
    )
    if target_only:
        return (
            f"Use your built-in image_generation tool to generate ONE edited 16:9 widescreen anime frame "
            f"sharpening ONLY what is actually visible in Image 1 (frame #{idx}). "
            f"Preserve the exact dark background, framing, lighting, color grade, and camera motion blur of Image 1. "
            f"Do NOT invent, add, or hallucinate any characters, limbs, faces, or silhouettes that are NOT already clearly visible in Image 1! "
            f"{anti_hallucination}"
            f"Convert waxy AI artifacts into clean hand-drawn anime directional speed streaks and crisp structural edges. "
            f"Copy the generated PNG to {out_path} and reply ONLY with {out_path}."
        )
    mode = job.get("mode", "blur_nb4")
    if mode == "anatomy":
        return (
            f"Use your built-in image_generation tool to generate ONE edited 16:9 widescreen anime frame "
            f"performing senior animation-director anatomy correction (作监修型) on Image 2 (frame #{idx}). "
            f"Image 1 is the previous crisp reference, Image 2 is the target frame to repair, Image 3 is the next crisp reference. "
            f"Lock camera framing, background geometry, lighting, color grade, and extreme anime exaggeration/foreshortening strictly to Image 2. "
            f"Fix ONLY broken anatomy (melted faces, fused/extra limbs or fingers, impossible twisted joints) matching canonical character design from Images 1 and 3. "
            f"NEVER copy Image 1 or Image 3 pose and NEVER insert characters/limbs not already present in Image 2. "
            f"{anti_hallucination}"
            f"Preserve canonical limb counts matching the visible character in Image 2; never invent extra tiny arms or merged legs. "
            f"Copy the generated PNG to {out_path} and reply ONLY with {out_path}."
        )
    if mode == "blur_nb2":
        return (
            f"Use your built-in image_generation tool to generate ONE edited 16:9 widescreen crisp anime keyframe "
            f"restoring Image 2 (frame #{idx}) using Image 1 and Image 3 strictly as character/lineart sharpness references. "
            f"Re-render ONLY the exact timestamp, camera angle, composition, lighting, debris cloud, and mid-motion pose visible in Image 2. "
            f"CRITICAL: Do NOT copy Image 1's or Image 3's pose, and NEVER insert characters, heads, or floating limbs that are NOT visibly present in Image 2! "
            f"If Image 2 is mostly dark motion-streaked scenery/whip-pan with no full figure visible, preserve that empty dark motion-streaked bridge cleanly instead of pulling characters from Images 1 or 3. "
            f"{anti_hallucination}"
            f"Replace AI watercolor mush, waxy smear, and melted faces with crisp 2D anime ink linework and sharp shattering glass/debris shards. "
            f"Preserve out-of-focus background bokeh exactly as in Image 2. Zero framing shift, zero crop, exact color palette and brightness match to Image 2. "
            f"Copy the generated PNG to {out_path} and reply ONLY with {out_path}."
        )
    return (
        f"Use your built-in image_generation tool to generate ONE edited 16:9 widescreen anime frame "
        f"surgically restoring Image 2 (frame #{idx}) using Image 1 and Image 3 strictly as crisp character/style references. "
        f"Re-render ONLY the exact moment, camera framing, background geometry, lighting, color grade, and character pose/positions visible in Image 2. "
        f"CRITICAL: Do NOT copy Image 1's or Image 3's pose, and NEVER insert characters, heads, or floating limbs that are NOT visibly present in Image 2! "
        f"Eliminate ALL AI waxy smearing, melted faces, and multi-limb double-ghost blobs from Image 2. Cleanly separate overlapping characters' torsos, clothes, and legs. "
        f"{anti_hallucination}"
        f"Render visible faces, eyes, hair, tattoos, clothing, and torsos with crisp 2D anime ink lineart, keeping ONLY subtle natural directional motion streaks on fastest outer edges. "
        f"Preserve out-of-focus background bokeh as in Image 2. Zero zoom drift, zero crop, exact color temperature and exposure match to Image 2. "
        f"Copy the generated PNG to {out_path} and reply ONLY with {out_path}."
    )


def run_one(job, out_dir, codex_bin, model, effort, acct_dirs, base_tmp, timeout_s, extra_env, worker_q, max_retries, target_only_set, overwrite_set, abort_event, jpeg_q=0):
    idx = job["frame"]
    out_path = os.path.join(out_dir, f"f{idx:04d}.png")
    if idx not in overwrite_set and os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
        return {"frame": idx, "ok": True, "skipped": True, "out": out_path, "dt": 0.0, "acct": "cached"}
    if abort_event.is_set():
        return {"frame": idx, "ok": False, "out": "", "dt": 0.0, "acct": "", "err": "aborted_quota"}

    target_only = idx in target_only_set
    last_err = ""
    for attempt in range(1, max_retries + 1):
        if abort_event.is_set():
            return {"frame": idx, "ok": False, "out": "", "dt": 0.0, "acct": "", "err": "aborted_quota"}
        acct_idx, worker_id = worker_q.get()
        acct_dir = acct_dirs[acct_idx]
        acct_name = os.path.basename(acct_dir)
        whome = make_worker_home(base_tmp, acct_dir, worker_id)
        gen_dir = os.path.join(whome, "generated_images")
        before_files = set(glob.glob(os.path.join(gen_dir, "**", "*.png"), recursive=True))
        env = os.environ.copy()
        env.update(extra_env)
        env["CODEX_HOME"] = whome
        env["CODEX_CUA"] = "1"
        env["CODEX_FULL"] = "1"

        prompt = build_prompt(job, out_path, target_only=target_only)
        jpg_dir = os.path.join(base_tmp, "jpg_cache")
        if target_only:
            imgs = ["-i", maybe_to_jpeg(job["target"], jpg_dir, jpeg_q)]
        else:
            imgs = [
                "-i", maybe_to_jpeg(job["prev"], jpg_dir, jpeg_q),
                "-i", maybe_to_jpeg(job["target"], jpg_dir, jpeg_q),
                "-i", maybe_to_jpeg(job["next"], jpg_dir, jpeg_q),
            ]
        cmd = [
            codex_bin, "exec", "--skip-git-repo-check", "--ephemeral",
            "--sandbox", "workspace-write", "--color", "never",
            "--cd", out_dir,
            *(["-m", model] if model else []),
            "-c", f'model_reasoning_effort="{effort}"',
            "--enable", "image_generation",
            *imgs, "-"
        ]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, env=env, timeout=timeout_s)
            dt = round(time.time() - t0, 2)
            # Check output (always prefer newly generated file in overwrite mode!)
            if idx in overwrite_set:
                after_files = set(glob.glob(os.path.join(gen_dir, "**", "*.png"), recursive=True))
                new_pngs = sorted(after_files - before_files, key=lambda x: os.path.getmtime(x))
                if new_pngs and os.path.getsize(new_pngs[-1]) > 50_000:
                    shutil.copy2(new_pngs[-1], out_path)
                    overwrite_set.discard(idx)
                    return {"frame": idx, "ok": True, "skipped": False, "out": out_path, "dt": dt, "acct": acct_name, "attempt": attempt, "target_only": target_only}
            else:
                if not (os.path.exists(out_path) and os.path.getsize(out_path) > 50_000):
                    after_files = set(glob.glob(os.path.join(gen_dir, "**", "*.png"), recursive=True))
                    new_pngs = sorted(after_files - before_files, key=lambda x: os.path.getmtime(x))
                    if new_pngs and os.path.getsize(new_pngs[-1]) > 50_000:
                        shutil.copy2(new_pngs[-1], out_path)
                if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
                    return {"frame": idx, "ok": True, "skipped": False, "out": out_path, "dt": dt, "acct": acct_name, "attempt": attempt, "target_only": target_only}
            blob = ((p.stderr or "") + " " + (p.stdout or ""))
            low = blob.lower()
            if any(k in low for k in ("usage limit", "hit your usage", "reset after", "quota exceeded")):
                last_err = f"hard_quota:{blob[-200:]}"
            elif "429" in low or "rate limit" in low or "rate_limit" in low:
                last_err = f"429:{blob[-200:]}"
            else:
                last_err = f"rc={p.returncode}_no_img:{blob[-200:]}"
        except subprocess.TimeoutExpired:
            dt = round(time.time() - t0, 2)
            # Check if file landed right before timeout!
            if idx not in overwrite_set and os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
                return {"frame": idx, "ok": True, "skipped": False, "out": out_path, "dt": dt, "acct": acct_name, "attempt": attempt, "late_land": True}
            last_err = f"timeout_{dt}s"
        except Exception as e:
            dt = round(time.time() - t0, 2)
            last_err = f"exc:{type(e).__name__}:{e}"
        finally:
            worker_q.put((acct_idx, worker_id))

        if attempt < max_retries:
            sleep_s = (8 if ("429" in last_err or "hard_quota" in last_err) else 4) * attempt
            time.sleep(sleep_s)

    return {"frame": idx, "ok": False, "out": "", "dt": 0.0, "acct": "", "err": last_err.replace("\n", " ")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--codex-bin", required=True)
    ap.add_argument("--acct-dirs", required=True)
    ap.add_argument("--model", default="", help="Optional model override (defaults to CLI configured model)")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--proxy", default="")
    ap.add_argument("--only-frames", default="")
    ap.add_argument("--target-only-frames", default="")
    ap.add_argument("--overwrite-frames", default="")
    ap.add_argument("--jpeg-q", type=int, default=0, help="If >0 (e.g. 90), convert input PNGs to Q JPEG before upload (8-10x smaller)")
    ap.add_argument("--summary-name", default="gen_summary.json")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jobs = json.load(open(args.manifest))["jobs"]
    if args.only_frames:
        want = {int(x) for x in args.only_frames.split(",") if x.strip()}
        jobs = [j for j in jobs if j["frame"] in want]
    target_only_set = {int(x) for x in args.target_only_frames.split(",") if x.strip()}
    overwrite_set = {int(x) for x in args.overwrite_frames.split(",") if x.strip()}
    acct_dirs = [os.path.expanduser(p.strip()) for p in args.acct_dirs.split(",") if p.strip()]
    extra_env = {}
    if args.proxy:
        extra_env["HTTPS_PROXY"] = args.proxy
        extra_env["HTTP_PROXY"] = args.proxy
        extra_env["ALL_PROXY"] = args.proxy
    else:
        for k in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY"):
            extra_env[k] = ""

    base_tmp = tempfile.mkdtemp(prefix="gpt_igpool_")
    os.chmod(base_tmp, 0o700)
    worker_q = queue.Queue()
    for w in range(args.concurrency):
        worker_q.put((w % len(acct_dirs), w))

    t0 = time.time()
    log_path = os.path.join(args.out_dir, "gen_results.jsonl")
    results = []
    lock = threading.Lock()
    abort_event = threading.Event()
    consec_quota = 0
    print(f"[IG_START] jobs={len(jobs)} C={args.concurrency} jpeg_q={args.jpeg_q} accts={[os.path.basename(a) for a in acct_dirs]} target_only={sorted(target_only_set)} overwrite={sorted(overwrite_set)}", flush=True)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [
                ex.submit(run_one, j, args.out_dir, args.codex_bin, args.model, args.effort, acct_dirs, base_tmp, args.timeout, extra_env, worker_q, args.max_retries, target_only_set, overwrite_set, abort_event, args.jpeg_q)
                for j in jobs
            ]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                results.append(r)
                done += 1
                with lock:
                    with open(log_path, "a") as f:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                if not r["ok"] and "hard_quota" in r.get("err", ""):
                    consec_quota += 1
                    if consec_quota >= 6:
                        print("[ABORT] Repeated hard_quota across workers — stopping cleanly to preserve progress!", flush=True)
                        abort_event.set()
                elif r["ok"] and not r.get("skipped"):
                    consec_quota = 0
                if done % 10 == 0 or done == len(jobs) or not r["ok"]:
                    oks = sum(1 for x in results if x["ok"])
                    el = time.time() - t0
                    ipm = oks / max(el / 60.0, 1e-6)
                    print(f"[{done}/{len(jobs)}] ok={oks} fail={done-oks} frame=#{r['frame']:04d} ok={r['ok']} dt={r['dt']}s acct={r.get('acct')} ({ipm:.2f} img/min)", flush=True)
    finally:
        shutil.rmtree(base_tmp, ignore_errors=True)

    oks = [r for r in results if r["ok"]]
    fails = [r for r in results if not r["ok"]]
    wall = round(time.time() - t0, 2)
    summary = {
        "total": len(jobs), "ok": len(oks), "fail": len(fails),
        "wall_s": wall, "img_per_min": round(len(oks) / max(wall / 60.0, 1e-6), 2),
        "concurrency": args.concurrency,
        "by_acct": dict(Counter(r["acct"] for r in oks)),
        "failed_frames": [{"frame": r["frame"], "err": r.get("err", "")} for r in fails],
    }
    with open(os.path.join(args.out_dir, args.summary_name), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[IG_DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
