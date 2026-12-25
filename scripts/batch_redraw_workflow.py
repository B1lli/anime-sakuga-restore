#!/usr/bin/env python3
"""
Production Barrier-Free Sliding-Window + AIMD Adaptive Redraw Scheduler for `anime-sakuga-restore`.

Designed to run via `run_workflow(ScriptPath=".../batch_redraw_workflow.py", Args={...})`
and seamlessly bridge `two_tier_pipeline.py prepare-jobs` -> Phase A1 (`image-generator`
sliding window) -> Phase A2 (multi-process `two_tier_pipeline.py postprocess --workers 0`)
-> Phase B (single batched `read_file` on `postprocess_qa_2x_board.jpg`) -> Phase C (rework
only failed/rejected jobs via `rework_from`).

Also cleanly importable as a standard Python module for unit tests / simulation.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

DEFAULT_INITIAL_CONCURRENCY = 8  # Proven 8 simultaneous OKs with 0x HTTP 503 before 5h quota cap
DEFAULT_MIN_CONCURRENCY = 3
DEFAULT_MAX_CONCURRENCY = 12
DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_BACKOFF_S = 4.0
DEFAULT_HARD_QUOTA_ABORT_S = 120

RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "output_path": {"type": "string"},
        "error_type": {"type": "string"},
        "error_msg": {"type": "string"},
        "attempts": {"type": "integer"},
        "model_reported": {"type": "string"},
    },
    "required": ["ok", "output_path", "error_type", "error_msg", "attempts", "model_reported"],
}


def parse_reset_eta_seconds(text: str) -> Optional[int]:
    """Parse durations like '3h11m16s', '45m', '90s' from quota error messages."""
    if not text:
        return None
    m = re.search(r"reset\s+after\s+((?:\d+h)?(?:\d+m)?(?:\d+s)?)", text, re.I)
    if not m or not m.group(1):
        return None
    dur = m.group(1)
    h = int(m_h.group(1)) if (m_h := re.search(r"(\d+)h", dur, re.I)) else 0
    mi = int(m_m.group(1)) if (m_m := re.search(r"(\d+)m", dur, re.I)) else 0
    s = int(m_s.group(1)) if (m_s := re.search(r"(\d+)s", dur, re.I)) else 0
    total = h * 3600 + mi * 60 + s
    return total if total > 0 else None


def classify_error(err_text: str, declared: str = "", hard_quota_abort_s: int = DEFAULT_HARD_QUOTA_ABORT_S) -> Tuple[str, Optional[int]]:
    """
    Classify backend failure into:
      - 'NONE'
      - '429_QUOTA_HARD'  (rolling quota exhausted; circuit-break immediately!)
      - '429_TRANSIENT'   (short rate-limit burst; retry w/ backoff + AIMD MD)
      - '503'             (transient capacity error; retry w/ backoff + AIMD MD)
      - 'TIMEOUT'         (transient timeout; retry w/ backoff)
      - 'OTHER'
    """
    eta_s = parse_reset_eta_seconds(err_text)
    t = (err_text or "").lower()
    d = (declared or "").upper().strip()

    if eta_s is not None and eta_s >= hard_quota_abort_s:
        return "429_QUOTA_HARD", eta_s
    if eta_s is not None:
        return "429_TRANSIENT", eta_s
    if "429_quota_hard" in d.lower():
        return "429_QUOTA_HARD", eta_s
    if "429" in d or "429" in t or "resource_exhausted" in t or "quota exceeded" in t or "rate limit" in t:
        return "429_TRANSIENT", eta_s
    if "503" in d or "503" in t or "unavailable" in t or "overloaded" in t or "high demand" in t or "capacity" in t:
        return "503", eta_s
    if "TIMEOUT" in d or "timeout" in t or "timed out" in t or "deadline" in t:
        return "TIMEOUT", eta_s
    if d == "NONE" and not t:
        return "NONE", None
    return "OTHER", eta_s


class AIMDController:
    """
    Additive-Increase / Multiplicative-Decrease concurrency controller for image generation.
    - Starts at `initial_c` (default 8).
    - Transient 429/503 burst (>= `decrease_streak` consecutive OR >= `burst_threshold` within
      `burst_window_s`) triggers MD: `cur = max(min_c, cur // 2)` with cooldown.
    - Sustained success window (`max(4, cur // 2)` consecutive OKs) triggers AI:
      `cur = min(max_c, cur + 1)`.
    - Hard quota 429 trips `circuit_open = True` so remaining jobs dump cleanly to rework_queue.json.
    """

    def __init__(
        self,
        initial_c: int = DEFAULT_INITIAL_CONCURRENCY,
        min_c: int = DEFAULT_MIN_CONCURRENCY,
        max_c: int = DEFAULT_MAX_CONCURRENCY,
        decrease_streak: int = 2,
        burst_threshold: int = 2,
        burst_window_s: float = 15.0,
        decrease_cooldown_s: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_c = max(1, int(min_c))
        self.max_c = max(self.min_c, int(max_c))
        self.cur = max(self.min_c, min(self.max_c, int(initial_c)))
        self.decrease_streak = max(1, int(decrease_streak))
        self.burst_threshold = max(1, int(burst_threshold))
        self.burst_window_s = float(burst_window_s)
        self.decrease_cooldown_s = float(decrease_cooldown_s)
        self.clock = clock

        self.consec_ok = 0
        self.consec_rl = 0
        self.recent_rl_ts: Deque[float] = deque()
        self.last_decrease_ts = -1e9
        self.circuit_open = False
        self.circuit_reason = ""
        self.reset_eta_s: Optional[int] = None
        self.events: List[Dict[str, Any]] = []

    def _record_event(self, kind: str, old_c: int, new_c: int, detail: str, t_rel: float) -> None:
        self.events.append({
            "t_rel_s": round(t_rel, 3),
            "event": kind,
            "old_c": old_c,
            "new_c": new_c,
            "detail": detail,
        })

    def on_success(self, t_rel: float) -> Optional[Tuple[int, int]]:
        self.consec_rl = 0
        self.consec_ok += 1
        win = max(4, self.cur // 2)
        if self.consec_ok >= win and self.cur < self.max_c and not self.circuit_open:
            old_c = self.cur
            self.cur = min(self.max_c, self.cur + 1)
            self.consec_ok = 0
            self._record_event("AI_INCREASE", old_c, self.cur, f"consec_ok>={win}", t_rel)
            return old_c, self.cur
        return None

    def on_failure(self, err_type: str, t_rel: float, err_msg: str = "", eta_s: Optional[int] = None) -> Optional[Tuple[int, int]]:
        now = self.clock()
        self.consec_ok = 0
        if err_type == "429_QUOTA_HARD":
            self.circuit_open = True
            self.circuit_reason = err_msg[:260]
            self.reset_eta_s = eta_s
            self._record_event("CIRCUIT_OPEN_HARD_QUOTA", self.cur, 0, f"eta_s={eta_s}", t_rel)
            return (self.cur, 0)

        if err_type in ("429_TRANSIENT", "503"):
            self.consec_rl += 1
            self.recent_rl_ts.append(now)
            while self.recent_rl_ts and now - self.recent_rl_ts[0] > self.burst_window_s:
                self.recent_rl_ts.popleft()
            hit_streak = self.consec_rl >= self.decrease_streak
            hit_burst = len(self.recent_rl_ts) >= self.burst_threshold
            if (hit_streak or hit_burst) and (now - self.last_decrease_ts >= self.decrease_cooldown_s):
                old_c = self.cur
                new_c = max(self.min_c, self.cur // 2)
                self.cur = new_c
                self.last_decrease_ts = now
                self.consec_rl = 0
                self.recent_rl_ts.clear()
                why = f"{err_type} streak/burst"
                self._record_event("MD_DECREASE", old_c, new_c, why, t_rel)
                return old_c, new_c
        return None


def safe_job_id(job: Dict[str, Any], idx: int) -> str:
    raw = str(job.get("job_key") or job.get("tag_name") or job.get("case_id") or f"job_{idx:03d}")
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_") or f"job_{idx:03d}"


def build_prompt_for_job(job: Dict[str, Any]) -> str:
    if job.get("prompt_text"):
        base_prompt = str(job["prompt_text"]).strip()
    elif job.get("prompt_path") and Path(job["prompt_path"]).is_file():
        base_prompt = Path(job["prompt_path"]).read_text(encoding="utf-8").strip()
    else:
        inputs = list(job.get("inputs_order") or job.get("inputs") or [])
        i1 = inputs[0] if len(inputs) > 0 else "image1.png"
        i2 = inputs[1] if len(inputs) > 1 else "image2.png"
        i3 = inputs[2] if len(inputs) > 2 else "image3.png"
        route = str(job.get("route", "NB-4")).upper()
        notes = str(job.get("canonical_notes", "Maintain strict canonical limb/finger counts and clean 2D anime lineart.")).strip()
        if route == "NB-2":
            base_prompt = (
                "Generate an edited 16:9 widescreen crisp anime keyframe restoring Image 2 using Image 1 and Image 3 as character/lineart references.\n"
                f"- Image 1 (PREV): {i1}\n- Image 2 (TARGET): {i2}\n- Image 3 (NEXT): {i3}\n"
                f"- Eliminate waxy smear with sharp 2D ink linework and crisp debris shards. {notes} Keep bokeh & color grade locked to Image 2."
            )
        elif route == "AN-3":
            boxes = job.get("callout_boxes") or []
            box_desc = "; ".join(f"{b.get('label','DEFECT')}{b.get('box',[])}" for b in boxes) if boxes else "boxed defect regions"
            base_prompt = (
                "Act as a senior Chief Animation Director performing surgical key-animation correction on Image 1.\n"
                f"- Image 1 (TARGET): {i1}\n- Image 2 (CALLOUT GUIDE ONLY — NEVER render boxes/labels): {i2}\n- Image 3 (CLEAN REF): {i3}\n"
                f"- Repair regions: {box_desc}. {notes} Keep everything outside boxes pixel-faithful and preserve extreme sakuga exaggeration."
            )
        elif route == "AN-2":
            base_prompt = (
                "Act as a senior Chief Animation Director performing key-animation correction on Image 2 using Image 1 and Image 3 as references.\n"
                f"- Image 1 (PREV): {i1}\n- Image 2 (TARGET): {i2}\n- Image 3 (NEXT): {i3}\n"
                f"- Lock framing, background, lighting, subtitles, and mid-action pose to Image 2. {notes} Preserve dynamic exaggeration."
            )
        else:
            base_prompt = (
                "Generate an edited 16:9 widescreen anime frame restoring Image 2 using Image 1 and Image 3 as crisp character/style references.\n"
                f"- Image 1 (PREV): {i1}\n- Image 2 (TARGET): {i2}\n- Image 3 (NEXT): {i3}\n"
                f"- Lock framing, background, color grade, and pose to Image 2. {notes} Keep subtle directional motion streaks on fastest edges only."
            )

    inputs = list(job.get("inputs_order") or job.get("inputs") or [])
    input_block = "\n".join(f"  {k+1}. {p}" for k, p in enumerate(inputs))
    tag = str(job.get("_safe_id", "frame"))

    # Speed-optimized wrapper contract: eliminates redundant post-gen read_file & internal retry stalls
    return (
        f"Batch redraw job `{tag}` (FAST SINGLE-ATTEMPT — DO NOT RETRY, DO NOT INSPECT OUTPUT).\n\n"
        f"Input image paths (exact order for generate_image):\n{input_block}\n\n"
        f"{base_prompt}\n\n"
        "EXECUTION CONTRACT (CRITICAL FOR THROUGHPUT):\n"
        "1. Immediately call `generate_image` ONCE (16:9 aspect ratio) with the exact input paths in order above and output name "
        f"`{tag}`. Keep pre-call thinking minimal.\n"
        "2. Do NOT read back, critique, or inspect the generated image (QA is performed centrally in Phase B).\n"
        "3. Do NOT retry on HTTP 503, HTTP 429, RESOURCE_EXHAUSTED, UNAVAILABLE, or timeout.\n"
        "4. Immediately call `finish` with: ok (bool), output_path (exact absolute path or ''), "
        "error_type ('NONE'|'503'|'429'|'TIMEOUT'|'OTHER'), error_msg (verbatim short error or ''), attempts (int), model_reported (str)."
    )


def stage_output_image(src_path: str, raw_dir: Path, safe_id: str, min_bytes: int = 10240) -> Tuple[bool, str, int]:
    """Copy generated image into `<out_dir>/raw/` and validate non-empty size."""
    if not src_path:
        return False, "", 0
    src = Path(src_path)
    if not src.is_file():
        return False, "", 0
    sz = src.stat().st_size
    if sz < min_bytes:
        return False, "", sz
    raw_dir.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower() if src.suffix else ".jpg"
    dst = raw_dir / f"{safe_id}{ext}"
    shutil.copy2(src, dst)
    return True, str(dst.resolve()), sz


async def run_sliding_window_pool(
    jobs: List[Dict[str, Any]],
    worker_fn: Callable[[Dict[str, Any], int], Awaitable[Dict[str, Any]]],
    initial_c: int = DEFAULT_INITIAL_CONCURRENCY,
    min_c: int = DEFAULT_MIN_CONCURRENCY,
    max_c: int = DEFAULT_MAX_CONCURRENCY,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff_s: float = DEFAULT_BASE_BACKOFF_S,
    jitter_range_s: Tuple[float, float] = (0.5, 3.0),
    hard_quota_abort_s: int = DEFAULT_HARD_QUOTA_ABORT_S,
    decrease_cooldown_s: float = 20.0,
    burst_window_s: float = 15.0,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
    logger: Callable[[str], Any] = print,
) -> Dict[str, Any]:
    """
    Barrier-free async sliding window pool with AIMD concurrency control,
    jittered exponential backoff retries, and hard-quota circuit breaking.

    Every completion immediately triggers refilling up to `aimd.cur` in-flight tasks
    (no wave barrier waiting for the slowest tail frame!).
    """
    t0 = clock()
    wall_start = time.time()
    aimd = AIMDController(
        initial_c=initial_c,
        min_c=min_c,
        max_c=max_c,
        decrease_cooldown_s=decrease_cooldown_s,
        burst_window_s=burst_window_s,
        clock=clock,
    )

    pending: List[Dict[str, Any]] = []
    for idx, job in enumerate(jobs):
        jcopy = dict(job)
        jcopy["_safe_id"] = safe_job_id(jcopy, idx)
        jcopy["_attempt"] = 0
        jcopy["_ready_at"] = 0.0
        pending.append(jcopy)

    in_flight: Dict[asyncio.Task, Dict[str, Any]] = {}
    attempts_log: List[Dict[str, Any]] = []
    completed: Dict[str, Dict[str, Any]] = {}
    failed_final: Dict[str, Dict[str, Any]] = {}
    c_timeline: List[Dict[str, Any]] = [{"t_rel_s": 0.0, "cur_c": aimd.cur, "in_flight": 0, "pending": len(pending)}]

    def snap(note: str = "") -> None:
        c_timeline.append({
            "t_rel_s": round(clock() - t0, 3),
            "cur_c": aimd.cur,
            "in_flight": len(in_flight),
            "pending": len(pending),
            "done_ok": len(completed),
            "done_fail": len(failed_final),
            "note": note,
        })

    async def invoke_wrapped(job: Dict[str, Any], attempt_num: int) -> Dict[str, Any]:
        s_rel = round(clock() - t0, 4)
        s_mono = clock()
        s_ts = time.time()
        try:
            raw = await worker_fn(job, attempt_num)
        except Exception as exc:
            raw = {
                "ok": False,
                "output_path": "",
                "error_type": "OTHER",
                "error_msg": str(exc)[:500],
                "attempts": 1,
                "model_reported": "unknown",
            }
        e_mono = clock()
        err_msg = str(raw.get("error_msg", ""))[:500]
        ok = bool(raw.get("ok"))
        if ok:
            err_type, eta_s = "NONE", None
        else:
            err_type, eta_s = classify_error(err_msg, str(raw.get("error_type", "")), hard_quota_abort_s=hard_quota_abort_s)
            if err_type == "NONE":
                err_type = "OTHER"
        return {
            "safe_id": job["_safe_id"],
            "job_key": job.get("job_key", job["_safe_id"]),
            "attempt": attempt_num,
            "start_ts": round(s_ts, 4),
            "start_rel_s": s_rel,
            "end_ts": round(time.time(), 4),
            "end_rel_s": round(e_mono - t0, 4),
            "latency_s": round(e_mono - s_mono, 4),
            "ok": ok,
            "output_path": str(raw.get("output_path", "")),
            "staged_path": str(raw.get("staged_path", "")),
            "file_bytes": int(raw.get("file_bytes", 0) or 0),
            "error_type": err_type,
            "reset_eta_s": eta_s,
            "error_msg": err_msg,
            "model_reported": str(raw.get("model_reported", "unknown")),
        }

    def launch_ready() -> None:
        if aimd.circuit_open:
            return
        now = clock()
        i = 0
        while len(in_flight) < aimd.cur and i < len(pending):
            if pending[i]["_ready_at"] <= now:
                job = pending.pop(i)
                job["_attempt"] += 1
                t = asyncio.create_task(invoke_wrapped(job, job["_attempt"]))
                in_flight[t] = job
            else:
                i += 1

    while pending or in_flight:
        launch_ready()
        if not in_flight:
            if aimd.circuit_open:
                break
            # All pending items are in backoff wait — sleep until earliest ready_at
            next_t = min(j["_ready_at"] for j in pending)
            wait_s = max(0.01, next_t - clock())
            await sleep_fn(wait_s)
            continue

        # If some tasks wait in backoff while we still have spare slots, wake up at earliest ready_at too
        timeout = None
        if not aimd.circuit_open and len(in_flight) < aimd.cur and pending:
            soonest = min(j["_ready_at"] for j in pending)
            timeout = max(0.01, soonest - clock())

        done_tasks, _ = await asyncio.wait(
            list(in_flight.keys()),
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done_tasks:
            job = in_flight.pop(task)
            rec = task.result()
            attempts_log.append(rec)
            t_rel = clock() - t0

            if rec["ok"]:
                completed[job["_safe_id"]] = {"job": job, "result": rec}
                chg = aimd.on_success(t_rel)
                logger(
                    f"[OK] {rec['safe_id']} (a{rec['attempt']}) {rec['latency_s']:.2f}s | "
                    f"done={len(completed)}/{len(jobs)} in_flight={len(in_flight)} cur_c={aimd.cur}"
                    + (f" [AIMD {chg[0]}->{chg[1]}]" if chg else "")
                )
                if chg:
                    snap(f"AI {chg[0]}->{chg[1]}")
            else:
                err_type = rec["error_type"]
                chg = aimd.on_failure(err_type, t_rel, err_msg=rec["error_msg"], eta_s=rec["reset_eta_s"])
                retryable = err_type in ("503", "429_TRANSIENT", "TIMEOUT")
                if retryable and job["_attempt"] <= max_retries and not aimd.circuit_open:
                    backoff = base_backoff_s * (1.7 ** (job["_attempt"] - 1)) + random.uniform(*jitter_range_s)
                    job["_ready_at"] = clock() + backoff
                    pending.append(job)
                    logger(
                        f"[RETRY] {rec['safe_id']} {err_type} (a{rec['attempt']}/{max_retries+1}) "
                        f"backoff={backoff:.1f}s cur_c={aimd.cur}"
                        + (f" [AIMD {chg[0]}->{chg[1]}]" if chg else "")
                    )
                    if chg:
                        snap(f"MD {chg[0]}->{chg[1]}")
                else:
                    failed_final[job["_safe_id"]] = {"job": job, "result": rec}
                    logger(
                        f"[FAIL] {rec['safe_id']} {err_type} (a{rec['attempt']}) "
                        f"{'CIRCUIT_OPEN' if aimd.circuit_open else 'MAX_RETRIES'} | {rec['error_msg'][:90]}"
                    )
                    if chg:
                        snap(f"{'CIRCUIT_OPEN' if aimd.circuit_open else 'MD'} {chg[0]}->{chg[1]}")

        if aimd.circuit_open and not in_flight:
            break

    # Any still-pending jobs when circuit breaker tripped go into rework queue cleanly
    deferred_jobs = []
    for job in pending:
        deferred_jobs.append({k: v for k, v in job.items() if not k.startswith("_")})

    wall_s = round(clock() - t0, 4)
    ok_lats = sorted(v["result"]["latency_s"] for v in completed.values())
    all_lats = sorted(r["latency_s"] for r in attempts_log)
    slowest_ok = max(ok_lats) if ok_lats else 0.0
    slowest_any = max(all_lats) if all_lats else 0.0
    denom = slowest_ok if slowest_ok > 0 else slowest_any

    return {
        "total_jobs": len(jobs),
        "ok": len(completed),
        "failed": len(failed_final),
        "deferred_by_quota": len(deferred_jobs),
        "total_attempts": len(attempts_log),
        "retries_issued": max(0, len(attempts_log) - len(completed) - len(failed_final)),
        "circuit_open": aimd.circuit_open,
        "circuit_reason": aimd.circuit_reason,
        "reset_eta_s": aimd.reset_eta_s,
        "initial_concurrency": initial_c,
        "final_concurrency": aimd.cur,
        "min_concurrency": min_c,
        "max_concurrency": max_c,
        "wall_start_ts": round(wall_start, 4),
        "wall_end_ts": round(time.time(), 4),
        "wall_time_s": wall_s,
        "slowest_single_ok_s": round(slowest_ok, 4),
        "slowest_single_any_s": round(slowest_any, 4),
        "median_ok_s": round(ok_lats[len(ok_lats) // 2], 4) if ok_lats else 0.0,
        "wall_vs_slowest_ratio": round(wall_s / denom, 3) if denom > 0 else 0.0,
        "throughput_ok_img_per_min": round(len(completed) / (wall_s / 60.0), 3) if wall_s > 0 else 0.0,
        "aimd_events": aimd.events,
        "concurrency_timeline": c_timeline,
        "completed": {k: {"result": v["result"], "job": {kk: vv for kk, vv in v["job"].items() if not kk.startswith("_")}} for k, v in completed.items()},
        "failed_final": {k: {"result": v["result"], "job": {kk: vv for kk, vv in v["job"].items() if not kk.startswith("_")}} for k, v in failed_final.items()},
        "deferred_jobs": deferred_jobs,
        "attempts_log": attempts_log,
    }


def build_postprocess_batch_items(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for safe_id, entry in summary["completed"].items():
        job = entry["job"]
        res = entry["result"]
        raw_path = res.get("staged_path") or res.get("output_path")
        if not raw_path:
            continue
        item: Dict[str, Any] = {
            "tag_name": safe_id,
            "frame_idx": job.get("frame_idx"),
            "mode": job.get("mode", "blur" if str(job.get("tier", "tier1")).lower() == "tier1" else "anatomy"),
            "raw_path": raw_path,
            "target_path": job.get("target_path") or job.get("target"),
            "motion_mask_path": job.get("motion_mask_path") or job.get("motion_mask"),
        }
        if job.get("job_dir"):
            item["job_dir"] = job["job_dir"]
        if job.get("defect_boxes") is not None:
            item["defect_boxes"] = job["defect_boxes"]
        elif job.get("callout_boxes"):
            item["defect_boxes"] = [cb["box"] for cb in job["callout_boxes"] if "box" in cb]
        if job.get("roi_box") is not None:
            item["roi_box"] = job["roi_box"]
        if job.get("protect_boxes") is not None:
            item["protect_boxes"] = job["protect_boxes"]
        items.append(item)
    return items


def _load_jobs_from_args(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    if cfg.get("rework_from"):
        rf = json.loads(Path(cfg["rework_from"]).read_text(encoding="utf-8"))
        if isinstance(rf, dict) and "jobs" in rf:
            jobs = list(rf["jobs"])
        elif isinstance(rf, dict) and ("failed_final" in rf or "deferred_jobs" in rf):
            jobs = [v["job"] for v in rf.get("failed_final", {}).values()] + list(rf.get("deferred_jobs", []))
        else:
            jobs = list(rf)
    elif cfg.get("jobs_manifest"):
        m = json.loads(Path(cfg["jobs_manifest"]).read_text(encoding="utf-8"))
        jobs = list(m["jobs"] if isinstance(m, dict) else m)
    else:
        jobs = list(cfg.get("jobs", []))

    only_keys = set(cfg.get("rework_job_keys") or [])
    if only_keys:
        jobs = [j for j in jobs if j.get("job_key") in only_keys or j.get("case_id") in only_keys or j.get("tag_name") in only_keys]
    return jobs


async def workflow_main(cfg: Dict[str, Any], agent_fn: Any, log_fn: Any, phase_fn: Any) -> Dict[str, Any]:
    """Complete Phase A1 (sliding-window image-gen) -> Phase A2 (parallel postprocess) entrypoint."""
    jobs = _load_jobs_from_args(cfg)
    if not jobs:
        raise ValueError("No jobs loaded. Supply `jobs_manifest`, `jobs`, or `rework_from` in Args.")

    out_dir = Path(cfg["out_dir"]).resolve()
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    initial_c = int(cfg.get("initial_concurrency", DEFAULT_INITIAL_CONCURRENCY))
    min_c = int(cfg.get("min_concurrency", DEFAULT_MIN_CONCURRENCY))
    max_c = int(cfg.get("max_concurrency", DEFAULT_MAX_CONCURRENCY))
    max_retries = int(cfg.get("max_retries", DEFAULT_MAX_RETRIES))
    base_backoff_s = float(cfg.get("base_backoff_s", DEFAULT_BASE_BACKOFF_S))
    hard_quota_abort_s = int(cfg.get("hard_quota_abort_s", DEFAULT_HARD_QUOTA_ABORT_S))
    wrapper_model = cfg.get("wrapper_model") or None

    phase_fn(f"Phase A1: Sliding Window Gen ({len(jobs)} jobs, C0={initial_c}, AIMD [{min_c},{max_c}])")
    log_fn(f"Loaded {len(jobs)} job(s) -> staging raw images under {raw_dir}")

    async def _ig_worker(job: Dict[str, Any], attempt_num: int) -> Dict[str, Any]:
        prompt = build_prompt_for_job(job)
        route = str(job.get("route", "GEN"))
        kw: Dict[str, Any] = {
            "schema": RESULT_SCHEMA,
            "role": f"IG {job['_safe_id']} a{attempt_num} {route}",
            "type_name": "image-generator",
            "workspace": "inherit",
        }
        if wrapper_model:
            kw["model"] = wrapper_model
        res = await agent_fn(prompt, **kw)
        out_p = str(res.get("output_path", "")).strip()
        if res.get("ok") and out_p:
            staged_ok, staged_path, sz = stage_output_image(out_p, raw_dir, job["_safe_id"])
            if staged_ok:
                return {**res, "ok": True, "staged_path": staged_path, "file_bytes": sz}
            return {
                **res,
                "ok": False,
                "error_type": "OTHER",
                "error_msg": f"Output missing or too small ({sz}B): {out_p}",
            }
        return res

    summary = await run_sliding_window_pool(
        jobs=jobs,
        worker_fn=_ig_worker,
        initial_c=initial_c,
        min_c=min_c,
        max_c=max_c,
        max_retries=max_retries,
        base_backoff_s=base_backoff_s,
        hard_quota_abort_s=hard_quota_abort_s,
        logger=log_fn,
    )

    telem_path = out_dir / "raw_generation_telemetry.json"
    telem_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save rework queue (failed + quota-deferred) for clean Phase C resume
    rework_jobs = [v["job"] for v in summary["failed_final"].values()] + list(summary["deferred_jobs"])
    partial_queue = bool(rework_jobs)
    fallback_policy_warning = (
        "PARTIAL QUEUE: Do NOT splice missing frames via unbounded neighbor/shot fallback; "
        "either complete rework_queue first or enforce max_fallback_dist=2, max_hold=3 with orig_fallback."
        if partial_queue
        else ""
    )
    rework_path = out_dir / "rework_queue.json"
    rework_path.write_text(
        json.dumps(
            {
                "circuit_open": summary["circuit_open"],
                "reset_eta_s": summary["reset_eta_s"],
                "partial_queue": partial_queue,
                "fallback_policy_warning": fallback_policy_warning,
                "num_rework": len(rework_jobs),
                "jobs": rework_jobs,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if partial_queue:
        log_fn(f"[WARN] {fallback_policy_warning} ({len(rework_jobs)} job(s) remaining)")

    # Save Phase A2 batch manifest
    pp_items = build_postprocess_batch_items(summary)
    pp_batch_path = out_dir / "postprocess_batch.json"
    pp_batch_path.write_text(json.dumps({"items": pp_items}, indent=2, ensure_ascii=False), encoding="utf-8")

    pp_result = None
    if cfg.get("run_postprocess", True) and pp_items:
        phase_fn(f"Phase A2: Multi-Core Postprocess ({len(pp_items)} frames)")
        py_bin = str(cfg.get("postprocess_python") or sys.executable or shutil.which("python3") or "python3")
        if not Path(py_bin).is_file():
            py_bin = shutil.which("python3") or "python3"
        pipe_py = str(
            cfg.get("pipeline_script")
            or (Path(__file__).resolve().parent / "two_tier_pipeline.py")
        )
        run_dir = str(cfg.get("run_dir") or str(out_dir))
        workers = int(cfg.get("postprocess_workers", 0))
        cmd = [py_bin, pipe_py, "postprocess", "--run-dir", run_dir, "--batch", str(pp_batch_path), "--workers", str(workers)]
        if cfg.get("postprocess_force", False):
            cmd.append("--force")
        t_pp = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        pp_wall = round(time.monotonic() - t_pp, 3)
        pp_result = {
            "returncode": proc.returncode,
            "wall_time_s": pp_wall,
            "qa_board": str(Path(run_dir) / "postprocess" / "postprocess_qa_2x_board.jpg"),
            "stdout_tail": proc.stdout[-1200:],
            "stderr_tail": proc.stderr[-800:],
        }
        log_fn(f"Postprocess finished rc={proc.returncode} in {pp_wall:.2f}s -> {pp_result['qa_board']}")

    final_report = {
        "ok": summary["ok"],
        "failed": summary["failed"],
        "deferred_by_quota": summary["deferred_by_quota"],
        "total_jobs": summary["total_jobs"],
        "wall_time_s": summary["wall_time_s"],
        "slowest_single_ok_s": summary["slowest_single_ok_s"],
        "wall_vs_slowest_ratio": summary["wall_vs_slowest_ratio"],
        "throughput_ok_img_per_min": summary["throughput_ok_img_per_min"],
        "circuit_open": summary["circuit_open"],
        "reset_eta_s": summary["reset_eta_s"],
        "partial_queue": partial_queue,
        "fallback_policy_warning": fallback_policy_warning,
        "telemetry_json": str(telem_path),
        "postprocess_batch_json": str(pp_batch_path),
        "rework_queue_json": str(rework_path),
        "postprocess": pp_result,
    }
    print(json.dumps(final_report, indent=2, ensure_ascii=False))
    return final_report


# ---------------------------------------------------------------------------
# run_workflow Entrypoint (top-level await supported inside `run_workflow`)
# ---------------------------------------------------------------------------
if "agent" in globals() and "args" in globals():
    await workflow_main(dict(args), agent, log, phase)
