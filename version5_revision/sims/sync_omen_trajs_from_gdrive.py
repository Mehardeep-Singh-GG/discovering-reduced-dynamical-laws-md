#!/usr/bin/env python3
"""Safely and sequentially download & SHA-256-verify HP Omen trajectories from Google Drive.

STRICT SAFETY GUARANTEES:
- Strictly READ-ONLY on Google Drive: ONLY invokes `gdrive readonly ls` and
  `gdrive readonly download`. Never deletes, moves, renames, or modifies anything on Drive.
- Zero overload: single-threaded sequential downloads, polite inter-call sleep (1.5 s),
  exponential backoff on 403 RATE_LIMIT_EXCEEDED / transient errors, single-instance PID lock.
- Atomic SHA-256 verification: downloads to `<target>.part`, verifies exact SHA-256 against
  `manifests/runs/<run_id>.json`, and only then atomically replaces `<target>`. Removes
  `.part` immediately on mismatch or failure so corrupted files never land in `trajectories/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WORKSPACE = Path("/Users/mac/molecular dynamics")
MANIFESTS_DIR = WORKSPACE / "version5_revision" / "manifests" / "runs"
CACHE_DIR = WORKSPACE / "version5_revision" / "cache"
LOCK_FILE = CACHE_DIR / "gdrive_pull.lock"
VERIFIED_CACHE_FILE = CACHE_DIR / "gdrive_pull_verified.json"
STATUS_FILE = CACHE_DIR / "gdrive_pull_status.json"

DRIVE_ROOT_FOLDER_ID = "11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc"
FOLDER_MIME = "application/vnd.google-apps.folder"
API_PAUSE_S = 1.5
BACKOFF_SCHEDULE_S = (8, 16, 30, 45, 60, 60)
TRAJ_PREFIX = "version5_revision/trajectories/"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc_now()}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_omen_manifests() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not MANIFESTS_DIR.exists():
        return records
    for p in sorted(MANIFESTS_DIR.glob("*.json")):
        if p.name.startswith("smoke_"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            log(f"WARN: failed to parse manifest {p.name}: {exc}")
            continue
        if data.get("worker") != "hp_omen" or data.get("status") != "COMPLETE":
            continue
        traj_rel = str(data.get("trajectory_file", "")).replace("\\", "/").lstrip("/")
        expected_sha = str(data.get("sha256", "")).strip().lower()
        if not traj_rel or not expected_sha:
            log(f"WARN: manifest {p.name} missing trajectory_file or sha256")
            continue
        if traj_rel.startswith(TRAJ_PREFIX):
            drive_rel = traj_rel[len(TRAJ_PREFIX):]
        else:
            drive_rel = traj_rel
        records.append(
            {
                "run_id": data.get("run_id", p.stem),
                "traj_rel": traj_rel,
                "drive_rel": drive_rel,
                "target": WORKSPACE / traj_rel,
                "sha256": expected_sha,
            }
        )
    return records


def is_local_verified(rec: dict[str, Any], vcache: dict[str, Any]) -> tuple[bool, int]:
    target: Path = rec["target"]
    if not target.exists():
        return False, 0
    st = target.stat()
    if st.st_size <= 0:
        return False, 0
    key = rec["traj_rel"]
    cached = vcache.get(key)
    if (
        isinstance(cached, dict)
        and cached.get("size") == st.st_size
        and cached.get("mtime_ns") == st.st_mtime_ns
        and cached.get("sha256") == rec["sha256"]
    ):
        return True, st.st_size
    log(f"VERIFY existing local file: {rec['traj_rel']} ({st.st_size:,} B)")
    actual = sha256_file(target)
    if actual == rec["sha256"]:
        vcache[key] = {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": actual,
            "verified_utc": utc_now(),
        }
        save_json_atomic(VERIFIED_CACHE_FILE, vcache)
        return True, st.st_size
    log(f"WARN: local file SHA mismatch for {rec['traj_rel']}: got {actual[:12]} expected {rec['sha256'][:12]}")
    return False, 0


def parse_gdrive_ls_output(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if not text:
        return []
    data = json.loads(text)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("files", "items", "entries", "data"):
            val = data.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
    raise ValueError(f"Unexpected gdrive ls JSON structure: {type(data).__name__}")


def run_gdrive_with_backoff(args: list[str], desc: str) -> subprocess.CompletedProcess[str]:
    cmd = ["gdrive", "readonly", *args]
    last_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(len(BACKOFF_SCHEDULE_S) + 1):
        time.sleep(API_PAUSE_S)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        last_proc = proc
        if proc.returncode == 0:
            return proc
        combined = f"{proc.stdout}\n{proc.stderr}"
        is_rate_or_transient = any(
            tok in combined
            for tok in (
                "RATE_LIMIT_EXCEEDED",
                "rateLimitExceeded",
                "403",
                "429",
                "500",
                "502",
                "503",
                "504",
                "timeout",
                "EOF",
                "connection reset",
            )
        )
        if attempt < len(BACKOFF_SCHEDULE_S) and is_rate_or_transient:
            wait_s = BACKOFF_SCHEDULE_S[attempt]
            log(f"BACKOFF {wait_s}s after attempt {attempt + 1} failed ({desc}): {combined.strip().splitlines()[0] if combined.strip() else proc.returncode}")
            time.sleep(wait_s)
            continue
        break
    assert last_proc is not None
    raise RuntimeError(
        f"gdrive failed ({desc}, rc={last_proc.returncode}): "
        f"{(last_proc.stderr or last_proc.stdout).strip()[:400]}"
    )


def gdrive_ls_folder(folder_id: str, rel_label: str) -> list[dict[str, Any]]:
    proc = run_gdrive_with_backoff(["ls", folder_id, "--max", "0", "--json"], f"ls {rel_label}")
    return parse_gdrive_ls_output(proc.stdout)


def walk_drive_files(root_id: str) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    queue: list[tuple[str, str]] = [(root_id, "")]
    while queue:
        fid, prefix = queue.pop(0)
        entries = gdrive_ls_folder(fid, prefix or "<root>")
        for item in entries:
            name = str(item.get("name", "")).strip()
            item_id = str(item.get("id", "")).strip()
            mime = str(item.get("mimeType", "")).strip()
            if not name or not item_id:
                continue
            rel = f"{prefix}/{name}" if prefix else name
            if mime == FOLDER_MIME:
                queue.append((item_id, rel))
            else:
                size_raw = item.get("size")
                try:
                    size = int(size_raw) if size_raw is not None else -1
                except (TypeError, ValueError):
                    size = -1
                # If duplicate names exist, prefer the largest non-zero entry
                prev = found.get(rel)
                if prev is None or size > prev["size"]:
                    found[rel] = {"id": item_id, "size": size, "name": name}
    return found


def write_status(
    total: int,
    verified_files: list[str],
    pending_files: list[str],
    downloaded_bytes: int,
    last_error: str | None,
    state: str,
) -> None:
    save_json_atomic(
        STATUS_FILE,
        {
            "state": state,
            "drive_root_folder_id": DRIVE_ROOT_FOLDER_ID,
            "read_only": True,
            "verified_count": len(verified_files),
            "total_omen_manifests": total,
            "downloaded_bytes": downloaded_bytes,
            "downloaded_gb": round(downloaded_bytes / (1024 ** 3), 4),
            "verified_files": verified_files,
            "pending_files": pending_files,
            "last_error": last_error,
            "updated_utc": utc_now(),
        },
    )


def run_pass(vcache: dict[str, Any]) -> None:
    manifests = load_omen_manifests()
    verified_files: list[str] = []
    missing_recs: list[dict[str, Any]] = []
    downloaded_bytes = 0

    for rec in manifests:
        ok, sz = is_local_verified(rec, vcache)
        if ok:
            verified_files.append(rec["drive_rel"])
            downloaded_bytes += sz
        else:
            missing_recs.append(rec)

    pending_labels = [r["drive_rel"] for r in missing_recs]
    log(
        f"PASS start: {len(verified_files)}/{len(manifests)} verified locally "
        f"({downloaded_bytes / (1024 ** 3):.3f} GiB), {len(missing_recs)} missing"
    )
    write_status(len(manifests), verified_files, pending_labels, downloaded_bytes, None, "SCANNING")

    if not missing_recs:
        log("All currently known Omen manifests are locally verified.")
        write_status(len(manifests), verified_files, [], downloaded_bytes, None, "IDLE_UP_TO_DATE")
        return

    try:
        drive_map = walk_drive_files(DRIVE_ROOT_FOLDER_ID)
    except Exception as exc:
        err = str(exc)
        log(f"ERROR scanning Drive folder: {err}")
        write_status(len(manifests), verified_files, pending_labels, downloaded_bytes, err, "ERROR_RETRY_LATER")
        return

    log(f"Drive scan complete: {len(drive_map)} remote files visible in {DRIVE_ROOT_FOLDER_ID}")
    last_error: str | None = None
    remaining_pending: list[str] = []

    for rec in missing_recs:
        drel = rec["drive_rel"]
        remote = drive_map.get(drel)
        if remote is None:
            remaining_pending.append(drel)
            continue
        if remote["size"] == 0:
            log(f"SKIP 0-byte remote file (still uploading/incomplete?): {drel}")
            remaining_pending.append(drel)
            continue

        target: Path = rec["target"]
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        if part.exists():
            part.unlink()

        log(f"DOWNLOAD start: {drel} (id={remote['id']}, remote_size={remote['size']})")
        write_status(
            len(manifests),
            verified_files,
            [drel] + [r for r in remaining_pending],
            downloaded_bytes,
            last_error,
            f"DOWNLOADING:{rec['run_id']}",
        )
        try:
            run_gdrive_with_backoff(
                ["download", remote["id"], "--out", str(part)],
                f"download {drel}",
            )
            if not part.exists() or part.stat().st_size <= 0:
                raise RuntimeError("Downloaded .part file missing or 0 bytes")
            if remote["size"] > 0 and part.stat().st_size != remote["size"]:
                raise RuntimeError(
                    f"Size mismatch: local={part.stat().st_size} remote={remote['size']}"
                )
            actual_sha = sha256_file(part)
            if actual_sha != rec["sha256"]:
                raise RuntimeError(
                    f"SHA-256 mismatch: got={actual_sha} expected={rec['sha256']}"
                )
            os.replace(part, target)
            st = target.stat()
            vcache[rec["traj_rel"]] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": actual_sha,
                "verified_utc": utc_now(),
                "drive_file_id": remote["id"],
            }
            save_json_atomic(VERIFIED_CACHE_FILE, vcache)
            verified_files.append(drel)
            downloaded_bytes += st.st_size
            log(f"VERIFIED OK: {drel} ({st.st_size:,} B, sha256={actual_sha[:12]}...)")
        except Exception as exc:
            last_error = f"{drel}: {exc}"
            log(f"ERROR downloading/verifying {drel}: {exc}")
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
            remaining_pending.append(drel)

        write_status(
            len(manifests),
            verified_files,
            remaining_pending,
            downloaded_bytes,
            last_error,
            "RUNNING",
        )

    final_state = "IDLE_UP_TO_DATE" if not remaining_pending else "WAITING_FOR_UPLOADS"
    write_status(len(manifests), verified_files, remaining_pending, downloaded_bytes, last_error, final_state)
    log(
        f"PASS complete: {len(verified_files)}/{len(manifests)} verified "
        f"({downloaded_bytes / (1024 ** 3):.3f} GiB), {len(remaining_pending)} pending"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe read-only Google Drive downloader for HP Omen trajectories.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--once", action="store_true", help="Run a single sync pass and exit.")
    group.add_argument("--loop", action="store_true", help="Run continuously in a low-priority loop.")
    parser.add_argument("--interval", type=int, default=600, help="Seconds between passes in --loop mode (default: 600).")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lock_fh = LOCK_FILE.open("w")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("Another instance of sync_omen_trajs_from_gdrive.py is already running; exiting cleanly.")
        return 0
    lock_fh.write(f"{os.getpid()}\n")
    lock_fh.flush()

    log(f"START sync_omen_trajs_from_gdrive.py pid={os.getpid()} mode={'once' if args.once else f'loop({args.interval}s)'}")
    vcache = load_json(VERIFIED_CACHE_FILE, {})
    try:
        while True:
            run_pass(vcache)
            if args.once:
                break
            log(f"Sleeping {args.interval}s before next pass...")
            time.sleep(args.interval)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
