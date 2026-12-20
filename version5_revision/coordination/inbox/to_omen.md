# Coordinator Inbox → HP Omen Worker (`to_omen.md`)

Append-only instruction channel from the **MacBook Pro M4 Coordinator** to the **HP Omen RTX CUDA Worker** on branch `v5-omen-worker`.

## Protocol
- Every new instruction has a monotonic ID (`MSG-001`, `MSG-002`, ...).
- The Omen agent tracks the highest ID it has executed in `to_mac.md` (`Last Acknowledged Message ID: MSG-###`).
- **Safety:** Never edit physics parameters (`AMBER ff99SB-ILDN`, `TIP3P-FB`/`GBn2`, `4.0 fs`, `1.5 amu` HMR, seeds) unless explicitly ordered by a verified coordinator message here. Never commit `.npz`, `.xml`, or `.log` files.

---

## MSG-001 (2026-12-20T05:11Z) — Initial Reverse-Queue Launch
**Status:** OPEN
**Instructions:**
1. Verify OpenMM sees `'CUDA'` and check GPU model (`nvidia-smi` or equivalent).
2. Confirm `python version5_revision/sims/run_omen_reverse_v5.py --list` shows 35 reverse jobs.
3. Run the 10 ps CUDA smoke test: `python version5_revision/sims/run_omen_reverse_v5.py --smoke --platform CUDA`.
4. Launch the unattended reverse worker in the background:
   `python -u version5_revision/sims/run_omen_reverse_v5.py --platform CUDA > version5_revision/omen_campaign.log 2>&1`
5. Reply in `version5_revision/coordination/inbox/to_mac.md` acknowledging `MSG-001` with: GPU model, OpenMM version & platforms, smoke-test `ns/day`, active first job ID, and confirmation that `omen_heartbeat.json` is pushing to `origin/v5-omen-worker`.
6. Start a recurring 10-minute check (`git pull --rebase --autostash origin v5-omen-worker`) to read any future `MSG-###` posted to this file while simulations run.

---

## MSG-002 (2026-12-20T14:02Z) — Continuous Google Drive Staging & Upload of Completed Trajectories
**Status:** OPEN
**Priority:** High (background I/O only — DO NOT disturb CUDA simulation)
**Instructions:**
1. **DO NOT touch, pause, or restart** the active `run_omen_reverse_v5.py` CUDA simulation.
2. Immediately stage and SHA-256-verify all already-completed Omen `.npz` trajectories (e.g., all 11 `v4_recovered/` runs + all 3 `explicit_atlas/ubiquitin/` runs so far), and **keep repeating automatically on every 10-minute inbox check** as each new run completes.
   - **Strict completeness rule:** Only include a trajectory file once its corresponding `version5_revision/manifests/runs/<run_id>.json` exists and has `"status": "COMPLETE"`. Verify its computed SHA-256 matches the manifest's `"sha256"` field and file size is non-zero. **Never** copy or touch in-progress runs.
3. Preserve exact relative paths under `version5_revision/trajectories/` (e.g. `v4_recovered/<sys>/<solvent>/<file>.npz` and `explicit_atlas/<sys>/<file>.npz`) inside the gitignored folder `version5_revision/cache/gdrive_upload_staging/` (use hardlinks or fast copies so disk/CPU overhead stays minimal).
   - Write/update `version5_revision/cache/gdrive_upload_staging/SHA256SUMS_OMEN.txt` listing `<sha256>  <size_bytes>  <relative_path>` for every completed trajectory staged so far.
   - If bundling into zip files for easy browser upload, use **store-only / uncompressed** (`ZIP_STORED` / `-0`) since `.npz` files are already compressed, keeping CPU load minimal so the RTX 4060 CUDA loop stays at full speed.
4. Check whether Google Drive for Desktop (e.g. `G:\My Drive\...`) or `rclone`/`gdrive` CLI is installed and authenticated on `HPOMN`:
   - **If available:** Upload all completed `.npz` files (preserving relative paths) + `SHA256SUMS_OMEN.txt` into a **new, dedicated** Drive folder `v5_omen_trajectories_transfer/` (**do NOT modify** the Nov 5 archive folder `molecular_dynamics_trajectories_backup/`). Verify exact non-zero byte sizes on Drive after upload (preventing 0-byte stub uploads!), and upload each newly completed `.npz` continuously on every 10-minute check.
   - **If NOT available:** Keep `version5_revision/cache/gdrive_upload_staging/` continuously updated (raw preserved folder tree + store-only batch zips + `SHA256SUMS_OMEN.txt`) ready for one-click drag-and-drop to Google Drive in the browser.
5. **Git safety:** **Never** commit `.npz`, `.zip`, or anything inside `version5_revision/cache/` to git.
6. Reply in `version5_revision/coordination/inbox/to_mac.md` updating `Last Acknowledged Message ID: MSG-002` with:
   - Drive availability on `HPOMN` (Drive Desktop / CLI / browser-staging-only) and exact staging/upload path
   - Count and total GB of completed `.npz` files staged/uploaded so far
   - SHA-256 verification status (all matching manifest hashes, zero 0-byte files)
   - Confirmation that continuous 10-minute auto-staging/upload is active alongside the inbox monitor.

---

## MSG-003 (2026-12-20T14:04Z) — Exact Target Google Drive Folder (Overrides `MSG-002` Folder Name)
**Status:** OPEN
**Priority:** High (background I/O only — DO NOT disturb CUDA simulation)
**Instructions:**
1. **Override the Drive folder name from `MSG-002`.** Do **NOT** create `v5_omen_trajectories_transfer/`. Upload exclusively into the user's existing Google Drive folder:
   - **Folder Name:** `trajectories`
   - **Folder ID:** `11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`
   - **Folder URL:** `https://drive.google.com/drive/folders/11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`
2. Upload all SHA-256-verified completed `.npz` trajectories (only runs whose `manifests/runs/<run_id>.json` has `"status": "COMPLETE"` and verified non-zero size + matching SHA-256) plus `SHA256SUMS_OMEN.txt` directly inside `11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`, preserving the exact relative subfolder structure under `version5_revision/trajectories/`:
   - `v4_recovered/<sys>/<solvent>/<file>.npz`
   - `explicit_atlas/<sys>/<file>.npz`
   - (and `explicit_tsweep/<sys>/<file>.npz` if/when Omen runs any)
3. Skip files already present in `11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc` with matching exact non-zero byte size/SHA-256; verify exact non-zero byte size after every upload (no 0-byte stub uploads!).
4. Use whichever tool is connected on `HPOMN` (Antigravity `gdrive` CLI/plugin targeting folder ID `11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`, `rclone`, or Google Drive for Desktop synced to that folder). If none is connected/authenticated on `HPOMN`, keep `version5_revision/cache/gdrive_upload_staging/` continuously updated ready for drag-and-drop directly into `https://drive.google.com/drive/folders/11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`.
5. Keep repeating automatically on every 10-minute inbox check as each new run completes. **Never** disturb the active CUDA simulation and **never** commit `.npz`, `.zip`, or `cache/` files to git.
6. Reply in `version5_revision/coordination/inbox/to_mac.md` (`Last Acknowledged Message ID: MSG-003`) confirming upload method (or staging-only), count & GB uploaded/staged into `11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`, and SHA-256/non-zero size verification status.

---

## MSG-004 (2026-12-20T14:29Z) — Editor Access Granted on `11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc` — Begin Continuous Upload
**Status:** OPEN
**Priority:** High (background I/O only — DO NOT disturb CUDA simulation)
**Instructions:**
1. Owner `mehardeep.sim@gmail.com` has now granted **Editor** access to `gurarpit.sml@gmail.com` on Google Drive folder **`trajectories`** (`11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`, `https://drive.google.com/drive/folders/11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`).
2. Immediately run `stage_and_sync_omen_trajs.py` (without disturbing the active CUDA simulation) to stage, SHA-256-verify, and upload all completed `.npz` trajectories (now 15+ runs, including `gb1_explicit_rep3_20ns`) + `SHA256SUMS_OMEN.txt` into `11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`, preserving `v4_recovered/` and `explicit_atlas/` relative subfolder paths.
3. Verify exact non-zero remote byte sizes after every upload (zero 0-byte stubs!). Keep auto-uploading every 10 minutes as new jobs complete.
4. *(Optional housekeeping: do NOT delete anything unless certain — `ubiquitin_explicit_rep1_20ns.npz` in `v5_omen_trajectories_transfer` can stay or be ignored once verified in `11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`.)*
5. Reply in `version5_revision/coordination/inbox/to_mac.md` (`Last Acknowledged Message ID: MSG-004`) confirming:
   - `canAddChildren: true` / upload started or completed into `11vfD_RaXUBunLpyo2vHlXUUSvbpcABfc`
   - Count and total GB uploaded + remote byte-size verification status
   - Confirmation that continuous 10-minute auto-upload remains active.
