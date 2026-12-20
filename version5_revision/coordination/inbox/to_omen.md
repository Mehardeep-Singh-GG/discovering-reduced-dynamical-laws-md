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
