#!/usr/bin/env python3
"""
version5_revision/sims/sync_mac_manifests_to_git.py
===================================================
Lightweight Mac-side coordination publisher. Reads Mac's live
`version5_revision/tierA_campaign.log`, updates `coordination/mac_heartbeat.json`
and `coordination/claims/<active_run_id>.json`, and pushes Mac's completed
`manifests/runs/*.json` + `coordination/` to `origin/v5-omen-worker` without
interrupting the running Tier A OpenMM process (`run_tierA_v5.py`).
"""
import os
import re
import json
import time
import socket
import argparse
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V5_DIR = os.path.join(ROOT, 'version5_revision')
LOG_PATH = os.path.join(V5_DIR, 'tierA_campaign.log')
MAN_DIR = os.path.join(V5_DIR, 'manifests', 'runs')
COORD_DIR = os.path.join(V5_DIR, 'coordination')
CLAIMS_DIR = os.path.join(COORD_DIR, 'claims')
os.makedirs(CLAIMS_DIR, exist_ok=True)

GIT_BRANCH = 'v5-omen-worker'


def parse_mac_log():
    if not os.path.exists(LOG_PATH):
        return dict(active_run_id=None, progress_pct=0.0, ns_per_day=0.0, done_ids=[])
    txt = open(LOG_PATH).read()
    starts = re.findall(r'>>> Job \d+/\d+ \(([^)]+)\): (\S+)', txt)
    dones = re.findall(r'=== DONE (\S+) \|', txt)
    active_batch, active_id = (starts[-1][0], starts[-1][1]) if starts else (None, None)
    if active_id in dones:
        pct, rate = 100.0, 0.0
    else:
        prog = re.findall(rf'\[{re.escape(active_id or "")}\] \d+/\d+ \((\d+)%\) \| [\d.]+s \| ([\d.]+) ns/day', txt)
        pct = float(prog[-1][0]) if prog else 0.0
        rate = float(prog[-1][1]) if prog else 0.0
    return dict(active_batch=active_batch, active_run_id=active_id, progress_pct=pct, ns_per_day=rate, done_ids=dones)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-push', action='store_true')
    args = ap.parse_args()

    info = parse_mac_log()
    hb = dict(
        worker='macbook_m4',
        hostname=socket.gethostname(),
        status='RUNNING' if info['active_run_id'] not in info['done_ids'] else 'IDLE',
        active_batch=info['active_batch'],
        active_run_id=info['active_run_id'],
        progress_pct=info['progress_pct'],
        ns_per_day=info['ns_per_day'],
        jobs_done_in_log=len(info['done_ids']),
        done_run_ids=info['done_ids'],
        updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    )
    with open(os.path.join(COORD_DIR, 'mac_heartbeat.json'), 'w') as f:
        json.dump(hb, f, indent=2)

    # Write claims for Mac's completed + currently active jobs so Omen skips them
    claim_ids = list(info['done_ids'])
    if info['active_run_id'] and info['active_run_id'] not in claim_ids:
        claim_ids.append(info['active_run_id'])
    for rid in claim_ids:
        cp = os.path.join(CLAIMS_DIR, f'{rid}.json')
        if not os.path.exists(cp):
            with open(cp, 'w') as f:
                json.dump(dict(
                    run_id=rid, worker='macbook_m4',
                    hostname=socket.gethostname(),
                    claimed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                ), f, indent=2)

    print(f"[mac sync] active={info['active_run_id']} ({info['progress_pct']:.0f}%, {info['ns_per_day']:.1f} ns/day) | done={len(info['done_ids'])}")
    if args.no_push:
        return

    subprocess.run(['git', 'pull', '--rebase', '--autostash', 'origin', GIT_BRANCH], cwd=ROOT)
    subprocess.run(['git', 'add', 'version5_revision/coordination', 'version5_revision/manifests/runs'], cwd=ROOT)
    st = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=ROOT)
    if st.returncode != 0:
        msg = f"mac sync: {info['active_run_id']} {info['progress_pct']:.0f}% ({len(info['done_ids'])} done)"
        subprocess.check_call(['git', 'commit', '-m', msg], cwd=ROOT)
        subprocess.check_call(['git', 'push', 'origin', GIT_BRANCH], cwd=ROOT)
        print(f"[mac sync] pushed: {msg}")
    else:
        print("[mac sync] no new manifest/heartbeat changes to push.")


if __name__ == '__main__':
    main()
