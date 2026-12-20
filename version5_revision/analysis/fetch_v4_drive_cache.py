#!/usr/bin/env python3
"""
Fetches the 7 intact large archived V4 .npz files from Google Drive backup root
`147mTkz06Q1xAEJZCsYYeMEgHlNusZrpF` into `version5_revision/cache/v4_tmp/`,
skipping the 11 files whose Nov 5 Drive uploads are 0-byte stubs (`size=None`)
and recording the full integrity audit in
`version5_revision/results/drive_archive_integrity_audit.json`.

Every downloaded file is verified by EXACT byte size AND SHA-256 against
`m30_verification_report.json`.
"""
import os
import json
import subprocess
import time
import hashlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CACHE = os.path.join(ROOT, 'version5_revision', 'cache', 'v4_tmp')
RES_DIR = os.path.join(ROOT, 'version5_revision', 'results')
os.makedirs(CACHE, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# Verified intact non-zero application/x-zip entries from Drive audit:
INTACT_FILES = [
    ('bpti', 'implicit_gbn2', 'bpti_rep2_chunk000.npz', '14qXw-RyVgveUVl8CmW1Pktgc_UnKg_MJ', 160831351),
    ('bpti', 'implicit_gbn2', 'bpti_rep3_chunk000.npz', '1GDt86JGqKUmo-eAx1-AoEIqoh5abd05C', 160927046),
    ('barnase', 'implicit_gbn2', 'barnase_rep2_chunk000.npz', '1cIGZIAuDUZ6kr2lKlZ4myOWE94R72Q03', 291093135),
    ('lysozyme', 'explicit_pme', 'lysozyme_rep2_chunk000.npz', '1lUTcvmdzJS2WoiHsSF6T5Mfq1QkJJhZm', 135941143),
    ('lysozyme', 'explicit_pme', 'lysozyme_rep3_chunk000.npz', '1qVo0QbznxuipH3_9MiupuRbG6WJilVVr', 136295677),
    ('dhfr', 'explicit_pme', 'dhfr_rep1_chunk000.npz', '1i2iaZN7Jxq3dSMHDL1hOi6jVUT21e1Aj', 169426936),
    ('mbp', 'explicit_pme', 'mbp_rep1_chunk000.npz', '1KsMOhPQLrh-VYk0phK0iaYIHIFhnP7Ax', 381678919),
]

# Confirmed 0-byte incomplete Nov 5 uploads (size=None, mime=application/octet-stream):
INCOMPLETE_STUBS = [
    ('bpti', 'implicit_gbn2', 'bpti_rep1_chunk000.npz', '1m2s2sy4ACulTbmJvC659-KTSRD6lRfWA'),
    ('barnase', 'implicit_gbn2', 'barnase_rep1_chunk000.npz', '1IuGdTlMy3DpRbK2FLFjflD_u6j4y8LOL'),
    ('barnase', 'implicit_gbn2', 'barnase_rep3_chunk000.npz', '1R0aQMsKFh8i3XybgOJ0W11Je2sOnQvl0'),
    ('lysozyme', 'explicit_pme', 'lysozyme_rep1_chunk000.npz', '1ze7PwO6xEDlXAw3FclSXLZINn5yllss_'),
    ('dhfr', 'explicit_pme', 'dhfr_rep2_chunk000.npz', '1Ad3XPkvgdJ9SxCPbjfSf_a2uRNixxmty'),
    ('dhfr', 'explicit_pme', 'dhfr_rep3_chunk000.npz', '1Hd-yXvYW24lec3Q1YlQog3wmMCr-I1Wq'),
    ('adk', 'explicit_pme', 'adk_rep1_chunk000.npz', '1boJ6QzC0jYWPkCASfv1AhzUXP31PTRqj'),
    ('adk', 'explicit_pme', 'adk_rep2_chunk000.npz', '1zRaEk5uxiBsLwdpm4xHqy4qz9SRH4xds'),
    ('adk', 'explicit_pme', 'adk_rep3_chunk000.npz', '1BI3R3iWmq8lRQJbtxqxPsX-Cern2MWOW'),
    ('mbp', 'explicit_pme', 'mbp_rep2_chunk000.npz', '1AKUSKAtX0bQlIAsSR1CHA1yOOymQeWgZ'),
    ('mbp', 'explicit_pme', 'mbp_rep3_chunk000.npz', '1LAFD_qaS2j_5loXmkQ1zrElgf5a1J-Pl'),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download_verified(fid, dst, exp_sz, exp_sha, max_attempts=10):
    for attempt in range(1, max_attempts + 1):
        try:
            if os.path.exists(dst) and os.path.getsize(dst) != exp_sz:
                os.remove(dst)
            subprocess.check_call(['gdrive', 'readonly', 'download', fid, '--out', dst])
            got = os.path.getsize(dst) if os.path.exists(dst) else -1
            if got == exp_sz:
                act_sha = sha256_file(dst)
                if act_sha == exp_sha:
                    return True, act_sha
                print(f"    [ERR] SHA256 mismatch for {dst}: got {act_sha[:12]}, exp {exp_sha[:12]}", flush=True)
                return False, act_sha
            print(f"    [WARN] size mismatch on attempt {attempt}: got {got}, exp {exp_sz}", flush=True)
        except subprocess.CalledProcessError as e:
            print(f"    [WARN] download attempt {attempt}/{max_attempts} failed (exit {e.returncode})", flush=True)
        time.sleep(min(30, 8 * attempt))
    return False, None


def main():
    m30 = json.load(open(os.path.join(ROOT, 'version4_godtier', 'results', 'm30_verification_report.json')))
    g1 = m30['gates']['M30_G1_15sys_3rep_atlas']['systems']

    # Clean any stale 0-byte stubs from previous runs
    for sk, sol, fname, _ in INCOMPLETE_STUBS:
        p = os.path.join(CACHE, sk, sol, fname)
        if os.path.exists(p) and os.path.getsize(p) == 0:
            os.remove(p)

    verified = []
    failed = []
    for sk, sol, fname, fid, exp_sz in INTACT_FILES:
        dst_dir = os.path.join(CACHE, sk, sol)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, fname)
        rep_idx = int(fname.split('_rep')[1][0])
        exp_sha = g1[sk][f'rep{rep_idx}']['lead_sha256']

        if os.path.exists(dst) and os.path.getsize(dst) == exp_sz:
            act_sha = sha256_file(dst)
            if act_sha == exp_sha:
                print(f"  [SKIP verified] {fname} ({exp_sz/1e6:.1f} MB)", flush=True)
                verified.append(dict(system=sk, solvent=sol, file=fname, drive_id=fid, bytes=exp_sz, sha256=act_sha, status='CACHED_VERIFIED'))
                continue

        t0 = time.time()
        print(f"  [FETCH] {fname} ({exp_sz/1e6:.1f} MB)...", flush=True)
        ok, act_sha = download_verified(fid, dst, exp_sz, exp_sha)
        if ok:
            dt = time.time() - t0
            print(f"  [OK+SHA256] {fname}: {exp_sz/1e6:.1f} MB in {dt:.1f}s ({exp_sz/1e6/max(dt,0.1):.1f} MB/s)", flush=True)
            verified.append(dict(system=sk, solvent=sol, file=fname, drive_id=fid, bytes=exp_sz, sha256=act_sha, status='DOWNLOADED_VERIFIED'))
        else:
            failed.append(dict(system=sk, solvent=sol, file=fname, drive_id=fid, bytes=exp_sz, actual_sha256=act_sha))
        time.sleep(2.0)

    audit = dict(
        backup_root_id='147mTkz06Q1xAEJZCsYYeMEgHlNusZrpF',
        timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        n_intact_verified=len(verified),
        n_failed=len(failed),
        n_incomplete_stubs_on_drive=len(INCOMPLETE_STUBS),
        verified_large_files=verified,
        failed_files=failed,
        incomplete_drive_stubs=[
            dict(system=sk, solvent=sol, file=fname, drive_id=fid, status='INCOMPLETE_UPLOAD_SIZE_NONE_0B')
            for sk, sol, fname, fid in INCOMPLETE_STUBS
        ],
    )
    audit_path = os.path.join(RES_DIR, 'drive_archive_integrity_audit.json')
    with open(audit_path, 'w') as f:
        json.dump(audit, f, indent=2)
    print(f"\nSaved audit -> {audit_path}", flush=True)
    if failed:
        raise SystemExit(1)
    print(f"DONE: {len(verified)}/7 intact large V4 files verified locally; {len(INCOMPLETE_STUBS)} incomplete Drive stubs documented.", flush=True)


if __name__ == '__main__':
    main()
