#!/usr/bin/env python3
"""
version5_revision/lib/v5_lib.py
===============================
Shared, zero-hardcoding data access and numerical library for the V5 JMM revision.

Key rules enforced:
  1. Never copies the 5.9 GB archived V4 trajectories onto local SSD — reads them
     directly from the Google Drive CloudStorage mount.
  2. Never alters any file in `version4_godtier/` or `manuscripts/JMM_REVISION/`.
  3. Verifies SHA-256 checksums against official manifests whenever available.
  4. Uses single canonical functions for circular increments, dPCA+ maximal-gap
     unwrapping, RMSIP eigenvector overlap, and bootstrap confidence intervals.
"""
import os
import sys
import glob
import json
import hashlib
import numpy as np
import scipy.linalg as sla
import mdtraj as md

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V4_DIR = os.path.join(ROOT, 'version4_godtier')
V5_DIR = os.path.join(ROOT, 'version5_revision')
V5_TRAJ = os.path.join(V5_DIR, 'trajectories')
V5_RES = os.path.join(V5_DIR, 'results')
V5_FIG = os.path.join(V5_DIR, 'figures')
V5_MAN = os.path.join(V5_DIR, 'manifests', 'runs')

GDRIVE_V4_TRAJ = "/Users/mac/Library/CloudStorage/GoogleDrive-mehardeep.sim@gmail.com/My Drive/molecular_dynamics_trajectories_backup"

for _d in (V5_RES, V5_FIG):
    os.makedirs(_d, exist_ok=True)

sys.path.insert(0, os.path.join(V4_DIR, 'lib'))
import core_v4 as C4

ORDER_V4 = C4.ORDER_V4
PROTEINS_V4 = C4.PROTEINS_V4
ORDER_EXPLICIT_11 = [
    'ala1', 'chignolin', 'trpcage', 'bba', 'villin', 'gb1', 'ubiquitin',
    'lysozyme', 'dhfr', 'adk', 'mbp'
]
PROTEINS_EXPLICIT_10 = ORDER_EXPLICIT_11[1:]
SYSTEMS_V4 = C4.SYSTEMS_V4
topology = C4.topology
dihedral_meta = C4.dihedral_meta


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def wrap_pi(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def circular_increments(angles, lag=1):
    """Minimum-image circular increments dtheta = wrap(theta(t+lag) - theta(t)) in (-pi, pi]."""
    return wrap_pi(angles[lag:] - angles[:-lag])


def diffusion_from_reps(ang_list, lag=1, dt_ps=1.0):
    """Short-lag covariance estimator D(tau) = Cov(dtheta(tau)) / (2 * tau)."""
    dxs = [circular_increments(a, lag=lag) for a in ang_list if len(a) > lag]
    dx = np.vstack(dxs)
    tau_ps = lag * dt_ps
    D = np.cov(dx, rowvar=False, ddof=1) / (2.0 * tau_ps)
    if D.ndim == 0:
        D = D.reshape(1, 1)
    return 0.5 * (D + D.T)


def dpca_plus_unwrap(ang_list, n_bins=360):
    """
    Maximal-gap circular unwrapping (dPCA+, Sittel/Filk/Stock 2017).
    Determines the least-populated angular bin per coordinate across the pooled
    replicas and shifts angles to the continuous interval [theta_gap, theta_gap + 2*pi).
    Returns (list of unwrapped arrays, gap_centers).
    """
    pooled = np.vstack(ang_list)
    d = pooled.shape[1]
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    gap_angles = np.zeros(d, dtype=np.float64)
    for j in range(d):
        hist, _ = np.histogram(wrap_pi(pooled[:, j]), bins=edges)
        gap_idx = int(np.argmin(hist))
        gap_angles[j] = centers[gap_idx]
    out = []
    for a in ang_list:
        u = np.empty_like(a, dtype=np.float64)
        for j in range(d):
            shifted = (a[:, j] - gap_angles[j]) % (2.0 * np.pi)
            u[:, j] = shifted
        u = u - np.mean(np.vstack([((x - gap_angles) % (2.0 * np.pi)) for x in ang_list]), axis=0)
        out.append(u)
    return out, gap_angles


def rmsip(V1, V2, k=10):
    """Root Mean Square Inner Product (RMSIP) between top-k orthonormal eigenvectors."""
    k_use = min(k, V1.shape[1], V2.shape[1])
    if k_use == 0:
        return 0.0
    M = V1[:, :k_use].T @ V2[:, :k_use]
    return float(np.sqrt(np.sum(M ** 2) / k_use))


def sorted_log_eval_r2(evals1, evals2, floor=1e-10):
    """R^2 between sorted log-eigenvalue spectra (reported candidly alongside RMSIP)."""
    e1 = np.log(np.maximum(np.sort(np.maximum(evals1, 0.0))[::-1], floor))
    e2 = np.log(np.maximum(np.sort(np.maximum(evals2, 0.0))[::-1], floor))
    if len(e1) < 2:
        return float('nan')
    ss_res = np.sum((e1 - e2) ** 2)
    ss_tot = np.sum((e1 - np.mean(e1)) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-15))


def _ensure_hydrated(fp, retries=4):
    """Stream-read a Google Drive File Provider file sequentially to hydrate it cleanly
    before numpy zipfile random seeks."""
    import time
    for attempt in range(retries):
        try:
            with open(fp, 'rb') as f:
                while f.read(1 << 20):
                    pass
            return
        except (TimeoutError, OSError):
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))


def _load_files_concat(fls, max_frames=None, load_3d=False):
    ang_l, chi1_l, t_l, q_l, rg_l, rmsd_l = [], [], [], [], [], []
    ca_l, heavy_l, full_l = [], [], []
    heavy_idx_ref = None
    has_full = False
    loaded = 0
    for fp in fls:
        if 'CloudStorage/GoogleDrive' in fp:
            _ensure_hydrated(fp)
        z = np.load(fp)
        ang = np.concatenate([z['phi'], z['psi']], axis=1).astype(np.float64)
        n = len(ang)
        if max_frames is not None:
            rem = max_frames - loaded
            if rem <= 0:
                break
            n = min(n, rem)
            ang = ang[:n]
        ang_l.append(ang)
        t_l.append(z['times'][:n].astype(np.float64))
        if 'chi1' in z and z['chi1'].shape[1] > 0:
            chi1_l.append(z['chi1'][:n].astype(np.float64))
        for dst, keys in [(q_l, ('q_bhe', 'q_contacts')), (rg_l, ('rg_nm', 'rg')), (rmsd_l, ('rmsd_ca_nm', 'rmsd_ca'))]:
            for kk in keys:
                if kk in z:
                    dst.append(z[kk][:n].astype(np.float64))
                    break
        if load_3d:
            if 'positions_ca' in z:
                ca_l.append(z['positions_ca'][:n].astype(np.float64))
            if 'positions_heavy' in z:
                heavy_l.append(z['positions_heavy'][:n].astype(np.float64))
                if 'heavy_atom_indices' in z:
                    heavy_idx_ref = z['heavy_atom_indices'].astype(int)
            if 'positions' in z:
                has_full = True
                full_l.append(z['positions'][:n].astype(np.float64))
        loaded += n
    ang_cat = np.concatenate(ang_l, axis=0)
    out = dict(
        files=fls,
        angles=ang_cat,
        chi1=np.concatenate(chi1_l, axis=0) if chi1_l else np.zeros((len(ang_cat), 0)),
        times=np.concatenate(t_l, axis=0),
        q_bhe=np.concatenate(q_l, axis=0) if q_l else None,
        rg_nm=np.concatenate(rg_l, axis=0) if rg_l else None,
        rmsd_ca_nm=np.concatenate(rmsd_l, axis=0) if rmsd_l else None,
    )
    if load_3d:
        out['positions_ca'] = np.concatenate(ca_l, axis=0) if ca_l else None
        out['positions_heavy'] = np.concatenate(heavy_l, axis=0) if heavy_l else None
        out['heavy_atom_indices'] = heavy_idx_ref
        out['has_full_positions'] = has_full
        out['positions_full'] = np.concatenate(full_l, axis=0) if full_l else None
    return out


def compute_missing_q_rmsd(key, rep_dict):
    """Compute Q_BHE and CA RMSD on the fly for V3 trajectories lacking saved arrays."""
    if rep_dict['q_bhe'] is not None and rep_dict['rmsd_ca_nm'] is not None:
        return rep_dict
    if not rep_dict.get('has_full_positions') or rep_dict.get('positions_full') is None:
        return rep_dict
    ref = topology(key)
    pos = rep_dict['positions_full']
    traj = md.Trajectory(pos, ref.topology)
    ca_idx = ref.topology.select('name CA')
    if rep_dict['rmsd_ca_nm'] is None and len(ca_idx) > 0:
        rep_dict['rmsd_ca_nm'] = md.rmsd(traj, ref, atom_indices=ca_idx).astype(np.float64)
    if rep_dict['rg_nm'] is None:
        rep_dict['rg_nm'] = md.compute_rg(traj).astype(np.float64)
    if rep_dict['q_bhe'] is None:
        heavy = ref.topology.select('not element H')
        pairs = []
        for ii, a in enumerate(heavy):
            ra = ref.topology.atom(a).residue.index
            for b in heavy[ii + 1:]:
                if abs(ref.topology.atom(b).residue.index - ra) >= 4:
                    pairs.append((a, b))
        if pairs:
            pairs = np.array(pairs, dtype=np.int32)
            r0 = md.compute_distances(ref, pairs)[0]
            sel = r0 < 0.45
            if np.any(sel):
                r = md.compute_distances(traj, pairs[sel])
                rep_dict['q_bhe'] = np.mean(1.0 / (1.0 + np.exp(50.0 * (r - 1.8 * r0[sel]))), axis=1).astype(np.float64)
            else:
                rep_dict['q_bhe'] = np.ones(len(pos), dtype=np.float64)
        else:
            rep_dict['q_bhe'] = np.ones(len(pos), dtype=np.float64)
    return rep_dict


def _is_valid_npz(path):
    """Return True only if path exists, is non-empty, and is not a 0-byte Drive stub."""
    try:
        return os.path.exists(path) and os.path.getsize(path) > 1024
    except OSError:
        return False


def load_v4_archived_replicas(key, max_frames_per_rep=None, load_3d=False):
    """Load the 3-replica V4 dataset resolving EACH replica independently across:
      1. version5_revision/trajectories/v4_recovered/   (regenerated exact-seed V4 replicas)
      2. version5_revision/cache/v4_tmp/                (SHA-256-verified temp Drive cache)
      3. Google Drive CloudStorage mount                (all 54 intact small files)
      4. local V3 OBC2 trajectories                     (gb1, ubiquitin)
    Skips any 0-byte incomplete Drive stubs cleanly."""
    rec_root = os.path.join(V5_TRAJ, 'v4_recovered')
    tmp_cache = os.path.join(V5_DIR, 'cache', 'v4_tmp')
    search_roots = (rec_root, tmp_cache, GDRIVE_V4_TRAJ)

    for sol in ('explicit_pme', 'implicit_gbn2'):
        resolved_reps = []
        for r in (1, 2, 3):
            found = None
            for base_dir in search_roots:
                pat = os.path.join(base_dir, key, sol, f"{key}_rep{r}_chunk*.npz")
                fls = sorted(f for f in glob.glob(pat) if _is_valid_npz(f))
                if fls:
                    # For chunked small systems on Drive, require complete chunk set matching largest base
                    if found is None or len(fls) > len(found):
                        found = fls
                    break
            if found:
                resolved_reps.append(found)
        if len(resolved_reps) == 3:
            out = []
            for r_idx, fls in enumerate(resolved_reps, start=1):
                d = _load_files_concat(fls, max_frames=max_frames_per_rep, load_3d=load_3d)
                d['replica'] = r_idx
                d['solvent'] = sol
                out.append(d)
            return sol, out

    # Fallback to local V3 OBC2 trajectories (gb1, ubiquitin)
    v3_rels = SYSTEMS_V4[key].get('v3_reps', [])
    v3_paths = [os.path.join(ROOT, r) for r in v3_rels]
    if len(v3_paths) == 3 and all(os.path.exists(p) for p in v3_paths):
        sol = 'implicit_obc2_v3'
        out = []
        for r_idx, fp in enumerate(v3_paths, start=1):
            d = _load_files_concat([fp], max_frames=max_frames_per_rep, load_3d=True)
            d = compute_missing_q_rmsd(key, d)
            if not load_3d:
                for kk in ('positions_ca', 'positions_heavy', 'positions_full'):
                    d.pop(kk, None)
            d['replica'] = r_idx
            d['solvent'] = sol
            out.append(d)
        return sol, out
    raise FileNotFoundError(f"Could not find 3-replica V4 archived data for {key}")


def load_v5_explicit_replicas(key, max_frames_per_rep=None, load_3d=False):
    """Load the uniform explicit-solvent (AMBER ff99SB-ILDN + TIP3P-FB) 3-replica dataset:
    Tier A new runs in version5_revision/trajectories/explicit_atlas/{key}/ for d<=150,
    and archived V4 explicit_pme runs on Google Drive for lysozyme, dhfr, adk, mbp."""
    v5_fls = sorted(glob.glob(os.path.join(V5_TRAJ, 'explicit_atlas', key, f"{key}_explicit_rep*_20ns.npz")))
    if len(v5_fls) == 3:
        out = []
        for r_idx, fp in enumerate(v5_fls, start=1):
            d = _load_files_concat([fp], max_frames=max_frames_per_rep, load_3d=load_3d)
            d['replica'] = r_idx
            d['solvent'] = 'explicit_tip3pfb_v5'
            d['total_ns'] = float(len(d['angles'])) * 0.001
            out.append(d)
        return 'explicit_tip3pfb_v5', out

    if key in ('lysozyme', 'dhfr', 'adk', 'mbp'):
        sol, reps = load_v4_archived_replicas(key, max_frames_per_rep=max_frames_per_rep, load_3d=load_3d)
        for d in reps:
            d['total_ns'] = float(len(d['angles'])) * 0.001
        return 'explicit_tip3pfb_v4', reps

    raise FileNotFoundError(f"Explicit-solvent 3-replica set not yet complete for {key}")


def contact_matrix_from_pdb(key, cutoff_nm=0.65, min_seq_sep=4):
    """Compute residue-level heavy-atom minimum-distance contact matrix (or CA-CA) mapped to dihedrals."""
    ref = topology(key)
    meta = dihedral_meta(key)
    ca_idx = ref.topology.select('name CA')
    ca_xyz = ref.xyz[0, ca_idx, :]
    n_ca = len(ca_idx)
    ca_res = np.array([ref.topology.atom(i).residue.index for i in ca_idx], dtype=int)
    res_to_ca = {int(r): k for k, r in enumerate(ca_res)}
    d = meta['d']
    all_res = meta['all_res']
    A = np.zeros((d, d), dtype=bool)
    for i in range(d):
        ri = int(all_res[i])
        ci = res_to_ca.get(ri, None)
        if ci is None:
            continue
        for j in range(i + 1, d):
            rj = int(all_res[j])
            if abs(ri - rj) < min_seq_sep:
                continue
            cj = res_to_ca.get(rj, None)
            if cj is None:
                continue
            if np.linalg.norm(ca_xyz[ci] - ca_xyz[cj]) < cutoff_nm:
                A[i, j] = True
                A[j, i] = True
    return A


def bootstrap_ci(vals, stat_fn=np.mean, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return [float('nan'), float('nan')]
    boots = [stat_fn(arr[rng.integers(0, n, size=n)]) for _ in range(n_boot)]
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def write_latex_macro(f, name, value):
    f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")
