#!/usr/bin/env python3
"""
version5_revision/sims/run_omen_reverse_v5.py
=============================================
Cross-platform (Windows / WSL2 / Linux) reverse-order OpenMM CUDA worker for the
HP Omen laptop — running BACK-TO-FRONT so MacBook Pro M4 (forward: batch1->2->3)
and HP Omen (reverse: batch4 recovery -> batch3 -> batch2) meet cleanly in the
middle with ZERO duplicate work.

Coordination Protocol (branch `v5-omen-worker`):
  - Before each job: `git pull --rebase --autostash origin v5-omen-worker`
  - Skips any job whose manifest (`manifests/runs/<run_id>.json`) or claim
    (`coordination/claims/<run_id>.json`) already exists from either machine.
  - On job start, every 20% progress checkpoint, and job finish: updates
    `coordination/omen_heartbeat.json` + claim/manifest JSON and pushes cleanly
    to `origin/v5-omen-worker` (never pushing .npz, .xml, or .log binaries).
  - Never crashes an active MD simulation if GitHub network sync transiently fails.

Physics Protocol (100% IDENTICAL to Mac):
  - Force field: AMBER ff99SB-ILDN ('amber99sbildn.xml')
  - Explicit solvent: TIP3P-FB ('tip3pfb.xml'), rhombic dodecahedron >=1.2 nm
    padding (enlarged if min box height < 2.2 nm), 0.15 M NaCl, PME 1.0 nm cutoff
    (ewaldErrorTolerance=1e-4), HBonds constraints, rigidWater=True, HMR=1.5 amu,
    4.0 fs step, LangevinMiddleIntegrator (BAOAB, gamma=1.0 ps^-1).
    Equilibration: min(500) -> 50 ps NVT -> 150 ps NPT (MCBarostat 1 bar, freq=25)
                   -> remove barostat -> NVT production (0 frames discarded).
  - Implicit GBn2 (only for 3 recovered V4 replicas: barnase rep3/1, bpti rep1):
    implicit/gbn2.xml, NoCutoff, HBonds, HMR=1.5 amu, 4.0 fs step, 10 ps NVT equil.
"""
import os
import sys
import json
import time
import socket
import hashlib
import argparse
import subprocess
import numpy as np
import openmm
from openmm import app, unit
import mdtraj as md

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V4_STRUCT = os.path.join(ROOT, 'version4_godtier', 'structures')
V5_DIR = os.path.join(ROOT, 'version5_revision')
TRAJ_DIR = os.path.join(V5_DIR, 'trajectories')
MAN_DIR = os.path.join(V5_DIR, 'manifests', 'runs')
COORD_DIR = os.path.join(V5_DIR, 'coordination')
CLAIMS_DIR = os.path.join(COORD_DIR, 'claims')

for _d in (TRAJ_DIR, MAN_DIR, COORD_DIR, CLAIMS_DIR):
    os.makedirs(_d, exist_ok=True)

PDB_MAP = {
    'ala1': os.path.join(V4_STRUCT, 'ala1_ACE_ALA_NME.pdb'),
    'chignolin': os.path.join(V4_STRUCT, 'chignolin_1UAO.pdb'),
    'trpcage': os.path.join(V4_STRUCT, 'trpcage_1L2Y.pdb'),
    'bba': os.path.join(V4_STRUCT, 'bba_1FME.pdb'),
    'villin': os.path.join(V4_STRUCT, 'villin_2F4K.pdb'),
    'gb1': os.path.join(V4_STRUCT, 'gb1_1PGA.pdb'),
    'ubiquitin': os.path.join(V4_STRUCT, 'ubiquitin_1UBQ.pdb'),
    'bpti': os.path.join(V4_STRUCT, 'bpti_5PTI.pdb'),
    'barnase': os.path.join(V4_STRUCT, 'barnase_1BNI.pdb'),
    'lysozyme': os.path.join(V4_STRUCT, 'lysozyme_1AKI.pdb'),
    'dhfr': os.path.join(V4_STRUCT, 'dhfr_1RX2.pdb'),
    'adk': os.path.join(V4_STRUCT, 'adk_4AKE_open.pdb'),
    'mbp': os.path.join(V4_STRUCT, 'mbp_1OMP_open.pdb'),
}

GIT_BRANCH = 'v5-omen-worker'


def build_reverse_queue():
    """Exact 35-job back-to-front queue (heaviest CUDA-friendly jobs first).
    Every run_id & output path matches Mac's scripts 1-to-1 so folders merge cleanly."""
    jobs = []

    # ── 1. Batch 4 Recovery (11 missing Nov 5 Drive stubs, exact V4 seeds) ────
    b4 = [
        dict(key='mbp', rep=3, solvent='explicit_pme', seed=218851, ns=10.0),
        dict(key='mbp', rep=2, solvent='explicit_pme', seed=280205, ns=10.0),
        dict(key='adk', rep=3, solvent='explicit_pme', seed=453901, ns=10.0),
        dict(key='adk', rep=2, solvent='explicit_pme', seed=254867, ns=10.0),
        dict(key='adk', rep=1, solvent='explicit_pme', seed=608545, ns=10.0),
        dict(key='dhfr', rep=3, solvent='explicit_pme', seed=438535, ns=10.0),
        dict(key='dhfr', rep=2, solvent='explicit_pme', seed=255145, ns=10.0),
        dict(key='lysozyme', rep=1, solvent='explicit_pme', seed=561246, ns=10.0),
        dict(key='barnase', rep=3, solvent='implicit_gbn2', seed=72003, ns=10.0),
        dict(key='barnase', rep=1, solvent='implicit_gbn2', seed=72001, ns=10.0),
        dict(key='bpti', rep=1, solvent='implicit_gbn2', seed=62001, ns=10.0),
    ]
    for it in b4:
        k, r, sol = it['key'], it['rep'], it['solvent']
        jobs.append(dict(
            batch='batch4_recovery',
            run_id=f'recovered_{k}_rep{r}_{sol}',
            system_key=k, replica_index=r, solvent=sol,
            temperature_k=300.0, friction_ps=1.0, time_step_fs=4.0, hmr_amu=1.5,
            stride_ps=1.0, ns=it['ns'], seed=it['seed'],
            out_rel_npz=os.path.join('version5_revision', 'trajectories', 'v4_recovered', k, sol, f'{k}_rep{r}_chunk000.npz'),
        ))

    # ── 2. Reverse Batch 3 (ubiquitin -> gb1 -> villin, rep 3 -> 1) ───────────
    for s_idx, sk in [(3, 'ubiquitin'), (2, 'gb1'), (1, 'villin')]:
        for r in (3, 2, 1):
            run_id = f'{sk}_explicit_rep{r}_20ns'
            jobs.append(dict(
                batch='batch3', run_id=run_id,
                system_key=sk, replica_index=r, solvent='explicit_pme',
                temperature_k=300.0, friction_ps=1.0, time_step_fs=4.0, hmr_amu=1.5,
                stride_ps=1.0, ns=20.0, seed=56000 + 10 * s_idx + r,
                out_rel_npz=os.path.join('version5_revision', 'trajectories', 'explicit_atlas', sk, f'{run_id}.npz'),
            ))

    # ── 3. Reverse Batch 2 (T-sweeps gb1/chignolin -> bba -> trpcage -> chignolin)
    for s_idx, sk in [(2, 'gb1'), (1, 'chignolin')]:
        for t_idx, T in [(3, 340.0), (2, 320.0), (1, 280.0)]:
            run_id = f'{sk}_explicit_T{int(T)}K_10ns'
            jobs.append(dict(
                batch='batch2_tsweep', run_id=run_id,
                system_key=sk, replica_index=t_idx, solvent='explicit_pme',
                temperature_k=T, friction_ps=1.0, time_step_fs=4.0, hmr_amu=1.5,
                stride_ps=1.0, ns=10.0, seed=55000 + 10 * s_idx + t_idx,
                out_rel_npz=os.path.join('version5_revision', 'trajectories', 'explicit_tsweep', sk, f'{run_id}.npz'),
            ))
    for s_idx, sk in [(3, 'bba'), (2, 'trpcage'), (1, 'chignolin')]:
        for r in (3, 2, 1):
            run_id = f'{sk}_explicit_rep{r}_20ns'
            jobs.append(dict(
                batch='batch2', run_id=run_id,
                system_key=sk, replica_index=r, solvent='explicit_pme',
                temperature_k=300.0, friction_ps=1.0, time_step_fs=4.0, hmr_amu=1.5,
                stride_ps=1.0, ns=20.0, seed=54000 + 10 * s_idx + r,
                out_rel_npz=os.path.join('version5_revision', 'trajectories', 'explicit_atlas', sk, f'{run_id}.npz'),
            ))

    return jobs


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def select_platform(requested=None):
    avail = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    if requested and requested in avail:
        plat_name = requested
    elif 'CUDA' in avail:
        plat_name = 'CUDA'
    elif 'OpenCL' in avail:
        plat_name = 'OpenCL'
    else:
        plat_name = 'CPU'
    plat = openmm.Platform.getPlatformByName(plat_name)
    props = {}
    if plat_name == 'CUDA':
        props['Precision'] = 'mixed'
    elif plat_name == 'OpenCL':
        props['Precision'] = 'single'
    return plat, plat_name, props


def native_contact_pairs_from_traj(ref_traj, cutoff_nm=0.45, min_seq_sep=4):
    heavy = ref_traj.topology.select('not element H')
    pairs = []
    for ii, a in enumerate(heavy):
        ra = ref_traj.topology.atom(a).residue.index
        for b in heavy[ii + 1:]:
            if abs(ref_traj.topology.atom(b).residue.index - ra) >= min_seq_sep:
                pairs.append((a, b))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32)
    pairs = np.array(pairs, dtype=np.int32)
    r0 = md.compute_distances(ref_traj, pairs)[0]
    sel = r0 < cutoff_nm
    return pairs[sel], r0[sel].astype(np.float32)


def git_run(args, timeout=45):
    return subprocess.run(
        ['git'] + args, cwd=ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout
    )


def git_pull_safe(enable_git=True):
    if not enable_git:
        return
    try:
        r = git_run(['pull', '--rebase', '--autostash', 'origin', GIT_BRANCH], timeout=60)
        if r.returncode != 0:
            print(f"  [git pull warn] {r.stdout.strip()[:160]}", flush=True)
    except Exception as e:
        print(f"  [git pull warn] {e}", flush=True)


def git_sync_push(commit_msg, enable_git=True):
    if not enable_git:
        return
    try:
        git_run(['add', 'version5_revision/coordination', 'version5_revision/manifests/runs'], timeout=30)
        st = git_run(['diff', '--cached', '--quiet'])
        if st.returncode == 0:
            return  # nothing staged
        git_run(['commit', '-m', commit_msg], timeout=30)
        for attempt in range(1, 4):
            p = git_run(['push', 'origin', GIT_BRANCH], timeout=60)
            if p.returncode == 0:
                print(f"  [git push ok] {commit_msg}", flush=True)
                return
            git_run(['pull', '--rebase', '--autostash', 'origin', GIT_BRANCH], timeout=60)
            time.sleep(2 * attempt)
        print(f"  [git push warn] gave up after 3 tries for: {commit_msg}", flush=True)
    except Exception as e:
        print(f"  [git push warn] {e}", flush=True)


def write_heartbeat(status, run_id=None, batch=None, pct=0.0, ns_per_day=0.0,
                    completed=0, skipped=0, total=0, extra=None, enable_git=True, push_msg=None):
    hb = dict(
        worker='hp_omen',
        hostname=socket.gethostname(),
        status=status,
        active_run_id=run_id,
        active_batch=batch,
        progress_pct=round(float(pct), 1),
        ns_per_day=round(float(ns_per_day), 2),
        jobs_completed_this_worker=completed,
        jobs_skipped_already_claimed_or_done=skipped,
        total_reverse_queue=total,
        updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    )
    if extra:
        hb.update(extra)
    with open(os.path.join(COORD_DIR, 'omen_heartbeat.json'), 'w') as f:
        json.dump(hb, f, indent=2)
    if push_msg:
        git_sync_push(push_msg, enable_git=enable_git)


def is_done_or_claimed_by_other(run_id):
    man_p = os.path.join(MAN_DIR, f'{run_id}.json')
    if os.path.exists(man_p):
        try:
            m = json.load(open(man_p))
            if m.get('status') == 'COMPLETE':
                return True, f"manifest COMPLETE ({m.get('campaign', m.get('worker', 'unknown'))})"
        except Exception:
            pass
    claim_p = os.path.join(CLAIMS_DIR, f'{run_id}.json')
    if os.path.exists(claim_p):
        try:
            c = json.load(open(claim_p))
            if c.get('worker') != 'hp_omen':
                return True, f"claimed by {c.get('worker')}"
        except Exception:
            pass
    return False, ''


def write_claim(run_id, batch):
    claim_p = os.path.join(CLAIMS_DIR, f'{run_id}.json')
    with open(claim_p, 'w') as f:
        json.dump(dict(
            run_id=run_id, batch=batch, worker='hp_omen',
            hostname=socket.gethostname(),
            claimed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        ), f, indent=2)


def run_job(job, platform_name='CUDA', enable_git=True, completed=0, skipped=0, total=0):
    run_id = job['run_id']
    sys_key = job['system_key']
    sol = job['solvent']
    out_npz = os.path.join(ROOT, job['out_rel_npz'])
    out_man = os.path.join(MAN_DIR, f'{run_id}.json')
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)

    pdb_path = PDB_MAP[sys_key]
    solute_pdb = app.PDBFile(pdb_path)
    n_solute_atoms = solute_pdb.topology.getNumAtoms()
    solute_md_top = md.Topology.from_openmm(solute_pdb.topology)
    ref_solute_traj = md.load(pdb_path)
    heavy_idx = solute_md_top.select('not element H')
    ca_idx = solute_md_top.select('name CA')

    temp_k = float(job['temperature_k'])
    friction_ps = float(job['friction_ps'])
    dt_fs = float(job['time_step_fs'])
    hmr_amu = float(job['hmr_amu'])
    stride_ps = float(job['stride_ps'])
    ns = float(job['ns'])
    seed = int(job['seed'])

    print(f"\n=== START {run_id} | sys={sys_key} | sol={sol} | T={temp_k}K | ns={ns} | seed={seed} ===", flush=True)

    if sol == 'explicit_pme':
        ff = app.ForceField('amber99sbildn.xml', 'tip3pfb.xml')
        pad_nm = 1.2
        while True:
            modeller = app.Modeller(solute_pdb.topology, solute_pdb.positions)
            modeller.addSolvent(
                ff, model='tip3p', padding=pad_nm * unit.nanometers,
                boxShape='dodecahedron', ionicStrength=0.15 * unit.molar,
                positiveIon='Na+', negativeIon='Cl-'
            )
            bv = np.array(modeller.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometers))
            vol = abs(np.linalg.det(bv))
            heights = [vol / np.linalg.norm(np.cross(bv[(i + 1) % 3], bv[(i + 2) % 3])) for i in range(3)]
            if min(heights) >= 2.2 or pad_nm > 3.0:
                break
            pad_nm += 0.2
        sim_top, init_pos = modeller.topology, modeller.positions
        system = ff.createSystem(
            sim_top, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometers,
            ewaldErrorTolerance=1.0e-4, constraints=app.HBonds, rigidWater=True,
            hydrogenMass=(hmr_amu * unit.amu) if hmr_amu > 1.01 else None
        )
        ff_desc = f"amber99sbildn.xml + tip3pfb.xml (PME 1.0nm, dodecahedron >=1.2nm, 0.15M NaCl, HMR={hmr_amu}amu)"
        equil_desc = "min(500) -> 50.0ps NVT -> 150.0ps NPT(1bar MCBarostat freq=25) -> remove barostat -> NVT production (0 post-equil frames discarded)"
    elif sol == 'implicit_gbn2':
        ff = app.ForceField('amber99sbildn.xml', 'implicit/gbn2.xml')
        sim_top, init_pos = solute_pdb.topology, solute_pdb.positions
        system = ff.createSystem(
            sim_top, nonbondedMethod=app.NoCutoff, constraints=app.HBonds,
            hydrogenMass=(hmr_amu * unit.amu) if hmr_amu > 1.01 else None
        )
        ff_desc = f"amber99sbildn.xml + implicit/gbn2.xml (GBn2, NoCutoff, HMR={hmr_amu}amu)"
        equil_desc = "min(500) -> 10.0ps NVT -> NVT production (0 post-equil frames discarded)"
    else:
        raise ValueError(sol)

    plat, plat_name, props = select_platform(platform_name)
    integ = openmm.LangevinMiddleIntegrator(temp_k * unit.kelvin, friction_ps / unit.picosecond, dt_fs * unit.femtoseconds)
    integ.setRandomNumberSeed(seed)
    sim = app.Simulation(sim_top, system, integ, plat, props)

    t_eq0 = time.time()
    sim.context.setPositions(init_pos)
    sim.minimizeEnergy(maxIterations=500)
    sim.context.setVelocitiesToTemperature(temp_k * unit.kelvin, seed)
    if sol == 'explicit_pme':
        eq_nvt_ps = float(job.get('equil_nvt_ps', 50.0))
        eq_npt_ps = float(job.get('equil_npt_ps', 150.0))
        if eq_nvt_ps > 0:
            sim.step(int(round(eq_nvt_ps * 1000.0 / dt_fs)))
        if eq_npt_ps > 0:
            baro_idx = system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, temp_k * unit.kelvin, 25))
            sim.context.reinitialize(preserveState=True)
            sim.step(int(round(eq_npt_ps * 1000.0 / dt_fs)))
            system.removeForce(baro_idx)
            sim.context.reinitialize(preserveState=True)
    else:
        sim.step(int(round(float(job.get('equil_nvt_ps', 10.0)) * 1000.0 / dt_fs)))
    sim.context.setTime(0.0 * unit.picoseconds)
    eq_wall = time.time() - t_eq0

    stride_steps = max(1, int(round(stride_ps * 1000.0 / dt_fs)))
    total_steps = max(stride_steps, int(round(ns * 1e6 / dt_fs)))
    n_frames = total_steps // stride_steps

    pos_solute_all = np.empty((n_frames, n_solute_atoms, 3), dtype=np.float32)
    times_ps = np.empty(n_frames, dtype=np.float32)
    t0 = time.time()
    report_every = max(1000, n_frames // 5)
    for k in range(n_frames):
        sim.step(stride_steps)
        st = sim.context.getState(getPositions=True, enforcePeriodicBox=(sol == 'explicit_pme'))
        coords_nm = st.getPositions(asNumpy=True).value_in_unit(unit.nanometers)
        pos_solute_all[k] = coords_nm[:n_solute_atoms]
        times_ps[k] = st.getTime().value_in_unit(unit.picoseconds)
        if (k + 1) % report_every == 0 or (k + 1) == n_frames:
            el = time.time() - t0
            pct = (k + 1) / n_frames * 100.0
            rate = (k + 1) * stride_ps / 1000.0 / max(el / 86400.0, 1e-12)
            print(f"  [{run_id}] {k+1}/{n_frames} ({pct:.0f}%) | {el:.1f}s | {rate:.1f} ns/day ({plat_name})", flush=True)
            if (k + 1) < n_frames:
                write_heartbeat(
                    'RUNNING', run_id=run_id, batch=job['batch'], pct=pct, ns_per_day=rate,
                    completed=completed, skipped=skipped, total=total,
                    extra=dict(platform=plat_name), enable_git=enable_git,
                    push_msg=f"omen progress: {run_id} {pct:.0f}% ({rate:.0f} ns/day)"
                )

    wall = time.time() - t0
    if not np.all(np.isfinite(pos_solute_all)):
        raise RuntimeError(f"Non-finite coordinates detected in {run_id}!")

    traj_solute = md.Trajectory(pos_solute_all, solute_md_top)
    phi_idx, phi = md.compute_phi(traj_solute)
    psi_idx, psi = md.compute_psi(traj_solute)
    chi1_idx, chi1 = md.compute_chi1(traj_solute)

    bhe_pairs, bhe_r0 = native_contact_pairs_from_traj(ref_solute_traj)
    if len(bhe_pairs) > 0:
        r_dist = md.compute_distances(traj_solute, bhe_pairs)
        q_bhe = np.mean(1.0 / (1.0 + np.exp(50.0 * (r_dist - 1.8 * bhe_r0))), axis=1).astype(np.float32)
    else:
        q_bhe = np.ones(n_frames, dtype=np.float32)

    rmsd_ca_nm = md.rmsd(traj_solute, ref_solute_traj, atom_indices=ca_idx).astype(np.float32)
    rg_nm = md.compute_rg(traj_solute).astype(np.float32)

    save_dict = dict(
        positions_heavy=pos_solute_all[:, heavy_idx, :],
        positions_ca=pos_solute_all[:, ca_idx, :],
        heavy_atom_indices=heavy_idx.astype(np.int32),
        ca_atom_indices=ca_idx.astype(np.int32),
        times=times_ps,
        phi=phi.astype(np.float32),
        psi=psi.astype(np.float32),
        chi1=chi1.astype(np.float32) if len(chi1_idx) else np.zeros((n_frames, 0), dtype=np.float32),
        phi_atoms=phi_idx.astype(np.int32),
        psi_atoms=psi_idx.astype(np.int32),
        chi1_atoms=chi1_idx.astype(np.int32) if len(chi1_idx) else np.zeros((0, 4), dtype=np.int32),
        q_bhe=q_bhe,
        rmsd_ca_nm=rmsd_ca_nm,
        rg_nm=rg_nm,
        temperature_k=np.float32(temp_k),
        friction_ps=np.float32(friction_ps),
        time_step_fs=np.float32(dt_fs),
        hmr_amu=np.float32(hmr_amu),
        stride_ps=np.float32(stride_ps),
        seed=np.int32(seed),
        replica_index=np.int32(job['replica_index']),
    )
    if n_solute_atoms <= 1800:
        save_dict['positions'] = pos_solute_all

    np.savez_compressed(out_npz, **save_dict)

    ns_actual = float(n_frames * stride_ps / 1000.0)
    ns_per_day = ns_actual / max(wall / 86400.0, 1e-12)
    man = dict(
        status='COMPLETE',
        worker='hp_omen',
        hostname=socket.gethostname(),
        campaign='version5_revision_omen_reverse',
        run_id=run_id,
        batch=job['batch'],
        system_key=sys_key,
        replica_index=int(job['replica_index']),
        solvent=sol,
        trajectory_file=job['out_rel_npz'].replace('\\', '/'),
        sha256=sha256_file(out_npz),
        input_pdb=os.path.relpath(pdb_path, ROOT).replace('\\', '/'),
        input_pdb_sha256=sha256_file(pdb_path),
        force_field=ff_desc,
        integrator='LangevinMiddleIntegrator (BAOAB)',
        equilibration=equil_desc,
        production_ensemble='NVT',
        temperature_k=temp_k,
        friction_ps=friction_ps,
        time_step_fs=dt_fs,
        hmr_amu=hmr_amu,
        stride_ps=stride_ps,
        seed=seed,
        total_frames=int(n_frames),
        total_time_ns=ns_actual,
        n_total_particles=int(sim_top.getNumAtoms()),
        n_solute_atoms=int(n_solute_atoms),
        d=int(phi.shape[1] + psi.shape[1]),
        mean_q_bhe=round(float(np.mean(q_bhe)), 5),
        mean_rmsd_ca_nm=round(float(np.mean(rmsd_ca_nm)), 5),
        mean_rg_nm=round(float(np.mean(rg_nm)), 5),
        frac_folded_q07=round(float(np.mean(q_bhe >= 0.70)), 5),
        equil_wall_s=round(eq_wall, 2),
        wall_time_s=round(wall, 2),
        ns_per_day=round(ns_per_day, 2),
        platform=plat_name,
        openmm_version=openmm.__version__,
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    )
    with open(out_man, 'w') as f:
        json.dump(man, f, indent=2)
    print(f"=== DONE {run_id} | {ns_per_day:.1f} ns/day ({plat_name}) | <Q>={man['mean_q_bhe']:.3f} | sha256={man['sha256'][:12]}... ===", flush=True)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true', help='List the 35-job reverse queue and exit')
    ap.add_argument('--smoke', action='store_true', help='Run 10 ps ala1 CUDA smoke test only')
    ap.add_argument('--platform', default='CUDA', help='OpenMM platform (default CUDA, auto-fallback)')
    ap.add_argument('--no-git', action='store_true', help='Disable git pull/push coordination')
    args = ap.parse_args()

    queue = build_reverse_queue()
    if args.list:
        print(f"Reverse Omen Queue: {len(queue)} jobs (back-to-front)")
        for i, j in enumerate(queue, start=1):
            print(f"  {i:2d}. [{j['batch']:15s}] {j['run_id']:36s} | {j['solvent']:13s} | T={j['temperature_k']:5.1f}K | {j['ns']:4.1f}ns | seed={j['seed']}")
        return

    if args.smoke:
        smoke_job = dict(
            batch='smoke', run_id='smoke_omen_ala1_10ps',
            system_key='ala1', replica_index=1, solvent='explicit_pme',
            temperature_k=300.0, friction_ps=1.0, time_step_fs=4.0, hmr_amu=1.5,
            stride_ps=1.0, ns=0.01, seed=99998, equil_nvt_ps=2.0, equil_npt_ps=2.0,
            out_rel_npz=os.path.join('version5_revision', 'trajectories', 'smoke', 'smoke_omen_ala1_10ps.npz'),
        )
        man = run_job(smoke_job, platform_name=args.platform, enable_git=False)
        print(f"[SMOKE VERIFY] platform={man['platform']} | {man['ns_per_day']:.1f} ns/day | sha256={man['sha256'][:12]}...", flush=True)
        return

    enable_git = not args.no_git
    print(f"Starting HP Omen REVERSE Worker ({len(queue)} jobs, platform={args.platform}, git_sync={enable_git})", flush=True)
    completed, skipped = 0, 0
    for i, job in enumerate(queue, start=1):
        git_pull_safe(enable_git)
        run_id = job['run_id']
        taken, reason = is_done_or_claimed_by_other(run_id)
        if taken:
            print(f"[SKIP {i}/{len(queue)}] {run_id} ({reason})", flush=True)
            skipped += 1
            continue
        write_claim(run_id, job['batch'])
        write_heartbeat(
            'STARTING', run_id=run_id, batch=job['batch'], pct=0.0,
            completed=completed, skipped=skipped, total=len(queue),
            enable_git=enable_git, push_msg=f"omen claim: {run_id} ({i}/{len(queue)})"
        )
        try:
            man = run_job(job, platform_name=args.platform, enable_git=enable_git,
                          completed=completed, skipped=skipped, total=len(queue))
            completed += 1
            write_heartbeat(
                'JOB_DONE', run_id=run_id, batch=job['batch'], pct=100.0, ns_per_day=man['ns_per_day'],
                completed=completed, skipped=skipped, total=len(queue),
                extra=dict(last_sha256=man['sha256'], last_mean_q=man['mean_q_bhe'], platform=man['platform']),
                enable_git=enable_git, push_msg=f"omen done: {run_id} ({man['ns_per_day']:.0f} ns/day, <Q>={man['mean_q_bhe']:.3f})"
            )
        except Exception as e:
            write_heartbeat(
                'ERROR', run_id=run_id, batch=job['batch'],
                completed=completed, skipped=skipped, total=len(queue),
                extra=dict(error=str(e)), enable_git=enable_git,
                push_msg=f"omen ERROR on {run_id}: {str(e)[:60]}"
            )
            raise

    write_heartbeat(
        'ALL_DONE', completed=completed, skipped=skipped, total=len(queue),
        enable_git=enable_git, push_msg=f"omen ALL_DONE: {completed} completed, {skipped} skipped"
    )
    print(f"\nHP OMEN REVERSE QUEUE FINISHED: {completed} completed, {skipped} skipped (met Mac in the middle!).", flush=True)


if __name__ == '__main__':
    main()
