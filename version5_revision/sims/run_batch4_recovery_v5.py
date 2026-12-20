#!/usr/bin/env python3
"""
version5_revision/sims/run_batch4_recovery_v5.py
================================================
Standalone resumable recovery runner to regenerate the 11 V4 trajectory replicas
whose Nov 5 Google Drive backup uploads were incomplete (0-byte stubs).

Uses the EXACT V4 physics protocol and exact original seeds from
`version4_godtier/manifests/runs/` (AMBER ff99SB-ILDN, 4.0 fs, HMR=1.5 amu,
1.0 ps stride, 10.0 ns, 300.0 K, gamma=1.0 ps^-1, OpenMM OpenCL).

WAIT until `run_tierA_v5.py` finishes before running this on M4 OpenCL so the two
jobs do not compete for the GPU.

Outputs:
  version5_revision/trajectories/v4_recovered/{key}/{solvent}/{key}_rep{r}_chunk000.npz
  version5_revision/manifests/runs/recovered_{key}_rep{r}_{solvent}.json
"""
import os
import sys
import json
import time
import hashlib
import argparse
import numpy as np
import openmm
from openmm import app, unit
import mdtraj as md

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
V4_STRUCT = os.path.join(ROOT, 'version4_godtier', 'structures')
V5_DIR = os.path.join(ROOT, 'version5_revision')
REC_DIR = os.path.join(V5_DIR, 'trajectories', 'v4_recovered')
MAN_DIR = os.path.join(V5_DIR, 'manifests', 'runs')
CACHE_DIR = os.path.join(V5_DIR, 'cache', 'recovery_build')

for _d in (REC_DIR, MAN_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

PDB_MAP = {
    'bpti': os.path.join(V4_STRUCT, 'bpti_5PTI.pdb'),
    'barnase': os.path.join(V4_STRUCT, 'barnase_1BNI.pdb'),
    'lysozyme': os.path.join(V4_STRUCT, 'lysozyme_1AKI.pdb'),
    'dhfr': os.path.join(V4_STRUCT, 'dhfr_1RX2.pdb'),
    'adk': os.path.join(V4_STRUCT, 'adk_4AKE_open.pdb'),
    'mbp': os.path.join(V4_STRUCT, 'mbp_1OMP_open.pdb'),
}

RECOVERY_JOBS = [
    # Implicit GBn2 (~15 min total on M4 OpenCL)
    dict(key='bpti', rep=1, solvent='implicit_gbn2', seed=62001, ns=10.0),
    dict(key='barnase', rep=1, solvent='implicit_gbn2', seed=72001, ns=10.0),
    dict(key='barnase', rep=3, solvent='implicit_gbn2', seed=72003, ns=10.0),
    # Explicit TIP3P-FB PME (~17 hr total on M4 OpenCL)
    dict(key='lysozyme', rep=1, solvent='explicit_pme', seed=561246, ns=10.0),
    dict(key='dhfr', rep=2, solvent='explicit_pme', seed=255145, ns=10.0),
    dict(key='dhfr', rep=3, solvent='explicit_pme', seed=438535, ns=10.0),
    dict(key='adk', rep=1, solvent='explicit_pme', seed=608545, ns=10.0),
    dict(key='adk', rep=2, solvent='explicit_pme', seed=254867, ns=10.0),
    dict(key='adk', rep=3, solvent='explicit_pme', seed=453901, ns=10.0),
    dict(key='mbp', rep=2, solvent='explicit_pme', seed=280205, ns=10.0),
    dict(key='mbp', rep=3, solvent='explicit_pme', seed=218851, ns=10.0),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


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


def run_recovery_job(job, platform_name='OpenCL'):
    key, rep, sol, seed, ns = job['key'], job['rep'], job['solvent'], job['seed'], job['ns']
    out_dir = os.path.join(REC_DIR, key, sol)
    os.makedirs(out_dir, exist_ok=True)
    out_npz = os.path.join(out_dir, f"{key}_rep{rep}_chunk000.npz")
    out_man = os.path.join(MAN_DIR, f"recovered_{key}_rep{rep}_{sol}.json")
    run_id = f"recovered_{key}_rep{rep}_{sol}"

    if os.path.exists(out_npz) and os.path.exists(out_man):
        try:
            m = json.load(open(out_man))
            if m.get('status') == 'COMPLETE' and os.path.getsize(out_npz) > 1024:
                print(f"[SKIP complete] {run_id}", flush=True)
                return m
        except Exception:
            pass

    pdb_path = PDB_MAP[key]
    solute_pdb = app.PDBFile(pdb_path)
    n_solute_atoms = solute_pdb.topology.getNumAtoms()
    solute_md_top = md.Topology.from_openmm(solute_pdb.topology)
    ref_solute_traj = md.load(pdb_path)
    heavy_idx = solute_md_top.select('not element H')
    ca_idx = solute_md_top.select('name CA')

    temp_k = 300.0
    friction_ps = 1.0
    dt_fs = 4.0
    hmr_amu = 1.5
    stride_ps = 1.0

    print(f"\n=== START {run_id} | sol={sol} | seed={seed} | ns={ns} ===", flush=True)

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
        sim_top = modeller.topology
        init_pos = modeller.positions
        system = ff.createSystem(
            sim_top, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometers,
            ewaldErrorTolerance=1.0e-4, constraints=app.HBonds, rigidWater=True,
            hydrogenMass=hmr_amu * unit.amu
        )
        ff_desc = "amber99sbildn.xml + tip3pfb.xml (PME 1.0nm, dodecahedron >=1.2nm, 0.15M NaCl, HMR=1.5amu)"
        equil_desc = "min(500) -> 50ps NVT -> 150ps NPT(1bar MCBarostat freq=25) -> remove barostat -> NVT production"
    elif sol == 'implicit_gbn2':
        ff = app.ForceField('amber99sbildn.xml', 'implicit/gbn2.xml')
        sim_top = solute_pdb.topology
        init_pos = solute_pdb.positions
        system = ff.createSystem(
            sim_top, nonbondedMethod=app.NoCutoff, constraints=app.HBonds,
            hydrogenMass=hmr_amu * unit.amu
        )
        ff_desc = "amber99sbildn.xml + implicit/gbn2.xml (GBn2, NoCutoff, HMR=1.5amu)"
        equil_desc = "min(500) -> 10ps NVT -> NVT production"
    else:
        raise ValueError(sol)

    avail = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    plat_name = platform_name if platform_name in avail else ('CUDA' if 'CUDA' in avail else ('OpenCL' if 'OpenCL' in avail else 'CPU'))
    plat = openmm.Platform.getPlatformByName(plat_name)
    props = {'Precision': 'single'} if plat_name == 'OpenCL' else ({'Precision': 'mixed'} if plat_name == 'CUDA' else {})

    integ = openmm.LangevinMiddleIntegrator(temp_k * unit.kelvin, friction_ps / unit.picosecond, dt_fs * unit.femtoseconds)
    integ.setRandomNumberSeed(int(seed))
    sim = app.Simulation(sim_top, system, integ, plat, props)
    sim.context.setPositions(init_pos)
    sim.minimizeEnergy(maxIterations=500)
    sim.context.setVelocitiesToTemperature(temp_k * unit.kelvin, int(seed))
    if sol == 'explicit_pme':
        sim.step(int(round(50000.0 / dt_fs)))
        baro_idx = system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, temp_k * unit.kelvin, 25))
        sim.context.reinitialize(preserveState=True)
        sim.step(int(round(150000.0 / dt_fs)))
        system.removeForce(baro_idx)
        sim.context.reinitialize(preserveState=True)
    else:
        sim.step(int(round(10000.0 / dt_fs)))
    sim.context.setTime(0.0 * unit.picoseconds)

    stride_steps = int(round(stride_ps * 1000.0 / dt_fs))
    total_steps = int(round(ns * 1e6 / dt_fs))
    n_frames = total_steps // stride_steps

    pos_solute_all = np.empty((n_frames, n_solute_atoms, 3), dtype=np.float32)
    times_ps = np.empty(n_frames, dtype=np.float32)
    t0 = time.time()
    for k in range(n_frames):
        sim.step(stride_steps)
        st = sim.context.getState(getPositions=True, enforcePeriodicBox=(sol == 'explicit_pme'))
        coords_nm = st.getPositions(asNumpy=True).value_in_unit(unit.nanometers)
        pos_solute_all[k] = coords_nm[:n_solute_atoms]
        times_ps[k] = st.getTime().value_in_unit(unit.picoseconds)
        if (k + 1) % 2000 == 0 or (k + 1) == n_frames:
            el = time.time() - t0
            rate = (k + 1) * stride_ps / 1000.0 / max(el / 86400.0, 1e-12)
            print(f"  [{run_id}] {k+1}/{n_frames} ({(k+1)/n_frames*100:.0f}%) | {el:.1f}s | {rate:.1f} ns/day", flush=True)
    wall = time.time() - t0
    if not np.all(np.isfinite(pos_solute_all)):
        raise RuntimeError(f"Non-finite coordinates in {run_id}")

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
        replica_index=np.int32(rep),
    )
    if n_solute_atoms <= 1800:
        save_dict['positions'] = pos_solute_all
    np.savez_compressed(out_npz, **save_dict)

    ns_per_day = ns / max(wall / 86400.0, 1e-12)
    man = dict(
        status='COMPLETE',
        campaign='version5_revision_batch4_recovery',
        run_id=run_id,
        system_key=key,
        replica_index=rep,
        solvent=sol,
        trajectory_file=os.path.relpath(out_npz, ROOT),
        sha256=sha256_file(out_npz),
        input_pdb=os.path.relpath(pdb_path, ROOT),
        input_pdb_sha256=sha256_file(pdb_path),
        force_field=ff_desc,
        equilibration=equil_desc,
        production_ensemble='NVT',
        temperature_k=temp_k,
        friction_ps=friction_ps,
        time_step_fs=dt_fs,
        hmr_amu=hmr_amu,
        stride_ps=stride_ps,
        seed=seed,
        total_frames=int(n_frames),
        total_time_ns=ns,
        n_total_particles=int(sim_top.getNumAtoms()),
        n_solute_atoms=int(n_solute_atoms),
        d=int(phi.shape[1] + psi.shape[1]),
        mean_q_bhe=round(float(np.mean(q_bhe)), 5),
        mean_rmsd_ca_nm=round(float(np.mean(rmsd_ca_nm)), 5),
        mean_rg_nm=round(float(np.mean(rg_nm)), 5),
        wall_time_s=round(wall, 2),
        ns_per_day=round(ns_per_day, 2),
        platform=plat_name,
        openmm_version=openmm.__version__,
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    )
    with open(out_man, 'w') as f:
        json.dump(man, f, indent=2)
    print(f"=== DONE {run_id} | {ns_per_day:.1f} ns/day | <Q>={man['mean_q_bhe']:.3f} | sha256={man['sha256'][:12]}... ===", flush=True)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--platform', default='OpenCL')
    ap.add_argument('--only', nargs='*', default=None, help='Optional filter e.g. bpti barnase')
    args = ap.parse_args()

    jobs = RECOVERY_JOBS if not args.only else [j for j in RECOVERY_JOBS if j['key'] in args.only]
    print(f"Starting Batch 4 Recovery Queue: {len(jobs)} missing V4 replicas", flush=True)
    t_all = time.time()
    for i, job in enumerate(jobs, start=1):
        print(f"\n>>> Recovery {i}/{len(jobs)}: {job['key']} rep{job['rep']} ({job['solvent']})", flush=True)
        run_recovery_job(job, platform_name=args.platform)
    print(f"\nBATCH 4 RECOVERY COMPLETE: {len(jobs)} replicas in {(time.time() - t_all)/3600.0:.2f} hr", flush=True)


if __name__ == '__main__':
    main()
