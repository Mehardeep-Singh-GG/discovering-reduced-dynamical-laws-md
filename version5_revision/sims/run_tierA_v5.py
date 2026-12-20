#!/usr/bin/env python3
"""
version5_revision/sims/run_tierA_v5.py
======================================
Unattended, resumable Tier A explicit-solvent OpenMM OpenCL MD campaign for
the Journal of Molecular Modeling V5 revision (Submission e7854994-cf82-45b3-8e51-e9bd5fa6b0fb).

Uniform Physics Protocol (100% identical to explicit-solvent V4 enzymes):
  - Force field: AMBER ff99SB-ILDN ('amber99sbildn.xml') + TIP3P-FB ('tip3pfb.xml')
  - Box: Rhombic dodecahedron, 1.2 nm padding (enlarged if min box height < 2.2 nm),
         0.15 M NaCl (Na+, Cl-)
  - Electrostatics: PME, 1.0 nm real-space cutoff, ewaldErrorTolerance=1e-4
  - Constraints: HBonds, rigidWater=True
  - Integrator: LangevinMiddleIntegrator (BAOAB), gamma = 1.0 ps^-1
  - Equilibration:
      1. Energy minimization (maxIterations=500)
      2. Maxwell-Boltzmann velocities at target T (deterministic seed)
      3. 50 ps NVT thermalization
      4. 150 ps NPT density equilibration (MonteCarloBarostat, 1.0 bar, freq=25)
      5. Remove barostat, reinitialize(preserveState=True), reset clock to 0.0 ps
  - Production: NVT (0 discarded post-equilibration frames; full time series saved)
  - For HMR-vs-no-HMR matched controls (Batch 1), BOTH runs load the exact same
    equilibrated XML state + solvated PDB + system XML (differing only in HMR mass
    and timestep).

Every completed run writes:
  - <out_npz>: compressed NPZ with positions_heavy, positions_ca, (positions if n_solute<=1800),
               heavy_atom_indices, ca_atom_indices, times, phi, psi, chi1, phi_atoms, psi_atoms,
               chi1_atoms, q_bhe, rmsd_ca_nm, rg_nm, and full protocol metadata
  - <out_xml>: final OpenMM XML checkpoint state
  - <out_manifest>: JSON manifest with SHA-256 hashes, exact particle counts, throughput,
                    equilibration lengths, and final summary stats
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
TRAJ_DIR = os.path.join(V5_DIR, 'trajectories')
MAN_DIR = os.path.join(V5_DIR, 'manifests', 'runs')
CACHE_DIR = os.path.join(V5_DIR, 'cache')

for _d in (TRAJ_DIR, MAN_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

PDB_MAP = {
    'ala1': os.path.join(V4_STRUCT, 'ala1_ACE_ALA_NME.pdb'),
    'chignolin': os.path.join(V4_STRUCT, 'chignolin_1UAO.pdb'),
    'trpcage': os.path.join(V4_STRUCT, 'trpcage_1L2Y.pdb'),
    'bba': os.path.join(V4_STRUCT, 'bba_1FME.pdb'),
    'villin': os.path.join(V4_STRUCT, 'villin_2F4K.pdb'),
    'gb1': os.path.join(V4_STRUCT, 'gb1_1PGA.pdb'),
    'ubiquitin': os.path.join(V4_STRUCT, 'ubiquitin_1UBQ.pdb'),
}

EQUIL_NVT_PS = 50.0
EQUIL_NPT_PS = 150.0
MIN_MAX_ITER = 500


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


def select_platform(requested='OpenCL'):
    avail = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    plat_name = requested if requested in avail else ('CUDA' if 'CUDA' in avail else ('OpenCL' if 'OpenCL' in avail else 'CPU'))
    plat = openmm.Platform.getPlatformByName(plat_name)
    props = {}
    if plat_name == 'CUDA':
        props['Precision'] = 'mixed'
    elif plat_name == 'OpenCL':
        props['Precision'] = 'single'
    return plat, plat_name, props


def solvate_system(pdb_path, solv_pdb_path):
    solute_pdb = app.PDBFile(pdb_path)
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
    with open(solv_pdb_path, 'w') as f:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, f)
    return modeller.topology, modeller.positions, pad_nm


def build_pme_system(sim_top, hmr_amu):
    ff = app.ForceField('amber99sbildn.xml', 'tip3pfb.xml')
    hmr_mass = (hmr_amu * unit.amu) if (hmr_amu and hmr_amu > 1.01) else None
    system = ff.createSystem(
        sim_top, nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * unit.nanometers, ewaldErrorTolerance=1.0e-4,
        constraints=app.HBonds, rigidWater=True, hydrogenMass=hmr_mass
    )
    return system


def prepare_shared_equil_state(system_key, state_tag, temperature_k=300.0, friction_ps=1.0,
                               seed=50001, platform_name='OpenCL', equil_nvt_ps=EQUIL_NVT_PS,
                               equil_npt_ps=EQUIL_NPT_PS):
    """Create a solvated PDB + equilibrated NVT state NPZ (positions, velocities, box vectors)
    at standard 1.008 amu H mass, 2 fs so matched HMR vs no-HMR runs share the EXACT same
    starting conformation, velocities, and periodic box without barostat parameter residue."""
    solv_pdb_path = os.path.join(CACHE_DIR, f"{system_key}_{state_tag}_solvated.pdb")
    equil_npz_path = os.path.join(CACHE_DIR, f"{system_key}_{state_tag}_equil.npz")
    if os.path.exists(solv_pdb_path) and os.path.exists(equil_npz_path):
        print(f"[cache hit] shared equil state {system_key}/{state_tag}", flush=True)
        return solv_pdb_path, equil_npz_path

    pdb_path = PDB_MAP[system_key]
    sim_top, init_pos, pad_nm = solvate_system(pdb_path, solv_pdb_path)
    system = build_pme_system(sim_top, hmr_amu=1.008)
    plat, plat_name, props = select_platform(platform_name)
    dt_fs = 2.0
    integ = openmm.LangevinMiddleIntegrator(temperature_k * unit.kelvin, friction_ps / unit.picosecond, dt_fs * unit.femtoseconds)
    integ.setRandomNumberSeed(int(seed))
    sim = app.Simulation(sim_top, system, integ, plat, props)
    sim.context.setPositions(init_pos)
    sim.minimizeEnergy(maxIterations=MIN_MAX_ITER)
    sim.context.setVelocitiesToTemperature(temperature_k * unit.kelvin, int(seed))
    sim.step(int(round(equil_nvt_ps * 1000.0 / dt_fs)))
    baro_idx = system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, temperature_k * unit.kelvin, 25))
    sim.context.reinitialize(preserveState=True)
    sim.step(int(round(equil_npt_ps * 1000.0 / dt_fs)))
    st = sim.context.getState(getPositions=True, getVelocities=True)
    pos_nm = np.array(st.getPositions(asNumpy=True).value_in_unit(unit.nanometers), dtype=np.float64)
    vel_nm_ps = np.array(st.getVelocities(asNumpy=True).value_in_unit(unit.nanometers / unit.picosecond), dtype=np.float64)
    bv_nm = np.array(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometers), dtype=np.float64)
    np.savez(equil_npz_path, positions_nm=pos_nm, velocities_nm_ps=vel_nm_ps, box_vectors_nm=bv_nm)
    print(f"[equil ready] {system_key}/{state_tag} | atoms={sim_top.getNumAtoms()} | pad={pad_nm:.1f} nm", flush=True)
    return solv_pdb_path, equil_npz_path


def run_job(job, platform_name='OpenCL'):
    """Execute one explicit-solvent NVT production run (with optional shared equil state)."""
    run_id = job['run_id']
    sys_key = job['system_key']
    sub_dir = os.path.join(TRAJ_DIR, job['subdir'])
    os.makedirs(sub_dir, exist_ok=True)
    out_npz = os.path.join(sub_dir, f"{run_id}.npz")
    out_xml = os.path.join(sub_dir, f"{run_id}_final_state.xml")
    out_man = os.path.join(MAN_DIR, f"{run_id}.json")

    if os.path.exists(out_npz) and os.path.exists(out_man):
        try:
            man = json.load(open(out_man))
            if man.get('status') == 'COMPLETE' and os.path.getsize(out_npz) > 1024:
                print(f"[SKIP complete] {run_id} ({man.get('total_frames')} frames, {man.get('ns_per_day'):.1f} ns/day)", flush=True)
                return man
        except Exception:
            pass

    pdb_path = PDB_MAP[sys_key]
    solute_pdb = app.PDBFile(pdb_path)
    n_solute_atoms = solute_pdb.topology.getNumAtoms()
    solute_md_top = md.Topology.from_openmm(solute_pdb.topology)
    ref_solute_traj = md.load(pdb_path)
    heavy_idx = solute_md_top.select('not element H')
    ca_idx = solute_md_top.select('name CA')

    temp_k = float(job['temperature_k'])
    friction_ps = float(job.get('friction_ps', 1.0))
    dt_fs = float(job['time_step_fs'])
    hmr_amu = float(job['hmr_amu'])
    stride_ps = float(job['stride_ps'])
    ns = float(job['ns'])
    seed = int(job['seed'])
    equil_nvt_ps = float(job.get('equil_nvt_ps', EQUIL_NVT_PS))
    equil_npt_ps = float(job.get('equil_npt_ps', EQUIL_NPT_PS))
    shared_state = job.get('shared_equil_tag', None)

    print(f"\n=== START {run_id} | sys={sys_key} | T={temp_k}K | dt={dt_fs}fs | HMR={hmr_amu} | ns={ns} | stride={stride_ps}ps ===", flush=True)

    pad_nm = 1.2
    solv_pdb_path = os.path.join(CACHE_DIR, f"{run_id}_solvated.pdb")
    equil_xml_loaded = None

    if shared_state:
        solv_pdb_path, equil_xml_loaded = prepare_shared_equil_state(
            sys_key, shared_state, temperature_k=temp_k, friction_ps=friction_ps,
            seed=int(job.get('equil_seed', 50000)), platform_name=platform_name,
            equil_nvt_ps=equil_nvt_ps, equil_npt_ps=equil_npt_ps
        )
        solv_pdb = app.PDBFile(solv_pdb_path)
        sim_top = solv_pdb.topology
        init_pos = solv_pdb.positions
    else:
        sim_top, init_pos, pad_nm = solvate_system(pdb_path, solv_pdb_path)

    system = build_pme_system(sim_top, hmr_amu=hmr_amu)
    plat, plat_name, props = select_platform(platform_name)
    integ = openmm.LangevinMiddleIntegrator(
        temp_k * unit.kelvin,
        friction_ps / unit.picosecond,
        dt_fs * unit.femtoseconds
    )
    integ.setRandomNumberSeed(seed)
    sim = app.Simulation(sim_top, system, integ, plat, props)

    t_eq0 = time.time()
    if equil_xml_loaded is not None:
        eq = np.load(equil_xml_loaded)
        bv = eq['box_vectors_nm']
        sim.context.setPeriodicBoxVectors(
            openmm.Vec3(*bv[0]) * unit.nanometers,
            openmm.Vec3(*bv[1]) * unit.nanometers,
            openmm.Vec3(*bv[2]) * unit.nanometers,
        )
        sim.context.setPositions(eq['positions_nm'] * unit.nanometers)
        if job.get('reseed_velocities', False):
            sim.context.setVelocitiesToTemperature(temp_k * unit.kelvin, seed)
        else:
            sim.context.setVelocities(eq['velocities_nm_ps'] * (unit.nanometers / unit.picosecond))
        sim.context.setTime(0.0 * unit.picoseconds)
    else:
        sim.context.setPositions(init_pos)
        sim.minimizeEnergy(maxIterations=MIN_MAX_ITER)
        sim.context.setVelocitiesToTemperature(temp_k * unit.kelvin, seed)
        if equil_nvt_ps > 0:
            sim.step(int(round(equil_nvt_ps * 1000.0 / dt_fs)))
        if equil_npt_ps > 0:
            baro_idx = system.addForce(
                openmm.MonteCarloBarostat(1.0 * unit.bar, temp_k * unit.kelvin, 25)
            )
            sim.context.reinitialize(preserveState=True)
            sim.step(int(round(equil_npt_ps * 1000.0 / dt_fs)))
            system.removeForce(baro_idx)
            sim.context.reinitialize(preserveState=True)
        sim.context.setTime(0.0 * unit.picoseconds)
    eq_wall = time.time() - t_eq0

    stride_steps = max(1, int(round(stride_ps * 1000.0 / dt_fs)))
    total_steps = max(stride_steps, int(round(ns * 1e6 / dt_fs)))
    n_frames = total_steps // stride_steps

    # Verify exact stride alignment
    actual_stride_ps = stride_steps * dt_fs / 1000.0
    if abs(actual_stride_ps - stride_ps) > 1e-6:
        raise RuntimeError(f"Stride mismatch for {run_id}: requested {stride_ps} ps, got {actual_stride_ps} ps")

    pos_solute_all = np.empty((n_frames, n_solute_atoms, 3), dtype=np.float32)
    times_ps = np.empty(n_frames, dtype=np.float32)

    t0 = time.time()
    report_every = max(1000, n_frames // 5)
    for k in range(n_frames):
        sim.step(stride_steps)
        st = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
        coords_nm = st.getPositions(asNumpy=True).value_in_unit(unit.nanometers)
        pos_solute_all[k] = coords_nm[:n_solute_atoms]
        times_ps[k] = st.getTime().value_in_unit(unit.picoseconds)
        if (k + 1) % report_every == 0 or (k + 1) == n_frames:
            el = time.time() - t0
            rate = (k + 1) * actual_stride_ps / 1000.0 / max(el / 86400.0, 1e-12)
            print(f"  [{run_id}] {k+1}/{n_frames} ({(k+1)/n_frames*100:.0f}%) | {el:.1f}s | {rate:.1f} ns/day", flush=True)

    wall = time.time() - t0
    if not np.all(np.isfinite(pos_solute_all)):
        raise RuntimeError(f"Non-finite coordinates detected in {run_id}!")

    sim.saveState(out_xml)

    # Compute solute observables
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
        stride_ps=np.float32(actual_stride_ps),
        seed=np.int32(seed),
        equil_nvt_ps=np.float32(equil_nvt_ps),
        equil_npt_ps=np.float32(equil_npt_ps),
    )
    if n_solute_atoms <= 1800:
        save_dict['positions'] = pos_solute_all

    # Check final periodic box vectors
    final_bv = np.array(sim.context.getState().getPeriodicBoxVectors().value_in_unit(unit.nanometers))
    final_vol_nm3 = float(abs(np.linalg.det(final_bv)))

    np.savez_compressed(out_npz, **save_dict)

    ns_actual = float(n_frames * actual_stride_ps / 1000.0)
    ns_per_day = ns_actual / max(wall / 86400.0, 1e-12)
    man = dict(
        status='COMPLETE',
        campaign='version5_revision_tierA',
        run_id=run_id,
        batch=job.get('batch', 'smoke'),
        role=job.get('role', ''),
        system_key=sys_key,
        replica_index=int(job.get('replica_index', 1)),
        trajectory_file=os.path.relpath(out_npz, ROOT),
        sha256=sha256_file(out_npz),
        state_xml_file=os.path.relpath(out_xml, ROOT),
        state_xml_sha256=sha256_file(out_xml),
        input_pdb=os.path.relpath(pdb_path, ROOT),
        input_pdb_sha256=sha256_file(pdb_path),
        shared_equil_tag=shared_state,
        force_field=f"amber99sbildn.xml + tip3pfb.xml (PME 1.0nm, dodecahedron >=1.2nm, 0.15M NaCl, HMR={hmr_amu}amu)",
        integrator='LangevinMiddleIntegrator (BAOAB)',
        equilibration=f"min({MIN_MAX_ITER}) -> {equil_nvt_ps:.1f}ps NVT -> {equil_npt_ps:.1f}ps NPT(1bar MCBarostat freq=25) -> remove barostat -> NVT production (0 post-equil frames discarded)",
        production_ensemble='NVT',
        temperature_k=temp_k,
        friction_ps=friction_ps,
        time_step_fs=dt_fs,
        hmr_amu=hmr_amu,
        stride_ps=actual_stride_ps,
        seed=seed,
        total_frames=int(n_frames),
        total_time_ns=ns_actual,
        n_total_particles=int(sim_top.getNumAtoms()),
        n_solute_atoms=int(n_solute_atoms),
        n_phi=int(phi.shape[1]),
        n_psi=int(psi.shape[1]),
        d=int(phi.shape[1] + psi.shape[1]),
        final_box_vol_nm3=round(final_vol_nm3, 4),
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
    print(f"=== DONE {run_id} | {ns_per_day:.1f} ns/day | <Q>={man['mean_q_bhe']:.3f} | <RMSD>={man['mean_rmsd_ca_nm']:.3f} nm | sha256={man['sha256'][:12]}... ===", flush=True)
    return man


def build_tierA_queue():
    jobs = []

    # ── Batch 1: HMR vs No-HMR Control + Ala1 Explicit & T-Sweep ──────────────
    # A2: Matched HMR (4fs, 1.5 amu) vs No-HMR (2fs, 1.008 amu), 0.2 ps stride, shared equil state
    for sk, eq_seed in [('chignolin', 51000), ('gb1', 52000)]:
        jobs.append(dict(
            batch='batch1', role='hmr_control_no_hmr', run_id=f'{sk}_explicit_nohmr_2fs_10ns',
            subdir='hmr_controls', system_key=sk, replica_index=1,
            temperature_k=300.0, time_step_fs=2.0, hmr_amu=1.008, stride_ps=0.2, ns=10.0,
            seed=eq_seed + 1, equil_seed=eq_seed, shared_equil_tag='hmr_ctrl_300K'
        ))
        jobs.append(dict(
            batch='batch1', role='hmr_control_hmr', run_id=f'{sk}_explicit_hmr_4fs_10ns',
            subdir='hmr_controls', system_key=sk, replica_index=1,
            temperature_k=300.0, time_step_fs=4.0, hmr_amu=1.5, stride_ps=0.2, ns=10.0,
            seed=eq_seed + 1, equil_seed=eq_seed, shared_equil_tag='hmr_ctrl_300K'
        ))

    # A1-Ala1: 3 x 20 ns explicit TIP3P-FB at 300 K
    for r in (1, 2, 3):
        jobs.append(dict(
            batch='batch1', role='explicit_atlas', run_id=f'ala1_explicit_rep{r}_20ns',
            subdir='explicit_atlas/ala1', system_key='ala1', replica_index=r,
            temperature_k=300.0, time_step_fs=4.0, hmr_amu=1.5, stride_ps=1.0, ns=20.0,
            seed=53000 + r
        ))

    # A3-Ala1: Genuine explicit-water T-sweep at 280, 320, 340 K (5 ns each)
    for idx, T in enumerate((280.0, 320.0, 340.0), start=1):
        jobs.append(dict(
            batch='batch1', role='explicit_tsweep', run_id=f'ala1_explicit_T{int(T)}K_5ns',
            subdir='explicit_tsweep/ala1', system_key='ala1', replica_index=idx,
            temperature_k=T, time_step_fs=4.0, hmr_amu=1.5, stride_ps=1.0, ns=5.0,
            seed=53100 + idx
        ))

    # ── Batch 2: Small-Protein Explicit Atlas + Genuine Explicit T-Sweeps ─────
    for s_idx, sk in enumerate(('chignolin', 'trpcage', 'bba'), start=1):
        for r in (1, 2, 3):
            jobs.append(dict(
                batch='batch2', role='explicit_atlas', run_id=f'{sk}_explicit_rep{r}_20ns',
                subdir=f'explicit_atlas/{sk}', system_key=sk, replica_index=r,
                temperature_k=300.0, time_step_fs=4.0, hmr_amu=1.5, stride_ps=1.0, ns=20.0,
                seed=54000 + 10 * s_idx + r
            ))

    # A3: Genuine explicit-water T-sweep for Chignolin & GB1 at 280, 320, 340 K (10 ns each)
    for s_idx, sk in enumerate(('chignolin', 'gb1'), start=1):
        for t_idx, T in enumerate((280.0, 320.0, 340.0), start=1):
            jobs.append(dict(
                batch='batch2', role='explicit_tsweep', run_id=f'{sk}_explicit_T{int(T)}K_10ns',
                subdir=f'explicit_tsweep/{sk}', system_key=sk, replica_index=t_idx,
                temperature_k=T, time_step_fs=4.0, hmr_amu=1.5, stride_ps=1.0, ns=10.0,
                seed=55000 + 10 * s_idx + t_idx
            ))

    # ── Batch 3: Medium-Protein Explicit Atlas (Villin, GB1, Ubiquitin) ───────
    for s_idx, sk in enumerate(('villin', 'gb1', 'ubiquitin'), start=1):
        for r in (1, 2, 3):
            jobs.append(dict(
                batch='batch3', role='explicit_atlas', run_id=f'{sk}_explicit_rep{r}_20ns',
                subdir=f'explicit_atlas/{sk}', system_key=sk, replica_index=r,
                temperature_k=300.0, time_step_fs=4.0, hmr_amu=1.5, stride_ps=1.0, ns=20.0,
                seed=56000 + 10 * s_idx + r
            ))

    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='Run 10 ps ala1 smoke test only')
    ap.add_argument('--batches', nargs='+', default=['batch1', 'batch2', 'batch3'])
    ap.add_argument('--platform', default='OpenCL')
    args = ap.parse_args()

    if args.smoke:
        smoke_job = dict(
            batch='smoke', role='smoke_test', run_id='smoke_ala1_10ps',
            subdir='smoke', system_key='ala1', replica_index=1,
            temperature_k=300.0, time_step_fs=4.0, hmr_amu=1.5, stride_ps=1.0, ns=0.01,
            seed=99999, equil_nvt_ps=2.0, equil_npt_ps=2.0
        )
        man = run_job(smoke_job, platform_name=args.platform)
        z = np.load(os.path.join(ROOT, man['trajectory_file']))
        print(f"[SMOKE VERIFY] keys={sorted(z.files)} | phi={z['phi'].shape} | psi={z['psi'].shape} | pos={z['positions'].shape} | nan_phi={np.isnan(z['phi']).sum()}", flush=True)
        return

    queue = [j for j in build_tierA_queue() if j['batch'] in args.batches]
    print(f"Starting Tier A V5 Queue: {len(queue)} jobs across batches={args.batches}", flush=True)
    t_all = time.time()
    for i, job in enumerate(queue, start=1):
        print(f"\n>>> Job {i}/{len(queue)} ({job['batch']}): {job['run_id']}", flush=True)
        run_job(job, platform_name=args.platform)
    print(f"\nTIER A QUEUE COMPLETE: {len(queue)} jobs in {(time.time() - t_all)/3600.0:.2f} hr", flush=True)


if __name__ == '__main__':
    main()
