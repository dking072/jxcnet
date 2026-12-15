"""One runtime for every ML-B97K+J model: load a checkpoint with its runtime settings.

The organic model (M1, wB97X-D/def2-SVPD, scripts/train_qm9_cs.py) and the transition-metal model (M3,
B3LYP5-D3(BJ)/def2-TZVP, scripts/train_tm_cs.py) run through the same production path: tiled B97, linear THC K,
learned J grid (Gaussian-cell J, no ML-J), linear-scaling local one-electron terms with the free-atom J0
(scripts/qm9_local_one_electron.py), integral-free pair-RI K0, dense SCF linear algebra with the smooth near-null
metric, and the force Lagrangian.  What differs between models is data, collected in one record:

  runtime_settings(checkpoint) -> dict(
      family        "m1" | "tm"
      functional    MLES_FUNCTIONAL (read at import by the compiled THC kernels: set before the runtime is imported)
      basis         the model's AO basis (the checkpoint's elements record; def2-svpd for M1)
      free_atoms    MLES_FREE_ATOMS: the teacher's free-atom bank (P0, J0 sources, K0 tables)
      j_grid        MLES_J_GRID: the learned J grid (TM and joint M1 checkpoints: the checkpoint itself; staged M1
                    checkpoints: the separate J-grid checkpoint)
      pair_ri_tables, pair_ri_fit_cutoff, pair_ri_metric_extension
                    MLES_PAIR_RI_TABLES / _FIT_CUTOFF / _METRIC_EXTENSION (None: the runtime's M1 tables; the TM
                    tables are full-range, fitted to 14 bohr, and need no metric extension)
      smooth_taus   MLES_SMOOTH_TAUS: the near-null smooth-metric ladder (TM 1e-3; M1 1e-4,1e-3)
      smooth_profile, smooth_width, smooth_shift, lindep_mode
                    MLES_SMOOTH_PROFILE / _WIDTH / _SHIFT, MLES_LINDEP_MODE: the near-null treatment (None = the
                    runtime default: smooth, gauss profile); a per-model choice
      smooth_min_atoms  MLES_SMOOTH_MIN_ATOMS: the smooth metric from this many atoms on (None = 30, below it the full
                    basis; TM 0: every size)
      lindep_threshold, auto_lindep_threshold
                    MLES_LINDEP_THRESHOLD ("auto": the smooth metric in smooth mode, the hard cutoff from 30 atoms in
                    hard mode; a number: the hard canonical cutoff at every size, closed and open shell) and
                    MLES_AUTO_LINDEP_THRESHOLD (the hard "auto" cutoff from 30 atoms; default 1e-4)
      one_electron, k0_mode   GeometryContext options ("local", "pair_ri"; MLES_ONE_ELECTRON / MLES_K0_MODE override)
      work_scale    MLES_WORK_SCALE: chunk / work budget multiplier (TM 2; M1 "auto": 2 on data-centre GPUs, 1 elsewhere)
      scf_adiis     MLES_SCF_ADIIS: ADIIS + CDIIS far from convergence in the dense SCF (TM 1; M1 plain CDIIS)
      s0_force_density  MLES_S0_FORCE_DENSITY: S0 force at the SCF's input density (TM "input"; M1 the output density)
      scf_fock_graph, scf_fp64_eigh
                    MLES_SCF_FOCK_GRAPH / MLES_SCF_FP64_EIGH: the data-centre SCF paths (M1 the code default "auto";
                    TM "0")
      spoke_checkpoint_above  MLES_SPOKE_CHECKPOINT_ABOVE: spoke-head checkpointing (M1 above 16384 spokes; TM always)
      xc_compiled   MLES_XC_COMPILED: compiled wB97X-D point partials (scripts/xc_point_derivatives.py; M1 on, TM "0")
      dc_speed2     MLES_SCF_PURIFY / MLES_TILED_GEOMETRY_FUSED / MLES_TILED_SKIP_ZERO_SLICES / MLES_SHARED_AO_CACHE /
                    MLES_B97_RESPONSE_COMPILED / MLES_CELL_AO_TABLE_GB / MLES_OK_COMPILE / MLES_K_CHART_TAPE_ATOMS /
                    MLES_PAIR_RI_RETAIN_GB / MLES_TDA_MO_COMPILE / MLES_LOCAL_BATCH_CACHE / MLES_K_DUALS_COMPILE /
                    MLES_REUSE_KQ / MLES_THC_SHARE_COUPLING
                    (M1 the code defaults, TM "0": its validated path)
      force_defer_sync  MLES_FORCE_DEFER_SYNC: one host read-back in the local runtime's force assembly
                    (scripts/qm9_cs_excited_force._defer_force_syncs; M1 the code default 1, TM "0")
      trunk_chunk_one_sync  MLES_TRUNK_CHUNK_ONE_SYNC: Equiformer target-chunk edge lists with one read-back per
                    block (model/pbe_operator/equiformer_patches.py; M1 "1", TM "0"; code default 0, so
                    training and other callers of the trunk keep the official function)
      trunk_plain_linear  MLES_TRUNK_PLAIN_LINEAR: plain F.linear for the frozen trunk's chunked-derivative linears
                    outside forward-mode AD (M1 "auto": 1 on data-centre GPUs; TM "0")
      timing_sync   MLES_TIMING_SYNC: device synchronizations of the sub-stage timings (scripts/cuda_graph_replay.timing_sync;
                    M1 "0": the host queues ahead, TM "1")
      trunk_tape_atoms  MLES_TRUNK_TAPE_ATOMS: up to this many atoms the Equiformer trunk keeps its block tapes for the
                    force backward instead of the test suite's block checkpoints (NAO_EQUIFORMER_CHECKPOINT_BLOCKS=1:
                    recomputed in the backward); set as NAO_EQUIFORMER_CHECKPOINT_MIN_NODES = value + 1 unless that is
                    set (model/pbe_operator/equiformer_patches.py applies it to unpatched copies of the official
                    source too).  "auto" (M1 default): 128 on data-centre GPUs, 64 on other GPUs with >= 24 GiB,
                    else 0; TM "0"
      m1_linear     size-dependent paths of large systems (TM keeps its validated numerics):
                    MLES_K_TDA_FORM / MLES_CPHF_K_FORM (THC exchange action in the MO chart or the AO form by size; TM
                    "mo"), MLES_TDA_B97_MO_COST (the MO-point B97 kernel only where it is the cheaper form; TM "0"),
                    MLES_K_COLUMN_SCREEN / MLES_K_DUAL_COLUMN_SCREEN (THC / dual chart column compression; TM "0"),
                    MLES_K_PAIR_SCREEN (density-bounded THC pair screening; TM "0"), MLES_K_GEMM (THC GEMM precision;
                    TM "fp32"), MLES_TILED_AO_CACHE_GB / MLES_TILED_GEOMETRY_CACHE_GB ("auto": GPU-sized tile AO
                    caches on >= 64 GiB cards; TM the fixed 4 / 2 GiB)
      m1_farfield   FD consistency, far field, Becke, force memory (TM keeps its numerics):
                    MLES_OVERLAP_EIGH (FP64 eigh of S for the near-null treatments above 3000 AOs; TM "fp32"),
                    MLES_ENERGY_READOUT (FP64 grid terms in the reported energies; TM "runtime"), MLES_K_FAR_FIELD
                    (THC monopole far field; TM "off"), MLES_BECKE_ROW_TIERS (tiered Becke row screen; TM "0"),
                    MLES_FORCE_ANALYTIC_ADJOINTS / MLES_TILED_SAVE_WORK (force-pass memory; TM "0")
      force_split   MLES_FORCE_SPLIT: the excited-state force of a context without a kept geometry graph in two
                    phases, orbital derivatives on the SCF context before the live rebuild (M1 "auto", TM "0")
      tda_k_diagonal_mo  MLES_TDA_K_DIAGONAL_RANGE_ANG_MO: the MO-chart TDA preconditioner's THC pair range (M1 "auto":
                    6 A under the data-centre small-system rule; TM "0", the exact diagonal)
      trunk_target_chunk_patch  MLES_TRUNK_TARGET_CHUNK_PATCH: target-node chunked trunk blocks for official
                    EquiformerV3 copies without them (model/pbe_operator/equiformer_patches.py; M1 "1", TM "0")
      m1_phase4     small-frame GPU work: MLES_K_TDA_MO_SPLIT (source-list parts of the fused THC
                    pair kernel; TM "1"), MLES_K_TDA_MO_CONFIG (its H200 launch table; TM "v1"), MLES_CPHF_K_FUSED_FORM
                    (the CPHF form choice at the fused kernel's rate; TM "0", its CPHF form is pinned to "mo" anyway),
                    MLES_CELL_J_NEAR_CACHE (stored cell-J near-field blocks; TM "0"), MLES_TDA_START (cold Davidson
                    start space roots + 6; TM "0", block_davidson's rule), MLES_DAVIDSON_LOWMEM (the low-memory
                    Davidson of memory-capped TDA solves; TM "0"), MLES_DAVIDSON_PRECOND_SHIFT (positive-definite
                    Davidson preconditioner floor, eV; code "auto": 1.0 eV in the low-memory Davidson, the signed floor
                    elsewhere; TM "0"), MLES_CPHF_K_MO_NOCC (the AO form of the CPHF exchange above 256 occupied
                    orbitals on consumer GPUs; TM's CPHF form is pinned to "mo")
      m1_phase5     small-frame launches: MLES_PAIR_RI_COMPILE (compiled pair-RI K0 table evaluation;
                    TM "0"), MLES_PAIR_RI_MM_BATCHED (batched partial-sum GEMMs, code "auto": small systems on data-centre GPUs;
                    TM "0"), MLES_PAIR_RI_BATCH_WASTE (batch
                    padding "auto": 3 for one-block plans of small systems on data-centre GPUs; TM "1.3"),
                    MLES_TRUNK_COMPILE (compiled EquiformerV3 edge geometry / embedding / blocks; M1 "all", TM "0"),
                    MLES_AO_GATHER_FUSED (AO group gathers inside the compiled kernels; TM "0"), MLES_PAIR_RI_POOL_LARGE_GB
                    (larger pair-RI pools on >= 120 GiB cards; TM "0"), MLES_K_AO_TRITON (fused AO-form THC pair kernels;
                    TM "0"; its force-backward kernels MLES_K_AO_TRITON_BACKWARD are off by default).  Exact switches
                    with code default 1 for both families: MLES_TRUNK_DROP_PATH_IDENTITY, MLES_HEAD_HOST_CONTROLS,
                    MLES_TRUNK_WIGNER_WARM (Wigner constants cached before the compiled edge geometry first runs)
  )

A checkpoint may carry its own ``runtime_settings`` (a dict with any of these keys); otherwise the family defaults
below apply.  An explicitly set environment variable always wins (``apply_runtime_settings`` only fills unset ones),
so the test suite's common/env.sh and existing job scripts keep their meaning.  Data files named by basename are
resolved next to the checkpoint, in MLES_DATA_ROOTS (colon-separated) and in the project's known data roots.

Usage:
    from scripts.runtime_model import load_runtime_model, context_options
    model, settings, options = load_runtime_model(checkpoint)        # options: configure(model, "linear")
    ctx = GeometryContext(model, numbers, positions_ang, charge=q, **context_options(settings))
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

__all__ = ["runtime_settings", "apply_runtime_settings", "prepare_runtime", "load_runtime_model", "context_options",
           "model_family", "release_compositions", "DATA_ROOTS"]

# further places the families' data files are looked for (first existing wins), under the machine's data and work
# roots: $MLES_DATA (local data directory) and $MLES_WORK (cluster work directory); unset roots are skipped
DATA_ROOTS = tuple(root for root in (os.path.expandvars(template) for template in (
    "$MLES_DATA/tm_train_mirror",       # local mirror of the TM training data
    "$MLES_WORK/tm_train",              # TM training data
    "$MLES_WORK/organics/model",        # M1
    "$MLES_WORK/qm9model",              # M1
)) if "$" not in root)

FAMILY_DEFAULTS = {
    # M1: the J grid is a separate checkpoint (production plan_b_cos; MLES_J_GRID wins, as in the test suite's
    # common/env.sh); free atoms and pair-RI tables are the runtime's built-in M1 defaults
    "m1": dict(functional="wb97xd", basis="def2-svpd", free_atoms=None,
               j_grid=("m1_j_grid_plan_b_cos.pt", "j_grid_plan_b_cos.pt"), ml_j="0",
               pair_ri_tables=None, pair_ri_fit_cutoff=None, pair_ri_metric_extension=None, smooth_taus="1e-4,1e-3",
               smooth_profile=None, smooth_width=None, smooth_shift=None, lindep_mode=None, smooth_min_atoms=None,
               lindep_threshold=None, auto_lindep_threshold=None, one_electron="local", k0_mode="pair_ri",
               # data-centre GPUs: 2x chunk budgets (H200 frames of controls/timing_organic -1.6 to -6 %, +0.6 GiB)
               work_scale="auto", scf_adiis=None, s0_force_density=None, scf_fock_graph=None, scf_fp64_eigh=None,
               spoke_checkpoint_above=None, xc_compiled=None, scf_purify=None, geometry_fused=None,
               skip_zero_slices=None, shared_ao_cache=None, b97_response_compiled=None, cell_ao_table=None,
               # trunk block tapes below 128 atoms on data-centre GPUs ("auto"); official Equiformer copies that
               # ignore NAO_EQUIFORMER_CHECKPOINT_MIN_NODES get it from the wrapper in
               # model/pbe_operator/equiformer_patches.py
               ok_compile=None, k_chart_tape=None, trunk_tape_atoms="auto", pair_ri_retain=None,
               tda_mo_compile=None, timing_sync="0", local_batch_cache=None, k_duals_compile=None, reuse_kq=None,
               release_empty_cache=None,
               thc_share_coupling=None, force_defer_sync=None, trunk_chunk_one_sync="1",
               # plain F.linear in the frozen trunk (model/pbe_operator/chunked_linear.py): "auto" = 1 on
               # data-centre GPUs
               trunk_plain_linear="auto",
               # m1_linear: code defaults (None)
               k_tda_form=None, cphf_k_form=None, b97_mo_cost=None, k_column_screen=None, k_dual_column_screen=None,
               k_pair_screen=None, k_gemm=None, tiled_ao_cache=None, tiled_geometry_cache=None,
               # m1_farfield: code defaults (None)
               overlap_eigh=None, energy_readout=None, k_far_field=None, becke_row_tiers=None,
               force_analytic_adjoints=None, tiled_save_work=None,
               # m1_phase3: code defaults (None); the chunked trunk blocks on official Equiformer copies without them
               tda_k_diagonal_mo=None, trunk_target_chunk_patch="1",
               # m1_phase4: code defaults (None)
               k_tda_mo_split=None, k_tda_mo_config=None, cphf_k_fused_form=None, cell_j_near_cache=None,
               tda_start=None, davidson_lowmem=None, davidson_precond_shift=None,
               # m1_phase5: code defaults (None) except the compiled trunk ("all": edge geometry, embedding,
               # transformer blocks)
               pair_ri_compile=None, pair_ri_mm_batched=None, pair_ri_batch_waste=None, trunk_compile="all",
               ao_gather_fused=None, pair_ri_pool_large=None, k_ao_triton=None),
    "tm": dict(functional="b3lyp5", basis="def2-tzvp", free_atoms="free_atoms_tm19_def2tzvp_b3lyp5_p0v1.pt",
               j_grid="<checkpoint>", ml_j="0", pair_ri_tables="pair_ri_k0_tm19_def2tzvp_b17_f32.pt",
               pair_ri_fit_cutoff=14.0, pair_ri_metric_extension="", smooth_taus="1e-3",
               # TM near-null treatment: the smooth metric at tau 1e-3 at every size, closed and open shell
               # (lindep_threshold "auto" + smooth mode; a number would be the hard cut).  Against the hard 1e-3 cutoff
               # with m3_joint_jlevel_w3: ground-state force 17.5 vs 20.0 meV/A (lower for 45 of 50 complexes; the large
               # Sc complexes MOMKIJ / DACHEY / JOCFAL higher), UKS state forces 2-3 meV/A lower, TDA and dSCF unchanged,
               # forces consistent with the energy (FD ~1 vs 13-14 meV/A) and no energy jumps in dynamics.  The hard
               # cutoff stays available (MLES_LINDEP_MODE=hard MLES_LINDEP_THRESHOLD=1e-3).  M1 keeps its own rule.
               smooth_profile=None, smooth_width=None, smooth_shift=None, lindep_mode="smooth", smooth_min_atoms="0",
               lindep_threshold="auto", auto_lindep_threshold=None, one_electron="local", k0_mode="pair_ri",
               # 2x chunk / work budgets (MLES_WORK_SCALE; constant-size temporaries, no O(N^2) term): fewer launches
               # in the context and force passes, 97-atom S1 MD step 17.5 -> 16.8 s for +0.7 GiB peak (H200, results
               # within the run-to-run scatter); 4x gains nothing more.  Transition-metal complexes are < ~150 atoms.
               work_scale="2",
               # ADIIS + CDIIS far from convergence (scripts/qm9_cs_dense_scf.py, MLES_SCF_ADIIS): cold free-atom starts
               # of Fe(II) / Sc complexes left plain CDIIS in a limit cycle (MATHAT 115 builds through the level-shift
               # fallback, VADTIH 64, EDIRAN 45 -> 21, 21, 19); below rms 1e-3 the iteration is plain CDIIS
               scf_adiis="1",
               # S0 force Lagrangian at the SCF's converged input density with its own Fock (scripts/qm9_cs_excited_force,
               # MLES_S0_FORCE_DENSITY): no Fock build at the output density; closer to a 1e-9 SCF than the output density
               s0_force_density="input",
               # the data-centre SCF paths (CUDA-graph Fock builds without the low-rank THC factor,
               # FP64 iteration eigh) are M1 settings: the TM SCFs keep their validated path (cold Fe(II) / Sc complexes
               # are sensitive to the SCF trajectory)
               scf_fock_graph="0", scf_fp64_eigh="0",
               # spoke-head tapes (memory for compute, M1 default below 16384 spokes): the TM evaluations target 24-32 GB
               # cards, the head stays checkpointed
               spoke_checkpoint_above="0",
               # compiled wB97X-D point partials: an M1 (wB97X-D restricted adapter) path; TM transfers keep the eager one
               xc_compiled="0",
               # dc_speed2 (M1 data-centre speed): TM keeps its validated numerics
               scf_purify="0", geometry_fused="0", skip_zero_slices="0", shared_ao_cache="0",
               b97_response_compiled="0", cell_ao_table="0", ok_compile="0", k_chart_tape="0",
               trunk_tape_atoms="0", pair_ri_retain="0", tda_mo_compile="0", timing_sync="1",
               local_batch_cache="0", k_duals_compile="0", reuse_kq="0", thc_share_coupling="0",
               release_empty_cache="1",
               # dc_speed3: TM keeps its force assembly order and the original trunk chunking
               force_defer_sync="0", trunk_chunk_one_sync="0", trunk_plain_linear="0",
               # m1_linear: the TM transfers keep the MO-chart actions, the memory-gated MO-point kernel, the
               # full THC layout and pair list and IEEE FP32 GEMMs
               k_tda_form="mo", cphf_k_form="mo", b97_mo_cost="0", k_column_screen="off", k_dual_column_screen="off",
               k_pair_screen="0", k_gemm="fp32", tiled_ao_cache="4", tiled_geometry_cache="2",
               # m1_farfield: the TM family keeps the FP32 + refinement overlap eigh above 3000 AOs (the setting
               # of the test-7 runs with both near-null treatments) and the force pass's energy readout
               overlap_eigh="fp32", energy_readout="runtime",
               # and its THC pair list, the single-tier Becke row screen and the force pass's leaf adjoints / FP64
               # saved point-pass densities (the memory paths matter above ~1000 atoms; TM complexes are < 150)
               k_far_field="off", becke_row_tiers="0", force_analytic_adjoints="0", tiled_save_work="0",
               # m1_phase3: the TM transfers keep the one-pass force Lagrangian (the split form acts only in
               # the live-geometry rebuild regime above ~600-1000 atoms anyway)
               force_split="0", tda_k_diagonal_mo="0", trunk_target_chunk_patch="0",
               # m1_phase4: the TM transfers keep the single-program THC pair kernel and its launch table, and
               # the recomputed cell-J near-field blocks
               k_tda_mo_split="1", k_tda_mo_config="v1", cphf_k_fused_form="0", cell_j_near_cache="0",
               tda_start="0", davidson_lowmem="0", davidson_precond_shift="0",
               # m1_phase5: the TM transfers keep the eager pair-RI tables and partial sums, the evaluator's
               # batch padding, the eager trunk and the eager AO-kernel gathers
               pair_ri_compile="0", pair_ri_mm_batched="0", pair_ri_batch_waste="1.3", trunk_compile="0",
               ao_gather_fused="0", pair_ri_pool_large="0", k_ao_triton="0"),
}

# The TM family's pins of M1 numerics, in groups.  Each group can be lifted (the TM family then takes M1's value of
# every key in it) with MLES_TM_LIFT=<group>,<group>,... or "all"; MLES_TM_LIFT=none keeps every pin.  The validated
# per-model physics choices (functional, basis, tables, the near-null treatment, smooth_taus, ADIIS, the S0 force at
# the input density) are not in any group.
TM_PIN_GROUPS = {
    "work_scale": ("work_scale",),
    "dc_speed": ("scf_fock_graph", "scf_fp64_eigh", "spoke_checkpoint_above", "xc_compiled"),
    "dc_speed2": ("scf_purify", "geometry_fused", "skip_zero_slices", "shared_ao_cache", "b97_response_compiled",
                  "cell_ao_table", "ok_compile", "k_chart_tape", "trunk_tape_atoms", "pair_ri_retain", "tda_mo_compile",
                  "timing_sync", "local_batch_cache", "k_duals_compile", "reuse_kq", "thc_share_coupling",
                  "release_empty_cache"),
    "dc_speed3": ("force_defer_sync", "trunk_chunk_one_sync", "trunk_plain_linear"),
    "m1_linear": ("k_tda_form", "cphf_k_form", "b97_mo_cost", "k_column_screen", "k_dual_column_screen",
                  "k_pair_screen", "k_gemm", "tiled_ao_cache", "tiled_geometry_cache"),
    "m1_farfield": ("overlap_eigh", "energy_readout", "k_far_field", "becke_row_tiers", "force_analytic_adjoints",
                    "tiled_save_work"),
    "m1_phase3": ("force_split", "tda_k_diagonal_mo", "trunk_target_chunk_patch"),
    "m1_phase4": ("k_tda_mo_split", "k_tda_mo_config", "cphf_k_fused_form", "cell_j_near_cache", "tda_start",
                  "davidson_lowmem", "davidson_precond_shift"),
    "m1_phase5": ("pair_ri_mm_batched", "pair_ri_batch_waste", "trunk_compile", "ao_gather_fused",
                  "pair_ri_pool_large", "k_ao_triton"),
}
# Kept per model outside the groups: pair_ri_compile "0".  M1's "auto" compiles the K0 table kernels on data-centre GPUs
# below 100 atoms; with the 19-element def2-TZVP tables the inductor compile runs > 1 h in sympy range simplification
# on the H200 (in pair_ri_exchange._fit_chunk).
# Groups lifted by default for the TM family (MLES_TM_LIFT unset): all of them (the M3 results stay within the
# run-to-run scatter); MLES_TM_LIFT=none restores every pin.
TM_LIFT_DEFAULT = tuple(TM_PIN_GROUPS)


def tm_lifted_groups():
    """The TM pin groups lifted in this process (MLES_TM_LIFT, else TM_LIFT_DEFAULT)."""
    raw = os.environ.get("MLES_TM_LIFT")
    if raw is None:
        return tuple(TM_LIFT_DEFAULT)
    names = [n.strip() for n in raw.split(",") if n.strip()]
    if names in (["none"], ["0"], []):
        return ()
    if names in (["all"], ["1"]):
        return tuple(TM_PIN_GROUPS)
    unknown = [n for n in names if n not in TM_PIN_GROUPS]
    if unknown:
        raise ValueError(f"MLES_TM_LIFT: unknown pin groups {unknown} (known: {sorted(TM_PIN_GROUPS)})")
    return tuple(names)


ENV = dict(functional="MLES_FUNCTIONAL", free_atoms="MLES_FREE_ATOMS", j_grid="MLES_J_GRID", ml_j="MLES_ML_J",
           pair_ri_tables="MLES_PAIR_RI_TABLES", pair_ri_fit_cutoff="MLES_PAIR_RI_FIT_CUTOFF",
           pair_ri_metric_extension="MLES_PAIR_RI_METRIC_EXTENSION", smooth_taus="MLES_SMOOTH_TAUS",
           smooth_profile="MLES_SMOOTH_PROFILE", smooth_width="MLES_SMOOTH_WIDTH", smooth_shift="MLES_SMOOTH_SHIFT",
           lindep_mode="MLES_LINDEP_MODE", smooth_min_atoms="MLES_SMOOTH_MIN_ATOMS",
           lindep_threshold="MLES_LINDEP_THRESHOLD",
           auto_lindep_threshold="MLES_AUTO_LINDEP_THRESHOLD", work_scale="MLES_WORK_SCALE",
           scf_adiis="MLES_SCF_ADIIS", s0_force_density="MLES_S0_FORCE_DENSITY",
           scf_fock_graph="MLES_SCF_FOCK_GRAPH", scf_fp64_eigh="MLES_SCF_FP64_EIGH",
           spoke_checkpoint_above="MLES_SPOKE_CHECKPOINT_ABOVE", xc_compiled="MLES_XC_COMPILED",
           scf_purify="MLES_SCF_PURIFY", geometry_fused="MLES_TILED_GEOMETRY_FUSED",
           skip_zero_slices="MLES_TILED_SKIP_ZERO_SLICES", shared_ao_cache="MLES_SHARED_AO_CACHE",
           b97_response_compiled="MLES_B97_RESPONSE_COMPILED", cell_ao_table="MLES_CELL_AO_TABLE_GB",
           ok_compile="MLES_OK_COMPILE", k_chart_tape="MLES_K_CHART_TAPE_ATOMS",
           trunk_tape_atoms="MLES_TRUNK_TAPE_ATOMS", pair_ri_retain="MLES_PAIR_RI_RETAIN_GB",
           tda_mo_compile="MLES_TDA_MO_COMPILE", timing_sync="MLES_TIMING_SYNC",
           local_batch_cache="MLES_LOCAL_BATCH_CACHE", k_duals_compile="MLES_K_DUALS_COMPILE",
           reuse_kq="MLES_REUSE_KQ", thc_share_coupling="MLES_THC_SHARE_COUPLING",
           release_empty_cache="MLES_RELEASE_EMPTY_CACHE", force_defer_sync="MLES_FORCE_DEFER_SYNC",
           trunk_chunk_one_sync="MLES_TRUNK_CHUNK_ONE_SYNC", trunk_plain_linear="MLES_TRUNK_PLAIN_LINEAR",
           k_tda_form="MLES_K_TDA_FORM", cphf_k_form="MLES_CPHF_K_FORM", b97_mo_cost="MLES_TDA_B97_MO_COST",
           k_column_screen="MLES_K_COLUMN_SCREEN", k_dual_column_screen="MLES_K_DUAL_COLUMN_SCREEN",
           k_pair_screen="MLES_K_PAIR_SCREEN", k_gemm="MLES_K_GEMM", tiled_ao_cache="MLES_TILED_AO_CACHE_GB",
           tiled_geometry_cache="MLES_TILED_GEOMETRY_CACHE_GB", overlap_eigh="MLES_OVERLAP_EIGH",
           energy_readout="MLES_ENERGY_READOUT", k_far_field="MLES_K_FAR_FIELD", becke_row_tiers="MLES_BECKE_ROW_TIERS",
           force_analytic_adjoints="MLES_FORCE_ANALYTIC_ADJOINTS", tiled_save_work="MLES_TILED_SAVE_WORK",
           force_split="MLES_FORCE_SPLIT", tda_k_diagonal_mo="MLES_TDA_K_DIAGONAL_RANGE_ANG_MO",
           trunk_target_chunk_patch="MLES_TRUNK_TARGET_CHUNK_PATCH", k_tda_mo_split="MLES_K_TDA_MO_SPLIT",
           k_tda_mo_config="MLES_K_TDA_MO_CONFIG", cphf_k_fused_form="MLES_CPHF_K_FUSED_FORM",
           cell_j_near_cache="MLES_CELL_J_NEAR_CACHE", tda_start="MLES_TDA_START", davidson_lowmem="MLES_DAVIDSON_LOWMEM",
           davidson_precond_shift="MLES_DAVIDSON_PRECOND_SHIFT", pair_ri_compile="MLES_PAIR_RI_COMPILE",
           pair_ri_mm_batched="MLES_PAIR_RI_MM_BATCHED", pair_ri_batch_waste="MLES_PAIR_RI_BATCH_WASTE",
           trunk_compile="MLES_TRUNK_COMPILE", ao_gather_fused="MLES_AO_GATHER_FUSED",
           pair_ri_pool_large="MLES_PAIR_RI_POOL_LARGE_GB", k_ao_triton="MLES_K_AO_TRITON")


_STATES = {}     # checkpoint path -> loaded state, between prepare_runtime and load_runtime_model

# environment defaults scripts/train_qm9_cs.py sets at import for its trainer (restored around the M1 model load)
_TRAINER_COMPILE_FLAGS = ("MLES_SH_COMPILE", "MLES_BECKE_COMPILE")


def _load_state(checkpoint):
    import torch
    if isinstance(checkpoint, dict):
        return checkpoint
    key = str(Path(checkpoint).expanduser().resolve())
    if key not in _STATES:
        _STATES[key] = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return _STATES[key]


def model_family(state):
    """"tm" for a train_tm_cs.py checkpoint (its model carries the elements record: species, basis, functional),
    "m1" for the organic model (train_qm9_cs.py)."""
    elements = state.get("model", {}).get("elements") if isinstance(state.get("model"), dict) else None
    return "tm" if elements is not None else "m1"


def _resolve(name, checkpoint):
    """An existing path for a data file: as given, next to the checkpoint, or by basename in the data roots."""
    if name is None:
        return None
    candidates = [Path(name).expanduser()]
    base = Path(name).name
    if checkpoint is not None and not isinstance(checkpoint, dict):
        candidates.append(Path(checkpoint).expanduser().resolve().parent / base)
    from scripts.data_files import data_roots
    roots = data_roots() + list(DATA_ROOTS)
    candidates += [Path(r).expanduser() / base for r in roots]
    for path in candidates:
        if path.exists():
            return str(path)
    raise FileNotFoundError(f"runtime data file {name!r} not found (looked next to the checkpoint, in "
                            f"MLES_DATA_ROOTS and in {DATA_ROOTS})")


def runtime_settings(checkpoint, state=None):
    """The runtime settings record of a checkpoint (path or loaded state): family defaults, then the checkpoint's own
    ``runtime_settings`` / elements record, with data files resolved to existing paths.  Explicit environment
    variables are not consulted here (see apply_runtime_settings)."""
    state = _load_state(checkpoint) if state is None else state
    family = model_family(state)
    settings = dict(FAMILY_DEFAULTS[family], family=family)
    if family == "tm":
        elements = state["model"]["elements"]
        settings["basis"] = str(elements.get("basis", settings["basis"]))
        settings["functional"] = str(elements.get("functional", settings["functional"]))
        # the bank the model was trained with, when it is reachable (else the family default by basename)
        trained = state.get("args", {}).get("free_atoms")
        if trained is not None:
            settings["free_atoms"] = str(trained)
    settings.update(state.get("runtime_settings") or {})
    if family == "tm":
        lifted = tm_lifted_groups()
        for group in lifted:
            for key in TM_PIN_GROUPS[group]:
                settings[key] = FAMILY_DEFAULTS["m1"].get(key)
        settings["tm_lifted"] = ",".join(lifted)
    # comparison modes for any entry point: MLES_ONE_ELECTRON=dense, MLES_K0_MODE=exact
    settings["one_electron"] = os.environ.get("MLES_ONE_ELECTRON", settings["one_electron"])
    settings["k0_mode"] = os.environ.get("MLES_K0_MODE", settings["k0_mode"])
    if family == "m1" and state.get("j_master") is not None and not isinstance(checkpoint, dict):
        # an M1 checkpoint of a joint run (train_qm9_cs --components ...,jgrid) holds its J grid: that grid, not the
        # separate J-grid file of the staged checkpoints
        settings["j_grid"] = "<checkpoint>"
    if settings.get("j_grid") == "<checkpoint>":
        if isinstance(checkpoint, dict):
            raise ValueError("a TM model's J grid is its own checkpoint: pass the checkpoint path")
        settings["j_grid"] = str(checkpoint)
    elif isinstance(settings.get("j_grid"), (tuple, list)):      # candidate names: the first one found, else none
        found = None
        for name in settings["j_grid"]:
            try:
                found = _resolve(name, checkpoint)
                break
            except FileNotFoundError:
                continue
        settings["j_grid"] = found
    settings["step"] = state.get("step")
    for key in ("free_atoms", "pair_ri_tables"):
        if settings.get(key) is not None:
            try:
                settings[key] = _resolve(settings[key], checkpoint)
            except FileNotFoundError:
                if key == "free_atoms" and family == "tm":     # trained path gone: the family bank by name
                    settings[key] = _resolve(FAMILY_DEFAULTS["tm"]["free_atoms"], checkpoint)
                else:
                    # pair-RI tables not on this machine: keep the name; a pair-RI context then fails on it (the
                    # exact-K0 comparison mode does not need them)
                    settings[key] = str(settings[key])
    return settings


def apply_runtime_settings(settings):
    """Fill the unset environment variables of the settings (explicit values win) and check the process-wide
    functional: the compiled THC kernels read MLES_FUNCTIONAL once at import."""
    for key, var in ENV.items():
        value = settings.get(key)
        if value is not None and var not in os.environ:
            os.environ[var] = str(value)
    trunk = (os.environ.get("MLES_TRUNK_TAPE_ATOMS") or "0").strip().lower()
    if trunk == "auto":
        # data-centre GPUs: tapes below 128 atoms (+1-4 GiB at 10-76 atoms, the force pass's block recomputation is
        # ~20-30 ms of host launches on the H200 node); other GPUs with >= 24 GiB: below 64 atoms (RTX 5090: frames
        # 1-4 % faster up to 49 atoms for <= +2.1 GiB; +4 GiB and 0.4 % at 76 atoms)
        from scripts.cuda_graph_replay import datacentre_gpu
        import torch
        if datacentre_gpu():
            trunk = "128"
        elif torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 24 * 2**30:
            trunk = "64"
        else:
            trunk = "0"
    if (os.environ.get("MLES_TRUNK_PLAIN_LINEAR") or "").strip().lower() == "auto":
        from scripts.cuda_graph_replay import datacentre_gpu
        os.environ["MLES_TRUNK_PLAIN_LINEAR"] = "1" if datacentre_gpu() else "0"
    if int(float(trunk)) > 0 and "NAO_EQUIFORMER_CHECKPOINT_MIN_NODES" not in os.environ:
        # memory for compute: no block recomputation in the force backward below this size
        os.environ["NAO_EQUIFORMER_CHECKPOINT_MIN_NODES"] = str(int(float(trunk)) + 1)
    if os.environ.get("MLES_FUNCTIONAL", "wb97xd").strip().lower() != settings["functional"]:
        raise ValueError(f"MLES_FUNCTIONAL={os.environ.get('MLES_FUNCTIONAL')!r} but the {settings['family']} "
                         f"checkpoint was trained for {settings['functional']!r}")
    thc = sys.modules.get("scripts.qm9_k_thc_linear")
    if thc is not None:
        from model.functional_spec import SPECS
        spec = SPECS[settings["functional"]]
        if (thc._X_FULL, thc._X_LR) != (spec.exchange_full, spec.exchange_long_range):
            raise RuntimeError("scripts.qm9_k_thc_linear was imported for another functional: load the runtime model "
                               "before importing the runtime modules")
    effective = {key: os.environ.get(var) for key, var in ENV.items()}
    return dict(settings, effective_environment=effective)


def _build_tm(state, device):
    from types import SimpleNamespace
    had_flag = "FOCK_INFERENCE_DISABLE_GPU4PYSCF" in os.environ
    from scripts.train_tm_cs import build_model           # (sets FOCK_INFERENCE_DISABLE_GPU4PYSCF at import)
    if not had_flag:
        os.environ.pop("FOCK_INFERENCE_DISABLE_GPU4PYSCF", None)
    args = SimpleNamespace(**{**dict(element_shells=None, k_identity=True), **state["args"]})
    os.environ["MLES_BECKE_ITERATIONS"] = "3"
    model = build_model(args, device)
    model.load_state_dict(state["model"])
    for module in model.modules().values():
        module.requires_grad_(False)
    model.trunk.eval()
    if model.j_cell is None:
        # the training J (train_tm_cs.j_cell): parameter-free full-range Gaussian-cell Coulomb on the learned J grid,
        # AO-charge correction (configure() sets the charge mode from the J-grid checkpoint)
        from scripts.qm9_gaussian_cell_j import GaussianCellJ
        model.j_cell = GaussianCellJ(0.0, 1.0, True, points="b97", charge="ao")
    return model


def _is_m1_j_grid(path):
    """True for an M1 J grid: the staged J-grid file or the M1 checkpoint of test-suite/common/env.sh (M1_CKPT)."""
    if not path:
        return False
    if Path(path).name in FAMILY_DEFAULTS["m1"]["j_grid"]:
        return True
    m1 = os.environ.get("M1_CKPT")
    return bool(m1) and Path(path).resolve() == Path(m1).resolve()


def prepare_runtime(checkpoint, j_mode="learned"):
    """Settings of the checkpoint applied to the environment (explicit variables win).  Call it before importing the
    runtime modules when the entry point does not know the model family in advance (MLES_FUNCTIONAL is read at
    import); load_runtime_model calls it again (idempotent, the state is cached)."""
    state = _load_state(checkpoint)
    settings = runtime_settings(checkpoint, state)
    if j_mode == "exact":
        settings["j_grid"] = None
        os.environ.pop("MLES_J_GRID", None)
    elif settings["family"] == "tm" and _is_m1_j_grid(os.environ.get("MLES_J_GRID", "")):
        # test-suite/common/env.sh exports M1's J grid (the staged J-grid file, or the joint M1 checkpoint itself);
        # M3 carries its own (19 elements) in the checkpoint, and M1's (5 elements) cannot be attached to it
        os.environ.pop("MLES_J_GRID")
    return apply_runtime_settings(settings)


def load_runtime_model(checkpoint, *, device="cuda", mode="linear", j_mode="learned"):
    """(model, settings, options) of any ML-B97K+J checkpoint on the production runtime.

    ``j_mode`` "exact" (comparison mode) drops the learned J grid (MLES_J_GRID unset for this process).
    ``options`` is check_qm9_cs_linear_runtime.configure's dict (solver, lindep) with the settings' one_electron and
    k0_mode."""
    import torch
    # MLES_COMPILED_DONATED (default 0): compiled backwards without donated buffers.  The runtime's compiled kernels
    # under autograd (hub-spoke harmonics, Becke chunks, THC pair couplings) then accept retain_graph: a several-root
    # force Lagrangian backpropagates the ground terms with it (RuntimeError "compiled with non-empty donated buffers"
    # otherwise); the buffers only save memory inside the compiled backward
    if os.environ.get("MLES_COMPILED_DONATED", "0") != "1":
        import torch._functorch.config as functorch_config
        functorch_config.donated_buffer = False
    state = _load_state(checkpoint)
    settings = prepare_runtime(checkpoint, j_mode)
    device = torch.device(device)
    from scripts.check_qm9_cs_linear_runtime import configure
    if settings["family"] == "tm":
        model = _build_tm(state, device)
    else:
        from scripts.check_qm9_cs_dense_scf import load_model
        # load_model imports scripts.train_qm9_cs, whose import sets the trainer's MLES_SH_COMPILE=0 /
        # MLES_BECKE_COMPILE=0 defaults (eager kernels for its double-backward losses): the runtime keeps
        # whatever the caller set (unset: the compiled kernels).  Without this the M1 runtime runs its spherical
        # harmonics and both grids' Becke partitions eagerly: +10k kernel launches per 33-38-atom S1 frame.
        compile_flags = {k: os.environ.get(k) for k in _TRAINER_COMPILE_FLAGS}
        model = load_model(checkpoint)
        for k, v in compile_flags.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if not isinstance(checkpoint, dict):
        _STATES.pop(str(Path(checkpoint).expanduser().resolve()), None)
    options = configure(model, mode)
    if j_mode == "learned" and settings.get("j_grid") and getattr(model, "j_grid_master", None) is None:
        raise RuntimeError(f"the learned J grid {settings['j_grid']} was not attached")
    options = dict(options, k0_mode=settings["k0_mode"])
    if mode == "linear":
        options["one_electron"] = settings["one_electron"]
    return model, settings, options


def context_options(settings, options=None):
    """GeometryContext keyword arguments of the settings (one-electron path and K0)."""
    out = dict(one_electron=settings["one_electron"], k0_mode=settings["k0_mode"])
    if options is not None:
        out["one_electron"] = options.get("one_electron", out["one_electron"])
    return out


def release_compositions():
    """Drop the runtime's per-composition GPU caches: the pair-RI K0 evaluators (one per composition) and the local
    one-electron element tables (S_n tables, envelopes: one per element set and basis, ~0.5 GB for a def2-TZVP metal
    complex).  A stream of different compositions (evaluations over many TM complexes) would otherwise grow GPU memory
    without bound; MD of one composition keeps them.  The memory-mapped pair-RI tables stay."""
    from scripts import qm9_cs_runtime, qm9_local_one_electron
    cache = getattr(qm9_cs_runtime, "_PAIR_RI", None)
    if cache:
        for key in [k for k in cache if k != "tables"]:
            del cache[key]
        # the device copies of the element-pair tables (fits, metrics) the evaluators built: shared by the
        # compositions of one process, so a stream of TM complexes accumulated every pair it touched (GiBs).  They
        # move to pinned host memory (LRU within MLES_PAIR_RI_HOST_GB, default 8): the next composition reloads the
        # pairs it shares instead of rebuilding them
        tables = cache.get("tables")
        for runtime in (getattr(tables, "__dict__", {}).get("_runtime_cache") or {}).values():
            runtime.offload()
    qm9_local_one_electron._TABLES.clear()
    import torch
    torch.cuda.empty_cache()
