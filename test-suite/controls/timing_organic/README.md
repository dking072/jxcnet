# Wall time of the organic model against GPU4PySCF and against interatomic potentials

Results in the paper: Fig. 1c (wall time of a ground-state SCF and of one S₁ energy and force against GPU4PySCF with
direct and with density-fitted integrals), the timings quoted in the Results, and Methods Fig. 6 (one ground-state
energy and force against two machine-learned interatomic potentials).

One S₁ calculation comprises the SCF, three TDA roots (four for pyrazine) and the analytic S₁ force, at
ωB97X-D/def2-SVPD. GPU4PySCF runs in double precision with the settings of the reference (direct Coulomb and exchange,
grid level 4) and with density fitting (def2-universal-jkfit). Every timed calculation is a cold start from the
free-atom density; compilation and kernel builds happen in an untimed first call. The model's time is the minimum of
six calls in two processes up to 76 atoms, of one call at 113–196 atoms and of two calls for the droplets; GPU4PySCF
is credited with its fastest call (one call at 113 and 118 atoms).

## Inputs

- `inputs/s1_frames_upto76.json`: pyrazine, methyl salicylate, 3-hydroxyflavone, ibuprofen, testosterone and
  atorvastatin (10–76 atoms);
- `inputs/s1_frames_large.json`, `inputs/s1_frames_teacher_large_{a,b}.json`: paclitaxel, erythromycin, valinomycin,
  Ala₁₆ and cyclosporin A (113–196 atoms);
- `inputs/s1_frames_droplets.json`: 3-hydroxyflavone in droplets of 91, 168 and 258 water molecules (301–802 atoms;
  4,000–10,511 basis functions), built by `scripts/build_solvated_droplets.py`.

## Commands

    source test-suite/common/env.sh
    python -m scripts.profile_m1_frames run $M1_CKPT inputs/s1_frames_upto76.json --output model_a.json --repeat 3
    python -m scripts.profile_m1_frames run $M1_CKPT inputs/s1_frames_large.json --output model_large.json --repeat 1
    python -m scripts.profile_m1_frames run $M1_CKPT inputs/s1_frames_droplets.json --output droplets.json --repeat 2
    python -m scripts.organics_force_audit run $M1_CKPT inputs/s1_frames_upto76.json \
        --output teacher.jsonl --engines teacher teacher_df --teacher-warm-max-atoms 30 --repeat 3

One ground-state energy and force, one process per method (MACE-POLAR-1-L in its own environment,
`scripts/mace_load.py`):

    frames="inputs/s1_frames_upto76.json inputs/s1_frames_large.json inputs/s1_frames_droplets.json"
    python -m scripts.time_s0_mlip_cost mace $frames --model polar-1-l --repeat 3 --large-atoms 300 \
        --large-repeat 2 --output f4_s0_mace_polar_1_l_b200.json
    python -m scripts.time_s0_mlip_cost equiformer $M1_CKPT $frames --repeat 3 --large-atoms 300 --large-repeat 2 \
        --output f4_s0_equiformer_v3_b200.json
    python -m scripts.time_s0_mlip_cost jxcnet $M1_CKPT $frames --repeat 3 --large-atoms 300 --large-repeat 2 \
        --warm-repeat 2 --output f4_s0_jxcnet_b200.json
    python -m scripts.time_s0_mlip_cost summarize f4_s0_*_b200.json

## Expected results (`expected/`)

S₁ calculation on one NVIDIA B200: the model (`f4_smooth_b200_{a,b}_upto76.json`, `f4_smooth_b200_large.json`) and
GPU4PySCF (`f4_teacher_rep3_upto76_b200.jsonl`, `f4_teacher_only_upto76_b200.jsonl`, `f4_upto76_b200.jsonl`,
`f4_large_teacher_{a,b}_b200.jsonl`, `f4_large_teacher_df_{a,b}_b200.jsonl`):

| molecule | atoms | model (s) | GPU4PySCF direct / model | GPU4PySCF density-fitted / model |
|---|---|---|---|---|
| pyrazine | 10 | 0.262 | 83 | 7.8 |
| methyl salicylate | 19 | 0.380 | 91 | 10.8 |
| 3-hydroxyflavone | 28 | 0.690 | 70 | 11.0 |
| ibuprofen | 33 | 0.670 | 58 | 9.5 |
| testosterone | 49 | 1.349 | 75 | 12.3 |
| atorvastatin | 76 | 4.412 | 112 | 14.9 |
| paclitaxel | 113 | 12.5 | 188 | out of memory |
| erythromycin | 118 | 11.7 | 120 | out of memory |

The SCF of GPU4PySCF with direct integrals takes 10–15 iterations up to 49 atoms, 21–32 for atorvastatin (three
calls of the same calculation), 23 for erythromycin and 49 for paclitaxel; with density fitting it takes 10–14. It
converges the energy to 10⁻¹⁰ Ha. The model takes 10–17 Fock builds, 10 or 11 from 33 atoms on, to a root mean square
of the occupied–virtual block of the Fock matrix of 5 × 10⁻⁷ Ha. The time of one iteration is the wall time of the SCF
with its set-up divided by the number of iterations (`timing.scf_s` and `timing.scf_cycles` for GPU4PySCF,
`timing.context_s + timing.scf_s` and `timing.fock_builds` for the model; the fastest call of each):

| molecule | atoms | model (s per iteration) | GPU4PySCF direct (s per iteration) | ratio | ratio of the whole SCF |
|---|---|---|---|---|---|
| pyrazine | 10 | 0.0126 | 0.376 | 30 | 30 |
| methyl salicylate | 19 | 0.0135 | 0.484 | 36 | 37 |
| 3-hydroxyflavone | 28 | 0.0200 | 0.604 | 30 | 29 |
| ibuprofen | 33 | 0.0240 | 0.581 | 24 | 29 |
| testosterone | 49 | 0.0445 | 1.01 | 23 | 29 |
| atorvastatin | 76 | 0.108 | 2.28 | 21 | 46 |
| paclitaxel | 113 | 0.303 | 7.15 | 24 | 105 |
| erythromycin | 118 | 0.285 | 6.81 | 24 | 50 |

Against density-fitted GPU4PySCF the model is 2.4–5.3 times faster per iteration and 2.4–6.7 times for the whole SCF.

The model alone at 162–196 atoms takes 28.9–35.9 s on the B200 and runs within the 32 GB of an RTX 5090
(`f4_smooth_rtx5090_large.json`).

Droplets on the B200 (`f4_smooth_b200_droplets.json`):

| system | atoms | basis functions | S₁ calculation (s) | ground state (s) |
|---|---|---|---|---|
| 3-hydroxyflavone + 91 H₂O | 301 | 4,000 | 65.4 | 11.0 |
| 3-hydroxyflavone + 168 H₂O | 532 | 7,001 | 182.2 | 28.2 |
| 3-hydroxyflavone + 258 H₂O | 802 | 10,511 | 366.8 | 56.8 |

One ground-state energy and force on the B200 (`f4_s0_{jxcnet,equiformer_v3,mace_polar_1_l}_b200.json`; the fastest
of three calls, two from 300 atoms on, after an untimed first call): the model takes 11–21 times as long as an
EquiformerV3 potential with the architecture of its trunk, and 4 times (10 atoms) to 300 times (802 atoms) as long
as MACE-POLAR-1-L; started from the converged density of the same geometry it takes 12–27% less time.
