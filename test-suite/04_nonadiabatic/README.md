# 04 — Surface hopping: internal conversion in pyrazine and proton transfer in methyl salicylate

Results in the paper: Fig. 4a (state populations of pyrazine) and Fig. 4b (keto* population of methyl salicylate).

Curvature-driven trajectory surface hopping: fewest-switches hops from the curvature of the adiabatic energies,
velocity rescaling and energy-based decoherence (C = 0.1 Ha), with velocity-Verlet steps of 0.5 fs. The model and the
reference (GPU4PySCF ωB97X-D/def2-SVPD, TDA, grid level 4) run from identical Wigner initial conditions, so that the
comparison is paired. Pyrazine uses the organic model (`m1_joint_6k`); methyl salicylate uses the organic model and
the fine-tuned model (`m1pt_joint`). Driver: `scripts/nonadiabatic_ktsh.py`.

## Inputs

Wigner samples of the ground-state minimum at T = 0 (`numbers`, `x0_ang`, `positions_ang`, `velocities_au`,
`frequencies_cm`, `start_states`):

| file | system | samples | start state | settings |
|---|---|---|---|---|
| `inputs/pyrazine_conditions.json` | pyrazine | 64 | the brightest of the four lowest reference roots | 4 roots, 200 steps (100 fs) |
| `inputs/ms_conditions.json` | methyl salicylate, first draw | 64 | S₁ | 3 roots, 400 steps (200 fs) |
| `inputs/ms_conditions_reserved.json` | methyl salicylate, second draw | 128 | S₁ | as the first draw |

`inputs/ms_start_geometry.json` holds the starting geometry of methyl salicylate and the atoms of its hydrogen bond
(`roles: {o_phenol, h, o_carbonyl}`). The conditions are written by

    python -m scripts.nonadiabatic_ktsh prepare --output DIR --samples 64 --roots 4 --seed 0            # pyrazine
    python -m scripts.nonadiabatic_ktsh prepare --geometry ms_start_geometry.json --samples 64 --roots 3 --seed 0
    python -m scripts.nonadiabatic_ktsh prepare --geometry <minimum> --samples 192 --roots 1 --seed 1 --no-start-states

The second draw uses samples 0–127 of the last command.

## Commands

    I=test-suite/04_nonadiabatic/inputs
    export M1_MODEL=m1_joint_6k; source test-suite/common/env.sh     # the fine-tuned model: M1_MODEL=m1pt_joint
    # pyrazine, trajectory i
    python -m scripts.nonadiabatic_ktsh run --engine model --checkpoint $M1_CKPT \
        --conditions $I/pyrazine_conditions.json --output pyr_swarm --count 1 --task $i --steps 200 --dt-fs 0.5 \
        --roots 4 --warm --save-positions-every 10
    python -m scripts.nonadiabatic_ktsh run --engine teacher --conditions $I/pyrazine_conditions.json \
        --output pyr_swarm --count 1 --task $i --steps 200 --dt-fs 0.5 --roots 4 --warm --save-positions-every 10
    # methyl salicylate, trajectory i (second draw: ms_conditions_reserved.json with --hop-seed-base 1064)
    python -m scripts.nonadiabatic_ktsh run --engine model --checkpoint $M1_CKPT \
        --conditions $I/ms_conditions.json --initial-state 1 --output ms_swarm --count 1 --task $i --steps 400 \
        --dt-fs 0.5 --roots 3 --warm --save-positions-every 2
    python -m scripts.nonadiabatic_ktsh run --engine teacher --conditions $I/ms_conditions.json --initial-state 1 \
        --output ms_swarm --count 1 --task $i --steps 400 --dt-fs 0.5 --roots 3 --warm --save-positions-every 2
    # summaries
    python -m scripts.nonadiabatic_ktsh summarize --output pyr_swarm --steps 200 --dt-fs 0.5 --paired
    python scripts/summarize_ktsh_paired_bootstrap.py pyr_swarm --steps 200
    python scripts/summarize_ktsh_esipt.py --swarm ms_swarm --roles $I/ms_start_geometry.json --steps 400 \
        --json ms_ktsh_summary.json

Several jobs can share one output directory with `--count 64 --task 0 --stale-minutes 90`: each takes the next
unclaimed trajectory, and an interrupted job continues from its restart point.

## Expected results

### Pyrazine (64 paired trajectories)

`expected/pyrazine_ktsh_summary.json`, `expected/pyrazine_paired_bootstrap.json`:

| | model | reference | model − reference (paired 95% bootstrap) |
|---|---|---|---|
| S₁ fraction at 25 / 50 / 75 / 100 fs | 0.23 / 0.38 / 0.55 / 0.53 | 0.23 / 0.44 / 0.55 / 0.53 | +0.00 [−0.09, +0.09] / −0.06 [−0.19, +0.06] / +0.00 [−0.14, +0.14] / +0.00 [−0.19, +0.19] |
| S₀ fraction at 25 / 50 / 75 / 100 fs | 0.00 / 0.02 / 0.02 / 0.02 | 0.00 / 0.00 / 0.00 / 0.02 | +0.00 [+0.00, +0.00] / +0.02 [+0.00, +0.05] / +0.02 [+0.00, +0.05] / +0.00 [−0.05, +0.05] |
| S₂ fraction at 25 / 50 / 75 / 100 fs | 0.27 / 0.31 / 0.22 / 0.28 | 0.27 / 0.33 / 0.22 / 0.27 | +0.00 [−0.09, +0.08] / −0.02 [−0.14, +0.12] / +0.00 [−0.09, +0.09] / +0.02 [−0.11, +0.16] |
| S₃ + S₄ fraction at 25 / 50 / 75 / 100 fs | 0.50 / 0.30 / 0.22 / 0.17 | 0.50 / 0.23 / 0.23 / 0.19 | +0.00 [−0.09, +0.09] / +0.06 [−0.06, +0.19] / −0.02 [−0.14, +0.11] / −0.02 [−0.14, +0.12] |
| population of the bright states (S₃ and S₄) below one half | 15.5 fs | 14.0 fs | |

None of the 20 paired differences (the fractions of S₀, S₁, S₂ and S₃ + S₄ at the four times and averaged over the
run) has a 95% interval that excludes zero.

### Methyl salicylate (192 paired trajectories)

`expected/ms_{m1pt,m1}_ktsh_summary_192.json` (`m1pt`: the fine-tuned model; `m1`: the organic model). Trajectories
0–63 are the first draw and 64–191 the second. The keto* fraction is the fraction of trajectories with d > 0 at that
time.

| | reference | fine-tuned model | paired difference | organic model | paired difference |
|---|---|---|---|---|---|
| proton transfer within 200 fs | 0.77 [0.71, 0.83] | 0.78 [0.72, 0.84] | +0.01 [−0.05, +0.06] | 0.92 [0.88, 0.95] | +0.15 [+0.08, +0.20] |
| keto* fraction at 50 fs | 0.35 | 0.32 | −0.03 [−0.07, +0.02] | 0.45 | +0.10 [+0.04, +0.17] |
| keto* fraction at 100 fs | 0.38 | 0.36 | −0.02 [−0.08, +0.05] | 0.39 | +0.01 [−0.07, +0.10] |
| keto* fraction at 150 fs | 0.32 | 0.36 | +0.04 [−0.05, +0.12] | 0.35 | +0.03 [−0.06, +0.11] |
| keto* fraction at 200 fs | 0.31 | 0.36 | +0.06 [−0.03, +0.14] | 0.34 | +0.03 [−0.05, +0.11] |
| median time of the first transfer (fs) | 39.5 | 43.5 | median +1.0 over 135 pairs | 39.0 | median −1.0 over 141 pairs |
