# Energy conservation and finite differences of the forces

Results in the paper: the Methods paragraph on energy conservation (ground-state dynamics of two QM9 molecules at
constant energy, and finite differences of the energy against the analytic forces).

## Finite differences of the ground-state energy

`scripts/check_fd_step_scan.py` solves the ground-state energy from a cold SCF at x₀ ± h·u for h = 0.0025, 0.005,
0.01, 0.02 and 0.04 bohr along four random directions u, twice at every geometry, and compares the central
difference with the analytic force:

    python -m scripts.check_fd_step_scan run $M1_CKPT --geometry <frames.json> --tag <tag> --output scan.jsonl
    python -m scripts.check_fd_step_scan summarize scan.jsonl

`summarize` separates the deviation into a force term that is not the derivative of the energy and the roughness of
the energy between neighbouring geometries, which comes from the rounding of the single-precision operators.

Expected: `expected/fd_scan/` (`fdscan_m1_*.jsonl`: the organic model; `fdscan_m3_GIJGUC.jsonl`: the transition-metal
model; `summary_steps.json`).

| system (atoms) | energy roughness (Ha) | force term (meV/Å) | analytic − finite difference, largest of four directions at 0.0025 / 0.005 / 0.01 / 0.02 / 0.04 bohr (meV/Å) |
|---|---|---|---|
| QM9 molecule 000121 (13) | 3.7–5.4 × 10⁻⁷ | −0.60 to −0.03 | 5.6 / 4.0 / 1.8 / 1.4 / 3.8 |
| methyl salicylate (19) | 1.0–3.0 × 10⁻⁶ | −1.61 to +2.14 | 27.8 / 10.3 / 8.6 / 6.0 / 3.4 |
| atorvastatin (76) | 4–7 × 10⁻⁷ | −1.1 to +0.1 | 8.7 / 6.9 / 3.0 / 2.3 / 0.8 |
| tmQM complex GIJGUC (71) | 0.5–4 × 10⁻⁷ | −0.5 to +0.2 | 4.7 / 3.5 / 1.4 / 1.2 / 0.4 |

The analytic force is the derivative of the energy to within 2.1 meV/Å along every direction (for methyl salicylate
the fitted force term has an uncertainty of 0.6–1.7 meV/Å, the roughness divided by twice the root sum of squares of
the steps); the remaining deviation of a central difference is the roughness of the energy divided by twice the step.

## Ground-state dynamics at constant energy

Two molecules of `inputs/m1_c5_qm9_s1_frames.json` (QM9 molecules 000121, 13 atoms, and 000568, 16 atoms) are
propagated on S₀ for 10,000 velocity-Verlet steps of 0.5 fs (5 ps), with velocities drawn at 300 K and a cold SCF at
every step:

    python -m scripts.check_lindep_dynamics $M1_CKPT --geometry inputs/m1_c5_qm9_s1_frames.json --tag qm9_000121 \
        --steps 10000 --dt-fs 0.5 --temperature 300 --lindep-mode smooth --resume \
        --output nve_qm9_000121_10000.jsonl                         # and qm9_000568
    python -m scripts.controls_m1_figures c5-nve qm9_000121=expected/nve_qm9_000121_10000.jsonl.gz \
        qm9_000568=expected/nve_qm9_000568_10000.jsonl.gz --geometries inputs/m1_c5_qm9_s1_frames.json \
        --json m1_c5_nve.json

Expected: `expected/nve_qm9_*_10000.jsonl.gz` (energies rounded to 10⁻¹⁰ Ha) and `expected/m1_c5_nve.json`.

| | molecule 000121 | molecule 000568 |
|---|---|---|
| drift of the conserved energy over 5 ps (mHa/ps) | −0.0014 | −0.0005 |
| RMS fluctuation about the line (mHa) | 0.009 | 0.016 |
