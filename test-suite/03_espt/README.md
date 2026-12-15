# 03 — Excited-state intramolecular proton transfer in methyl salicylate

Results in the paper: Methods Fig. 9 (S₁ energy along the proton-transfer coordinate) and the table of proton-transfer
energetics.

Ground- and S₁-state energetics along the proton-transfer coordinate d = r(O–H) − r(H···O) with the organic model
(`m1_joint_6k`), with the model fine-tuned on proton-transfer geometries of other molecules (`m1pt_joint`), and with
the reference (GPU4PySCF ωB97X-D/def2-SVPD, TDA, grid level 4). Methyl salicylate is not in the fine-tuning data.

Protocol, identical for the models and the reference (ASE BFGS, fmax 0.02 eV/Å; S₁ is the lowest of three TDA roots):

- minima: the S₀ minimum; the vertical S₁ energy there; enol*, the S₁ minimum reached from the Franck–Condon point;
- scan: S₁-relaxed constrained scan of d from −0.8 to +1.0 Å in steps of 0.1 Å (19 points), with S₀ at the same
  geometries; the barrier is the highest scan point between enol* and keto* relative to the lowest S₁ point at d < 0;
- keto*: unconstrained S₁ optimization from the scan point at d = 0.4 Å, and its emission energy.

## Inputs

- `inputs/espt_methyl_salicylate_enol.json`: the enol starting geometry.
- `inputs/ms_m1_12A_result.json`: the geometries from which the runs of every stage start, so that the models and the
  reference relax the same starting structures.

## Commands (one GPU each)

    I=test-suite/03_espt/inputs
    export M1_MODEL=m1pt_joint; source test-suite/common/env.sh        # the organic model: M1_MODEL=m1_joint_6k
    python -m scripts.espt_methyl_salicylate $M1_CKPT --which model --stages minima scan keto \
        --scan -0.8 1.0 19 --keto-from-d 0.4 --start-from $I/ms_m1_12A_result.json --output ms_m1pt.json
    # reference (the checkpoint argument is required by the driver and not used)
    python -m scripts.espt_methyl_salicylate $M1_CKPT --which teacher --stages minima scan keto \
        --scan -0.8 1.0 19 --keto-from-d 0.4 --start-from $I/ms_m1_12A_result.json --output ms_teacher.json
    python scripts/summarize_espt.py --model ms_m1pt.json --teacher ms_teacher*.json --name MS --json ms.json

## Expected results

`expected/ms_{m1,m1pt}_result.json` (all stages) and `expected/ms_{m1,m1pt}_vs_teacher.json` (summaries; `m1` is the
organic model and `m1pt` the fine-tuned model). Energies in eV:

| quantity | organic model | fine-tuned model | reference |
|---|---|---|---|
| S₁ barrier on the scan | none | 0.066 | 0.058 |
| adiabatic S₁ (enol* minimum − S₀ minimum) | | 4.419 | 4.429 |
| keto* emission | no keto* minimum | 3.512 | 3.511 |

Without proton-transfer data the S₁ surface of the organic model along the transfer coordinate is too flat, with
neither a barrier nor a keto* minimum. Tolerances for a rerun: transition energies and barriers ± 0.005 eV.

## Held-out proton-transfer frames

The proton-transfer data are 668 geometries of 38 other molecules with intramolecular hydrogen bonds
(`data/third_party/m1_pt_frames/`): 578 geometries of 33 molecules are used for the fine-tuning, and the 90
geometries of the other five molecules are held out. `expected/held_out_frames/` holds these 90 geometries
(`frames_validation.json`; reference energies and forces in `teacher_scalars_validation.json`) with the
ground-state rows of the organic model (`pilot_val_m1.jsonl`) and of the fine-tuned model (`pilot_val_m1pt.jsonl`):

    python -m scripts.organics_force_audit run $M1_CKPT frames_validation.json --engines model --output pilot_val.jsonl
    python scripts/compare_pt_pilot.py --model pilot_val.jsonl --teacher teacher_scalars_validation.json \
        --frames frames_validation.json --json summary.json

`expected/held_out_frames/summary.json`, ground-state force RMSE in meV/Å:

| frames | number | organic model | fine-tuned model |
|---|---|---|---|
| shared proton (scan frames with \|d\| ≤ 0.2 Å) | 30 | 58.0 | 14.7 |
| scan frames with \|d\| ≥ 0.4 Å | 40 | 34.4 | 14.6 |
| minima | 10 | 18.9 | 13.8 |
