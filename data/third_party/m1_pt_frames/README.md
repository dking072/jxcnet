# Proton-transfer geometries for the fine-tuning of the organic model

These geometries are our own. Thirty-eight molecules with an intramolecular O–H···O, O–H···N or N–H···O/N hydrogen
bond are chosen by SMILES in `scripts/build_pt_pilot.py`. The starting conformers are RDKit ETKDG + MMFF geometries
with the hydrogen bond formed (`data/manifests/pt_pilot/<name>.json`). The frames are geometries of the organic
model (`scripts/espt_methyl_salicylate.py --stages minima scan scan0`): the S₀ minimum, the S₁-relaxed minimum,
S₁- and S₀-relaxed constrained scans along d = r(X–H) − r(H···Y) from −0.6 to +0.6 Å, and two random displacements of
the S₀ minimum. The manifest is written by `scripts/build_pt_pilot_manifest.py`. Methyl salicylate is not among the
molecules.

## File

`pt_frames668.extxyz`: 668 frames, 578 for training (33 molecules) and 90 held out (five whole molecules:
aminophenylbenzoxazole, hbi, hydroxypicolinic_acid, o_vanillin and tropolone). Extended XYZ (Å). Keys: `id`,
`molecule`, `frame` (`s0min`, `s1min`, `s1scan_d±x.x`, `s0scan_d±x.x`, `rattle0/1`), `split`, `charge` and
`multiplicity`. The fine-tuning is described in `docs/training.md`, and the held-out frames are evaluated in
`test-suite/03_espt/`.
