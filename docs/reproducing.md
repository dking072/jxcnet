# Reproducing the paper

The numbers of the paper come from the directories of [`test-suite/`](../test-suite/); a few figure panels are drawn
from the extracts in `tex/paper/figures/data/` (below). Each directory of the test suite holds

- `README.md`: the protocol, the commands and the expected numbers;
- `inputs/`: geometries, initial conditions and manifests, as text;
- `expected/`: the outputs the commands produced.

The figure script reads only committed files: these `expected/` outputs and the extracts.

There are two levels of reproduction: the figures from the committed outputs (CPU, minutes), and rerunning a test to
regenerate its `expected/` files (GPU; minutes to days, see each README). The reference data of three of them are
deposited with the model files (`test-suite/checkpoints.json`), so that the errors of each model on its held-out set
can be recomputed without regenerating the reference: `qm9_test_references` (`T/00_qm9_test100/`),
`tmqm_test_references` (`T/07_tmqm/`) and `water_test_references` (`C/water_model_accuracy/`).

## Figures from committed data

    export PYTHONPATH=$PWD
    python scripts/plot_paper_figures.py all          # the paper's figures -> tex/paper/figures/
                                                      # (and tex/paper/figures/data/numbers.json: every number shown)
    cd tex/paper && make                              # references and main.pdf (tectonic)

`tex/paper/figures/data/` holds small extracts written from run directories that are not in the repository (one
configuration of liquid water, densities of the hydrated electron, absorption spectra, open-shell forces).

## Where each result comes from

`T/` is `test-suite/` and `C/` is `test-suite/controls/`.

| item | content | directory |
|---|---|---|
| Fig. 1b | learned against standard grids, organic model | `C/grids_organic/` |
| Fig. 1c | wall time against GPU4PySCF | `C/timing_organic/` |
| Fig. 2a | ΔSCF energies: GMTKN55; tmQM | `T/02_gmtkn55_ipea/`, `T/07_tmqm/` |
| Fig. 2b | forces of ground, excited, oxidized, reduced and triplet states | `T/00_qm9_test100/`, `T/07_tmqm/` |
| Fig. 2c | QUEST excitation energies; HOMO and LUMO energies | `T/01_quest/`, `T/07_tmqm/`; QUEST orbital energies: `tex/paper/figures/data/uvvis_spectra.json` (`orbitals.quest`) |
| Fig. 2d, 2e | absorption spectra and oscillator strengths; TDA excitation energies of tmQM complexes by metal | `tex/paper/figures/data/uvvis_spectra.json` (see below), `T/07_tmqm/` |
| Fig. 3a, 3b | liquid water: radial distribution function and infrared spectrum | `T/05_water/` |
| Fig. 3c | wall time of one MD step | `C/water_md_step_timing/` |
| Fig. 3d, 3e | hydrated electron: mechanisms and survival on S₁ | `T/06_hydrated_electron/` |
| Fig. 4a, 4b | surface hopping in pyrazine and methyl salicylate | `T/04_nonadiabatic/` |
| Methods Fig. 5 | learned against standard grids, transition-metal and water models | `C/grids_transition_metal/`, `C/water_model_accuracy/` |
| Methods Fig. 6 | cost against interatomic potentials | `C/timing_organic/` |
| Methods Fig. 7 | training on the labels of the summed terms | `C/label_sets/` |
| Methods Fig. 8 | other basis sets | `C/basis_sets/` |
| Methods Fig. 9 | proton-transfer scan of methyl salicylate | `T/03_espt/` |
| Table of the water model | errors on held-out configurations; wall time per MD step | `C/water_model_accuracy/`, `C/water_md_step_timing/`, `T/06_hydrated_electron/` |
| Table of liquid water | radial distribution functions and infrared bands | `T/05_water/` |
| Table of proton-transfer energetics | barrier and transition energies of methyl salicylate | `T/03_espt/` |
| Table of the three models | functional, basis set, data set, numbers of structures, grid sizes | `test-suite/checkpoints.json`, `docs/training.md` |
| Methods text | rotational invariance | `C/rotational_invariance/`, `C/water_model_accuracy/` |
| Methods text | energy conservation and finite differences | `C/energy_conservation_organic/`, `C/energy_conservation_water/` |
| Methods text | unseen ring frameworks; larger molecules | `C/unseen_ring_frameworks/`, `C/large_molecules/` |
| Methods text | wall time of one SCF iteration | `C/timing_organic/` |
| Methods text | forces of the molecular species of the GMTKN55 subsets | `T/02_gmtkn55_ipea/` |
| Methods text | broken-symmetry states of the complexes with an unstable reference; triplets of the validation complexes | `T/07_tmqm/` |
| Methods text | held-out proton-transfer frames | `T/03_espt/` |
| Methods text | free-atom exchange tables of other basis sets | `C/basis_sets/` |

The absorption spectra and oscillator strengths of Fig. 2d (QM9 test molecules, *p*-nitroaniline, free-base porphine
and the tmQM test complexes) and the orbital energies of the QUEST molecules are runs of
`scripts/uvvis_oscillators.py` for the model and for the reference (usage in its header), collected by

    python scripts/plot_paper_figures.py extract-uvvis --uvvis-dir <runs> --tm-labels <tmQM transfer labels>

into `tex/paper/figures/data/uvvis_spectra.json` (`sets.qm9`, `sets.tmqm`, `showcase`, `orbitals.quest`).

## Hardware

Accuracy numbers do not depend on the GPU beyond the tolerances stated in each README (single-precision grid passes
and nondeterministic reductions: forces to a few 0.1 meV/Å, roots to about 1 meV). Speed ratios are ratios within one job
on one GPU and depend on the class of GPU; the timing protocol is in the Methods.
