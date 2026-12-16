# 05 — Liquid water: radial distribution functions and infrared spectrum of the water model

Results in the paper: Fig. 3a and 3b (O–O radial distribution function and infrared spectrum) and the Methods table
of liquid-water properties.

One trajectory per method from the same configuration of 64 water molecules in a cubic cell of 12.42 Å (frame 0 of
deposited hydrated-electron trajectory 0) at 300 K with 0.5 fs steps: the water model (`m2c2oo_xc`, `m2c2oo_x`) and
the reference functional in CP2K 8.1 at converged settings (900 Ry, `REL_CUTOFF` 60, no density smoothing).

| | water model | CP2K |
|---|---|---|
| electronic structure | SCF at every step (orbital gradient 1e-5) | 900 Ry, `XC_SMOOTH_RHO NONE`, `XC_DERIV PW` |
| equilibration | 4,000 steps, Bussi thermostat, τ = 100 fs | 4,000 steps, CSVR thermostat, τ = 100 fs |
| production | to step 48,000, τ = 1 ps | to step 28,360, τ = 1 ps |
| dipole moment | Berry phase, every 2 steps | Berry phase, every step |

The first 3 ps are discarded. The infrared spectrum is the dipole-derivative autocorrelation function with the
harmonic quantum correction. Experimental references: infrared spectrum, Bertie and Lan, Appl. Spectrosc. 50, 1047
(1996) (`tex/paper/figures/data/water_ir_bertie_lan_1996.dat`); g_OO, X-ray diffraction at 295 K, Skinner et al.,
J. Chem. Phys. 138, 074506 (2013).

## Inputs

- The starting configuration is in `06_hydrated_electron/inputs/deposited_frames01.extxyz`:

      python -I test-suite/06_hydrated_electron/inputs/pack_si_frames.py \
          test-suite/06_hydrated_electron/inputs/deposited_frames01.extxyz si_frames.npz

- Model files `m2c2oo_xc`, `m2c2oo_x`, `m2_k0_tables` and `m2_rvv10_kernel` (`checkpoints.json`) and the architecture
  file `test-suite/common/inputs/m2_architecture_w64-qualify-o16-h8-a110.json`.

## Commands

Water model, equilibration and then production (the same command continues from `checkpoint.pt`):

    python -m scripts.pbeh40_fast_md si_frames.npz --si-id 0 --masses cp2k --thermostat bussi --temperature 300 \
        --dipole-every 2 --checkpoint-every 20 --output production_300K \
        --checkpoint <m2c2oo_xc> --exchange-checkpoint <m2c2oo_x> --k0-tables <m2_k0_tables> \
        --rvv10-kernel <m2_rvv10_kernel> --architecture-config test-suite/common/inputs/m2_architecture_w64-qualify-o16-h8-a110.json \
        --steps 4000 --tau-fs 100          # then the same with --steps 48000 --tau-fs 1000

CP2K, in restart segments on 48-core nodes:

    python -m scripts.cp2k_pbeh40_teacher segment --root md300 --si-npz si_frames.npz --walltime-s <seconds>
    srun cp2k.popt -i md300/seg_<k>/input.inp -o md300/seg_<k>/output.log
    python -m scripts.cp2k_pbeh40_teacher collect --root md300 --si-npz si_frames.npz ...

Analysis:

    python -m scripts.water_spectra --model production_300K --teacher teacher.npz --output spectra.json \
        --skip-ps 3 --plot-dir plots --exp-ir tex/paper/figures/data/water_ir_bertie_lan_1996.dat
    python -m scripts.water_test5_expected --spectra spectra.json --model-md production_300K \
        --out results          # not test-suite/05_water/expected, which holds the deposited files

## Expected results

`expected/summary.json` (the numbers below), `expected/gr.json` and `expected/ir.json`. Uncertainties are standard
errors over four contiguous blocks.

| quantity | water model | CP2K | experiment |
|---|---|---|---|
| production after the first 3 ps | 21.0 ps | 11.2 ps | |
| first g_OO peak: position / height | 2.71 Å / 3.50 ± 0.12 | 2.71 Å / 3.66 ± 0.02 | 2.80 Å / 2.57 |
| first g_OO minimum: position / height | 3.27 Å / 0.63 ± 0.04 | 3.27 Å / 0.51 ± 0.02 | 3.45 Å / 0.84 |
| first g_OO minimum over the span both runs cover | 0.54 ± 0.02 | 0.47 ± 0.02 | |
| infrared centroid, libration (300–1100 cm⁻¹) | 740 ± 7 | 745 ± 4 | 631 |
| infrared centroid, bend (1450–1900 cm⁻¹) | 1682 ± 1 | 1678 ± 2 | 1642 |
| infrared centroid, stretch (2800–4000 cm⁻¹) | 3523 ± 5 | 3509 ± 6 | 3384 |

A new trajectory samples different configurations, so the features of g(r) and of the infrared spectrum should agree
within about two block standard errors.
