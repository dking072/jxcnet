# Environment

## Python environment

Python 3.12.5 with:

| package | version |
|---|---|
| torch | 2.11.0+cu128 (2.11.0+cu126 on V100 and other sm_70 GPUs: the cu128 wheels have no sm_70 kernels) |
| torch-geometric | 2.8.0 |
| e3nn | 0.5.8 or 0.6.0 (0.4.x must not be used: it scales the grid features differently) |
| numpy | 2.5.1 |
| scipy | 1.18.0 |
| pyscf | 2.13.1 |
| gpu4pyscf-cuda12x | 1.7.6 (1.8.1 for the timings against GPU4PySCF, for the periodic calculations of the water reference and for the tmQM reference) |
| gpu4pyscf-libxc-cuda12x | 0.8.1 |
| cupy-cuda12x | 14.1.1 |
| pyscf-dispersion | 1.5.0 |
| dftd3 | 1.4.0 |
| ase | 3.29.0 |

The EquiformerV3 trunk (`third_party/equiformer_v3`) must be on `PYTHONPATH` together with the repository root. CP2K
8.1 (`cp2k.popt` with MPI) is used for the dynamics of the water reference. Analysis and plotting need numpy, scipy,
matplotlib and RDKit.

## Environment variables of the molecular runtime

| variable | value | meaning |
|---|---|---|
| `CKPT_DIR` | directory of the model files | see `checkpoints.json` |
| `M1_MODEL` | `m1_joint_6k` (default) or `m1pt_joint` | key of the organic model's checkpoint; `common/env.sh` sets `M1_CKPT` from it |
| `MLES_J_GRID` | the checkpoint itself | learned Coulomb grid; set when `common/env.sh` is sourced, so source it again after changing `M1_MODEL` |
| `MLES_THC_PAIR_CUTOFF_ANG` | unset (12 Å) | range of pairs of atoms in the ground-state exchange |
| `MLES_TDA_PAIR_CUTOFF_ANG` | unset (12 Å, the ground-state range) | range of pairs of atoms in the TDA kernel; a value applies only when it is larger than the ground-state range (the code default of 10 Å is not) |
| `NAO_EQUIFORMER_TARGET_CHUNK_NODES`, `NAO_EQUIFORMER_CHECKPOINT_BLOCKS` | `64`, `1` | memory chunking of the trunk |

`common/env.sh` sets these.

## Hardware

- Models and molecular references: NVIDIA GPUs of compute capability 7.0 (V100) or newer with at least 24 GB (the
  GPU of each run is recorded in its output). Older GPUs do not work (seen on a P100, sm_60): Triton's atomics need
  sm_70, `torch.compile` rejects them, and the GPU4PySCF 1.7.6 and gpu4pyscf-libxc 0.8.1 wheels carry code for sm_70
  and sm_80 only. The timings of the paper are on one NVIDIA B200 (molecules) and one NVIDIA H200 (water).
- Periodic PBEh(40)-rVV10 reference in GPU4PySCF: GPUs with at least 80 GB.
- CP2K: 48-core Intel Xeon Gold 6342 nodes.

## EquiformerV3 trunk

`third_party/equiformer_v3` is https://github.com/atomicarchitects/equiformer_v3 at commit
`a7300c58df683dc99cb48027d5bfd4c887486c48` with the changes of `third_party/equiformer_v3-a7300c5.patch` (memory
chunking and Cartesian Wigner rotations; SHA-256 of the patch
`aabc08139f0a43a5a79881d8f73c0c2fc4ccf980fd272df63ee80152a28070a2`):

    git clone https://github.com/atomicarchitects/equiformer_v3 third_party/equiformer_v3
    git -C third_party/equiformer_v3 checkout a7300c58df683dc99cb48027d5bfd4c887486c48
    git -C third_party/equiformer_v3 apply ../../test-suite/third_party/equiformer_v3-a7300c5.patch
