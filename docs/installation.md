# Installation

The exact versions used for every result are in
[`test-suite/ENVIRONMENT.md`](../test-suite/ENVIRONMENT.md). This page is the short
version.

## Python environment

Python ≥ 3.11 (tested with 3.12) and an NVIDIA GPU with CUDA 12 or 13. Install the following (versions as tested;
`pyproject.toml` gives the minimum versions):

| package | version | used for |
|---|---|---|
| torch | 2.11 (CUDA) | everything |
| e3nn | **0.5.8 or 0.6.0** | Equiformer trunk; e3nn 0.4.x scales the grid features differently and must not be used |
| torch-geometric | 2.8 | trunk graph utilities |
| numpy, scipy | 2.5, 1.18 | |
| pyscf | 2.13 | basis sets, one-electron integrals, CPU reference calculations |
| gpu4pyscf-cuda12x (+ gpu4pyscf-libxc-cuda12x, cupy-cuda12x) | 1.7.6 (1.8.1 for the timings against GPU4PySCF, for the periodic calculations of the water reference and for the tmQM reference) | reference calculations |
| pyscf-dispersion, dftd3 | 1.5, 1.4 | dispersion corrections |
| ase | 3.29 | geometry I/O, optimizers, MD utilities |
| matplotlib, rdkit | any recent | figures, test inputs |

Then install the package in development mode:

    pip install -e .

On GPUs that need CUDA 13, GPU4PySCF needs its CUDA-13 wheels.

## EquiformerV3 trunk

The trunk is the public EquiformerV3 at a pinned commit with the patch of this repository (memory chunking and Cartesian Wigner rotations;
12 files):

    git clone https://github.com/atomicarchitects/equiformer_v3 third_party/equiformer_v3
    git -C third_party/equiformer_v3 checkout a7300c58df683dc99cb48027d5bfd4c887486c48
    git -C third_party/equiformer_v3 apply ../../test-suite/third_party/equiformer_v3-a7300c5.patch

Both the repository root and the trunk must be on the Python path:

    export PYTHONPATH=$PWD:$PWD/third_party/equiformer_v3

`source test-suite/common/env.sh` sets this, together with the runtime defaults of the organic model and per-job compile
caches.

## Model files

The model files are deposited on Zenodo (https://doi.org/10.5281/zenodo.25113253). Fetch the files listed in
`test-suite/checkpoints.json` into one directory under their `filename` (`m1_joint_6k.pt`,
`pair_ri_k0_tables_etb17.pt`, …), point `CKPT_DIR` at it and check their SHA-256:

    python - "$CKPT_DIR" <<'EOF'
    import hashlib, json, pathlib, sys
    files = json.load(open("test-suite/checkpoints.json"))["files"]
    root = pathlib.Path(sys.argv[1])
    for key, rec in files.items():
        path = root / rec["filename"]
        if not path.exists():
            print(f"{key:28s} missing ({rec['filename']})")
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as handle:              # streamed: the largest table is 37.7 GB
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        print(f"{key:28s} {'ok' if digest.hexdigest() == rec['sha256'] else 'MISMATCH'}")
    EOF

The same record holds three archives of reference data (`qm9_test_references`, `tmqm_test_references` and
`water_test_references` of `checkpoints.json`), with which tests `00_qm9_test100` and `07_tmqm` and the control
`water_model_accuracy` can be rerun without regenerating the reference. They are not model files: unpack them
anywhere (`tar --zstd -xf <archive>`); each holds a `README.md` with the commands.

The files of the record are distributed under the GNU General Public License, version 3 or later (`LICENSE.txt` of
the record). One of the model files is not ours: `m2_rvv10_kernel.dat` is the rVV10 kernel table of CP2K
(`data/rVV10_kernel_table.dat`, unchanged; the same file in CP2K 8.1 and 2024.2), which the water model reads. It is
distributed under CP2K's licence, the GNU General Public License, version 2 or later; the record holds the licence
text (`m2_rvv10_kernel.LICENSE.txt`).

The water model reads one more file, which is not distributed with the model files: the GTH-PBE0 pseudopotentials of
H and O, written from the POTENTIAL_UZH database that is distributed with PySCF:

    python scripts/write_gth_pbe0_potentials.py      # -> data/pseudopotentials/GTH_PBE0_UZH_H_O

## Checks

    python -m pytest -q -m "not slow"        # unit tests (CPU; the CUDA tests are skipped without a GPU)
    python -m pytest -q -m slow              # six CUDA-only tests; four need the model files (CKPT_DIR)

## CP2K (optional)

CP2K 8.1 is needed only to regenerate the reference dynamics of the water model (tests 05 and 06). It reads its own
rVV10 kernel table and the pseudopotential file written above.
