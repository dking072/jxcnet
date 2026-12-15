"""Write the GTH-PBE0 pseudopotentials of H and O that the periodic code reads.

The file is not part of the repository. This script writes it from the POTENTIAL_UZH database that is distributed
with PySCF (entries GTH-PBE0-q1 and GTH-PBE0-q6):

    python scripts/write_gth_pbe0_potentials.py        # -> data/pseudopotentials/GTH_PBE0_UZH_H_O

The last name of each header line lets PySCF select the entry by element symbol, and CP2K reads the same file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "data/pseudopotentials/GTH_PBE0_UZH_H_O"
ENTRIES = (("H", "GTH-PBE0-q1"), ("O", "GTH-PBE0-q6"))


def database() -> Path:
    from pyscf.pbc.gto import pseudo

    path = Path(pseudo.__file__).resolve().parent / "POTENTIAL_UZH"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: this PySCF does not include the POTENTIAL_UZH database "
                                "(test-suite/ENVIRONMENT.md lists the version used)")
    return path


def entry(lines: list[str], symbol: str, name: str) -> list[str]:
    """The lines of one entry: its header, with the name ``GTH-PBE0`` appended, and its parameters."""
    for start, line in enumerate(lines):
        words = line.split()
        if len(words) >= 2 and words[0] == symbol and name in words[1:]:
            break
    else:
        raise ValueError(f"{name} of {symbol} is not in the database")
    block = [" ".join(words + ["GTH-PBE0"])]
    occupation = lines[start + 1].split()
    while len(occupation) > 1 and occupation[-1] == "0":      # occupations of empty angular momenta
        occupation.pop()
    block.append("    " + "    ".join(occupation))
    for line in lines[start + 2:]:
        if not line.strip() or line.lstrip().startswith("#"):
            break
        block.append(line.rstrip())
    return block


def write(path: Path = DEFAULT) -> Path:
    lines = database().read_text().splitlines()
    text = ["# GTH-PBE0 pseudopotentials of H and O from the POTENTIAL_UZH database distributed with PySCF",
            "# (scripts/write_gth_pbe0_potentials.py)."]
    for symbol, name in ENTRIES:
        text += ["#", "#PSEUDOPOTENTIAL"] + entry(lines, symbol, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT)
    print(write(parser.parse_args().output))
