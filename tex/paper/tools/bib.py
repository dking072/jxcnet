#!/usr/bin/env python3
"""Reference list of the paper in Nature style, ordered by first citation.

The entries are those of tex/paper/bibliography.tex ("Last, F. Title. \\emph{Journal} \\textbf{vol}, pages
(year).") plus EXTRA below.  Entries keep that format; above five
authors only the first is given, followed by "et al.", and preprints are cited as "Preprint at <URL> (year)".  Only
the keys cited in the given .tex file are written, in order of first citation, as a thebibliography environment.

Usage (tex/paper):  python tools/bib.py main.tex refs_main.tex
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "bibliography.tex"

# Entries not in bibliography.tex (same input format).
EXTRA = {
    "balcells2020": r"Balcells, D. \& Skjelstad, B. B. tmQM dataset---quantum geometries and properties of 18,000 "
                    r"transition metal complexes. \emph{J. Chem. Inf. Model.} \textbf{60}, 6135--6146 (2020).",
    "malosso2026": r"Malosso, C., How, W. B., D\'iaz Mir\'on, G., Hassanali, A. \& Ceriotti, M. Transferable machine "
                   r"learning of excited-state dynamics with extremal pooling. arXiv:2606.16859 (2026).",

    "guidon2009": r"Guidon, M., Hutter, J. \& VandeVondele, J. Robust periodic Hartree--Fock exchange for large-scale "
                  r"simulations using Gaussian basis sets. \emph{J. Chem. Theory Comput.} \textbf{5}, 3010--3021 (2009).",
    "grimme2011": r"Grimme, S., Ehrlich, S. \& Goerigk, L. Effect of the damping function in dispersion corrected density "
                  r"functional theory. \emph{J. Comput. Chem.} \textbf{32}, 1456--1465 (2011).",
    "grimme2010": r"Grimme, S., Antony, J., Ehrlich, S. \& Krieg, H. A consistent and accurate ab initio "
                  r"parametrization of density functional dispersion correction (DFT-D) for the 94 elements H--Pu. "
                  r"\emph{J. Chem. Phys.} \textbf{132}, 154104 (2010).",
    "weigend2005": r"Weigend, F. \& Ahlrichs, R. Balanced basis sets of split valence, triple zeta valence and quadruple zeta "
                   r"valence quality for H to Rn: design and assessment of accuracy. \emph{Phys. Chem. Chem. Phys.} "
                   r"\textbf{7}, 3297--3305 (2005).",
    "weigend2008": r"Weigend, F. Hartree--Fock exchange fitting basis sets for H to Rn. \emph{J. Comput. Chem.} \textbf{29}, "
                   r"167--175 (2008).",
    "sun2020": r"Sun, Q. \emph{et al.} Recent developments in the PySCF program package. \emph{J. Chem. Phys.} \textbf{153}, "
               r"024109 (2020).",
    # the free-atom (promolecular) density and its deformation in standard codes
    "soler2002": r"Soler, J. M., Artacho, E., Gale, J. D., Garc\'ia, A., Junquera, J., Ordej\'on, P. \& "
                 r"S\'anchez-Portal, D. The SIESTA method for ab initio order-N materials simulation. \emph{J. Phys.: "
                 r"Condens. Matter} \textbf{14}, 2745--2779 (2002).",
    # machine-learned density functionals: early work
    "durkan2019": r"Durkan, C., Bekasov, A., Murray, I. \& Papamakarios, G. Neural spline flows. In \emph{Advances "
                  r"in Neural Information Processing Systems} \textbf{32} (2019); arXiv:1906.04032.",
    "becke1993": r"Becke, A. D. Density-functional thermochemistry. III. The role of exact exchange. \emph{J. Chem. Phys.} "
                 r"\textbf{98}, 5648--5652 (1993).",
    "stephens1994": r"Stephens, P. J., Devlin, F. J., Chabalowski, C. F. \& Frisch, M. J. Ab initio calculation of vibrational "
                    r"absorption and circular dichroism spectra using density functional force fields. \emph{J. Phys. "
                    r"Chem.} \textbf{98}, 11623--11627 (1994).",
    "batzner2022": r"Batzner, S., Musaelian, A., Sun, L., Geiger, M., Mailoa, J. P., Kornbluth, M., Molinari, N., "
                   r"Smidt, T. E. \& Kozinsky, B. E(3)-equivariant graph neural networks for data-efficient and accurate "
                   r"interatomic potentials. \emph{Nat. Commun.} \textbf{13}, 2453 (2022).",
    "unke2021review": r"Unke, O. T., Chmiela, S., Sauceda, H. E., Gastegger, M., Poltavsky, I., Sch\"utt, K. T., "
                      r"Tkatchenko, A. \& M\"uller, K.-R. Machine learning force fields. \emph{Chem. Rev.} \textbf{121}, "
                      r"10142--10186 (2021).",
    "brockherde2017": r"Brockherde, F., Vogt, L., Li, L., Tuckerman, M. E., Burke, K. \& M\"uller, K.-R. Bypassing the "
                      r"Kohn--Sham equations with machine learning. \emph{Nat. Commun.} \textbf{8}, 872 (2017).",
    "whitten1973": r"Whitten, J. L. Coulombic potential energy integrals and approximations. \emph{J. Chem. Phys.} "
                   r"\textbf{58}, 4496--4501 (1973).",
    "laqua2020": r"Laqua, H., Thompson, T. H., Kussmann, J. \& Ochsenfeld, C. Highly efficient, linear-scaling "
                 r"seminumerical exact-exchange method for graphic processing units. \emph{J. Chem. Theory Comput.} "
                 r"\textbf{16}, 1456--1468 (2020).",
    "kokkila2015": r"Kokkila Schumacher, S. I. L., Hohenstein, E. G., Parrish, R. M., Wang, L.-P. \& Mart\'inez, T. J. "
                   r"Tensor hypercontraction second-order M{\o}ller--Plesset perturbation theory: grid optimization and "
                   r"reaction energies. \emph{J. Chem. Theory Comput.} \textbf{11}, 3042--3052 (2015).",
    "hillersbendtsen2025": r"Hillers-Bendtsen, A. E. \& Mart\'inez, T. J. Accelerating Hartree--Fock and density "
                           r"functional theory calculations using tensor hypercontraction. "
                           r"\emph{J. Chem. Theory Comput.} \textbf{21}, 11595--11603 (2025).",
    "hillersbendtsen2026": r"Hillers-Bendtsen, A. E., Lu, L. \& Mart\'inez, T. J. Non-negative least squares "
                           r"reweighting and pruning of quadrature grids for tensor hypercontraction. "
                           r"\emph{J. Chem. Theory Comput.} \textbf{22}, 7657--7666 (2026).",
    "kohn1996": r"Kohn, W. Density functional and density matrix method scaling linearly with the number of atoms. "
                r"\emph{Phys. Rev. Lett.} \textbf{76}, 3168--3171 (1996).",
    "loos2025": r"Loos, P.-F., Boggio-Pasqua, M., Blondel, A., Lipparini, F. \& Jacquemin, D. QUEST database of "
                r"highly-accurate excitation energies. \emph{J. Chem. Theory Comput.} \textbf{21}, 8010--8033 (2025).",
    "prentice2020": r"Prentice, J. C. A. \emph{et al.} The ONETEP linear-scaling density functional theory program. "
                    r"\emph{J. Chem. Phys.} \textbf{152}, 174111 (2020).",
    "nakata2020": r"Nakata, A. \emph{et al.} Large scale and linear scaling DFT with the CONQUEST code. "
                  r"\emph{J. Chem. Phys.} \textbf{152}, 164112 (2020).",
    "ratcliff2020": r"Ratcliff, L. E. \emph{et al.} Flexibilities of wavelets as a computational basis set for "
                    r"large-scale electronic structure calculations. \emph{J. Chem. Phys.} \textbf{152}, 194110 "
                    r"(2020).",
    "essmann1995": r"Essmann, U., Perera, L., Berkowitz, M. L., Darden, T., Lee, H. \& Pedersen, L. G. A smooth "
                   r"particle mesh Ewald method. \emph{J. Chem. Phys.} \textbf{103}, 8577--8593 (1995).",
    "vandevondele2005": r"VandeVondele, J., Krack, M., Mohamed, F., Parrinello, M., Chassaing, T. \& Hutter, J. "
                        r"Quickstep: fast and accurate density functional calculations using a mixed Gaussian and plane "
                        r"waves approach. \emph{Comput. Phys. Commun.} \textbf{167}, 103--128 (2005).",
    "ufimtsev2008": r"Ufimtsev, I. S. \& Mart\'inez, T. J. Quantum chemistry on graphical processing units. 1. "
                    r"Strategies for two-electron integral evaluation. \emph{J. Chem. Theory Comput.} \textbf{4}, "
                    r"222--231 (2008).",
    "seritan2021": r"Seritan, S. \emph{et al.} TeraChem: a graphical processing unit-accelerated electronic structure "
                   r"package for large-scale ab initio molecular dynamics. \emph{WIREs Comput. Mol. Sci.} \textbf{11}, "
                   r"e1494 (2021).",

    # interatomic potentials and atomistic foundation models
    "batatia2025": r"Batatia, I. \emph{et al.} A foundation model for atomistic materials chemistry. \emph{J. Chem. "
                   r"Phys.} \textbf{163}, 184110 (2025).",
    "wood2025": r"Wood, B. M. \emph{et al.} UMA: a family of universal models for atoms. In \emph{Advances in Neural "
                r"Information Processing Systems} \textbf{38} (2025); arXiv:2506.23971.",
    "levine2025": r"Levine, D. S. \emph{et al.} The Open Molecules 2025 (OMol25) dataset, evaluations, and models. "
                  r"arXiv:2505.08762 (2025).",
    "king2025les": r"King, D. S., Kim, D., Zhong, P. \& Cheng, B. Machine learning of charges and long-range "
                   r"interactions from energies and forces. \emph{Nat. Commun.} \textbf{16}, 8763 (2025).",
    "kaniselvan2025": r"Kaniselvan, M., Miller, B. K., Gao, M., Nam, J. \& Levine, D. S. Learning from the electronic "
                      r"structure of molecules across the periodic table. arXiv:2510.00224 (2025).",
    "venturella2026narf": r"Venturella, C., King, D. S., Liao, K., Li, J. \& Zhu, T. Learning compact and "
                          r"transferable representations of electron-hole interactions for large-scale "
                          r"excited-state simulations. arXiv:2611.35224 (2026).",
    # potentials for excited, charged and open-shell states
    "barrett2025": r"Barrett, R., Ortner, C. \& Westermayr, J. Transferable machine learning potential X-MACE for "
                   r"excited states using integrated DeepSets. arXiv:2502.12870 (2025).",
    "martyka2026": r"Martyka, M., Tong, X.-Y., Jankowska, J. \& Dral, P. O. OMNI-P2x universal neural network "
                   r"potential for excited-state simulations. \emph{Nat. Commun.} \textbf{17}, 4949 (2026).",
    "juergens2026": r"Juergens, D., St\"ohr, M., Hillers-Bendtsen, A. E., Fajen, O. J. \& Mart\'inez, T. J. Latent "
                    r"unified smooth Hamiltonians for excited state chemistry. arXiv:2609.01871 (2026).",
    # learned densities, Hamiltonians, density matrices and Green's functions
    "zhong2023": r"Zhong, Y., Yu, H., Su, M., Gong, X. \& Xiang, H. Transferable equivariant graph neural networks "
                 r"for the Hamiltonians of molecules and solids. \emph{npj Comput. Mater.} \textbf{9}, 182 (2023).",
    "tang2024": r"Tang, Z. \emph{et al.} A deep equivariant neural network approach for efficient hybrid density "
                r"functional calculations. \emph{Nat. Commun.} \textbf{15}, 8815 (2024).",
    "li2024nndft": r"Li, Y. \emph{et al.} Neural-network density functional theory based on variational energy "
                   r"minimization. \emph{Phys. Rev. Lett.} \textbf{133}, 076401 (2024).",
    "kim2026": r"Kim, S. \emph{et al.} Machine learning Hamiltonians are accurate energy-force predictors. In "
               r"\emph{Proceedings of the 43rd International Conference on Machine Learning (ICML)}, PMLR "
               r"\textbf{306}, 58218--58253 (2026); arXiv:2602.16897.",
    "zhang2025namd": r"Zhang, C. \emph{et al.} Advancing nonadiabatic molecular dynamics simulations in solids with "
                     r"E(3) equivariant deep neural Hamiltonians. \emph{Nat. Commun.} \textbf{16}, 2033 (2025).",
    "shao2023": r"Shao, X., Paetow, L., Tuckerman, M. E. \& Pavanello, M. Machine learning electronic structure "
                r"methods based on the one-electron reduced density matrix. \emph{Nat. Commun.} \textbf{14}, 6281 "
                r"(2023).",
    "venturella2025": r"Venturella, C., Li, J., Hillenbrand, C., Leyva Peralta, X., Liu, J. \& Zhu, T. Unified deep "
                      r"learning framework for many-body quantum chemistry via Green's functions. \emph{Nat. Comput. "
                      r"Sci.} \textbf{5}, 502--513 (2025).",
    # learned self-consistency: the Kohn--Sham map and its fixed point
    "song2026": r"Song, F. \& Feng, J. Neural network self-consistent fields for density functional theory. \emph{npj "
                r"Comput. Mater.} \textbf{12}, 289 (2026).",
    "zhang2024sc": r"Zhang, H. \emph{et al.} Self-consistency training for density-functional-theory Hamiltonian "
                   r"prediction. In \emph{Proceedings of the 41st International Conference on Machine Learning "
                   r"(ICML)}, PMLR \textbf{235}, 59329--59357 (2024); arXiv:2403.09560.",
    # learned functionals inside a self-consistent calculation
    "chen2021deepks": r"Chen, Y., Zhang, L., Wang, H. \& E, W. DeePKS: a comprehensive data-driven approach toward "
                      r"chemically accurate density functional theory. \emph{J. Chem. Theory Comput.} \textbf{17}, "
                      r"170--181 (2021).",
    "bystrom2024": r"Bystrom, K. \& Kozinsky, B. Nonlocal machine-learned exchange functional for molecules and "
                   r"solids. \emph{Phys. Rev. B} \textbf{110}, 075130 (2024).",
    "eberhard2026xc": r"Eberhard, E. S., Thiede, L. A., Aldossary, A., Burger, A., Gao, N., Bhethanabotla, V., "
                      r"Aspuru-Guzik, A. \& G\"unnemann, S. Derivative informed learning of exchange-correlation "
                      r"functionals. In \emph{Proceedings of the 43rd International Conference on Machine Learning "
                      r"(ICML)}, PMLR \textbf{306}, 27477--27502 (2026); arXiv:2606.04279.",
    # learned model Hamiltonians solved self-consistently, and differentiable quantum chemistry
    "zhou2022": r"Zhou, G., Lubbers, N., Barros, K., Tretiak, S. \& Nebgen, B. Deep learning of dynamically "
                r"responsive chemical Hamiltonians with semiempirical quantum mechanics. \emph{Proc. Natl Acad. Sci. "
                r"USA} \textbf{119}, e2120333119 (2022).",
    "cignoni2024": r"Cignoni, E., Suman, D., Nigam, J., Cupellini, L., Mennucci, B. \& Ceriotti, M. Electronic "
                   r"excited states from physically constrained machine learning. \emph{ACS Cent. Sci.} \textbf{10}, "
                   r"637--648 (2024).",
    "suman2025": r"Suman, D., Nigam, J., Saade, S., Pegolo, P., T\"urk, H., Zhang, X., Chan, G. K.-L. \& Ceriotti, M. "
                 r"Exploring the design space of machine learning models for quantum chemistry with a fully "
                 r"differentiable framework. \emph{J. Chem. Theory Comput.} \textbf{21}, 6505--6516 (2025).",
    "tamayo2018": r"Tamayo-Mendoza, T., Kreisbeck, C., Lindh, R. \& Aspuru-Guzik, A. Automatic differentiation in "
                  r"quantum chemistry with applications to fully variational Hartree--Fock. \emph{ACS Cent. Sci.} "
                  r"\textbf{4}, 559--566 (2018).",
    "zhang2022pyscfad": r"Zhang, X. \& Chan, G. K.-L. Differentiable quantum chemistry with PySCF for molecules and "
                        r"materials at the mean-field level and beyond. \emph{J. Chem. Phys.} \textbf{157}, 204801 "
                        r"(2022).",
    # the Fock matrix as the derivative of the energy; response and gradients of one functional
    "pople1992": r"Pople, J. A., Gill, P. M. W. \& Johnson, B. G. Kohn--Sham density-functional theory within a "
                 r"finite basis set. \emph{Chem. Phys. Lett.} \textbf{199}, 557--560 (1992).",
    "furche2002": r"Furche, F. \& Ahlrichs, R. Adiabatic time-dependent density functional methods for excited state "
                  r"properties. \emph{J. Chem. Phys.} \textbf{117}, 7433--7447 (2002).",
    # ground and excited states in electronic structure theory
    "almlof1982": r"Alml\"of, J., F{\ae}gri, K. \& Korsell, K. Principles for a direct SCF approach to LCAO--MO "
                  r"ab-initio calculations. \emph{J. Comput. Chem.} \textbf{3}, 385--399 (1982).",
    # interpolation points of tensor hypercontraction
    # machine-learning literature added with the December 2026 reference check
    "muller2025": r"M\"uller, C. \emph{et al.} Machine learning for nonadiabatic molecular dynamics: best practices "
                  r"and recent progress. \emph{Chem. Sci.} \textbf{16}, 17542--17567 (2025).",
    "friederich2026": r"Friederich, P. Toward universal excited-state machine-learned potentials: a local excitation "
                      r"Hamiltonian for size consistency and transferability. arXiv:2611.11019 (2026).",
    "pegolo2026": r"Pegolo, P., Abbott, J. W. \& Ceriotti, M. A general-purpose electron density model for molecular "
                  r"chemistry. arXiv:2611.34732 (2026).",
    "khan2026": r"Khan, D., Hanisch, M. D., Argatoff, N., Xie, E., Sharma, S. \& Anandkumar, A. Learning the "
                r"Kohn--Sham map with neural operators for quasi-linear scaling density functional theory. "
                r"arXiv:2608.23895 (2026).",
    "liu2025guess": r"Liu, Z., Ni, Y., Pu, Z., Sun, Q., Liu, S. \& Yan, W. Towards a transferable acceleration method "
                    r"for density functional theory. arXiv:2509.25724 (2025).",
    "eberhard2026sail": r"Eberhard, E. S., Kotsev, V., G\"uthle, T. \& G\"unnemann, S. Transferable SCF-acceleration "
                        r"through solver-aligned initialization learning. arXiv:2604.21657 (2026).",
    "xia2026": r"Xia, Y., Thie, A., Soon, J. \& Barca, G. M. J. NN-xTB: density functional accuracy at semi empirical "
               r"speed with neural network extended tight binding. \emph{Nat. Commun.} \textbf{17}, 7302 (2026).",
    "jin2026": r"Jin, Z., Abdallah, M. S., Kozinsky, B. \& Bystrom, K. RS-CIDER: a non-local machine learning model "
               r"for approximating screened hybrid functionals. arXiv:2609.13139 (2026).",
    "zhang2026lrtddft": r"Zhang, X. End-to-end differentiable learning of a single functional for DFT and "
                        r"linear-response TDDFT. \emph{J. Chem. Theory Comput.} \textbf{22}, 8215--8226 (2026).",
}

INITIAL = re.compile(r"^(?:[A-Z][a-z]?\.|[A-Z][a-z]?\.-[A-Z]\.|[A-Z]\.-[A-Z][a-z]?\.)(?:\s?(?:[A-Z][a-z]?\.|-[A-Z]\.))*$")

def report_items():
    text = REPORT.read_text()
    body = text[text.index(r"\begin{thebibliography}"):text.index(r"\end{thebibliography}")]
    items = {}
    for m in re.finditer(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\Z)", body, re.S):
        items[m.group(1)] = " ".join(m.group(2).split())
    items.update(EXTRA)
    return items

def split_authors(s):
    """'Last, F. M., Other, G. \\& Third, H. Title...' -> (['F. M. Last', ...], rest)."""
    words = s.replace(r" \& ", ", ").split(", ")
    # walk 'Last' / 'Initials' pairs separated by ', '
    out, rest = [], None
    k = 0
    while k < len(words):
        w = words[k]
        if w.startswith(r"\emph{et al.}"):
            out.append("et al.")
            rest = w[len(r"\emph{et al.}"):].strip()
            break
        last = w
        if k + 1 >= len(words):
            rest = w
            break
        nxt = words[k + 1]
        # the initials token may carry the start of the title: 'G. MACE: ...'
        m = re.match(r"^((?:[A-Z][a-z]?\.(?:-[A-Z][a-z]?\.)?\s?)+)(.*)$", nxt)
        if not m:
            rest = ", ".join(words[k:])
            break
        inits, tail = m.group(1).strip(), m.group(2)
        if last == "Jr." and out:
            out[-1] += ", Jr."
            k += 1
            continue
        if tail.startswith(r"\emph{et al.}"):
            out.append(f"{inits} {last}")
            out.append("et al.")
            rest = tail[len(r"\emph{et al.}"):].strip()
            if k + 2 < len(words):
                rest = ", ".join([rest] + words[k + 2:])
            break
        out.append(f"{inits} {last}")
        if tail:
            rest = ", ".join([tail] + words[k + 2:])
            break
        k += 2
        if k < len(words) and words[k] == "Jr.":
            out[-1] += ", Jr."
            k += 1
    return out, (rest or "").strip()

def nature(entry):
    """Nature style: the master format, with 'First, A. et al.' above five authors and preprints by their URL."""
    entry = " ".join(entry.split())
    authors, rest = split_authors(entry)
    if len(authors) > 5 and authors[-1] != "et al.":
        words = entry.replace(r" \& ", ", ").split(", ")
        inits = re.match(r"^((?:[A-Z][a-z]?\.(?:-[A-Z][a-z]?\.)?\s?)+)", words[1]).group(1).strip()
        entry = f"{words[0]}, {inits} \\emph{{et al.}} {rest}"
    entry = re.sub(r";\s*arXiv:[\w./-]+?(?=\.?$)", "", entry)              # published: the journal reference only
    entry = re.sub(r"arXiv:(\d{4}\.\d{4,5})(?:v\d+)?", r"Preprint at \\url{https://arxiv.org/abs/\1}", entry)
    return entry

def cited(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)                                    # a commented-out \cite cites nothing
    keys = []
    for m in re.finditer(r"\\cite(?:num|[pt])?\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            k = k.strip()
            if k and k not in keys:
                keys.append(k)
    return keys

def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    items = report_items()
    text = src.read_text()
    text = re.sub(r"\\input\{([^}]+)\}",
                  lambda m: (src.parent / m.group(1)).read_text() if (src.parent / m.group(1)).exists()
                  and not m.group(1).startswith("refs_") else "", text)
    keys = cited(text)
    missing = [k for k in keys if k not in items]
    if missing:
        raise SystemExit(f"missing references: {missing}")
    lines = [f"\\begin{{thebibliography}}{{{len(keys)}}}"]
    lines += [f"\\bibitem{{{k}}} {nature(items[k])}" for k in keys]
    lines.append("\\end{thebibliography}")
    dst.write_text("\n".join(lines) + "\n")
    print(f"{dst}: {len(keys)} references")

if __name__ == "__main__":
    main()
