# 0165: CELL_OPT inputs of the RPA benchmark crystals with three dispersion-including functionals, set up exactly as the PBE-D3 and
# r2SCAN columns of 0142 (make_inputs.py dft_input there): UZH TZV2P-MOLOPT basis sets with the GTH potentials of the SCAN family
# (r2SCAN-D4, r2SCAN+rVV10; finer XC grid as the r2SCAN column) or of the PBE family (rev-vdW-DF2), largest valence charge of the
# element in BASIS_MOLOPT_UZH (Na q9), cutoff 1000/60 Ry, EPS_DEFAULT 1e-14, EPS_SCF 1e-7, Broyden mixing of 0142, odd
# Gamma-centred k mesh n_i = ceil(30 A / |a_i|) of the experimental cell, KEEP_SPACE_GROUP.
# New against 0142: MAX_FORCE 1e-4 and RMS_FORCE 5e-5 (CP2K's default 4.5e-4 passes ~1 kbar along a soft axis, BiI3/XeF2 in 0142).
# Functionals:
#   r2scan_d4    r2SCAN + DFT-D4 (Caldeweyher et al. JCP 150, 154122 (2019)) with the r2SCAN damping parameters of the dftd4 library
#   r2scan_rvv10 r2SCAN + rVV10 with b = 11.95, C = 0.0093 (Ning et al. PRB 106, 075422 (2022): "we refit b = 11.95 for
#                r2SCAN+rVV10"; C = 0.0093 as for every semilocal functional)
#   rev_vdw_df2  rev-vdW-DF2 (Hamada PRB 89, 121103(R) (2014)): B86R exchange (libxc GGA_X_B86_R), LDA (PW92) correlation and the
#                vdW-DF2 nonlocal correlation (Lee et al. PRB 82, 081101 (2010), CP2K TYPE LMKLL)
# Kernel tables: the ones in CP2K's data directory (1024 radial points, k up to 64.3 bohr^-1) are not converged above
# k ~ 10 bohr^-1 and too short for the full 1000 Ry grid of a skewed cell (abort in interpolate_kernel). The nonlocal term is
# evaluated on the full density grid (no NON_LOCAL CUTOFF) with the converged tables of generate_kernel_tables.py.
# Structures: experimental cells of 0142 real_crystals.py; h-BN, black P and ice XI from the 0120 structure files (as their PBE-D3
# and r2SCAN cells in the 0142 table); black P with 300 K Fermi smearing as in 0120 (almost no gap, SCF oscillates otherwise).
# h-BN: Broyden ALPHA 0.1, NBUFFER 8 (with NBUFFER 32 the r2SCAN density residual stalls at 1e-6..1e-4 at constant energy and
# the SCF exceeds 300 steps; at the failing r2SCAN-D4 geometry 324 / 94 / 33 steps for NBUFFER 32 / 8 / 8 with ALPHA 0.1,
# energy equal to 1e-13 Ha, pressure to 0.3 bar; scf_hbn/). h-BN r2SCAN+rVV10 still stalls (residual 1e-6..3e-3, energy +-1e-7 Ha,
# noise of the rVV10 term in the low-density interlayer region): NON_LOCAL CUTOFF 600 Ry, which at the experimental cell equals the
# full grid to 1e-8 Ha and 1 bar (scf_hbn_rvv10/).
# Continuation: a run that CP2K reports converged with a stress eigenvalue above 20 bar (MAX_FORCE 1e-4 still passes a few
# 100 bar along a soft c axis, GaS) or that hit its wall time restarts from the cell and positions of its last restart file
# with MAX_FORCE 2e-6, RMS_FORCE 1e-6 as <xc>_<tag>_c<n> (the cell gradient is sigma times a face area: 20 bar along c of
# the hexagonal cells is ~3e-6 Ha/bohr; ZrSe2 r2SCAN-D4 passed 1e-5 with 39 bar); the k mesh stays that of the experimental cell.
# usage (Noctua, 0165 run folder):
#   python make_vdw_inputs.py new <pbed3|r2scan|r2scan_d4|r2scan_rvv10|rev_vdw_df2> <BASIS_MOLOPT_UZH> <name> ...
#        names = keys of real_crystals.py or h_bn, black_p, ice_xi, alpha_quartz, co2 (structure file structures_0120/<name>.txt)
#   python make_vdw_inputs.py continue <BASIS_MOLOPT_UZH> <project> ...   (project = <xc>_<tag>[_c<n>] with dft/<project>-1.restart)
import math
import os
import re
import sys

from real_crystals import real_crystals

R2SCAN = ("      &XC_FUNCTIONAL\n        &MGGA_X_R2SCAN\n        &END MGGA_X_R2SCAN\n"
          "        &MGGA_C_R2SCAN\n        &END MGGA_C_R2SCAN\n      &END XC_FUNCTIONAL\n"
          "      &XC_GRID\n        USE_FINER_GRID T\n      &END XC_GRID\n")
XC = {
    # the two functionals of the 0142 table, inputs as 0142 make_inputs.py (added 4 Dec 2026 for the crystals missing there)
    "pbed3": ("PBE", "      &XC_FUNCTIONAL PBE\n      &END XC_FUNCTIONAL\n      &VDW_POTENTIAL\n"
                     "        DISPERSION_FUNCTIONAL PAIR_POTENTIAL\n        &PAIR_POTENTIAL\n"
                     "          TYPE DFTD3(BJ)\n          REFERENCE_FUNCTIONAL PBE\n"
                     "          PARAMETER_FILE_NAME dftd3.dat\n        &END PAIR_POTENTIAL\n      &END VDW_POTENTIAL\n"),
    "r2scan": ("SCAN", R2SCAN),
    "r2scan_d4": ("SCAN", R2SCAN + "      &VDW_POTENTIAL\n        DISPERSION_FUNCTIONAL PAIR_POTENTIAL\n        &PAIR_POTENTIAL\n"
                                   "          TYPE DFTD4\n          REFERENCE_FUNCTIONAL r2SCAN\n"
                                   "        &END PAIR_POTENTIAL\n      &END VDW_POTENTIAL\n"),
    "r2scan_rvv10": ("SCAN", R2SCAN + "      &VDW_POTENTIAL\n        DISPERSION_FUNCTIONAL NON_LOCAL\n        &NON_LOCAL\n"
                                      "          TYPE RVV10\n          PARAMETERS 11.95 0.0093\n"
                                      "          KERNEL_FILE_NAME {rvv10_kernel}\n{nonlocal_cutoff}"
                                      "        &END NON_LOCAL\n      &END VDW_POTENTIAL\n"),
    "rev_vdw_df2": ("PBE", "      &XC_FUNCTIONAL\n        &GGA_X_B86_R\n        &END GGA_X_B86_R\n"
                           "        &LDA_C_PW\n        &END LDA_C_PW\n      &END XC_FUNCTIONAL\n"
                           "      &VDW_POTENTIAL\n        DISPERSION_FUNCTIONAL NON_LOCAL\n        &NON_LOCAL\n"
                           "          TYPE LMKLL\n          KERNEL_FILE_NAME {vdw_kernel}\n{nonlocal_cutoff}"
                           "        &END NON_LOCAL\n      &END VDW_POTENTIAL\n"),
}
STRUCTURES_0120 = {"h_bn", "black_p", "ice_xi", "alpha_quartz", "co2"}
# Fermi-Dirac smearing at 300 K: black P (as in 0120) and the crystals that are metallic or have zero gap in PBE (4 Dec 2026)
SMEARED = {"black_p", "Ge", "TiS2", "FeSi", "PtSe2", "PdO", "CdO", "InSb"}
# brucite: rev-vdW-DF2 at 1500 Ry (cutoff check) diverged with ALPHA 0.2 NBUFFER 32 (energy +5.9e6 Ha within the SCF)
BROYDEN_ALPHA_NBUFFER = {"h_bn": (0.1, 8), "MgOH2_brucite": (0.1, 8)}
NONLOCAL_CUTOFF_RY = {("r2scan_rvv10", "h_bn"): 600}
# Continuations with the FFT grid fixed to the start cell (CELL_REF): without CELL_REF CP2K rebuilds the grid at every cell step,
# and r2SCAN+rVV10 NaCl sits at the minimum exactly where the grid changes from 150 to 160 points per direction (energy jump
# 9e-6 Ha, pressure jump 100 bar, CELL_OPT alternates until MAX_ITER; nacl_rvv10_scan/).
FIXED_GRID_CONTINUATION = {("r2scan_rvv10", "NaCl")}
KERNEL_DIR = "/scratch/hpc-prf-metdyn/eprop2d1_Jan/54_Claude/gw_p43_rpa_rirs_small_cell_full_kp/0165_vdw_dft_lattice_constants/kernel_tables"
KERNELS = {"rvv10": f"{KERNEL_DIR}/rvv10_r32768_k4096.dat", "vdw": f"{KERNEL_DIR}/vdw_r32768_k4096.dat"}


def structure(name):
    """Cell vectors and Cartesian coordinates (Angstrom) of the experimental structure."""
    if name in STRUCTURES_0120:
        cell, atoms = [], []
        for t in (line.split() for line in open(f"structures_0120/{name}.txt")):
            if t[0] == "CELL":
                cell.append([float(x) for x in t[1:]])
            else:
                atoms.append((t[0], [float(x) for x in t[1:]]))
        return cell, atoms
    _, lattice, atoms = real_crystals()[name]
    return [list(map(float, v)) for v in lattice], [(el, list(map(float, r))) for el, r in atoms]


def uzh_valence(element, family, basis_file):
    return max(int(q) for q in re.findall(rf"^{element}\s+TZV2P-MOLOPT-{family}-GTH-q(\d+)", open(basis_file).read(), re.M))


def dft_kmesh(cell):
    n = [math.ceil(30.0 / math.sqrt(sum(x * x for x in v))) for v in cell]
    return [k + 1 - k % 2 for k in n]


def dft_input(project, xc_key, cell, atoms, basis_file, smear, k, max_force=1.0e-4, nonlocal_cutoff=None, kernels=KERNELS,
              broyden=(0.2, 32), fixed_grid=False, cutoff=1000):
    family, xc_section = XC[xc_key]
    xc_section = (xc_section.replace("{rvv10_kernel}", kernels["rvv10"]).replace("{vdw_kernel}", kernels["vdw"])
                  .replace("{nonlocal_cutoff}", f"          CUTOFF {nonlocal_cutoff}\n" if nonlocal_cutoff else ""))
    kinds = ""
    for el in sorted({el for el, _ in atoms}):
        q = uzh_valence(el, family, basis_file)
        kinds += f"    &KIND {el}\n      BASIS_SET TZV2P-MOLOPT-{family}-GTH-q{q}\n      POTENTIAL GTH-{family}-q{q}\n    &END KIND\n"
    cell_ref = ("      &CELL_REF\n" + "".join(f"        {v} {x[0]:14.8f} {x[1]:14.8f} {x[2]:14.8f}\n" for v, x in zip("ABC", cell))
                + "      &END CELL_REF\n") if fixed_grid else ""
    coords = "".join("      %-3s %14.8f %14.8f %14.8f\n" % (el, *p) for el, p in atoms)
    smear_section = ("      ADDED_MOS 20\n      &SMEAR ON\n        METHOD FERMI_DIRAC\n        ELECTRONIC_TEMPERATURE 300\n"
                     "      &END SMEAR\n") if smear else ""
    return f"""&GLOBAL
  PROJECT {project}
  PRINT_LEVEL MEDIUM
  RUN_TYPE CELL_OPT
&END GLOBAL
&MOTION
  &CELL_OPT
    KEEP_SPACE_GROUP T
    MAX_ITER 100
    MAX_FORCE {max_force:.1E}
    RMS_FORCE {0.5 * max_force:.1E}
    PRESSURE_TOLERANCE 10.0
    EXTERNAL_PRESSURE 0.0
  &END CELL_OPT
&END MOTION
&FORCE_EVAL
  STRESS_TENSOR ANALYTICAL
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT_UZH
    POTENTIAL_FILE_NAME POTENTIAL_UZH
    &KPOINTS
      SCHEME MONKHORST-PACK {k[0]} {k[1]} {k[2]}
      PARALLEL_GROUP_SIZE -1
    &END KPOINTS
    &MGRID
      CUTOFF {cutoff}
      REL_CUTOFF 60
    &END MGRID
    &QS
      METHOD GPW
      EPS_DEFAULT 1.0E-14
    &END QS
    &SCF
      EPS_SCF 1.0E-07
      MAX_SCF 300
{smear_section}      &MIXING
        METHOD BROYDEN_MIXING
        ALPHA {broyden[0]}
        BETA 0.5
        NBUFFER {broyden[1]}
      &END MIXING
      &PRINT
        &RESTART OFF
        &END RESTART
      &END PRINT
    &END SCF
    &XC
{xc_section}    &END XC
  &END DFT
  &PRINT
    &STRESS_TENSOR ON
    &END STRESS_TENSOR
  &END PRINT
  &SUBSYS
    &CELL
      A {cell[0][0]:14.8f} {cell[0][1]:14.8f} {cell[0][2]:14.8f}
      B {cell[1][0]:14.8f} {cell[1][1]:14.8f} {cell[1][2]:14.8f}
      C {cell[2][0]:14.8f} {cell[2][1]:14.8f} {cell[2][2]:14.8f}
{cell_ref}    &END CELL
    &COORD
{coords}    &END COORD
{kinds}  &END SUBSYS
&END FORCE_EVAL
"""


def tag_of(name):
    return re.sub(r"[^A-Za-z0-9]", "_", name)


def restart_structure(path):
    """Cell vectors and Cartesian coordinates (Angstrom) of the last geometry in a CP2K restart file."""
    text = open(path).read()
    cell_block = re.search(r"&CELL\n(.*?)&END CELL", text, re.S).group(1)
    cell = [[float(x) for x in re.search(rf"^\s*{v}\s+(.*)$", cell_block, re.M).group(1).split()[:3]] for v in "ABC"]
    coord_block = re.search(r"&COORD\n(.*?)&END COORD", text, re.S).group(1)
    assert "SCALED" not in coord_block
    atoms = [(t[0], [float(x) for x in t[1:4]]) for t in (line.split() for line in coord_block.splitlines()) if t]
    return cell, atoms


if __name__ == "__main__":
    os.makedirs("dft", exist_ok=True)
    if sys.argv[1] == "new":
        xc_key, basis_file, names = sys.argv[2], sys.argv[3], sys.argv[4:]
        for name in names:
            cell, atoms = structure(name)
            project = f"{xc_key}_{tag_of(name)}"
            with open(f"dft/{project}.inp", "w") as f:
                f.write(dft_input(project, xc_key, cell, atoms, basis_file, name in SMEARED, dft_kmesh(cell),
                                  broyden=BROYDEN_ALPHA_NBUFFER.get(name, (0.2, 32)),
                                  nonlocal_cutoff=NONLOCAL_CUTOFF_RY.get((xc_key, name))))
            print(f"{project:28s} atoms {len(atoms):2d}  k {dft_kmesh(cell)}")
    elif sys.argv[1] == "continue":
        basis_file, projects = sys.argv[2], sys.argv[3:]
        name_of_tag = {tag_of(n): n for n in list(real_crystals()) + sorted(STRUCTURES_0120)}
        for project in projects:
            xc_key = max((x for x in XC if project.startswith(x + "_")), key=len)  # r2scan_d4_X starts with r2scan_ too
            match = re.fullmatch(rf"{xc_key}_(.+?)(?:_c(\d+))?", project)
            tag, n = match.group(1), int(match.group(2) or 0)
            cell, atoms = restart_structure(f"dft/{project}-1.restart")
            k = dft_kmesh(structure(name_of_tag[tag])[0])
            new = f"{xc_key}_{tag}_c{n + 1}"
            with open(f"dft/{new}.inp", "w") as f:
                f.write(dft_input(new, xc_key, cell, atoms, basis_file, name_of_tag[tag] in SMEARED, k, max_force=2.0e-6,
                                  broyden=BROYDEN_ALPHA_NBUFFER.get(tag, (0.2, 32)),
                                  nonlocal_cutoff=NONLOCAL_CUTOFF_RY.get((xc_key, tag)),
                                  fixed_grid=(xc_key, tag) in FIXED_GRID_CONTINUATION))
            print(f"{new:28s} from dft/{project}-1.restart  k {k}")
    elif sys.argv[1] == "cutoff":
        # cutoff check: CELL_OPT at a higher density cutoff, started from the final cell at 1000 Ry, written to cutoff<Ry>/
        cutoff, basis_file, projects = int(sys.argv[2]), sys.argv[3], sys.argv[4:]
        name_of_tag = {tag_of(n): n for n in list(real_crystals()) + sorted(STRUCTURES_0120)}
        os.makedirs(f"cutoff{cutoff}", exist_ok=True)
        for project in projects:
            xc_key = max((x for x in XC if project.startswith(x + "_")), key=len)  # r2scan_d4_X starts with r2scan_ too
            tag = re.fullmatch(rf"{xc_key}_(.+?)(?:_c(\d+))?", project).group(1)
            cell, atoms = restart_structure(f"dft/{project}-1.restart")
            k = dft_kmesh(structure(name_of_tag[tag])[0])
            new = f"{xc_key}_{tag}"
            with open(f"cutoff{cutoff}/{new}.inp", "w") as f:
                f.write(dft_input(new, xc_key, cell, atoms, basis_file, name_of_tag[tag] in SMEARED, k, max_force=2.0e-6,
                                  broyden=BROYDEN_ALPHA_NBUFFER.get(tag, (0.2, 32)),
                                  nonlocal_cutoff=NONLOCAL_CUTOFF_RY.get((xc_key, tag)), cutoff=cutoff))
            print(f"cutoff{cutoff}/{new:28s} from dft/{project}-1.restart  k {k}")
