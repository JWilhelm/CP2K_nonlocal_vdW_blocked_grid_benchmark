# 0243: single points (energy, forces, analytic stress) of six layered crystals with three nonlocal vdW functionals, the nonlocal
# term on the full density grid (no NON_LOCAL CUTOFF), set up as the 0165 cell optimisations (make_vdw_inputs.dft_input) at the
# experimental cells. Each input is run with the current CP2K master and with the fix, at 8, 48, 96 and 192 MPI ranks: the
# density grid is distributed in blocks at the larger rank counts, where the current master aborts in prepare_nlvdw_density.
# usage (Otus, 0243 run folder): python make_benchmark_inputs.py <BASIS_MOLOPT_UZH> <vdW-DF kernel table> <rVV10 kernel table>
import os
import sys

import make_vdw_inputs as m

CRYSTALS = ["graphite", "h-BN", "MoS2", "PtS2", "GaS", "Bi2Se3"]
m.XC["optb88_vdw"] = ("PBE", "      &XC_FUNCTIONAL\n        &GGA_X_OPTB88_VDW\n        &END GGA_X_OPTB88_VDW\n"
                             "        &LDA_C_PW\n        &END LDA_C_PW\n      &END XC_FUNCTIONAL\n"
                             "      &VDW_POTENTIAL\n        DISPERSION_FUNCTIONAL NON_LOCAL\n        &NON_LOCAL\n"
                             "          TYPE DRSLL\n          KERNEL_FILE_NAME {vdw_kernel}\n{nonlocal_cutoff}"
                             "        &END NON_LOCAL\n      &END VDW_POTENTIAL\n")
FUNCTIONALS = ["optb88_vdw", "rev_vdw_df2", "r2scan_rvv10"]
RANKS = [8, 48, 96, 192]

basis_file, vdw_kernel, rvv10_kernel = sys.argv[1:4]
for xc in FUNCTIONALS:
    for name in CRYSTALS:
        cell, atoms = m.real_crystals()[name][1:]
        cell = [list(map(float, v)) for v in cell]
        atoms = [(el, list(map(float, r))) for el, r in atoms]
        text = m.dft_input("sp", xc, cell, atoms, basis_file, name in m.SMEARED, m.dft_kmesh(cell),
                           kernels={"rvv10": rvv10_kernel, "vdw": vdw_kernel})
        text = text.replace("  RUN_TYPE CELL_OPT", "  RUN_TYPE ENERGY_FORCE")
        text = text[:text.index("&MOTION")] + text[text.index("&FORCE_EVAL"):]
        text = text.replace("  &PRINT\n    &STRESS_TENSOR ON", "  &PRINT\n    &FORCES ON\n    &END FORCES\n    &STRESS_TENSOR ON")
        for binary in ("master", "fix"):
            for ranks in RANKS:
                d = f"{binary}/r{ranks}/{xc}_{m.tag_of(name)}"
                os.makedirs(d, exist_ok=True)
                with open(f"{d}/sp.inp", "w") as f:
                    f.write(text)
                with open(f"queue_{binary}_r{ranks}.txt", "a") as f:
                    f.write(f"{os.path.abspath(d)} sp.inp {ranks}\n")
