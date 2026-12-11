"""Collect energy, forces and stress of the 0243 benchmark (current CP2K master vs fix, 8/48/96/192 ranks).

Reference of each case: the fix at 8 ranks (grid never distributed in blocks there).
A run repeated with more SCF steps (directory <code>_rerun/) replaces the first run.
Writes benchmark_table.txt: one row per case and run, with blocked grid yes/no, status and the
largest deviation from the reference in energy (Ha), force component (Ha/bohr) and stress component (bar).
"""
import glob
import os
import re

RANKS = [8, 48, 96, 192]


def read_run(path):
    if not os.path.isfile(path):
        return {"status": "not run"}
    text = open(path).read()
    run = {"blocked": "YES" if re.search(r"the grid is blocked:\s+YES", text) else "NO"}
    if "CPASSERT" in text or "qs_dispersion_nonloc.F" in text and "[ABORT]" in text:
        run["status"] = "abort (CPASSERT)"
        return run
    if "SCF run NOT converged" in text:
        run["status"] = "SCF not converged"
        return run
    energy = re.findall(r"ENERGY\| Total FORCE_EVAL \( QS \) energy \[hartree\]\s+(\S+)", text)
    if not energy:
        run["status"] = "no energy"
        return run
    run["status"] = "ok"
    run["energy"] = float(energy[-1])
    run["forces"] = [
        [float(v) for v in m.groups()]
        for m in re.finditer(r"FORCES\|\s+\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+\S+\n", text)
    ]
    block = text[text.rfind("STRESS| Analytical stress tensor [bar]"):]
    run["stress"] = [
        [float(v) for v in m.groups()]
        for m in re.finditer(r"STRESS\|\s+[xyz]\s+(-?\d\S*)\s+(-?\d\S*)\s+(-?\d\S*)", block)
    ][:3]
    return run


def max_abs_difference(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


lines = [f"{'case':24s} {'code':7s} {'ranks':>5s} {'blocked':>7s} {'status':20s} {'max|dE| Ha':>11s} {'max|dF| Ha/bohr':>15s} {'max|dsigma| bar':>15s}"]
for case_dir in sorted(glob.glob("fix/r8/*/")):
    case = os.path.basename(case_dir.rstrip("/"))
    reference = read_run(f"fix/r8/{case}/sp.out")
    for code in ["master", "fix"]:
        for ranks in RANKS:
            run = read_run(f"{code}/r{ranks}/{case}/sp.out")
            rerun = f"{code}_rerun/r{ranks}/{case}/sp.out"
            if os.path.isfile(rerun):
                run = read_run(rerun)
                run["status"] += " (MAX_SCF 1000)"
            row = f"{case:24s} {code:7s} {ranks:5d} {run.get('blocked', '-'):>7s} {run['status']:20s}"
            if run["status"].startswith("ok") and reference["status"] == "ok":
                row += f" {abs(run['energy'] - reference['energy']):11.1e}"
                row += f" {max_abs_difference(run['forces'], reference['forces']):15.1e}"
                row += f" {max_abs_difference(run['stress'], reference['stress']):15.1e}"
            lines.append(row)
open("benchmark_table.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
