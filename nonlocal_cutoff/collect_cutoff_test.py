# 0243: runs with NON_LOCAL CUTOFF set (separate grid for the nonlocal term): optB88-vdW, 16 ranks, density grid in blocks
# (PW_GRID_BLOCKED TRUE, r16b) with the current CP2K master and with the fix, and the fix without blocks (r16) as reference.
# usage: python3 collect_cutoff_test.py <nonlocal_cutoff_test folder>
import re
import sys
root = sys.argv[1]


def read_run(path):
    text = open(path).read()
    energy = float(re.findall(r"ENERGY\| Total FORCE_EVAL.*?(-?\d+\.\d+)\s*$", text, re.M)[-1])
    forces = [list(map(float, m.groups())) for m in re.finditer(r"FORCES\|\s+\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+\S+\n", text)]
    stress = [list(map(float, m.groups())) for m in re.finditer(r"STRESS\|\s+[xyz]\s+(\S+)\s+(\S+)\s+(\S+)\n",
                                                                  text.split("STRESS| Analytical stress tensor [bar]")[-1])][:3]
    blocked = "YES" in re.findall(r"the grid is blocked:\s+(\w+)", text)
    return energy, forces, stress, blocked


print("%-34s %-8s %-22s %-22s %-22s %10s %10s" % ("case", "blocks", "E ref (no blocks, fix)", "E master (blocks)", "E fix (blocks)",
                                                 "dF max", "dsigma max"))
for crystal in ["graphite", "h_BN", "MoS2"]:
    for cut in [500, 1000]:
        case = "optb88_vdw_%s_c%d" % (crystal, cut)
        ref = read_run("%s/fix/r16/%s/sp.out" % (root, case))
        mas = read_run("%s/master/r16b/%s/sp.out" % (root, case))
        fix = read_run("%s/fix/r16b/%s/sp.out" % (root, case))
        df = max(abs(a - b) for fa, fb in zip(mas[1], fix[1]) for a, b in zip(fa, fb))
        ds = max(abs(a - b) for sa, sb in zip(mas[2], fix[2]) for a, b in zip(sa, sb))
        print("%-34s %-8s %22.15f %22.15f %22.15f %10.1e %10.1e" % (case, "yes" if fix[3] else "no", ref[0], mas[0], fix[0], df, ds))
print("dF max, dsigma max: largest difference of a force component (Ha/bohr) / stress component (bar) between master and fix, both with blocks")
