# Nonlocal van der Waals functionals on a density grid distributed in blocks

Inputs, outputs and scripts for the CP2K pull request that fixes the abort of nonlocal van der Waals functionals
(vdW-DF type and rVV10) when the density grid is distributed in blocks over the MPI ranks.

On the current CP2K master such a run stops in `prepare_nlvdw_density` (`qs_dispersion_nonloc.F`) at
`CPASSERT(np == SIZE(rho))`: the length of the local density array was taken from the number of local
reciprocal-space points, which differs from the local real-space size when the blocks are uneven.

Versions: current CP2K master 2751791e47 (10 Dec 2026) and the same with the change of the pull request (`fix.patch`).

## Benchmark

Six layered crystals (graphite, h-BN, MoS2, PtS2, GaS, Bi2Se3) at their experimental cells
(`real_crystals.py`), three functionals (optB88-vdW, rev-vdW-DF2, r2SCAN+rVV10), energy, forces and analytic stress,
TZV2P-MOLOPT-PBE-GTH / TZV2P-MOLOPT-SCAN-GTH (r2SCAN) with GTH pseudopotentials (UZH files), 1000 Ry cutoff, Monkhorst-Pack k-point meshes, no `NON_LOCAL%CUTOFF`
(the nonlocal term is evaluated on the main density grid). Each input was run on one node (Otus, PC2) with
8, 48, 96 and 192 MPI ranks, once with the current CP2K master and once with the pull request.

- `master/r<ranks>/<functional>_<crystal>/`, `fix/r<ranks>/<functional>_<crystal>/`: input `sp.inp` and output `sp.out`.
- `fix_rerun/r96/rev_vdw_df2_h_BN/`: the same run with `MAX_SCF 1000`; its SCF did not converge within 300 steps
  (318 steps needed; the same input needs 112 steps at 48 ranks without blocks).
- `benchmark_table.txt`: a table of all test cases (written by `collect_benchmark.py`): whether the grid was distributed
  in blocks, status, and the largest deviation of energy, force components and stress components from the run of the
  pull request at 8 ranks (no blocks there).
- `make_benchmark_inputs.py`, `make_vdw_inputs.py`, `real_crystals.py`: input generation.

Result: the grid is distributed in blocks in 20 of the 72 runs of each version (vdW-DF functionals at 96 and 192 ranks).
The current CP2K master aborts in 10 of them. With the pull request all 72 runs finish. Where both versions run, the
results are identical bit for bit. The deviations from the 8-rank run come from the SCF convergence (`EPS_SCF 1e-7`): they
are of the same size without blocks (48 ranks) and with the current CP2K master.

The kernel tables `vdw_r32768_k4096.dat` and `rvv10_r32768_k4096.dat` are not part of this repository (40 MB each); they are
written by `generate_kernel_tables.py` (`python generate_kernel_tables.py vdw 32768 4096 vdw_r32768_k4096.dat`, the same
with `rvv10`). The tables distributed with CP2K end at a wave vector below what a 1000 Ry density grid in these cells
needs. This is unrelated to the bug fixed here; the regtest below uses the table distributed with CP2K.

## Runs with `NON_LOCAL%CUTOFF`

With `NON_LOCAL%CUTOFF` the nonlocal term is evaluated on a grid of its own, which CP2K never distributes in blocks. The
same crystals (graphite, h-BN, MoS₂) with optB88-vdW and `NON_LOCAL%CUTOFF` 500 and 1000 Ry were run at 16 MPI ranks with
the main density grid distributed in blocks (`PW_GRID_BLOCKED TRUE`, folders `master/r16b`, `fix/r16b` in `nonlocal_cutoff/`)
and, as reference, without blocks (`fix/r16`). The current CP2K master and the pull request give bitwise identical
energies, forces and stress tensors (`nonlocal_cutoff/cutoff_table.txt`, written by `collect_cutoff_test.py`).

## Regtest

`regtest/Ar_energy_blocked_grid.inp` (added to `tests/QS/regtest-rVV10`): four Ar atoms with rVV10 in an orthorhombic cell,
`PW_GRID_BLOCKED TRUE`, density grid 40 x 45 x 45. Outputs of the current CP2K master (`master_n<ranks>.out`) and of the
pull request (`fix_n<ranks>.out`) at 1 to 4 ranks (`regtest_ranks.sh`):

| MPI ranks | current CP2K master | pull request |
|---|---|---|
| 1 | -84.669887179665224 | -84.669887179665224 |
| 2 | abort | -84.669887179665267 |
| 3 | abort | -84.669887179665238 |
| 4 | abort | -84.669887179665253 |

`scan_cells.sh` shows which cells abort at 2 ranks: those where the grid sizes along x and y differ in parity.
