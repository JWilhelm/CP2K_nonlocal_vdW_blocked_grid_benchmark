#!/bin/bash
# 2-rank master runs of the regtest candidate for several cells/cutoffs: grid sizes, blocked, abort?
module load chem CP2K/2026.2-foss-2025b-cpu >/dev/null 2>&1
export CP2K_DATA_DIR=$PWD/../../0000_build_otus_nlvdw/source/data OMP_NUM_THREADS=1
for a in 5.10 4.90 4.70; do for c in 150 180 220; do
  sed -e "s/PRINT_LEVEL LOW/PRINT_LEVEL MEDIUM/" -e "s/ABC 5.10 5.31 5.52/ABC $a 5.31 5.52/" -e "s/CUTOFF 180/CUTOFF $c/" -e "s/MAX_SCF 20/MAX_SCF 1/" Ar_energy_blocked_grid.inp > t.inp
  rm -f t.out; timeout 120 nice mpirun -np 2 ../../0000_build_otus_nlvdw/runtime_master/cp2k.sh -i t.inp -o t.out > /dev/null 2>&1
  echo "a=$a cut=$c grid $(grep -m3 'Bounds   [123]' t.out | awk '{print $NF}' | tr '\n' ' ') blocked $(grep -m1 'blocked' t.out | awk '{print $NF}') abort $(grep -c CPASSERT t.out)"
done; done
