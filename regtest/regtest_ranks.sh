#!/bin/bash
# regtest candidate with master and fix at 1-4 ranks (blocked grid forced): total energy or abort
module load chem CP2K/2026.2-foss-2025b-cpu >/dev/null 2>&1
export CP2K_DATA_DIR=$PWD/../../0000_build_otus_nlvdw/source/data OMP_NUM_THREADS=1
for b in master fix; do for n in 1 2 3 4; do
  rm -f ${b}_n$n.out; timeout 300 nice mpirun -np $n ../../0000_build_otus_nlvdw/runtime_$b/cp2k.sh -i Ar_energy_blocked_grid.inp -o ${b}_n$n.out > /dev/null 2>&1
  echo "$b n=$n $(grep 'ENERGY| Total' ${b}_n$n.out | awk '{print $NF}') abort $(grep -c CPASSERT ${b}_n$n.out) $(grep -m1 'CP2K   ' ${b}_n$n.out | awk '{print $(NF-1)}')"
done; done
