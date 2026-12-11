# 0165: kernel tables of the vdW-DF (vdW_kernel_table.dat, used by LMKLL/DRSLL) and rVV10 (rVV10_kernel_table.dat) nonlocal
# functionals with a finer radial mesh. Python port of Quantum ESPRESSO 6.4 PW/src/generate_vdW_kernel_table.f90 and
# generate_rVV10_kernel_table.f90 (same q meshes, r_max = 100 bohr, Gauss-Legendre quadrature in atan(a) with 256 points,
# radial Fourier transform, spline second derivatives; file format read by CP2K qs_dispersion_nonloc.F).
# Why: the tables distributed with CP2K have 1024 radial points, dr = 100/1024 bohr, and the same 1024 k points
# (dk = 2 pi / 100 bohr, k_max = 64.3 bohr^-1). (1) The trapezoidal radial transform has an error ~ (k dr)^2: phi(k) at
# k = 10 bohr^-1 is 8 % too small and above the Nyquist wave vector pi/dr = 32.2 bohr^-1 the values are aliased (|phi| rises
# again). (2) A full (non-spherical) 1000 Ry density grid in a skewed cell reaches beyond k_max (CPASSERT in interpolate_kernel).
# Here phi(r) is sampled on Nr_points radial points (dr = 100 bohr / Nr_points) for the transform, and the table holds
# Nk_points k points with the unchanged spacing dk = 2 pi / 100 bohr (k_max = Nk_points dk). With Nr_points = Nk_points = 1024
# the tables distributed with CP2K are reproduced (rVV10 to 1e-14; vdW-DF: see 0165 STATUS.txt).
# usage: python generate_kernel_tables.py <vdw|rvv10> <Nr_points> <Nk_points> <output file> [nproc]
import sys
from multiprocessing import Pool

import numpy as np

KIND, NR, NK, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
NPROC = int(sys.argv[5]) if len(sys.argv) > 5 else 1
R_MAX = 100.0
NQS = 20
Q_MESH = {
    "vdw": [1.0e-5, 0.0449420825586261, 0.0975593700991365, 0.159162633466142, 0.231286496836006, 0.315727667369529,
            0.414589693721418, 0.530335368404141, 0.665848079422965, 0.824503639537924, 1.010254382520950, 1.227727621364570,
            1.482340921174910, 1.780437058359530, 2.129442028133640, 2.538050036534580, 3.016440085356680, 3.576529545442460,
            4.232271035198720, 5.0],
    "rvv10": [1.0e-4, 3.0e-4, 5.893850845618885e-4, 1.008103720396345e-3, 1.613958359589310e-3, 2.490584839564653e-3,
              3.758997979748929e-3, 5.594297198907115e-3, 8.249838297569416e-3, 1.209220822453922e-2, 1.765183095571029e-2,
              2.569619042667097e-2, 3.733577865542191e-2, 5.417739477463518e-2, 7.854595729872216e-2, 0.113805449932145,
              0.164823306218807, 0.238642339497217, 0.345452975434964, 0.5],
}[KIND]
DR = R_MAX / NR
DK = 2.0 * np.pi / R_MAX
R = DR * np.arange(1, NR + 1)
SMALL = 1.0e-15
GAMMA = 4.0 * np.pi / 9.0


def gauss_legendre_in_atan(a_min, a_max, n):
    """prep_gaussian_quadrature of QE: Gauss-Legendre points and weights for t = atan(a) in [atan(a_min), atan(a_max)]."""
    x, w = np.polynomial.legendre.leggauss(n)
    midpoint = 0.5 * (np.arctan(a_min) + np.arctan(a_max))
    length = 0.5 * (np.arctan(a_max) - np.arctan(a_min))
    return midpoint + length * x, length * w


if KIND == "vdw":
    t, weights = gauss_legendre_in_atan(0.0, 64.0, 256)
    A = np.tan(t)
    A2 = A**2
    weights = weights * (1.0 + A2)
    SIN, COS = np.sin(A), np.cos(A)
    ai, bi = A[:, None], A[None, :]
    W_AB = (2.0 * weights[:, None] * weights[None, :]
            * ((3.0 - A2[:, None]) * bi * COS[None, :] * SIN[:, None] + (3.0 - A2[None, :]) * ai * COS[:, None] * SIN[None, :]
               + (A2[:, None] + A2[None, :] - 3.0) * SIN[:, None] * SIN[None, :] - 3.0 * ai * bi * COS[:, None] * COS[None, :])
            / (ai * bi))


def nu_of(d):
    """nu(a) of the vdW-DF kernel (Dion et al. PRL 92, 246401 (2004), Eq. 16) for an array of d, shape (len(d), 256)."""
    d = d[:, None]
    return np.where(d <= SMALL, A2[None, :] / 2.0, A2[None, :] / ((1.0 - np.exp(-(A2[None, :] * GAMMA) / d**2)) * 2.0))


def phi_real_space(pair):
    q1, q2 = Q_MESH[pair[0]], Q_MESH[pair[1]]
    if KIND == "rvv10":
        d1, d2 = q1 * R**2, q2 * R**2
        return -24.0 / ((d1 + 1.0) * (d2 + 1.0) * (d1 + d2 + 2.0))
    d1, d2 = q1 * R, q2 * R
    phi = np.empty(NR)
    for start in range(0, NR, 64):
        nu, nu1 = nu_of(d1[start:start + 64]), nu_of(d2[start:start + 64])
        w, x = nu[:, :, None], nu[:, None, :]
        y, z = nu1[:, :, None], nu1[:, None, :]
        T = (1.0 / (w + x) + 1.0 / (y + z)) * (1.0 / ((w + y) * (x + z)) + 1.0 / ((w + z) * (y + x)))
        phi[start:start + 64] = np.einsum("rab,ab->r", T, W_AB) / np.pi**2
    return phi


def radial_fft(phi):
    """phi(k_i), k_i = i dk, i = 0..NK, from phi(r_j), r_j = j dr, j = 1..NR (QE radial_fft, trapezoidal end correction)."""
    k = DK * np.arange(1, NK + 1)
    phi_k = np.empty(NK + 1)
    phi_k[0] = np.sum(phi * R**2) - 0.5 * R[-1]**2 * phi[-1]
    for start in range(0, NK, 256):
        kb = k[start:start + 256]
        phi_k[1 + start:1 + start + len(kb)] = ((np.sin(np.outer(kb, R)) @ (phi * R)) / kb
                                                - 0.5 * phi[-1] * R[-1] * np.sin(kb * R[-1]) / kb)
    return 4.0 * np.pi * phi_k * DR


def spline_second_derivatives(phi):
    """set_up_splines of QE (natural cubic spline on the uniform k mesh)."""
    d2 = np.zeros(NK + 1)
    tmp = np.zeros(NK + 1)
    for i in range(1, NK):
        temp_2 = 0.5 * d2[i - 1] + 2.0
        d2[i] = (0.5 - 1.0) / temp_2
        tmp[i] = (phi[i + 1] - phi[i]) / DK - (phi[i] - phi[i - 1]) / DK
        tmp[i] = (6.0 * tmp[i] / (2.0 * DK) - 0.5 * tmp[i - 1]) / temp_2
    d2[NK] = 0.0
    for i in range(NK - 1, -1, -1):
        d2[i] = d2[i] * d2[i + 1] + tmp[i]
    return d2


def kernel_and_second_derivative(pair):
    phi_k = radial_fft(phi_real_space(pair))
    return phi_k, spline_second_derivatives(phi_k)


def write_array(f, values):
    for start in range(0, len(values), 4):
        f.write("".join("%23.14E" % v for v in values[start:start + 4]) + "\n")


if __name__ == "__main__":
    pairs = [(q1, q2) for q1 in range(NQS) for q2 in range(q1 + 1)]
    with Pool(NPROC) as pool:
        tables = pool.map(kernel_and_second_derivative, pairs)
    with open(OUT, "w") as f:
        f.write("%5d%5d\n" % (NQS, NK))
        write_array(f, [R_MAX])
        write_array(f, Q_MESH)
        for itable in range(2):
            for table in tables:
                write_array(f, table[itable])
