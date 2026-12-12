"""Fused CUDA kernels (CuPy NVRTC, torch owns the arrays) for the per-node preprocessing of the TiO2 solver inputs,
with hand-written backward passes:

  classical(rho, sm)  octant means of eps, 1/eps, rho, rho/eps^2 and of the gradient of the smoothed density sm over
                      the 2 x 2 x 2 voxels of every octant (weights 2/3, 1/3), normal, subpixel-smoothed tensor and its inverse,
                      pole slope; written straight into the whole-grid octant tensors T (B, P, 8, 6, N, N) and the
                      slope diagonals Bd (B, P, 8, 3, N, N) (same model as tio2.coarse_classical_vox);
  corrected(T, d)     Cholesky-factor corrections of the octant tensors by the closure output d, scaled to
                      lambda_max <= 1 (same as train3d.corrected), in the (B, planes, 8, 6, N, N) layout.

One thread per coarse node does all its octants in registers; the backward kernels recompute the forward
intermediates. Replaces torch graphs of a few hundred small kernels (batched 3x3 cuBLAS products, rolls)."""
from __future__ import annotations

import numpy as np
import torch

_SRC = r"""
__device__ __forceinline__ int wrap(int a, int n) { return a < 0 ? a + n : (a >= n ? a - n : a); }

// symmetric 3x3 in the 6-vector order [00, 11, 22, 01, 02, 12]
__device__ __forceinline__ void inv6(const REAL* m, REAL* k) {
    REAL c00 = m[1]*m[2] - m[5]*m[5], c11 = m[0]*m[2] - m[4]*m[4], c22 = m[0]*m[1] - m[3]*m[3];
    REAL c01 = m[4]*m[5] - m[3]*m[2], c02 = m[3]*m[5] - m[4]*m[1], c12 = m[3]*m[4] - m[0]*m[5];
    REAL det = m[0]*c00 + m[3]*c01 + m[4]*c02, id = (REAL)1 / det;
    k[0] = c00*id; k[1] = c11*id; k[2] = c22*id; k[3] = c01*id; k[4] = c02*id; k[5] = c12*id;
}
__device__ __forceinline__ REAL s6(const REAL* m, int a, int b) {   // entry (a, b) of a 6-vector matrix
    if (a == b) return m[a];
    int lo = a < b ? a : b, hi = a < b ? b : a;
    return m[lo == 0 ? (hi == 1 ? 3 : 4) : 5];
}

// ---------------- classical model: anisotropic subpixel smoothing ----------------
// voxel fields at (z, y, x): e, 1/e, rho, rho/e^2, grad(sm) (central, periodic in x, y; replicated ends in z)
struct Vox { REAL f[7]; };
__device__ __forceinline__ void voxel(const REAL* rho, const REAL* sm, int b, int z, int y, int x, int Z, int n, int ny, REAL c, REAL ebg, REAL* f) {
    long pl = (long)ny * n, base = (long)b * Z * pl;
    REAL r = rho[base + z * pl + (long)y * n + x], e = ebg + r * c, ie = 1 / e;
    f[0] = e; f[1] = ie; f[2] = r; f[3] = r * ie * ie;
    const REAL* s = sm + base;
    f[4] = (REAL)0.5 * (s[z * pl + (long)y * n + wrap(x + 1, n)] - s[z * pl + (long)y * n + wrap(x - 1, n)]);
    f[5] = (REAL)0.5 * (s[z * pl + (long)wrap(y + 1, ny) * n + x] - s[z * pl + (long)wrap(y - 1, ny) * n + x]);
    int zu = z + 1 < Z ? z + 1 : Z - 1, zd = z - 1 >= 0 ? z - 1 : 0;
    f[6] = (REAL)0.5 * (s[zu * pl + (long)y * n + x] - s[zd * pl + (long)y * n + x]);
}
// the two voxels (index, weight) of an octant side along one axis: + side of node I: 3I (2/3), 3I+1 (1/3);
// - side: 3I-1 (2/3), 3I-2 (1/3)
__device__ __forceinline__ void side(int I, int bit, int* v, REAL* w) {
    if (!bit) { v[0] = 3*I; v[1] = 3*I + 1; } else { v[0] = 3*I - 1; v[1] = 3*I - 2; }
    w[0] = (REAL)2 / 3; w[1] = (REAL)1 / 3;
}
__device__ void oct_means(const REAL* rho, const REAL* sm, int b, int kz, int J, int I, int o, int Z, int n, int ny, REAL c, REAL ebg, REAL* a) {
    int vx[2], vy[2], vz[2]; REAL wx[2], wy[2], wz[2];
    side(I, o & 1, vx, wx); side(J, (o >> 1) & 1, vy, wy); side(kz, (o >> 2) & 1, vz, wz);
    for (int q = 0; q < 7; ++q) a[q] = 0;
    for (int iz = 0; iz < 2; ++iz) for (int iy = 0; iy < 2; ++iy) for (int ix = 0; ix < 2; ++ix) {
        REAL f[7], w = wx[ix] * wy[iy] * wz[iz];
        voxel(rho, sm, b, vz[iz], wrap(vy[iy], ny), wrap(vx[ix], n), Z, n, ny, c, ebg, f);
        for (int q = 0; q < 7; ++q) a[q] += w * f[q];
    }
}
// subpixel-smoothed tensor E (6), its inverse K (6) and the slope Bt (6) from the octant means a = (e, 1/e, rho, rho/e^2, g)
__device__ void kottke(const REAL* a, REAL dE, REAL* nv, REAL* E, REAL* K, REAL* Bt, bool* ok) {
    REAL g2 = a[4]*a[4] + a[5]*a[5] + a[6]*a[6];
    REAL nn = sqrt(g2 > (REAL)1e-24 ? g2 : (REAL)1e-24);
    *ok = nn > (REAL)1e-12;
    for (int q = 0; q < 3; ++q) nv[q] = *ok ? a[4 + q] / nn : (REAL)0;
    REAL H = 1 / a[1], beta = a[3] / (a[1] * a[1]);
    const int pa[6] = {0, 1, 2, 0, 0, 1}, pb[6] = {0, 1, 2, 1, 2, 2};
    for (int q = 0; q < 6; ++q) {
        REAL P = nv[pa[q]] * nv[pb[q]], I = q < 3 ? (REAL)1 : (REAL)0;
        Bt[q] = a[2] * (I - P) + beta * P;
        E[q] = a[0] * (I - P) + H * P + Bt[q] * dE;
    }
    inv6(E, K);
}

// KOTF: whole-grid octant tensors T (B, P, 8, 6, N, N) and slope diagonals Bd (B, P, 8, 3, N, N); slab nodes
// kz = p - k0 in 0..NS (up octants for kz < NS, down octants for kz > 0); background silica below plane
// k0 + NS/2, air from there on.
extern "C" __global__ void kotf(int B, int P, int N, int NY, int Z, int n, int ny, int k0, int NS, REAL c, REAL dE, REAL isub,
        REAL ebg, int kair, const REAL* rho, const REAL* sm, REAL* T, REAL* Bd) {
    int I = blockIdx.x * blockDim.x + threadIdx.x, J = blockIdx.y * blockDim.y + threadIdx.y;
    int pb = blockIdx.z * blockDim.z + threadIdx.z, p = pb % P, b = pb / P;
    if (I >= N || J >= NY || b >= B) return;
    long NN = (long)NY * N, nd = (long)J * N + I;
    int kz = p - k0;
    for (int o = 0; o < 8; ++o) {
        int bz = (o >> 2) & 1;
        bool valid = bz == 0 ? (kz >= 0 && kz < NS) : (kz >= 1 && kz <= NS);
        REAL bg = (bz == 0 ? p >= kair : p > kair) ? (REAL)1 : isub;    // outside the slab: silica, air from kair up
        REAL K[6] = {bg, bg, bg, 0, 0, 0}, Bt[6] = {0, 0, 0, 0, 0, 0};
        if (valid) {
            REAL a[7], nv[3], E[6]; bool ok;
            oct_means(rho, sm, b, kz, J, I, o, Z, n, ny, c, ebg, a);
            kottke(a, dE, nv, E, K, Bt, &ok);
        }
        long t0 = (((long)b * P + p) * 8 + o) * 6 * NN + nd, b0 = (((long)b * P + p) * 8 + o) * 3 * NN + nd;
        for (int q = 0; q < 6; ++q) T[t0 + q * NN] = K[q];
        for (int q = 0; q < 3; ++q) Bd[b0 + q * NN] = Bt[q];
    }
}

// KOTB1: per slab octant, the gradient of the 7 octant means from gT, gBd: G7 (B, NS+1, 8, 7, N, N).
extern "C" __global__ void kotb1(int B, int P, int N, int NY, int Z, int n, int ny, int k0, int NS, REAL c, REAL dE, REAL ebg,
        const REAL* rho, const REAL* sm, const REAL* gT, const REAL* gBd, REAL* G7) {
    int I = blockIdx.x * blockDim.x + threadIdx.x, J = blockIdx.y * blockDim.y + threadIdx.y;
    int kb = blockIdx.z * blockDim.z + threadIdx.z, kz = kb % (NS + 1), b = kb / (NS + 1);
    if (I >= N || J >= NY || b >= B) return;
    long NN = (long)NY * N, nd = (long)J * N + I;
    int p = k0 + kz;
    const int pa[6] = {0, 1, 2, 0, 0, 1}, pbb[6] = {0, 1, 2, 1, 2, 2};
    for (int o = 0; o < 8; ++o) {
        int bz = (o >> 2) & 1;
        bool valid = bz == 0 ? kz < NS : kz >= 1;
        long g0 = (((long)b * (NS + 1) + kz) * 8 + o) * 7 * NN + nd;
        if (!valid) { for (int q = 0; q < 7; ++q) G7[g0 + q * NN] = 0; continue; }
        REAL a[7], nv[3], E[6], K[6], Bt[6]; bool ok;
        oct_means(rho, sm, b, kz, J, I, o, Z, n, ny, c, ebg, a);
        kottke(a, dE, nv, E, K, Bt, &ok);
        long t0 = (((long)b * P + p) * 8 + o) * 6 * NN + nd, b0 = (((long)b * P + p) * 8 + o) * 3 * NN + nd;
        REAL G[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};       // gT placed at the stored entries (upper)
        for (int q = 0; q < 6; ++q) G[pa[q]][pbb[q]] = gT[t0 + q * NN];
        REAL Km[3][3];
        for (int r = 0; r < 3; ++r) for (int s = 0; s < 3; ++s) Km[r][s] = s6(K, r, s);
        REAL KG[3][3], M[3][3];                                  // M = K G K; dL/dE_full = -M
        for (int r = 0; r < 3; ++r) for (int s = 0; s < 3; ++s) { REAL v = 0; for (int t = 0; t < 3; ++t) v += Km[r][t] * G[t][s]; KG[r][s] = v; }
        for (int r = 0; r < 3; ++r) for (int s = 0; s < 3; ++s) { REAL v = 0; for (int t = 0; t < 3; ++t) v += KG[r][t] * Km[t][s]; M[r][s] = v; }
        REAL gE[6] = {-M[0][0], -M[1][1], -M[2][2], -(M[0][1] + M[1][0]), -(M[0][2] + M[2][0]), -(M[1][2] + M[2][1])};
        REAL gB[6];
        for (int q = 0; q < 6; ++q) gB[q] = (q < 3 ? gBd[b0 + q * NN] : (REAL)0) + dE * gE[q];
        REAL H = 1 / a[1], beta = a[3] / (a[1] * a[1]);
        REAL g_ea = 0, g_H = 0, g_fa = 0, g_beta = 0, gP[6];
        for (int q = 0; q < 6; ++q) {
            REAL P_ = nv[pa[q]] * nv[pbb[q]], Iq = q < 3 ? (REAL)1 : (REAL)0;
            g_ea += gE[q] * (Iq - P_); g_H += gE[q] * P_;
            g_fa += gB[q] * (Iq - P_); g_beta += gB[q] * P_;
            gP[q] = gE[q] * (H - a[0]) + gB[q] * (beta - a[2]);
        }
        REAL g[7];
        g[0] = g_ea; g[2] = g_fa;
        g[1] = -g_H / (a[1] * a[1]) - 2 * g_beta * a[3] / (a[1] * a[1] * a[1]);
        g[3] = g_beta / (a[1] * a[1]);
        REAL gn[3] = {0, 0, 0};
        for (int q = 0; q < 6; ++q) {
            if (q < 3) gn[q] += 2 * gP[q] * nv[q];
            else { gn[pa[q]] += gP[q] * nv[pbb[q]]; gn[pbb[q]] += gP[q] * nv[pa[q]]; }
        }
        if (ok) {
            REAL nn = sqrt(a[4]*a[4] + a[5]*a[5] + a[6]*a[6]), dot = nv[0]*gn[0] + nv[1]*gn[1] + nv[2]*gn[2];
            for (int q = 0; q < 3; ++q) g[4 + q] = (gn[q] - nv[q] * dot) / nn;
        } else { g[4] = g[5] = g[6] = 0; }
        for (int q = 0; q < 7; ++q) G7[g0 + q * NN] = g[q];
    }
}

// KOTB2: per voxel, gather of the octant-mean gradients: drho (direct dependence) and dg (gradient of grad(sm)).
extern "C" __global__ void kotb2(int B, int Z, int n, int ny, int N, int NY, int NS, REAL c, REAL ebg, const REAL* rho, const REAL* G7,
        REAL* drho, REAL* dgx, REAL* dgy, REAL* dgz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    int zb = blockIdx.z * blockDim.z + threadIdx.z, z = zb % Z, b = zb / Z;
    if (x >= n || y >= ny || b >= B) return;
    long NN = (long)NY * N;
    // covering octant sides along one axis: (node, bit, weight)
    int nx_[2], bx_[2], ny_[2], by_[2], nz_[2], bz_[2]; REAL wx_[2], wy_[2], wz_[2]; int cx = 0, cy = 0, cz = 0;
    #define COVER(v, M, nd, bt, wt, cnt, per) { int r = v % 3, q = v / 3; \
        if (r == 0) { nd[cnt] = q; bt[cnt] = 0; wt[cnt] = (REAL)2 / 3; ++cnt; } \
        else if (r == 1) { nd[cnt] = q; bt[cnt] = 0; wt[cnt] = (REAL)1 / 3; ++cnt; nd[cnt] = per ? (q + 1) % M : q + 1; bt[cnt] = 1; wt[cnt] = (REAL)1 / 3; ++cnt; } \
        else { nd[cnt] = per ? (q + 1) % M : q + 1; bt[cnt] = 1; wt[cnt] = (REAL)2 / 3; ++cnt; } }
    COVER(x, N, nx_, bx_, wx_, cx, 1)
    COVER(y, NY, ny_, by_, wy_, cy, 1)
    COVER(z, NS + 1, nz_, bz_, wz_, cz, 0)
    #undef COVER
    REAL d[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int iz = 0; iz < cz; ++iz) for (int iy = 0; iy < cy; ++iy) for (int ix = 0; ix < cx; ++ix) {
        int o = bx_[ix] + 2 * by_[iy] + 4 * bz_[iz];
        REAL w = wx_[ix] * wy_[iy] * wz_[iz];
        long g0 = (((long)b * (NS + 1) + nz_[iz]) * 8 + o) * 7 * NN + (long)ny_[iy] * N + nx_[ix];
        for (int q = 0; q < 7; ++q) d[q] += w * G7[g0 + q * NN];
    }
    long v = (((long)b * Z + z) * ny + y) * n + x;
    REAL r = rho[v], e = ebg + r * c, ie = 1 / e;
    drho[v] = d[0] * c - d[1] * c * ie * ie + d[2] + d[3] * (ie * ie - 2 * r * c * ie * ie * ie);
    dgx[v] = d[4]; dgy[v] = d[5]; dgz[v] = d[6];
}

// KOTB3: dsm = transpose of the central differences applied to dg.
extern "C" __global__ void kotb3(int B, int Z, int n, int ny, const REAL* dgx, const REAL* dgy, const REAL* dgz, REAL* dsm) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    int zb = blockIdx.z * blockDim.z + threadIdx.z, z = zb % Z, b = zb / Z;
    if (x >= n || y >= ny || b >= B) return;
    long pl = (long)ny * n, base = (long)b * Z * pl, row = base + z * pl + (long)y * n;
    REAL s = (REAL)0.5 * (dgx[row + wrap(x - 1, n)] - dgx[row + wrap(x + 1, n)]);
    s += (REAL)0.5 * (dgy[base + z * pl + (long)wrap(y - 1, ny) * n + x] - dgy[base + z * pl + (long)wrap(y + 1, ny) * n + x]);
    long col = base + (long)y * n + x;
    if (z - 1 >= 0) s += (REAL)0.5 * dgz[col + (z - 1) * pl];       // + term of node z-1
    if (z == Z - 1) s += (REAL)0.5 * dgz[col + z * pl];             // replicated top: + term of node Z-1
    if (z + 1 < Z) s -= (REAL)0.5 * dgz[col + (z + 1) * pl];        // - term of node z+1
    if (z == 0) s -= (REAL)0.5 * dgz[col];                          // replicated bottom: - term of node 0
    dsm[row + x] = s;
}

// ---------------- closure corrections through the Cholesky factor ----------------
struct Corr { REAL L[6], e[3], c[6], A[6], lam, s, q, p, r, phi; bool iso, rc; };
// L: [L00, L11, L22, L10, L20, L21]; c (corrected factor) likewise; A = c c^T in the 6-vector order
__device__ void corr_fwd(const REAL* m, const REAL* d, Corr& C) {
    C.L[0] = sqrt(m[0]); C.L[3] = m[3] / C.L[0]; C.L[4] = m[4] / C.L[0];
    C.L[1] = sqrt(m[1] - C.L[3] * C.L[3]); C.L[5] = (m[5] - C.L[4] * C.L[3]) / C.L[1];
    C.L[2] = sqrt(m[2] - C.L[4] * C.L[4] - C.L[5] * C.L[5]);
    for (int q = 0; q < 3; ++q) C.e[q] = exp(d[q]);
    C.c[0] = C.L[0] * C.e[0]; C.c[1] = C.L[1] * C.e[1]; C.c[2] = C.L[2] * C.e[2];
    C.c[3] = C.L[3] + (REAL)0.5 * d[3] * C.L[0]; C.c[4] = C.L[4] + (REAL)0.5 * d[4] * C.L[0]; C.c[5] = C.L[5] + (REAL)0.5 * d[5] * C.L[1];
    const REAL* c = C.c;
    C.A[0] = c[0]*c[0]; C.A[1] = c[3]*c[3] + c[1]*c[1]; C.A[2] = c[4]*c[4] + c[5]*c[5] + c[2]*c[2];
    C.A[3] = c[0]*c[3]; C.A[4] = c[0]*c[4]; C.A[5] = c[3]*c[4] + c[1]*c[5];
    // largest eigenvalue (closed form, as train3d.lam_max3)
    const REAL* A = C.A;
    C.q = (A[0] + A[1] + A[2]) / 3;
    REAL p1 = A[3]*A[3] + A[4]*A[4] + A[5]*A[5];
    REAL p2 = (A[0]-C.q)*(A[0]-C.q) + (A[1]-C.q)*(A[1]-C.q) + (A[2]-C.q)*(A[2]-C.q) + 2 * p1;
    C.iso = p2 < (REAL)1e-14;
    C.p = sqrt((C.iso ? (REAL)1 : p2) / 6);
    REAL b0 = (A[0]-C.q)/C.p, b1 = (A[1]-C.q)/C.p, b2 = (A[2]-C.q)/C.p, b3 = A[3]/C.p, b4 = A[4]/C.p, b5 = A[5]/C.p;
    REAL det = b0*(b1*b2 - b5*b5) - b3*(b3*b2 - b5*b4) + b4*(b3*b5 - b1*b4);
    REAL r = det / 2, lim = 1 - (REAL)1e-7;
    C.rc = r < -lim || r > lim;                                    // torch.clamp passes the gradient at the bounds
    C.r = r < -lim ? -lim : (r > lim ? lim : r);
    C.phi = acos(C.r) / 3;
    C.lam = C.iso ? C.q : C.q + 2 * C.p * cos(C.phi);
    C.s = C.lam > 1 ? C.lam : (REAL)1;
}

extern "C" __global__ void corrf(int B, int P, int N, int NY, const REAL* T, const REAL* d, REAL* out) {
    int I = blockIdx.x * blockDim.x + threadIdx.x, J = blockIdx.y * blockDim.y + threadIdx.y;
    int pb = blockIdx.z * blockDim.z + threadIdx.z;
    if (I >= N || J >= NY || pb >= B * P * 8) return;
    long NN = (long)NY * N, t0 = (long)pb * 6 * NN + (long)J * N + I;
    REAL m[6], dd[6];
    for (int q = 0; q < 6; ++q) { m[q] = T[t0 + q * NN]; dd[q] = d[t0 + q * NN]; }
    Corr C; corr_fwd(m, dd, C);
    for (int q = 0; q < 6; ++q) out[t0 + q * NN] = C.A[q] / C.s;
}

extern "C" __global__ void corrb(int B, int P, int N, int NY, const REAL* T, const REAL* d, const REAL* gout, REAL* gT, REAL* gd) {
    int I = blockIdx.x * blockDim.x + threadIdx.x, J = blockIdx.y * blockDim.y + threadIdx.y;
    int pb = blockIdx.z * blockDim.z + threadIdx.z;
    if (I >= N || J >= NY || pb >= B * P * 8) return;
    long NN = (long)NY * N, t0 = (long)pb * 6 * NN + (long)J * N + I;
    REAL m[6], dd[6], go[6];
    for (int q = 0; q < 6; ++q) { m[q] = T[t0 + q * NN]; dd[q] = d[t0 + q * NN]; go[q] = gout[t0 + q * NN]; }
    Corr C; corr_fwd(m, dd, C);
    const REAL* A = C.A;
    // out = A / s
    REAL gA[6], gs = 0;
    for (int q = 0; q < 6; ++q) { gA[q] = go[q] / C.s; gs -= go[q] * A[q] / (C.s * C.s); }
    REAL glam = C.lam >= 1 ? gs : (REAL)0;
    if (glam != 0) {
        if (C.iso) { for (int q = 0; q < 3; ++q) gA[q] += glam / 3; }
        else {
            // lam = q + 2 p cos(phi), phi = acos(r) / 3, r = D / (2 p^3), D = det(A - q I), p = sqrt(p2 / 6)
            REAL p = C.p, q = C.q, cphi = cos(C.phi), sphi = sin(C.phi);
            REAL Cm[6] = {A[0] - q, A[1] - q, A[2] - q, A[3], A[4], A[5]};
            REAL D = Cm[0]*(Cm[1]*Cm[2] - Cm[5]*Cm[5]) - Cm[3]*(Cm[3]*Cm[2] - Cm[5]*Cm[4]) + Cm[4]*(Cm[3]*Cm[5] - Cm[1]*Cm[4]);
            REAL dl_dr = C.rc ? (REAL)0 : 2 * p * sphi / (3 * sqrt(1 - C.r * C.r));
            REAL dl_dD = dl_dr / (2 * p * p * p);
            REAL dl_dp = 2 * cphi - dl_dr * 3 * D / (2 * p * p * p * p);
            // cofactors of C (symmetric): dD = sum adj_cd dC_cd
            REAL a00 = Cm[1]*Cm[2] - Cm[5]*Cm[5], a11 = Cm[0]*Cm[2] - Cm[4]*Cm[4], a22 = Cm[0]*Cm[1] - Cm[3]*Cm[3];
            REAL a01 = Cm[4]*Cm[5] - Cm[3]*Cm[2], a02 = Cm[3]*Cm[5] - Cm[4]*Cm[1], a12 = Cm[3]*Cm[4] - Cm[0]*Cm[5];
            REAL tr = a00 + a11 + a22;
            // dq = (dA00 + dA11 + dA22) / 3; dp = (sum_i (A_ii - q) dA_ii + 2 (A01 dA01 + A02 dA02 + A12 dA12)) / (6 p)
            REAL gq = glam * (1 - dl_dD * tr);
            REAL gp = glam * dl_dp;
            REAL gD = glam * dl_dD;
            gA[0] += gq / 3 + gD * a00 + gp * Cm[0] / (6 * p);
            gA[1] += gq / 3 + gD * a11 + gp * Cm[1] / (6 * p);
            gA[2] += gq / 3 + gD * a22 + gp * Cm[2] / (6 * p);
            gA[3] += 2 * gD * a01 + gp * 2 * A[3] / (6 * p);
            gA[4] += 2 * gD * a02 + gp * 2 * A[4] / (6 * p);
            gA[5] += 2 * gD * a12 + gp * 2 * A[5] / (6 * p);
        }
    }
    const REAL* c = C.c;
    REAL gc[6] = {0, 0, 0, 0, 0, 0};
    gc[0] += 2 * c[0] * gA[0] + c[3] * gA[3] + c[4] * gA[4];
    gc[3] += 2 * c[3] * gA[1] + c[0] * gA[3] + c[4] * gA[5];
    gc[1] += 2 * c[1] * gA[1] + c[5] * gA[5];
    gc[4] += 2 * c[4] * gA[2] + c[0] * gA[4] + c[3] * gA[5];
    gc[5] += 2 * c[5] * gA[2] + c[1] * gA[5];
    gc[2] += 2 * c[2] * gA[2];
    const REAL* L = C.L;
    REAL gL[6] = {0, 0, 0, 0, 0, 0}, gdd[6];
    gL[0] += C.e[0] * gc[0]; gdd[0] = c[0] * gc[0];
    gL[1] += C.e[1] * gc[1]; gdd[1] = c[1] * gc[1];
    gL[2] += C.e[2] * gc[2]; gdd[2] = c[2] * gc[2];
    gL[3] += gc[3]; gdd[3] = (REAL)0.5 * L[0] * gc[3]; gL[0] += (REAL)0.5 * dd[3] * gc[3];
    gL[4] += gc[4]; gdd[4] = (REAL)0.5 * L[0] * gc[4]; gL[0] += (REAL)0.5 * dd[4] * gc[4];
    gL[5] += gc[5]; gdd[5] = (REAL)0.5 * L[1] * gc[5]; gL[1] += (REAL)0.5 * dd[5] * gc[5];
    // Cholesky backward (reverse order of corr_fwd)
    REAL gm[6] = {0, 0, 0, 0, 0, 0};
    { REAL gt = gL[2] / (2 * L[2]); gm[2] += gt; gL[4] -= 2 * L[4] * gt; gL[5] -= 2 * L[5] * gt; }
    { REAL g = gL[5] / L[1]; gm[5] += g; gL[4] -= L[3] * g; gL[3] -= L[4] * g; gL[1] -= L[5] * g; }
    { REAL gt = gL[1] / (2 * L[1]); gm[1] += gt; gL[3] -= 2 * L[3] * gt; }
    { REAL g = gL[4] / L[0]; gm[4] += g; gL[0] -= L[4] * g; }
    { REAL g = gL[3] / L[0]; gm[3] += g; gL[0] -= L[3] * g; }
    gm[0] += gL[0] / (2 * L[0]);
    for (int q = 0; q < 6; ++q) { gT[t0 + q * NN] = gm[q]; gd[t0 + q * NN] = gdd[q]; }
}
"""

_MOD = {}
BLOCK = (32, 4, 2)


def _kernels(dtype):
    import cupy as cp
    key = str(dtype)
    if key not in _MOD:
        real = "double" if dtype == torch.float64 else "float"
        mod = cp.RawModule(code=_SRC.replace("REAL", real), options=("--std=c++14",))
        _MOD[key] = {k: mod.get_function(k) for k in ("kotf", "kotb1", "kotb2", "kotb3", "corrf", "corrb")}
    return _MOD[key]


def _launch(name, dtype, nx, ny, nz, *args):
    import cupy as cp
    real = np.float64 if dtype == torch.float64 else np.float32
    conv = [np.uintp(a.data_ptr()) if isinstance(a, torch.Tensor) else real(a) if isinstance(a, float) else np.int32(a)
            for a in args]
    grd = ((nx + BLOCK[0] - 1) // BLOCK[0], (ny + BLOCK[1] - 1) // BLOCK[1], (nz + BLOCK[2] - 1) // BLOCK[2])
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    _kernels(dtype)[name](grd, BLOCK, tuple(conv), stream=stream)


class _Classical(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rho, sm, P, k0, c, dE, isub, ebg, kair):
        rho, sm = rho.contiguous(), sm.contiguous()
        B, Z, ny, n = rho.shape
        N, NY, NS = n // 3, ny // 3, Z // 3
        T = torch.empty((B, P, 8, 6, NY, N), device=rho.device, dtype=rho.dtype)
        Bd = torch.empty((B, P, 8, 3, NY, N), device=rho.device, dtype=rho.dtype)
        _launch("kotf", rho.dtype, N, NY, B * P, B, P, N, NY, Z, n, ny, k0, NS, c, dE, isub, ebg,
                k0 + NS if kair is None else kair, rho, sm, T, Bd)
        ctx.save_for_backward(rho, sm)
        ctx.args = (P, k0, c, dE, ebg)
        return T, Bd

    @staticmethod
    def backward(ctx, gT, gBd):
        rho, sm = ctx.saved_tensors
        P, k0, c, dE, ebg = ctx.args
        B, Z, ny, n = rho.shape
        N, NY, NS = n // 3, ny // 3, Z // 3
        gT = torch.zeros((B, P, 8, 6, NY, N), device=rho.device, dtype=rho.dtype) if gT is None else gT.contiguous()
        gBd = torch.zeros((B, P, 8, 3, NY, N), device=rho.device, dtype=rho.dtype) if gBd is None else gBd.contiguous()
        G7 = torch.empty((B, NS + 1, 8, 7, NY, N), device=rho.device, dtype=rho.dtype)
        _launch("kotb1", rho.dtype, N, NY, B * (NS + 1), B, P, N, NY, Z, n, ny, k0, NS, c, dE, ebg, rho, sm, gT, gBd, G7)
        drho, dgx, dgy, dgz = (torch.empty_like(rho) for _ in range(4))
        _launch("kotb2", rho.dtype, n, ny, B * Z, B, Z, n, ny, N, NY, NS, c, ebg, rho, G7, drho, dgx, dgy, dgz)
        dsm = torch.empty_like(rho)
        _launch("kotb3", rho.dtype, n, ny, B * Z, B, Z, n, ny, dgx, dgy, dgz, dsm)
        return drho, dsm, None, None, None, None, None, None, None


class _Corrected(torch.autograd.Function):
    @staticmethod
    def forward(ctx, T, d):
        T, d = T.contiguous(), d.contiguous()
        B, P, NY, N = T.shape[0], T.shape[1], T.shape[-2], T.shape[-1]
        out = torch.empty_like(T)
        _launch("corrf", T.dtype, N, NY, B * P * 8, B, P, N, NY, T, d, out)
        ctx.save_for_backward(T, d)
        return out

    @staticmethod
    def backward(ctx, g):
        T, d = ctx.saved_tensors
        B, P, NY, N = T.shape[0], T.shape[1], T.shape[-2], T.shape[-1]
        gT, gd = torch.empty_like(T), torch.empty_like(d)
        _launch("corrb", T.dtype, N, NY, B * P * 8, B, P, N, NY, T, d, g.contiguous(), gT, gd)
        return gT, gd


def classical(rho, sm, P, k0, eps_ref, eps_inf, eps_sub, eps_bg=1.0, k_air=None):
    """Whole-grid octant tensors T (B, P, 8, 6, N, N) and slope diagonals Bd (B, P, 8, 3, N, N) of the slab voxels
    rho (B, Z, n, n) with the smoothed density sm (same shape); differentiable in rho and sm. A voxel of density r has
    permittivity eps_bg + r (eps - eps_bg) (eps_bg: the gap fill, air by default); outside the slab the octants are
    silica (eps_sub) below node plane k_air and air from it up (default: the slab top)."""
    return _Classical.apply(rho, sm, int(P), int(k0), float(eps_ref - eps_bg), float(eps_inf - eps_ref), float(1.0 / eps_sub),
                            float(eps_bg), None if k_air is None else int(k_air))


def corrected(T, d):
    """Octant tensors T (B, planes, 8, 6, N, N) corrected by d (same shape) through their Cholesky factors and
    scaled to lambda_max <= 1; differentiable."""
    if T.device.type == "cpu":
        from .cholesky import corrected as torch_corrected

        return torch_corrected(T.movedim(3, -1), d.movedim(3, -1)).movedim(-1, 3).contiguous()
    return _Corrected.apply(T, d)
