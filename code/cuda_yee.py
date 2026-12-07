"""Fused CUDA (CuPy NVRTC) Yee solver for the learned Hodge, with its exact discrete adjoint.

Same discretization as yee3d_torch.Simulation with K = S K0 S + O and N = N0:
  S   per edge sqrt of the K_loc diagonal (inputs Sx, Sy on node planes, Sz on half planes),
  O   in-plane quadrant couplings 0.25 * XY[q] between Ex and Ey (input XY, (B, P, 4, N, N)), or for a general 3D
      structure the 12 edge-pair couplings per node of the octant tensors (input OD, (B, P, 12, N, N)),
  K0, N0 global 25-point stencils (radius 2) with weights from the 6 polynomial coefficients.
Forward step:  FE1 g = curl H (+CPML) [- M sum J] | FE2 E += dt (S K0 (S g) + O g), source, DFT [| poles] |
               F3 c = curl E (+CPML)                | F4 H -= dt N0 c.
u = S g and the adjoint's S vbar are formed inside the stencils, never stored; CPML auxiliaries are touched on
CPML planes only. The backward pass either recomputes each 32-step chunk from a stored checkpoint or reconstructs
the interior in reverse, and runs the transposed steps, accumulating dL/dS, dL/dXY, dL/dOD, dL/dW on the GPU.
Torch owns every array; CuPy only compiles and launches.
"""
from __future__ import annotations

import os

import numpy as np
import torch

# threads per block (i, j, plane); stacking planes lets the z-neighbours of the 25-point stencils hit in L1.
BLOCK = tuple(int(v) for v in os.environ.get("LH_BLOCK", "32,2,4").split(","))
GRAPH = os.environ.get("LH_CUDA_GRAPH", "0") == "1"   # replay the time loops of RevRun as CUDA graphs (graph_run)

_SRC = r"""
#define IDX(b,k,j,i) ((((long)(b)*Kp + (k))*NY + (j))*N + (i))
__device__ __forceinline__ int wrap(int a, int n) { return a < 0 ? a + n : (a >= n ? a - n : a); }
__device__ __forceinline__ REAL at(const REAL* u, int b, int k, int j, int i, int Kp, int N, int NY) {
    if (k < 0 || k >= Kp) return (REAL)0;
    return u[IDX(b, k, wrap(j, NY), wrap(i, N))];
}
// Stencil accessors at a linear index (the centre plus an offset).
struct ArrA { const REAL* u;
    __device__ __forceinline__ REAL operator()(long id) const { return u[id]; } };
struct ProdA { const REAL* u; const REAL* s;         // u = s g formed on the fly (no stored u)
    __device__ __forceinline__ REAL operator()(long id) const { return s[id] * u[id]; } };
// Point (dk, dj, di) of a stencil centred at c0 = (k, j, i): lateral offsets ox / oy wrapped once per call, zero
// outside the planes [0, Kp) (d* compile-time constants after unrolling).
template <class A> __device__ __forceinline__ REAL spt(const A& u, long c0, int k, int Kp, int PS, const int* oy, const int* ox,
                                                       int dk, int dj, int di) {
    if (dk != 0 && (unsigned)(k + dk) >= (unsigned)Kp) return (REAL)0;
    return u(c0 + (dk * PS + oy[dj + 2] + ox[di + 2]));
}
// 25-point stencil along axis AX (0 x, 1 y, 2 z); a, b the transverse axes. w: c, p1, p2, t1, t2, pt, tt.
template <int AX, class A> __device__ __forceinline__ REAL stencil_t(const A& u, int b, int k, int j, int i, int Kp, int N, int NY, const REAL* w) {
    // unit (dk, dj, di) of the axis p and of the transverse a = p + 1, b = p + 2 (x, y, z cyclic)
    constexpr int pk = AX == 2, pj = AX == 1, pi = AX == 0;
    constexpr int ak = AX == 1, aj = AX == 0, ai = AX == 2;
    constexpr int bk = AX == 0, bj = AX == 2, bi = AX == 1;
    const long c0 = IDX(b, k, j, i);
    const REAL w0 = w[0];
    REAL s = w0 * u(c0);
    const REAL w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6];
    if (w1 == 0 && w2 == 0 && w3 == 0 && w4 == 0 && w5 == 0 && w6 == 0) return s;   // plain Yee
    const int PS = NY * N;
    int ox[5], oy[5];
    #pragma unroll
    for (int d = -2; d <= 2; ++d) { ox[d + 2] = wrap(i + d, N) - i; oy[d + 2] = (wrap(j + d, NY) - j) * N; }
    #define SP(dk, dj, di) spt(u, c0, k, Kp, PS, oy, ox, dk, dj, di)
    #pragma unroll
    for (int sg = -1; sg <= 1; sg += 2) {
        s += w1 * SP(sg*pk, sg*pj, sg*pi);
        s += w2 * SP(2*sg*pk, 2*sg*pj, 2*sg*pi);
        s += w3 * (SP(sg*ak, sg*aj, sg*ai) + SP(sg*bk, sg*bj, sg*bi));
        s += w4 * (SP(2*sg*ak, 2*sg*aj, 2*sg*ai) + SP(2*sg*bk, 2*sg*bj, 2*sg*bi));
        #pragma unroll
        for (int sh = -1; sh <= 1; sh += 2) {
            s += w5 * (SP(sg*pk + sh*ak, sg*pj + sh*aj, sg*pi + sh*ai) + SP(sg*pk + sh*bk, sg*pj + sh*bj, sg*pi + sh*bi));
            s += w6 * SP(sg*ak + sh*bk, sg*aj + sh*bj, sg*ai + sh*bi);
        }
    }
    #undef SP
    return s;
}
template <class A> __device__ __forceinline__ REAL stencil_a(const A& u, int b, int k, int j, int i, int Kp, int N, int NY, int p, const REAL* w) {
    return p == 0 ? stencil_t<0>(u, b, k, j, i, Kp, N, NY, w) : p == 1 ? stencil_t<1>(u, b, k, j, i, Kp, N, NY, w)
                                                                       : stencil_t<2>(u, b, k, j, i, Kp, N, NY, w);
}
__device__ __forceinline__ REAL stencil(const REAL* u, int b, int k, int j, int i, int Kp, int N, int NY, int p, const REAL* w) {
    return stencil_a(ArrA{u}, b, k, j, i, Kp, N, NY, p, w);
}
#define GRID_IDX_R int i = blockIdx.x * blockDim.x + threadIdx.x; int j = blockIdx.y * blockDim.y + threadIdx.y; \
    int kb = blockIdx.z * blockDim.z + threadIdx.z; int k = K0 + kb % NK; int b = kb / NK; if (i >= N || j >= NY || b >= B || k >= P) return;
#define GRID_IDX int i = blockIdx.x * blockDim.x + threadIdx.x; int j = blockIdx.y * blockDim.y + threadIdx.y; \
    int kb = blockIdx.z * blockDim.z + threadIdx.z; int k = kb % P; int b = kb / P; if (i >= N || j >= NY || b >= B) return;

// F3: c = curl E with CPML (updates Ph).  Hx, Hy faces on half planes, Hz on node planes.
extern "C" __global__ void f3(int B, int P, int N, int NY, const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez,
        REAL* __restrict__ Phx, REAL* __restrict__ Phy, const REAL* __restrict__ bh, const REAL* __restrict__ ah, REAL* __restrict__ cx, REAL* __restrict__ cy, REAL* __restrict__ cz) {
    GRID_IDX
    int Q = P - 1;
    if (k < Q) { int Kp = Q; long id = IDX(b,k,j,i);
      long n1 = (((long)b*P + k + 1)*NY + j)*N + i, n0 = (((long)b*P + k)*NY + j)*N + i;
      REAL dey = Ey[n1] - Ey[n0], dex = Ex[n1] - Ex[n0];
      REAL px = 0, py = 0;
      if (ah[k] != 0) { px = bh[k] * Phx[id] + ah[k] * dey; Phx[id] = px; py = bh[k] * Phy[id] + ah[k] * dex; Phy[id] = py; }
      cx[id] = (Ez[IDX(b,k,wrap(j+1, NY),i)] - Ez[id]) - (dey + px);
      cy[id] = (dex + py) - (Ez[IDX(b,k,j,wrap(i+1,N))] - Ez[id]); }
    { int Kp = P; long id = IDX(b,k,j,i);
      cz[id] = (Ey[IDX(b,k,j,wrap(i+1,N))] - Ey[id]) - (Ex[IDX(b,k,wrap(j+1, NY),i)] - Ex[id]); }
}

// F4: H -= dt N0 c  (also used for the adjoint c_bar = -dt N0 H_bar with sign = -1, out = c_bar).
extern "C" __global__ void f4(int B, int P, int N, int NY, REAL dt, REAL* __restrict__ Hx, REAL* __restrict__ Hy, REAL* __restrict__ Hz,
        const REAL* __restrict__ cx, const REAL* __restrict__ cy, const REAL* __restrict__ cz, const REAL* __restrict__ wn, int write_only, REAL* __restrict__ ox, REAL* __restrict__ oy, REAL* __restrict__ oz) {
    GRID_IDX
    int Q = P - 1;
    if (k < Q) { int Kp = Q; long id = IDX(b,k,j,i);
      REAL sx = stencil(cx, b, k, j, i, Q, N, NY, 0, wn), sy = stencil(cy, b, k, j, i, Q, N, NY, 1, wn);
      if (write_only) { ox[id] = -dt * sx; oy[id] = -dt * sy; } else { Hx[id] -= dt * sx; Hy[id] -= dt * sy; } }
    { int Kp = P; long id = IDX(b,k,j,i);
      REAL sz = stencil(cz, b, k, j, i, P, N, NY, 2, wn);
      if (write_only) oz[id] = -dt * sz; else Hz[id] -= dt * sz; }
}

// ---------------- adjoint ----------------
// A3a (faces): transpose of F3's CPML: q = Pbar_h + (-cbar_x | +cbar_y); Pbar_h <- bh q; d_ey = -cbar_x + ah q_x,
// d_ex = cbar_y + ah q_y (stored in place of cbar_x, cbar_y as dEy_bar, dEx_bar).
extern "C" __global__ void a3a(int B, int P, int N, int NY, REAL* Pbhx, REAL* Pbhy, const REAL* bh, const REAL* ah,
        REAL* cbx, REAL* cby, REAL* dbey, REAL* dbex) {
    GRID_IDX
    int Q = P - 1;
    if (k < Q) { int Kp = Q; long id = IDX(b,k,j,i);
      if (ah[k] == 0) return;                                    // A3b forms -cbar_x, cbar_y inline
      REAL qx = Pbhx[id] - cbx[id], qy = Pbhy[id] + cby[id];
      Pbhx[id] = bh[k] * qx; Pbhy[id] = bh[k] * qy;
      dbey[id] = -cbx[id] + ah[k] * qx; dbex[id] = cby[id] + ah[k] * qy; }
}

// A3b (edges): Ebar += C_E^T cbar (with dE bars), plus the DFT adjoint on plane km.
extern "C" __global__ void a3b(int B, int P, int N, int NY, REAL* __restrict__ Ebx, REAL* __restrict__ Eby, REAL* __restrict__ Ebz,
        const REAL* __restrict__ cbx, const REAL* __restrict__ cby, const REAL* __restrict__ cbz, const REAL* __restrict__ dbey, const REAL* __restrict__ dbex, const REAL* __restrict__ ah,
        int km, int F, const REAL* __restrict__ wdft, const REAL* __restrict__ G) {
    GRID_IDX
    int Q = P - 1;
    { int Kp = P; long id = IDX(b,k,j,i);
      REAL sx = cbz[id] - cbz[IDX(b,k,wrap(j-1, NY),i)];
      REAL sy = cbz[IDX(b,k,j,wrap(i-1,N))] - cbz[id];
      { int Kq = Q;
        if (k - 1 >= 0) { long m = (((long)b*Kq + k - 1)*NY + j)*N + i; bool c = ah[k - 1] != 0;
                          sx += c ? dbex[m] : cby[m]; sy += c ? dbey[m] : -cbx[m]; }
        if (k < Q)      { long m = (((long)b*Kq + k)*NY + j)*N + i;     bool c = ah[k] != 0;
                          sx -= c ? dbex[m] : cby[m]; sy -= c ? dbey[m] : -cbx[m]; } }
      if (k == km) {
        for (int f = 0; f < F; ++f) {
          REAL wc = wdft[2*f], ws = wdft[2*f+1];
          long a0 = ((((long)b*F + f)*2 + 0)*2)*NY*N + (long)j*N + i;
          sx += wc * G[a0] + ws * G[a0 + 2L*NY*N];
          sy += wc * G[a0 + (long)NY*N] + ws * G[a0 + 3L*NY*N];
        }
      }
      Ebx[id] += sx; Eby[id] += sy; }
    if (k < Q) { int Kp = Q; long id = IDX(b,k,j,i);
      Ebz[id] += (cbx[IDX(b,k,wrap(j-1, NY),i)] - cbx[id]) + (cby[id] - cby[IDX(b,k,j,wrap(i-1,N))]); }
}

// A2C (edges): F2^T with vbar = dt Ebar (Ebar zero on the PEC planes): gbar = S K0 (S vbar) + O vbar;
// dS += vbar K0(S g) + g K0(S vbar) and dXY (null for octant tensors) on planes GK0..GK1 only; K0(S g) is read
// from q when the reverse pass has it from FE2.
extern "C" __global__ void a2c(int B, int P, int N, int NY, REAL dt, const REAL* __restrict__ Ebx, const REAL* __restrict__ Eby, const REAL* __restrict__ Ebz,
        const REAL* __restrict__ Sx, const REAL* __restrict__ Sy, const REAL* __restrict__ Sz, const REAL* __restrict__ XY, const REAL* __restrict__ gx, const REAL* __restrict__ gy, const REAL* __restrict__ gz,
        const REAL* __restrict__ wk, REAL* __restrict__ gbx, REAL* __restrict__ gby, REAL* __restrict__ gbz, REAL* __restrict__ dSx, REAL* __restrict__ dSy, REAL* __restrict__ dSz, REAL* __restrict__ dXY,
        const REAL* __restrict__ qx, const REAL* __restrict__ qy, const REAL* __restrict__ qz, int GK0, int GK1) {
    GRID_IDX
    int Q = P - 1;
    bool gd = k >= GK0 && k <= GK1;
    { int Kp = P; long id = IDX(b,k,j,i);
      #define VX(jj,ii) (dt * Ebx[IDX(b,k,wrap(jj, NY),wrap(ii,N))])
      #define VY(jj,ii) (dt * Eby[IDX(b,k,wrap(jj, NY),wrap(ii,N))])
      REAL vx = dt * Ebx[id], vy = dt * Eby[id];
      REAL kx_t = dt * stencil_a(ProdA{Ebx, Sx}, b, k, j, i, P, N, NY, 0, wk), ky_t = dt * stencil_a(ProdA{Eby, Sy}, b, k, j, i, P, N, NY, 1, wk);
      long q0 = (((long)b*P + k)*4)*NY*N;
      REAL ox = 0, oy = 0;
      if (XY != nullptr) {
        #define XYQ(q,jj,ii) XY[q0 + (long)(q)*NY*N + (long)wrap(jj, NY)*N + wrap(ii,N)]
        ox = (REAL)0.25 * (XYQ(0,j,i) * vy + XYQ(2,j,i) * VY(j-1,i) + XYQ(1,j,i+1) * VY(j,i+1) + XYQ(3,j,i+1) * VY(j-1,i+1));
        oy = (REAL)0.25 * (XYQ(0,j,i) * vx + XYQ(1,j,i) * VX(j,i-1) + XYQ(2,j+1,i) * VX(j+1,i) + XYQ(3,j+1,i) * VX(j+1,i-1));
        #undef XYQ
      }
      bool in = (k > 0 && k < P - 1);
      gbx[id] = in ? Sx[id] * kx_t + ox : (REAL)0;
      gby[id] = in ? Sy[id] * ky_t + oy : (REAL)0;
      if (gd) {
        REAL kx_u = qx != nullptr ? qx[id] : stencil_a(ProdA{gx, Sx}, b, k, j, i, P, N, NY, 0, wk);
        REAL ky_u = qy != nullptr ? qy[id] : stencil_a(ProdA{gy, Sy}, b, k, j, i, P, N, NY, 1, wk);
        dSx[id] += vx * kx_u + gx[id] * kx_t;
        dSy[id] += vy * ky_u + gy[id] * ky_t;
      }
      if (gd && dXY != nullptr) {                                 // quadrant couplings owned by node (j, i)
        int jm = wrap(j-1, NY), im = wrap(i-1,N);
        dXY[q0 + 0L*NY*N + (long)j*N + i] += (REAL)0.25 * (vx * gy[id] + vy * gx[id]);
        dXY[q0 + 1L*NY*N + (long)j*N + i] += (REAL)0.25 * (VX(j,im) * gy[id] + vy * gx[IDX(b,k,j,im)]);
        dXY[q0 + 2L*NY*N + (long)j*N + i] += (REAL)0.25 * (vx * gy[IDX(b,k,jm,i)] + VY(jm,i) * gx[id]);
        dXY[q0 + 3L*NY*N + (long)j*N + i] += (REAL)0.25 * (VX(j,im) * gy[IDX(b,k,jm,i)] + VY(jm,i) * gx[IDX(b,k,j,im)]);
      }
      #undef VX
      #undef VY
    }
    if (k < Q) { int Kp = Q; long id = IDX(b,k,j,i);
      REAL kz_t = dt * stencil_a(ProdA{Ebz, Sz}, b, k, j, i, Q, N, NY, 2, wk);
      gbz[id] = Sz[id] * kz_t;
      if (gd) {
        REAL kz_u = qz != nullptr ? qz[id] : stencil_a(ProdA{gz, Sz}, b, k, j, i, Q, N, NY, 2, wk);
        dSz[id] += dt * Ebz[id] * kz_u + gz[id] * kz_t; } }
}

// A1a (edges): transpose of F1's CPML: q = Pbar_e + (-gbar_x | +gbar_y); Pbar_e <- be q; dHy_bar, dHx_bar.
extern "C" __global__ void a1a(int B, int P, int N, int NY, REAL* Pbex, REAL* Pbey, const REAL* be, const REAL* ae,
        const REAL* gbx, const REAL* gby, REAL* dbhy, REAL* dbhx) {
    GRID_IDX
    { int Kp = P; long id = IDX(b,k,j,i);
      if (k > 0 && k < P - 1 && ae[k] != 0) {                     // CPML planes only; A1b inlines the rest
        REAL qx = Pbex[id] - gbx[id], qy = Pbey[id] + gby[id];
        Pbex[id] = be[k] * qx; Pbey[id] = be[k] * qy;
        dbhy[id] = -gbx[id] + ae[k] * qx; dbhx[id] = gby[id] + ae[k] * qy; } }
}

// A1b (faces): Hbar += C_H^T gbar.
extern "C" __global__ void a1b(int B, int P, int N, int NY, REAL* __restrict__ Hbx, REAL* __restrict__ Hby, REAL* __restrict__ Hbz,
        const REAL* __restrict__ gbx, const REAL* __restrict__ gby, const REAL* __restrict__ gbz, const REAL* __restrict__ dbhy, const REAL* __restrict__ dbhx, const REAL* __restrict__ ae) {
    GRID_IDX
    int Q = P - 1;
    #define DBX(m, n) ((m) <= 0 || (m) >= P - 1 ? (REAL)0 : (ae[m] != 0 ? dbhx[n] : gby[n]))
    #define DBY(m, n) ((m) <= 0 || (m) >= P - 1 ? (REAL)0 : (ae[m] != 0 ? dbhy[n] : -gbx[n]))
    if (k < Q) { int Kp = Q; long id = IDX(b,k,j,i);
      long n0 = (((long)b*P + k)*NY + j)*N + i, n1 = (((long)b*P + k + 1)*NY + j)*N + i;
      Hbx[id] += (DBX(k, n0) - DBX(k + 1, n1)) + (gbz[IDX(b,k,wrap(j+1, NY),i)] - gbz[id]);
      Hby[id] += (DBY(k, n0) - DBY(k + 1, n1)) + (gbz[id] - gbz[IDX(b,k,j,wrap(i+1,N))]); }
    #undef DBX
    #undef DBY
    { int Kp = P; long id = IDX(b,k,j,i);
      Hbz[id] += (gbx[id] - gbx[IDX(b,k,wrap(j+1, NY),i)]) + (gby[IDX(b,k,j,wrap(i+1,N))] - gby[id]); }
}

// ---------------- full 3D (octant) couplings ----------------
// OD (B, P, 12, N, N): pair couplings of node (k, j, i), each the octant sum 1/8 sum over the third bit:
// [0..3] xy  Ex(k, j, i-bx) - Ey(k, j-by, i),  index bx + 2 by
// [4..7] xz  Ex(k, j, i-bx) - Ez(half k-bz, j, i), index bx + 2 bz
// [8..11] yz Ey(k, j-by, i) - Ez(half k-bz, j, i), index by + 2 bz
#define ODI(kk,c,jj,ii) OD[(((long)b*P + (kk))*12 + (c))*(long)NY*N + (long)wrap(jj, NY)*N + wrap(ii,N)]
#define PN(a,kk,jj,ii) a[(((long)b*P + (kk))*NY + wrap(jj, NY))*N + wrap(ii,N)]
#define QN(a,kk,jj,ii) a[(((long)b*(P-1) + (kk))*NY + wrap(jj, NY))*N + wrap(ii,N)]
__device__ __forceinline__ REAL qat(const REAL* a, int b, int kk, int jj, int ii, int P, int N, int NY) {
    return (kk >= 0 && kk < P - 1) ? QN(a, kk, jj, ii) : (REAL)0;
}
// Offsets of the octant-coupling neighbours of node (k, j, i): node-plane centre cP, half-plane centre cQ, OD channel
// 0 centre cO, plane stride PS, lateral offsets of i -/+ 1 (xm, xp) and j -/+ 1 (ym, yp), wrapped.
struct O3Idx { long cP, cQ, cO; int PS, xm, xp, ym, yp; };
__device__ __forceinline__ O3Idx o3idx(int b, int k, int j, int i, int P, int N, int NY) {
    O3Idx o; o.PS = NY * N;
    o.cP = (((long)b*P + k)*NY + j)*N + i; o.cQ = (((long)b*(P-1) + k)*NY + j)*N + i;
    o.cO = (((long)b*P + k)*12)*(long)o.PS + (long)j*N + i;
    o.xm = wrap(i - 1, N) - i; o.xp = wrap(i + 1, N) - i; o.ym = (wrap(j - 1, NY) - j) * N; o.yp = (wrap(j + 1, NY) - j) * N;
    return o;
}
// O g = off-diagonal octant couplings at the three edges owned by (k, j, i).
__device__ __forceinline__ void apply_o3(const REAL* OD, const REAL* gx, const REAL* gy, const REAL* gz, int b, int k, int j, int i,
                         int P, int N, int NY, REAL* ox, REAL* oy, REAL* oz) {
    const O3Idx o = o3idx(b, k, j, i, P, N, NY);
    #define OD_(dk, c, d) OD[o.cO + ((long)(dk) * 12 + (c)) * o.PS + (d)]
    #define GZ_(dk, d) ((unsigned)(k + (dk)) < (unsigned)(P - 1) ? gz[o.cQ + (dk) * o.PS + (d)] : (REAL)0)
    REAL sx = 0, sy = 0, sz = 0;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int du = u ? o.xp : 0, dv = v ? o.ym : 0, eu = u ? o.yp : 0, ev = v ? o.xm : 0;
            // Ex(k, j, i) as the x edge of node (k, j, i+bx), bx = u; partner bit v (by or bz)
            sx += OD_(0, u + 2*v, du) * gy[o.cP + dv + du] + OD_(0, 4 + u + 2*v, du) * GZ_(-v, du);
            // Ey(k, j, i) as the y edge of node (k, j+by, i), by = u; partner bits bx = v (xy), bz = v (yz)
            sy += OD_(0, v + 2*u, eu) * gx[o.cP + eu + ev] + OD_(0, 8 + u + 2*v, eu) * GZ_(-v, eu);
            // Ez(half k, j, i) as the z edge of node (k+bz, j, i), bz = u; partner bits bx = v (xz), by = v (yz)
            if (k < P - 1) {
              sz += OD_(u, 4 + v + 2*u, 0) * gx[o.cP + u * o.PS + ev] + OD_(u, 8 + v + 2*u, 0) * gy[o.cP + u * o.PS + dv]; }
        }
    }
    #undef OD_
    #undef GZ_
    *ox = sx; *oy = sy; *oz = sz;
}

// O3A: gbar += O vbar (after A2c), and dOD of node (k, j, i) += v_a g_b + v_b g_a over its 12 edge pairs;
// vbar = sv times the input (the barred E, sv = dt).
extern "C" __global__ void o3a(int B, int P, int N, int NY, const REAL* __restrict__ OD, const REAL* __restrict__ vx, const REAL* __restrict__ vy, const REAL* __restrict__ vz,
        const REAL* __restrict__ gx, const REAL* __restrict__ gy, const REAL* __restrict__ gz, REAL* __restrict__ gbx, REAL* __restrict__ gby, REAL* __restrict__ gbz, REAL* __restrict__ dOD, REAL sv, int K0, int NK) {
    GRID_IDX_R
    REAL ox, oy, oz;
    apply_o3(OD, vx, vy, vz, b, k, j, i, P, N, NY, &ox, &oy, &oz);
    if (k > 0 && k < P - 1) { PN(gbx,k,j,i) += sv * ox; PN(gby,k,j,i) += sv * oy; }
    if (k < P - 1) QN(gbz,k,j,i) += sv * oz;
    REAL vxe[2], gxe[2], vye[2], gye[2], vze[2], gze[2];
    const O3Idx o = o3idx(b, k, j, i, P, N, NY);
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dx = t ? o.xm : 0, dy = t ? o.ym : 0;
        const bool zin = (unsigned)(k - t) < (unsigned)(P - 1);
        vxe[t] = vx[o.cP + dx]; gxe[t] = gx[o.cP + dx];
        vye[t] = vy[o.cP + dy]; gye[t] = gy[o.cP + dy];
        vze[t] = zin ? vz[o.cQ - t * o.PS] : (REAL)0; gze[t] = zin ? gz[o.cQ - t * o.PS] : (REAL)0;
    }
    long d0 = (((long)b*P + k)*12)*(long)NY*N + (long)j*N + i, NN = (long)NY*N;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            dOD[d0 + (u + 2*v) * NN]     += sv * (vxe[u] * gye[v] + vye[v] * gxe[u]);
            dOD[d0 + (4 + u + 2*v) * NN] += sv * (vxe[u] * gze[v] + vze[v] * gxe[u]);
            dOD[d0 + (8 + u + 2*v) * NN] += sv * (vye[u] * gze[v] + vze[v] * gye[u]);
        }
    }
}
#undef ODI
#undef PN
#undef QN

// ---------------- Lorentz poles on the edges (explicit leapfrog ADE) ----------------
// Packed pole states (B, NQ, planes, N, N); coef[2q] = S_q, coef[2q+1] = w0_q^2 (grid units); W = per-edge weights.
#define PQ(a,q,kk,Kp) a[((((long)b*NQ + (q))*(Kp) + (kk))*NY + j)*N + i]

// ADEF: P += dt J; J += dt (S W e - w0^2 P) (after F2).  sign = -1: exact inverse (J -= ..., P -= dt J).
extern "C" __global__ void adef(int B, int P, int N, int NY, int NQ, REAL dt, const REAL* coef, int inverse,
        const REAL* Ex, const REAL* Ey, const REAL* Ez, const REAL* Wx, const REAL* Wy, const REAL* Wz,
        REAL* Px, REAL* Jx, REAL* Py, REAL* Jy, REAL* Pz, REAL* Jz, REAL* JSx, REAL* JSy, REAL* JSz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    for (int c = 0; c < 3; ++c) {
        if (c == 2 && k >= Q) break;
        int Kp = (c == 2) ? Q : P;
        long id = (((long)b*Kp + k)*NY + j)*N + i;
        const REAL* E = (c == 0) ? Ex : (c == 1) ? Ey : Ez;
        const REAL* W = (c == 0) ? Wx : (c == 1) ? Wy : Wz;
        REAL* Pp = (c == 0) ? Px : (c == 1) ? Py : Pz;
        REAL* Jp = (c == 0) ? Jx : (c == 1) ? Jy : Jz;
        REAL* JS = (c == 0) ? JSx : (c == 1) ? JSy : JSz;
        REAL e = E[id], w = W[id], js = 0;
        for (int q = 0; q < NQ; ++q) {
            REAL S = coef[2*q], w2 = coef[2*q+1];
            REAL pq = PQ(Pp,q,k,Kp), jq = PQ(Jp,q,k,Kp);
            if (!inverse) { REAL p1 = pq + dt * jq; PQ(Pp,q,k,Kp) = p1; jq = jq + dt * (S * w * e - w2 * p1); PQ(Jp,q,k,Kp) = jq; }
            else { jq = jq - dt * (S * w * e - w2 * pq); PQ(Jp,q,k,Kp) = jq; PQ(Pp,q,k,Kp) = pq - dt * jq; }
            js += jq;
        }
        JS[id] = js;
    }
}

// ADEA: transpose of ADEF given the forward e of that step: Ebar += dt S W Jbar; dW += dt S Jbar e;
// Pbar -= dt w0^2 Jbar; Jbar += dt Pbar.
extern "C" __global__ void adea(int B, int P, int N, int NY, int NQ, REAL dt, const REAL* coef,
        const REAL* Ex, const REAL* Ey, const REAL* Ez, const REAL* Wx, const REAL* Wy, const REAL* Wz,
        REAL* Ebx, REAL* Eby, REAL* Ebz, REAL* Pbx, REAL* Jbx, REAL* Pby, REAL* Jby, REAL* Pbz, REAL* Jbz,
        REAL* dWx, REAL* dWy, REAL* dWz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    for (int c = 0; c < 3; ++c) {
        if (c == 2 && k >= Q) break;
        int Kp = (c == 2) ? Q : P;
        long id = (((long)b*Kp + k)*NY + j)*N + i;
        const REAL* E = (c == 0) ? Ex : (c == 1) ? Ey : Ez;
        const REAL* W = (c == 0) ? Wx : (c == 1) ? Wy : Wz;
        REAL* Eb = (c == 0) ? Ebx : (c == 1) ? Eby : Ebz;
        REAL* Pb = (c == 0) ? Pbx : (c == 1) ? Pby : Pbz;
        REAL* Jb = (c == 0) ? Jbx : (c == 1) ? Jby : Jbz;
        REAL* dW = (c == 0) ? dWx : (c == 1) ? dWy : dWz;
        REAL e = E[id], w = W[id], eb = 0, dw = 0;
        for (int q = 0; q < NQ; ++q) {
            REAL S = coef[2*q], w2 = coef[2*q+1];
            REAL jb = PQ(Jb,q,k,Kp);
            eb += dt * S * w * jb;
            dw += dt * S * jb * e;
            REAL pb = PQ(Pb,q,k,Kp) - dt * w2 * jb;
            PQ(Pb,q,k,Kp) = pb;
            PQ(Jb,q,k,Kp) = jb + dt * pb;
        }
        Eb[id] += eb; dW[id] += dw;
    }
}

// ADEAM: ADEA with the coupling M: the forward drive M e is formed on the fly and t = dt sum_q S_q W Jbar_q is
// written (not accumulated) for Ebar += M t (MST).
extern "C" __global__ void adeam(int B, int P, int N, int NY, int NQ, REAL dt, const REAL* __restrict__ coef, const REAL* __restrict__ wm,
        const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez, const REAL* __restrict__ Wx, const REAL* __restrict__ Wy, const REAL* __restrict__ Wz,
        REAL* __restrict__ tx, REAL* __restrict__ ty, REAL* __restrict__ tz, REAL* __restrict__ Pbx, REAL* __restrict__ Jbx, REAL* __restrict__ Pby, REAL* __restrict__ Jby, REAL* __restrict__ Pbz, REAL* __restrict__ Jbz,
        REAL* __restrict__ dWx, REAL* __restrict__ dWy, REAL* __restrict__ dWz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    #define PQ2(a,q,kk,Kp) a[((((long)b*NQ + (q))*(Kp) + (kk))*NY + j)*N + i]
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (c == 2 && k >= Q) break;
        int Kp = (c == 2) ? Q : P;
        long id = (((long)b*Kp + k)*NY + j)*N + i;
        const REAL* E = (c == 0) ? Ex : (c == 1) ? Ey : Ez;
        const REAL* W = (c == 0) ? Wx : (c == 1) ? Wy : Wz;
        REAL* t = (c == 0) ? tx : (c == 1) ? ty : tz;
        REAL* Pb = (c == 0) ? Pbx : (c == 1) ? Pby : Pbz;
        REAL* Jb = (c == 0) ? Jbx : (c == 1) ? Jby : Jbz;
        REAL* dW = (c == 0) ? dWx : (c == 1) ? dWy : dWz;
        REAL w = W[id], eb = 0, dw = 0;
        REAL e = stencil(E, b, k, j, i, Kp, N, NY, c, wm);
        for (int q = 0; q < NQ; ++q) {
            REAL S = coef[2*q], w2 = coef[2*q+1];
            REAL jb = PQ2(Jb,q,k,Kp);
            eb += dt * S * w * jb;
            dw += dt * S * jb * e;
            REAL pb = PQ2(Pb,q,k,Kp) - dt * w2 * jb;
            PQ2(Pb,q,k,Kp) = pb;
            PQ2(Jb,q,k,Kp) = jb + dt * pb;
        }
        t[id] = eb; dW[id] += dw;
    }
    #undef PQ2
}

// JSUBA: transpose of JSUB: Jbar_q -= gbar (after A2b / O3A).
extern "C" __global__ void jsuba(int B, int P, int N, int NY, int NQ, const REAL* gbx, const REAL* gby, const REAL* gbz,
        REAL* Jbx, REAL* Jby, REAL* Jbz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    { long id = (((long)b*P + k)*NY + j)*N + i;                  // every plane: with M, the masked gbar spreads
      for (int q = 0; q < NQ; ++q) { PQ(Jbx,q,k,P) -= gbx[id]; PQ(Jby,q,k,P) -= gby[id]; } }
    if (k < Q) { long id = (((long)b*Q + k)*NY + j)*N + i;
      for (int q = 0; q < NQ; ++q) PQ(Jbz,q,k,Q) -= gbz[id]; }
}
#undef PQ

// MST: out (=|+=) stencil_M(in) per component (pole coupling M; acc = 1 accumulates).
extern "C" __global__ void mst(int B, int P, int N, int NY, const REAL* __restrict__ ix, const REAL* __restrict__ iy, const REAL* __restrict__ iz, const REAL* __restrict__ wm,
        int acc, REAL* __restrict__ ox, REAL* __restrict__ oy, REAL* __restrict__ oz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    { long id = (((long)b*P + k)*NY + j)*N + i;
      REAL sx = stencil(ix, b, k, j, i, P, N, NY, 0, wm), sy = stencil(iy, b, k, j, i, P, N, NY, 1, wm);
      if (acc) { ox[id] += sx; oy[id] += sy; } else { ox[id] = sx; oy[id] = sy; } }
    if (k < Q) { long id = (((long)b*Q + k)*NY + j)*N + i;
      REAL sz = stencil(iz, b, k, j, i, Q, N, NY, 2, wm);
      if (acc) oz[id] += sz; else oz[id] = sz; }
}

// ADEFM: the pole update of ADEF driven by M e computed in place (inverse = 1: exact inverse).
extern "C" __global__ void adefm(int B, int P, int N, int NY, int NQ, REAL dt, const REAL* __restrict__ coef, int inverse, const REAL* __restrict__ wm,
        const REAL* __restrict__ Ex, const REAL* __restrict__ Ey, const REAL* __restrict__ Ez, const REAL* __restrict__ Wx, const REAL* __restrict__ Wy, const REAL* __restrict__ Wz,
        REAL* __restrict__ Px, REAL* __restrict__ Jx, REAL* __restrict__ Py, REAL* __restrict__ Jy, REAL* __restrict__ Pz, REAL* __restrict__ Jz, REAL* __restrict__ JSx, REAL* __restrict__ JSy, REAL* __restrict__ JSz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    #define PQ2(a,q,kk,Kp) a[((((long)b*NQ + (q))*(Kp) + (kk))*NY + j)*N + i]
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (c == 2 && k >= Q) break;
        int Kp = (c == 2) ? Q : P;
        long id = (((long)b*Kp + k)*NY + j)*N + i;
        const REAL* E = (c == 0) ? Ex : (c == 1) ? Ey : Ez;
        const REAL* W = (c == 0) ? Wx : (c == 1) ? Wy : Wz;
        REAL* Pp = (c == 0) ? Px : (c == 1) ? Py : Pz;
        REAL* Jp = (c == 0) ? Jx : (c == 1) ? Jy : Jz;
        REAL w = W[id];
        if (w == 0) continue;                                       // no pole on this edge: P, J stay zero
        REAL e = stencil(E, b, k, j, i, Kp, N, NY, c, wm), js = 0;
        for (int q = 0; q < NQ; ++q) {
            REAL S = coef[2*q], w2 = coef[2*q+1];
            REAL pq = PQ2(Pp,q,k,Kp), jq = PQ2(Jp,q,k,Kp);
            if (!inverse) { REAL p1 = pq + dt * jq; PQ2(Pp,q,k,Kp) = p1; jq = jq + dt * (S * w * e - w2 * p1); PQ2(Jp,q,k,Kp) = jq; }
            else { jq = jq - dt * (S * w * e - w2 * pq); PQ2(Jp,q,k,Kp) = jq; PQ2(Pp,q,k,Kp) = pq - dt * jq; }
            js += jq;
        }
        ((c == 0) ? JSx : (c == 1) ? JSy : JSz)[id] = js;
    }
    #undef PQ2
}

// JSUBAM: transpose of GSUBM's subtraction: Jbar_q -= M gbar (every plane).
extern "C" __global__ void jsubam(int B, int P, int N, int NY, int NQ, const REAL* __restrict__ gbx, const REAL* __restrict__ gby, const REAL* __restrict__ gbz, const REAL* __restrict__ wm,
        REAL* __restrict__ Jbx, REAL* __restrict__ Jby, REAL* __restrict__ Jbz, int K0, int NK) {
    GRID_IDX_R
    int Q = P - 1;
    #define PQ2(a,q,kk,Kp) a[((((long)b*NQ + (q))*(Kp) + (kk))*NY + j)*N + i]
    { REAL sx = stencil(gbx, b, k, j, i, P, N, NY, 0, wm), sy = stencil(gby, b, k, j, i, P, N, NY, 1, wm);
      for (int q = 0; q < NQ; ++q) { PQ2(Jbx,q,k,P) -= sx; PQ2(Jby,q,k,P) -= sy; } }
    if (k < Q) { REAL sz = stencil(gbz, b, k, j, i, Q, N, NY, 2, wm);
      for (int q = 0; q < NQ; ++q) PQ2(Jbz,q,k,Q) -= sz; }
    #undef PQ2
}

// ---------------- fused forward step (two kernels for the E half step) ----------------
// FE1: g = curl H with CPML (auxiliaries touched on CPML planes only), minus [M] JS on the pole planes K0..K1,
// JS = sum_q J_q (null: no poles; wm = null: no M).
extern "C" __global__ void fe1(int B, int P, int N, int NY, const REAL* __restrict__ Hx, const REAL* __restrict__ Hy, const REAL* __restrict__ Hz,
        REAL* __restrict__ Pex, REAL* __restrict__ Pey, const REAL* __restrict__ be, const REAL* __restrict__ ae, REAL* __restrict__ gx, REAL* __restrict__ gy, REAL* __restrict__ gz,
        const REAL* __restrict__ JSx, const REAL* __restrict__ JSy, const REAL* __restrict__ JSz, const REAL* __restrict__ wm, int K0, int K1) {
    GRID_IDX
    int Q = P - 1;
    bool pq = JSx != nullptr && k >= K0 && k <= K1;
    { int Kp = P; long id = IDX(b,k,j,i);
      REAL vx = 0, vy = 0;
      if (k > 0 && k < P - 1) {
        int Kq = Q;
        REAL hy1 = Hy[(((long)b*Kq + k)*NY + j)*N + i], hy0 = Hy[(((long)b*Kq + k - 1)*NY + j)*N + i];
        REAL hx1 = Hx[(((long)b*Kq + k)*NY + j)*N + i], hx0 = Hx[(((long)b*Kq + k - 1)*NY + j)*N + i];
        REAL dhy = hy1 - hy0, dhx = hx1 - hx0;
        REAL px = 0, py = 0;
        if (ae[k] != 0) { px = be[k] * Pex[id] + ae[k] * dhy; Pex[id] = px; py = be[k] * Pey[id] + ae[k] * dhx; Pey[id] = py; }
        REAL hz = Hz[id];
        vx = (hz - Hz[IDX(b,k,wrap(j-1, NY),i)]) - (dhy + px);
        vy = (dhx + py) - (hz - Hz[IDX(b,k,j,wrap(i-1,N))]);
        if (pq) {
          if (wm != nullptr) { vx -= stencil(JSx, b, k, j, i, P, N, NY, 0, wm); vy -= stencil(JSy, b, k, j, i, P, N, NY, 1, wm); }
          else { vx -= JSx[id]; vy -= JSy[id]; } }
      }
      gx[id] = vx; gy[id] = vy; }
    if (k < Q) { int Kp = Q; long id = IDX(b,k,j,i);
      REAL v = (Hy[id] - Hy[IDX(b,k,j,wrap(i-1,N))]) - (Hx[id] - Hx[IDX(b,k,wrap(j-1, NY),i)]);
      if (pq) v -= (wm != nullptr) ? stencil(JSz, b, k, j, i, Q, N, NY, 2, wm) : JSz[id];
      gz[id] = v; }
}

// FE2: E += dt (S K0 (S g) + O g), with O the quadrant couplings XY (extruded layers) or the octant couplings OD on
// planes K0..K1 (3D); either may be null. Source on plane ks; DFT on plane km. With q != null also q = K0 (S g).
extern "C" __global__ void fe2(int B, int P, int N, int NY, REAL dt, REAL* __restrict__ Ex, REAL* __restrict__ Ey, REAL* __restrict__ Ez,
        const REAL* __restrict__ Sx, const REAL* __restrict__ Sy, const REAL* __restrict__ Sz, const REAL* __restrict__ XY, const REAL* __restrict__ OD,
        const REAL* __restrict__ gx, const REAL* __restrict__ gy, const REAL* __restrict__ gz, const REAL* __restrict__ wk, int ks, int pol, REAL src,
        int km, int F, const REAL* __restrict__ wdft, REAL* __restrict__ acc, int K0, int K1, REAL* __restrict__ qx, REAL* __restrict__ qy, REAL* __restrict__ qz) {
    GRID_IDX
    int Q = P - 1;
    bool o3 = OD != nullptr && k >= K0 && k <= K1;
    REAL o3x = 0, o3y = 0, o3z = 0;
    if (o3) apply_o3(OD, gx, gy, gz, b, k, j, i, P, N, NY, &o3x, &o3y, &o3z);
    { int Kp = P; long id = IDX(b,k,j,i);
      if (k > 0 && k < P - 1) {
        REAL ox = o3x, oy = o3y;
        if (XY != nullptr) {
          long q0 = (((long)b*P + k)*4)*NY*N;
          #define XYQ(q,jj,ii) XY[q0 + (long)(q)*NY*N + (long)wrap(jj, NY)*N + wrap(ii,N)]
          ox += (REAL)0.25 * (XYQ(0,j,i) * gy[id] + XYQ(2,j,i) * gy[IDX(b,k,wrap(j-1, NY),i)]
                   + XYQ(1,j,i+1) * gy[IDX(b,k,j,wrap(i+1,N))] + XYQ(3,j,i+1) * gy[IDX(b,k,wrap(j-1, NY),wrap(i+1,N))]);
          oy += (REAL)0.25 * (XYQ(0,j,i) * gx[id] + XYQ(1,j,i) * gx[IDX(b,k,j,wrap(i-1,N))]
                   + XYQ(2,j+1,i) * gx[IDX(b,k,wrap(j+1, NY),i)] + XYQ(3,j+1,i) * gx[IDX(b,k,wrap(j+1, NY),wrap(i-1,N))]);
          #undef XYQ
        }
        REAL kx = stencil_a(ProdA{gx, Sx}, b, k, j, i, P, N, NY, 0, wk), ky = stencil_a(ProdA{gy, Sy}, b, k, j, i, P, N, NY, 1, wk);
        if (qx != nullptr) { qx[id] = kx; qy[id] = ky; }
        REAL ex = Ex[id] + dt * (Sx[id] * kx + ox);
        REAL ey = Ey[id] + dt * (Sy[id] * ky + oy);
        if (k == ks) { if (pol == 0) ex += src; else ey += src; }
        Ex[id] = ex; Ey[id] = ey;
        if (k == km) {
          for (int f = 0; f < F; ++f) {
            REAL wc = wdft[2*f], ws = wdft[2*f+1];
            long a0 = ((((long)b*F + f)*2 + 0)*2)*NY*N + (long)j*N + i;     // acc (B, F, re/im, comp, N, N)
            acc[a0] += wc * ex; acc[a0 + (long)NY*N] += wc * ey;
            acc[a0 + 2L*NY*N] += ws * ex; acc[a0 + 3L*NY*N] += ws * ey;
          }
        }
      } else { Ex[id] = 0; Ey[id] = 0; } }
    if (k < Q) { int Kp = Q; long id = IDX(b,k,j,i);
      REAL st = stencil_a(ProdA{gz, Sz}, b, k, j, i, Q, N, NY, 2, wk);
      if (qz != nullptr) qz[id] = st;
      if (o3) Ez[id] += dt * (Sz[id] * st + o3z); else Ez[id] += dt * Sz[id] * st; }
}
// ---------------- interface record of the reverse reconstruction ----------------
// Record planes h = 0..2 HALO-1: node / half plane a-HALO+h (h < HALO) or b+1+h-HALO. HGAT copies three fields
// (half: bit c of hmask) to dst (3, B, 2 HALO, N, N); HSCT copies back.
__device__ __forceinline__ int hplane(int h, int a, int b, int HL) { return h < HL ? a - HL + h : b + 1 + h - HL; }
extern "C" __global__ void hgat(int B, int P, int N, int NY, int a, int b2, int HL, int hmask,
        const REAL* f0, const REAL* f1, const REAL* f2, REAL* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z, h = z % (2 * HL), bc = z / (2 * HL), bb = bc % B, c = bc / B;
    if (i >= N || j >= NY || c >= 3) return;
    const REAL* f = c == 0 ? f0 : (c == 1 ? f1 : f2);
    int Kp = (hmask >> c) & 1 ? P - 1 : P, p = hplane(h, a, b2, HL);
    dst[((((long)c * B + bb) * 2 * HL + h) * NY + j) * N + i] = f[(((long)bb * Kp + p) * NY + j) * N + i];
}
extern "C" __global__ void hsct(int B, int P, int N, int NY, int a, int b2, int HL, int hmask,
        REAL* f0, REAL* f1, REAL* f2, const REAL* src) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z, h = z % (2 * HL), bc = z / (2 * HL), bb = bc % B, c = bc / B;
    if (i >= N || j >= NY || c >= 3) return;
    REAL* f = c == 0 ? f0 : (c == 1 ? f1 : f2);
    int Kp = (hmask >> c) & 1 ? P - 1 : P, p = hplane(h, a, b2, HL);
    f[(((long)bb * Kp + p) * NY + j) * N + i] = src[((((long)c * B + bb) * 2 * HL + h) * NY + j) * N + i];
}
// ZOUT: zero the planes outside [lo, hi] of up to six arrays (half-plane arrays: bit m of hmask); the grid runs
// over the outside planes only.
extern "C" __global__ void zout(int B, int P, int N, int NY, int lo, int hi, int hmask,
        REAL* a0, REAL* a1, REAL* a2, REAL* a3, REAL* a4, REAL* a5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    int nout = lo + (P - 1 - hi), z = blockIdx.z * blockDim.z + threadIdx.z, kk = z % nout, bb = z / nout;
    if (i >= N || j >= NY || bb >= B) return;
    int p = kk < lo ? kk : hi + 1 + (kk - lo);
    REAL* arr[6] = {a0, a1, a2, a3, a4, a5};
    for (int m = 0; m < 6; ++m) {
        if (arr[m] == nullptr) continue;
        int Kp = (hmask >> m) & 1 ? P - 1 : P;
        if (p < Kp) arr[m][(((long)bb * Kp + p) * NY + j) * N + i] = 0;
    }
}
// ---------------- mirror ghosts of a symmetry-reduced (quarter) domain ----------------
// MFILL: ghost columns (axis 0) or rows (axis 1) of up to three arrays from their mirror images about the node planes
// GH and GH + Nq of that axis. kind bits per array: 1 half planes in z, 2 half-staggered along the axis, 4 odd parity.
// Node-staggered values at l mirror to 2 GH - l / 2 (GH + Nq) - l (odd: zero on the planes); half-staggered ones at l
// to 2 GH - 1 - l / 2 (GH + Nq) - 1 - l. Slots: 0..GH-1 low side, GH..2GH low on-plane / high side, see below.
extern "C" __global__ void mfill(int B, int P, int N, int NY, int GH, int Nq, int axis, int k0, int k1, int k2,
        REAL* a0, REAL* a1, REAL* a2) {
    int o = blockIdx.x * blockDim.x + threadIdx.x, slot = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z, c = z % 3, bp = z / 3, k = bp % P, b = bp / P;
    int NO = axis == 0 ? NY : N;
    if (o >= NO || slot >= 2 * GH + 3 || b >= B) return;
    REAL* a = c == 0 ? a0 : (c == 1 ? a1 : a2);
    int kind = c == 0 ? k0 : (c == 1 ? k1 : k2);
    if (a == nullptr) return;
    int Kp = (kind & 1) ? P - 1 : P;
    if (k >= Kp) return;
    bool half = (kind & 2) != 0;
    REAL p = (kind & 4) ? (REAL)-1 : (REAL)1;
    int dst = -1, src = -1;
    if (slot < GH) {                                         // low side ghosts l = GH - 1 - slot
        int kk = slot + 1;
        dst = GH - kk; src = half ? GH + kk - 1 : GH + kk;
    } else if (slot < 2 * GH + 1) {                          // high side ghosts
        int kk = slot - GH + 1;                              // 1..GH+1
        if (half) { dst = GH + Nq - 1 + kk; src = GH + Nq - kk; }
        else if (kk <= GH) { dst = GH + Nq + kk; src = GH + Nq - kk; }
    } else if (!half && (kind & 4)) {                        // odd node values vanish on the mirror planes
        dst = slot == 2 * GH + 1 ? GH : GH + Nq;
    }
    if (dst < 0) return;
    long base = ((long)b * Kp + k) * NY * (long)N;
    long id = axis == 0 ? base + (long)o * N + dst : base + (long)dst * N + o;
    if (src < 0) { a[id] = 0; return; }
    long is = axis == 0 ? base + (long)o * N + src : base + (long)src * N + o;
    a[id] = p * a[is];
}
"""

_KERNELS = ("f3", "f4", "a3a", "a3b", "a2c", "a1a", "a1b", "o3a", "adef", "adea", "adeam", "jsuba", "mst", "adefm", "jsubam", "fe1", "fe2", "hgat", "hsct", "zout", "mfill")
_MOD = {}
_RESTRICTED = ("o3a", "adef", "adea", "adeam", "jsuba", "mst", "adefm", "jsubam")
# Register caps per kernel (float; the stencil kernels are latency-bound and gain from more resident warps), by
# compute capability major: sweeps of 32..56 on the H200 (9) and the RTX PRO 6000 Blackwell (default); kernels not
# listed are compiled without a cap.
_REGCAP = {9: {"fe2": 48, "f4": 40, "o3a": 40, "fe1": 32, "adefm": 32, "adeam": 32, "jsubam": 32, "mst": 32},
           None: {"fe2": 48, "f4": 40, "fe1": 40, "jsubam": 40, "a3b": 40}}


def _module(dtype, cap=None):
    import cupy as cp
    key = (str(dtype), cap)
    if key not in _MOD:
        real = "double" if dtype == torch.float64 else "float"
        opts = ("--std=c++14",) + (() if cap is None or dtype == torch.float64 else (f"--maxrregcount={cap}",))
        _MOD[key] = cp.RawModule(code=_SRC.replace("REAL", real), options=opts)
    return _MOD[key]


def stencil_weights(c):
    """7 stencil weights (centre, p1, p2, t1, t2, pt, tt) from the 6 polynomial coefficients."""
    c0, c1, c2, c3, c4, c5 = [float(v) for v in c]
    return np.array([1 + 2 * c0 + 4 * c1 + 6 * c2 + 12 * c3 + 8 * c4 + 4 * c5, -c0 - 4 * c2 - 4 * c4, c2,
                     -c1 - 4 * c3 - 2 * c4 - 2 * c5, c3, c4, c5])


class CudaYee:
    """Holds the fixed problem data (grid, CPML, source, DFT, stencils) for one coarse configuration."""

    def __init__(self, sim, k0, n0, chunk=32):
        import cupy as cp
        self.cp, self.sim, self.g, self.chunk = cp, sim, sim.g, chunk
        self.dtype, self.dev = sim.dtype, sim.device
        t = lambda a: torch.as_tensor(np.asarray(a), device=self.dev, dtype=self.dtype).contiguous()
        be, ae, bh, ah = [c.reshape(-1) for c in sim.cpml]
        self.be, self.ae, self.bh, self.ah = [x.to(self.dtype).contiguous() for x in (be, ae, bh, ah)]
        self.wk = t(stencil_weights(k0 if k0 is not None else np.zeros(6)))
        self.wn = t(stencil_weights(n0 if n0 is not None else np.zeros(6)))
        self.wave = sim.wave.to(self.dtype).cpu().numpy().astype(np.float64)
        self.dft = sim.dft.to(self.dtype).contiguous()           # (steps, F, 2)
        caps = _REGCAP.get(torch.cuda.get_device_capability(self.dev)[0], _REGCAP[None])
        self.k = {n: _module(self.dtype, caps.get(n)).get_function(n) for n in _KERNELS}
        self._stream, self._stream_ptr = None, None
        self.nq, self.ade_coef, self.wm = 0, None, None
        self.active = None                                    # (k0, k1): node planes of octant couplings / poles
        self.ny = self.g.n                                    # rows of the local planes (strip + ghost rows)
        self.nx = self.g.n                                    # columns of the local planes (quarter + ghosts)

    def set_poles(self, coef, m=None):
        """Lorentz poles [(S_q, w0_q^2), ...] in grid units (time unit = cell / c), shared by every edge; the per-edge
        weights W are inputs of run(). m: coefficients of the symmetric pole coupling stencil M (None: identity).
        An empty list removes them."""
        self.nq = len(coef)
        self.ade_coef = torch.tensor([v for c in coef for v in c], device=self.dev, dtype=self.dtype) if coef else None
        self.wm = None if m is None else torch.as_tensor(np.asarray(stencil_weights(m)), device=self.dev,
                                                          dtype=self.dtype).contiguous()

    def mapply(self, x, y, z, out=None, acc=False):
        """M applied per component (fresh arrays unless out is given)."""
        B, P, N = x.shape[0], self.g.nz + 1, self.nx
        out = out or [torch.empty_like(x), torch.empty_like(y), torch.empty_like(z)]
        self._launch("mst", B, P, N, x, y, z, self.wm, 1 if acc else 0, *out)
        return out

    def pole_update(self, st, W, dt, inverse):
        """P, J update driven by M e (fused) or e."""
        B, P, N = st["Ex"].shape[0], self.g.nz + 1, self.nx
        PJ = (st["PX"], st["JX"], st["PY"], st["JY"], st["PZ"], st["JZ"], st["JSX"], st["JSY"], st["JSZ"])
        if self.wm is None:
            self._launch_q("adef", B, P, N, dt, self.ade_coef, inverse, st["Ex"], st["Ey"], st["Ez"], *W, *PJ)
        else:
            self._launch_q("adefm", B, P, N, dt, self.ade_coef, inverse, self.wm, st["Ex"], st["Ey"], st["Ez"], *W, *PJ)

    # -- launch helpers
    def _ptr(self, t):
        """Raw device pointer argument (the caller keeps the tensor alive; no per-launch array wrapping)."""
        return np.uintp(t.data_ptr())

    def _range(self, name, P, args):
        """Kernels of the octant couplings, poles and M run on the active node planes only (all when unset)."""
        if name not in _RESTRICTED:
            return P, args
        k0, k1 = self.active if self.active is not None else (0, P - 1)
        return k1 - k0 + 1, (*args, k0, k1 - k0 + 1)

    def _launch(self, name, B, P, N, *args):
        cp = self.cp
        blk = BLOCK
        nz, args = self._range(name, P, args)
        grd = ((N + blk[0] - 1) // blk[0], (self.ny + blk[1] - 1) // blk[1], (B * nz + blk[2] - 1) // blk[2])
        real = np.float64 if self.dtype == torch.float64 else np.float32
        conv = [self._ptr(a) if isinstance(a, torch.Tensor) else np.uintp(0) if a is None else real(a) if isinstance(a, float)
                else np.int32(a) for a in args]
        if self._stream is None or self._stream_ptr != torch.cuda.current_stream().cuda_stream:
            self._stream_ptr = torch.cuda.current_stream().cuda_stream
            self._stream = cp.cuda.ExternalStream(self._stream_ptr)
        self.k[name](grd, blk, (np.int32(B), np.int32(P), np.int32(N), np.int32(self.ny), *conv), stream=self._stream)

    def _launch_z(self, name, nz, B, P, N, *args):
        """Launch over an explicit z extent nz (record and clearing kernels)."""
        cp = self.cp
        blk = BLOCK
        grd = ((N + blk[0] - 1) // blk[0], (self.ny + blk[1] - 1) // blk[1], (nz + blk[2] - 1) // blk[2])
        real = np.float64 if self.dtype == torch.float64 else np.float32
        conv = [self._ptr(a) if isinstance(a, torch.Tensor) else np.uintp(0) if a is None else real(a) if isinstance(a, float)
                else np.int32(a) for a in args]
        if self._stream is None or self._stream_ptr != torch.cuda.current_stream().cuda_stream:
            self._stream_ptr = torch.cuda.current_stream().cuda_stream
            self._stream = cp.cuda.ExternalStream(self._stream_ptr)
        self.k[name](grd, blk, (np.int32(B), np.int32(P), np.int32(N), np.int32(self.ny), *conv), stream=self._stream)

    def _launch_ext(self, name, ext, *args):
        """Launch over explicit (x, y, z) thread extents; args passed as given (no B, P, N, NY prefix)."""
        cp = self.cp
        blk = BLOCK
        grd = tuple((e + b - 1) // b for e, b in zip(ext, blk))
        real = np.float64 if self.dtype == torch.float64 else np.float32
        conv = [self._ptr(a) if isinstance(a, torch.Tensor) else np.uintp(0) if a is None else real(a) if isinstance(a, float)
                else np.int32(a) for a in args]
        if self._stream is None or self._stream_ptr != torch.cuda.current_stream().cuda_stream:
            self._stream_ptr = torch.cuda.current_stream().cuda_stream
            self._stream = cp.cuda.ExternalStream(self._stream_ptr)
        self.k[name](grd, blk, tuple(conv), stream=self._stream)

    def clear_outside(self, lo, hi, arrays, half):
        """Zero the planes outside [lo, hi] of up to six (B, planes, N, N) arrays; half[m]: half-plane array."""
        B, P, N = arrays[0].shape[0], self.g.nz + 1, self.nx
        nout = lo + (P - 1 - hi)
        if nout > 0:
            arrs = list(arrays) + [None] * (6 - len(arrays))
            self._launch_z("zout", B * nout, B, P, N, lo, hi, sum(1 << m for m, h in enumerate(half) if h), *arrs)

    def _launch_q(self, name, B, P, N, *args):
        """Launch of a pole kernel (extra int NQ after N)."""
        cp = self.cp
        blk = BLOCK
        nz, args = self._range(name, P, args)
        grd = ((N + blk[0] - 1) // blk[0], (self.ny + blk[1] - 1) // blk[1], (B * nz + blk[2] - 1) // blk[2])
        real = np.float64 if self.dtype == torch.float64 else np.float32
        conv = [self._ptr(a) if isinstance(a, torch.Tensor) else np.uintp(0) if a is None else real(a) if isinstance(a, float)
                else np.int32(a) for a in args]
        if self._stream is None or self._stream_ptr != torch.cuda.current_stream().cuda_stream:
            self._stream_ptr = torch.cuda.current_stream().cuda_stream
            self._stream = cp.cuda.ExternalStream(self._stream_ptr)
        self.k[name](grd, blk, (np.int32(B), np.int32(P), np.int32(N), np.int32(self.ny), np.int32(self.nq), *conv), stream=self._stream)

    def new_state(self, B):
        P, N = self.g.nz + 1, self.nx
        z = lambda p: torch.zeros((B, p, self.ny, N), device=self.dev, dtype=self.dtype)
        st = dict(Ex=z(P), Ey=z(P), Ez=z(P - 1), Hx=z(P - 1), Hy=z(P - 1), Hz=z(P), Pex=z(P), Pey=z(P),
                  Phx=z(P - 1), Phy=z(P - 1))
        if self.nq:
            zq = lambda p: torch.zeros((B, self.nq, p, self.ny, N), device=self.dev, dtype=self.dtype)
            st.update(PX=zq(P), JX=zq(P), PY=zq(P), JY=zq(P), PZ=zq(P - 1), JZ=zq(P - 1),
                      JSX=z(P), JSY=z(P), JSZ=z(P - 1))                  # JS = sum_q J_q
        return st

    def planes(self, P):
        """Node planes of the octant couplings and poles."""
        return self.active if self.active is not None else (0, P - 1)

    # The step functions are generators that yield (name, arrays) after every kernel whose output is read at
    # y-neighbours: a single periodic domain ignores the yields, the strip decomposition (dist_yee) refreshes the
    # ghost rows of these arrays there.
    def e_half_gen(self, st, n, S, XY, OD, W, g, dt, src, km, acc, pol, Pe=None, q=(None, None, None)):
        """E half step: FE1 (g = C^T h - [M] sum J) and FE2 (E += dt K g, source, DFT); Pe: CPML auxiliaries
        (default st's), q: K0 (S g) output for the reverse pass."""
        B, P, N = st["Ex"].shape[0], self.g.nz + 1, self.nx
        k0, k1 = self.planes(P)
        JS = (st["JSX"], st["JSY"], st["JSZ"]) if W is not None else (None, None, None)
        Pe = (st["Pex"], st["Pey"]) if Pe is None else Pe
        self._launch("fe1", B, P, N, st["Hx"], st["Hy"], st["Hz"], *Pe, self.be, self.ae, *g, *JS, self.wm, k0, k1)
        yield "g", g
        self._launch("fe2", B, P, N, dt, st["Ex"], st["Ey"], st["Ez"], *S, XY, OD, *g, self.wk, self.g.spec["k_src"],
                     0 if pol == "x" else 1, src, km, 0 if km < 0 else self.dft.shape[1], self.dft[n], acc, k0, k1, *q)
        yield "E", (st["Ex"], st["Ey"], st["Ez"])

    def e_half(self, *args, **kw):
        for _ in self.e_half_gen(*args, **kw):
            pass

    def step_gen(self, st, n, S, XY, pol, acc, buf, keep_g=None, OD=None, W=None):
        B, P, N = st["Ex"].shape[0], self.g.nz + 1, self.nx
        g = (keep_g if keep_g is not None else buf["g"])[:3]
        yield from self.e_half_gen(st, n, S, XY, OD, W, g, float(self.g.courant), float(self.wave[n]),
                                   self.g.spec["k_mon"], acc, pol)
        if W is not None:
            self.pole_update(st, W, float(self.g.courant), 0)
            yield "JS", (st["JSX"], st["JSY"], st["JSZ"])
        cx, cy, cz = buf["c"]
        self._launch("f3", B, P, N, st["Ex"], st["Ey"], st["Ez"], st["Phx"], st["Phy"], self.bh, self.ah, cx, cy, cz)
        yield "c", (cx, cy, cz)
        self._launch("f4", B, P, N, float(self.g.courant), st["Hx"], st["Hy"], st["Hz"], cx, cy, cz, self.wn, 0,
                     cx, cy, cz)
        yield "H", (st["Hx"], st["Hy"], st["Hz"])

    def step(self, *args, **kw):
        for _ in self.step_gen(*args, **kw):
            pass

    def buffers(self, B):
        P, N = self.g.nz + 1, self.nx
        z = lambda p: torch.zeros((B, p, self.ny, N), device=self.dev, dtype=self.dtype)
        return dict(g=[z(P), z(P), z(P - 1)], c=[z(P - 1), z(P - 1), z(P)])


class _Adjoint:
    """Work arrays and one transposed step of the scheme (shared by the checkpointed and the reconstructing pass)."""

    def __init__(self, cy, B, XY, OD=None, W=None):
        P, N = cy.g.nz + 1, cy.nx
        z = lambda p: torch.zeros((B, p, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        self.cy, self.B, self.P, self.N = cy, B, P, N
        self.gplanes = (0, P - 1)                 # planes on which dS, dXY are accumulated
        self.adj = dict(Ex=z(P), Ey=z(P), Ez=z(P - 1), Hx=z(P - 1), Hy=z(P - 1), Hz=z(P), Pex=z(P), Pey=z(P),
                        Phx=z(P - 1), Phy=z(P - 1))
        self.dS = [z(P), z(P), z(P - 1)]
        self.dXY = None if XY is None else torch.zeros_like(XY)
        self.OD = OD
        self.dOD = None if OD is None else torch.zeros_like(OD)
        self.W = W
        if W is not None:
            zq = lambda p: torch.zeros((B, cy.nq, p, cy.ny, N), device=cy.dev, dtype=cy.dtype)
            self.adj.update(PX=zq(P), JX=zq(P), PY=zq(P), JY=zq(P), PZ=zq(P - 1), JZ=zq(P - 1))
            self.dW = [torch.zeros_like(w) for w in W]
        self.cb = [z(P - 1), z(P - 1), z(P)]
        self.db = [z(P - 1), z(P - 1)]            # dEy_bar, dEx_bar on half planes
        self.t = [z(P), z(P), z(P - 1)] if W is not None and cy.wm is not None else None
        self.gb = [z(P), z(P), z(P - 1)]
        self.dh = [z(P), z(P)]                    # dHy_bar, dHx_bar on node planes

    def step(self, n, S, XY, G, g, e=None):
        """Transpose of forward step n, given g = C^T h (- M sum J) of that step (and its new e with poles)."""
        self.part1(n, G, e)
        self.part2(n, S, XY, g)

    def part1(self, *args, **kw):
        for _ in self.part1_gen(*args, **kw):
            pass

    def part2(self, *args, **kw):
        for _ in self.part2_gen(*args, **kw):
            pass

    def part1_gen(self, n, G, e=None):
        """F4^T, F3^T (with the transform adjoint) and, with poles, the pole transpose (needs the forward e^{n+1})."""
        cy, B, P, N, adj = self.cy, self.B, self.P, self.N, self.adj
        cb, db = self.cb, self.db
        # F4^T: cbar = -dt N0 Hbar
        cy._launch("f4", B, P, N, float(cy.g.courant), adj["Hx"], adj["Hy"], adj["Hz"], adj["Hx"], adj["Hy"],
                   adj["Hz"], cy.wn, 1, cb[0], cb[1], cb[2])
        yield "cb", cb
        # F3^T (+ DFT adjoint of step n on plane km)
        cy._launch("a3a", B, P, N, adj["Phx"], adj["Phy"], cy.bh, cy.ah, cb[0], cb[1], db[0], db[1])
        cy._launch("a3b", B, P, N, adj["Ex"], adj["Ey"], adj["Ez"], cb[0], cb[1], cb[2], db[0], db[1], cy.ah,
                   cy.g.spec["k_mon"], cy.dft.shape[1], cy.dft[n], G)
        if self.W is not None:
            PJb = (adj["PX"], adj["JX"], adj["PY"], adj["JY"], adj["PZ"], adj["JZ"])
            if cy.wm is None:
                cy._launch_q("adea", B, P, N, float(cy.g.courant), cy.ade_coef, *e, *self.W, adj["Ex"], adj["Ey"], adj["Ez"],
                             *PJb, *self.dW)
            else:                                                   # Ebar += M (dt sum S W Jbar), drive M e on the fly
                cy._launch_q("adeam", B, P, N, float(cy.g.courant), cy.ade_coef, cy.wm, *e, *self.W, *self.t, *PJb, *self.dW)
                yield "t", self.t
                cy.mapply(*self.t, out=[adj["Ex"], adj["Ey"], adj["Ez"]], acc=True)
        yield "Ebar", (adj["Ex"], adj["Ey"], adj["Ez"])

    def part2_gen(self, n, S, XY, g, q=(None, None, None)):
        """F2^T (+ octant couplings), the transpose of the J subtraction, F1^T."""
        cy, B, P, N, adj = self.cy, self.B, self.P, self.N, self.adj
        gb, dh, dS = self.gb, self.dh, self.dS
        gx, gy, gz = g
        dt = float(cy.g.courant)
        for k in ("Ex", "Ey"):                                      # transpose of the PEC mask of F2
            adj[k][:, 0].zero_()
            adj[k][:, -1].zero_()
        # F2^T with vbar = dt Ebar
        cy._launch("a2c", B, P, N, dt, adj["Ex"], adj["Ey"], adj["Ez"], *S, XY, gx, gy, gz, cy.wk,
                   gb[0], gb[1], gb[2], dS[0], dS[1], dS[2], self.dXY, *q, *self.gplanes)
        if self.OD is not None:
            cy._launch("o3a", B, P, N, self.OD, adj["Ex"], adj["Ey"], adj["Ez"], gx, gy, gz, gb[0], gb[1], gb[2], self.dOD, dt)
        yield "gbar", gb
        if self.W is not None:                                      # Jbar_q -= M gbar
            if cy.wm is None:
                cy._launch_q("jsuba", B, P, N, gb[0], gb[1], gb[2], adj["JX"], adj["JY"], adj["JZ"])
            else:
                cy._launch_q("jsubam", B, P, N, gb[0], gb[1], gb[2], cy.wm, adj["JX"], adj["JY"], adj["JZ"])
        # F1^T
        cy._launch("a1a", B, P, N, adj["Pex"], adj["Pey"], cy.be, cy.ae, gb[0], gb[1], dh[0], dh[1])
        cy._launch("a1b", B, P, N, adj["Hx"], adj["Hy"], adj["Hz"], gb[0], gb[1], gb[2], dh[0], dh[1], cy.ae)
        yield "Hbar", (adj["Hx"], adj["Hy"], adj["Hz"])


class _Run(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Sx, Sy, Sz, XY, OD, Wx, Wy, Wz, cy: CudaYee, pol):
        B = Sx.shape[0]
        S = (Sx.contiguous(), Sy.contiguous(), Sz.contiguous())
        XY = None if XY is None else XY.contiguous()
        OD = None if OD is None else OD.contiguous()
        W = None if Wx is None else (Wx.contiguous(), Wy.contiguous(), Wz.contiguous())
        st = cy.new_state(B)
        buf = cy.buffers(B)
        F, N = cy.dft.shape[1], cy.nx
        acc = torch.zeros((B, F, 2, 2, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        ckpts = []
        need = any(ctx.needs_input_grad[:8])          # forward only (no checkpoints) when no gradient is needed
        for n in range(cy.g.steps):
            if need and n % cy.chunk == 0:
                ckpts.append({k: v.clone() for k, v in st.items()})
            cy.step(st, n, S, XY, pol, acc, buf, OD=OD, W=W)
        ctx.cy, ctx.pol, ctx.ckpts, ctx.OD, ctx.W, ctx.active = cy, pol, ckpts, OD, W, cy.active
        ctx.save_for_backward(*S, XY)
        return acc

    @staticmethod
    def backward(ctx, G):
        cy, pol = ctx.cy, ctx.pol
        cy.active = ctx.active
        Sx, Sy, Sz, XY = ctx.saved_tensors
        S = (Sx, Sy, Sz)
        B, P, N = Sx.shape[0], cy.g.nz + 1, cy.nx
        G = G.contiguous()
        z = lambda p: torch.zeros((B, p, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        A = _Adjoint(cy, B, XY, ctx.OD, ctx.W)
        buf = cy.buffers(B)
        acc_dummy = torch.zeros((B, cy.dft.shape[1], 2, 2, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        steps = cy.g.steps
        for c in reversed(range(len(ctx.ckpts))):
            n0, n1 = c * cy.chunk, min((c + 1) * cy.chunk, steps)
            st = {k: v_.clone() for k, v_ in ctx.ckpts[c].items()}
            gs, es = [], []
            for n in range(n0, n1):                # recompute the chunk, keeping g of every step
                keep = [z(P), z(P), z(P - 1)]
                cy.step(st, n, S, XY, pol, acc_dummy, buf, keep_g=keep, OD=ctx.OD, W=ctx.W)
                gs.append(keep)
                if ctx.W is not None:
                    es.append([st[k].clone() for k in ("Ex", "Ey", "Ez")])
            for n in reversed(range(n0, n1)):
                A.step(n, S, XY, G, gs[n - n0], es[n - n0] if ctx.W is not None else None)
        dW = A.dW if ctx.W is not None else (None, None, None)
        return A.dS[0], A.dS[1], A.dS[2], A.dXY, A.dOD, *dW, None, None


HALO = 3          # planes of the interface record: curl (1) + z radius of the K0 / N0 stencils (2)
_E, _H = ("Ex", "Ey", "Ez"), ("Hx", "Hy", "Hz")


def _clear_outside(t, lo, hi):
    """Zero the planes of t (B, planes, N, N) outside [lo, hi]."""
    t[:, :max(lo, 0)].zero_()
    t[:, hi + 1:].zero_()


def interior_interval(cy: CudaYee):
    """Largest node-plane interval [a, b] that the reverse reconstruction can rebuild: the curls it recomputes
    (E side on node planes a-2..b+2, H side on half planes a-3..b+2) see no CPML, and the record planes
    a-HALO..b+HALO exclude the PEC planes."""
    P = cy.g.nz + 1
    free_e = (cy.ae == 0).cpu().numpy()
    free_h = (cy.ah == 0).cpu().numpy()
    ok = [k for k in range(HALO + 1, P - 2 - HALO)
          if free_e[k - 2:k + 3].all() and free_h[k - 3:k + 3].all()]
    a, b = min(ok), max(ok)
    assert ok == list(range(a, b + 1)), "CPML-free planes are not contiguous"
    return a, b


def _pinned(cy, shape, dtype):
    """Pinned host record buffer of one solver (strip), kept for its next run of the same shape."""
    buf = getattr(cy, "_rec_host", None)
    if buf is None or buf.shape != torch.Size(shape) or buf.dtype != dtype:
        cy._rec_host = None
        cy._rec_host = torch.empty(shape, dtype=dtype, pin_memory=True)
    return cy._rec_host


class _Record:
    """Interface record (steps, 6, B, 2 HALO, N, N) of the reverse reconstruction: E^{n+1} (0..2) and H^{n+1/2} (3..5)
    on the record planes of every step. trace="device": one GPU array; trace="cpu": pinned host memory, written and
    read through two GPU blocks of K steps that a side stream copies while the solver runs; trace="auto": the GPU
    when the record takes less than 40% of the free GPU memory (the driver's free memory plus the unused part of
    torch's cache, so that the choice does not flip between runs). A segment of the run records steps n0..n1-1."""
    K = 16

    def __init__(self, cy, interval, B, trace, n0=0, n1=None, capacity=None):
        N, n1 = cy.nx, cy.g.steps if n1 is None else n1
        self.cy, self.B, self.n0, self.steps, (self.a, self.b) = cy, B, n0, n1 - n0, interval
        self.shape = (capacity or self.steps, 6, B, 2 * HALO, cy.ny, N)
        if trace == "auto":
            nbytes = int(np.prod(self.shape)) * torch.empty((), dtype=cy.dtype).element_size()
            free = torch.cuda.mem_get_info(cy.dev)[0] + torch.cuda.memory_reserved(cy.dev) - torch.cuda.memory_allocated(cy.dev)
            trace = "device" if nbytes < 0.4 * free else "cpu"
        self.trace = trace
        if trace == "device":
            self.buf = torch.empty(self.shape, dtype=cy.dtype, device=cy.dev)
        else:
            self.host = _pinned(cy, self.shape, cy.dtype)
            self.stage = torch.empty((2, self.K) + self.shape[1:], dtype=cy.dtype, device=cy.dev)
            self.copy = torch.cuda.Stream(device=cy.dev)
            self.ev_ready = [torch.cuda.Event(), torch.cuda.Event()]      # block in stage[i] is complete / loaded
            self.ev_free = [torch.cuda.Event(), torch.cuda.Event()]       # stage[i] may be overwritten
            self.blk_in = [None, None]

    def _slot(self, n):
        return self.buf[n] if self.trace == "device" else self.stage[(n // self.K) % 2, n % self.K]

    def _io(self, name, n, fields, c0, half):
        cy, P, N = self.cy, self.cy.g.nz + 1, self.cy.nx
        hm = sum(1 << c for c, h in enumerate(half) if h)
        cy._launch_z(name, 3 * self.B * 2 * HALO, self.B, P, N, self.a, self.b, HALO, hm, *fields, self._slot(n)[c0:c0 + 3])

    # forward
    def put(self, n, st, comps):
        """Record E (comps "E", after step n) or H (comps "H", before step n) of step n."""
        n -= self.n0
        if self.trace != "device" and n % self.K == 0 and comps == "H":
            i = (n // self.K) % 2
            if self.blk_in[i] is not None:                              # the copy of the block two back must be done
                torch.cuda.current_stream().wait_event(self.ev_free[i])
        if comps == "H":
            self._io("hgat", n, [st[k] for k in _H], 3, (True, True, False))
        else:
            self._io("hgat", n, [st[k] for k in _E], 0, (False, False, True))
            if self.trace != "device" and ((n + 1) % self.K == 0 or n == self.steps - 1):
                i, n0 = (n // self.K) % 2, (n // self.K) * self.K
                self.ev_ready[i].record()
                with torch.cuda.stream(self.copy):
                    self.copy.wait_event(self.ev_ready[i])
                    self.host[n0:n + 1].copy_(self.stage[i, :n + 1 - n0], non_blocking=True)
                    self.ev_free[i].record(self.copy)
                self.blk_in[i] = n0

    def finish_forward(self):
        if self.trace != "device":
            torch.cuda.current_stream().wait_stream(self.copy)

    # backward
    def _load(self, blk):
        i, n0 = blk % 2, blk * self.K
        n1 = min(n0 + self.K, self.steps)
        with torch.cuda.stream(self.copy):
            self.copy.wait_event(self.ev_free[i])
            self.stage[i, :n1 - n0].copy_(self.host[n0:n1], non_blocking=True)
            self.ev_ready[i].record(self.copy)
        self.blk_in[i] = blk

    def start_backward(self):
        if self.trace != "device":
            for i in range(2):
                self.ev_free[i].record()
            self.blk_in = [None, None]
            self._load((self.steps - 1) // self.K)

    def get(self, n, st, comps):
        """Write the recorded E or H of step n into the record planes of st."""
        n -= self.n0
        if self.trace != "device" and comps == "E" and (n == self.steps - 1 or (n + 1) % self.K == 0):
            blk, i = n // self.K, (n // self.K) % 2
            torch.cuda.current_stream().wait_event(self.ev_ready[i])
            if blk > 0:
                self._load(blk - 1)                                      # prefetch while this block is used
        if comps == "E":
            self._io("hsct", n, [st[k] for k in _E], 0, (False, False, True))
        else:
            self._io("hsct", n, [st[k] for k in _H], 3, (True, True, False))
            if self.trace != "device" and n % self.K == 0:
                self.ev_free[(n // self.K) % 2].record()


_STATE = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "Pex", "Pey", "Phx", "Phy", "PX", "JX", "PY", "JY", "PZ", "JZ", "JSX", "JSY", "JSZ")


class RevRun:
    """Forward pass and reverse-reconstruction adjoint of one periodic domain or one strip (dist_yee). The forward
    pass records E and H on HALO planes on each side of a CPML-free interior [a, b] at every step (_Record). The
    backward pass runs the lossless interior backwards in time from the final state with the forward kernels
    (negative time step, source subtracted, no transform), refills the record planes each step, and drives the adjoint
    with the rebuilt g = C^T h (- M sum J); the adjoint itself propagates through the whole domain, CPML included.
    segments > 1: the forward pass keeps only the full state at the starts of `segments` time segments (on the GPU,
    or in host memory with trace="cpu"); the backward pass re-runs each segment from its snapshot to record it, then
    reconstructs it backwards (record memory / segments for one extra forward pass; the reconstruction restarts
    from an exact state in every segment).
    forward() and backward(G) are generators (see CudaYee.step_gen); afterwards self.acc holds the exit-plane DFT
    and self.grads the gradients (exact for Sx, Sy, XY on node planes a..b and Sz on half planes a..b, zero
    elsewhere; with respect to the plane tensors exact on node planes a+1..b)."""

    def __init__(self, cy: CudaYee, S, XY, OD, W, pol, interval, trace, need, segments=1):
        self.cy, self.S, self.XY, self.OD, self.W, self.pol = cy, S, XY, OD, W, pol
        self.interval, self.trace, self.need, self.active = tuple(interval), trace, need, cy.active
        self.B = S[0].shape[0]
        steps = cy.g.steps
        self.seg_len = -(-steps // max(int(segments), 1))
        self.bounds = [(n0, min(n0 + self.seg_len, steps)) for n0 in range(0, steps, self.seg_len)]

    def _snapshot(self, st):
        host = self.trace == "cpu"
        return {k: (torch.empty(v.shape, dtype=v.dtype, pin_memory=True).copy_(v, non_blocking=True) if host else v.clone())
                for k, v in st.items() if k in _STATE}

    def forward(self):
        cy, B, S, XY, OD, W, pol = self.cy, self.B, self.S, self.XY, self.OD, self.W, self.pol
        a, b = self.interval
        st, buf = cy.new_state(B), cy.buffers(B)
        F, N, steps = cy.dft.shape[1], cy.nx, cy.g.steps
        self.acc = torch.zeros((B, F, 2, 2, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        if W is not None and not getattr(self, "capturing", False):     # poles must vanish where the record replaces the fields
            assert all(float(w[:, :a + 1].abs().max()) == 0 and float(w[:, b:].abs().max()) == 0 for w in W), \
                "pole weights must be zero outside the reconstructed interior"
        segmented = len(self.bounds) > 1
        rec = _Record(cy, (a, b), B, self.trace) if self.need and not segmented else None
        self.snaps = []
        for n in range(steps):
            if self.need and segmented and n % self.seg_len == 0:
                self.snaps.append(self._snapshot(st))
            if rec is not None:
                rec.put(n, st, "H")                                # h^{n+1/2}, before the step
            yield from cy.step_gen(st, n, S, XY, pol, self.acc, buf, OD=OD, W=W)
            if rec is not None:
                rec.put(n, st, "E")                                # e^{n+1}
        if rec is not None:
            rec.finish_forward()
        self.rec = rec
        self.final = st if self.need else None

    def _record_segment(self, k, st, buf):
        """Re-run segment k from its snapshot (st ends in the exact state of the segment end) and record it."""
        cy, B = self.cy, self.B
        n0, n1 = self.bounds[k]
        for name, v in self.snaps[k].items():
            st[name].copy_(v, non_blocking=True)
        rec = _Record(cy, self.interval, B, self.trace, n0, n1, self.seg_len)
        dummy = torch.zeros((B, cy.dft.shape[1], 2, 2, cy.ny, cy.nx), device=cy.dev, dtype=cy.dtype)   # DFT not kept
        for n in range(n0, n1):
            rec.put(n, st, "H")
            yield from cy.step_gen(st, n, self.S, self.XY, self.pol, dummy, buf, OD=self.OD, W=self.W)
            rec.put(n, st, "E")
        rec.finish_forward()
        self.rec = rec

    def backward(self, G):
        cy, S, XY, OD, W, pol = self.cy, self.S, self.XY, self.OD, self.W, self.pol
        (a, b), Sx, Sy, Sz = self.interval, *S
        cy.active = self.active
        B, P, N = self.B, cy.g.nz + 1, cy.nx
        st = self.final
        F6 = [st[k] for k in (*_E, *_H)]
        H6 = (False, False, True, True, True, False)               # Ez, Hx, Hy live on half planes
        z = lambda p: torch.zeros((B, p, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        Pe, Ph = (z(P), z(P)), (z(P - 1), z(P - 1))                 # CPML auxiliaries: zero off the CPML
        buf = cy.buffers(B)
        g = buf["g"]
        cx, cyy, cz = buf["c"]
        A = _Adjoint(cy, B, XY, OD, W)
        A.gplanes = (a, b)                                         # the returned gradients live on a..b
        q = [z(P), z(P), z(P - 1)]                                 # K0 (S g) of the rebuilt step, shared with A2C
        dt, ks = float(cy.g.courant), cy.g.spec["k_src"]
        for k in reversed(range(len(self.bounds))):
            n0, n1 = self.bounds[k]
            if len(self.bounds) > 1:
                yield from self._record_segment(k, st, buf)
            rec = self.rec
            cy.clear_outside(a, b, F6, H6)                         # only the interior is rebuilt
            rec.start_backward()
            for n in reversed(range(n0, n1)):
                rec.get(n, st, "E")                                # e^{n+1} on the record planes
                yield from A.part1_gen(n, G, [st[k] for k in _E])  # adjoint F4^T, F3^T (+ poles, with e^{n+1})
                cy._launch("f3", B, P, N, st["Ex"], st["Ey"], st["Ez"], Ph[0], Ph[1], cy.bh, cy.ah, cx, cyy, cz)
                yield "c", (cx, cyy, cz)
                cy._launch("f4", B, P, N, -dt, st["Hx"], st["Hy"], st["Hz"], cx, cyy, cz, cy.wn, 0, cx, cyy, cz)
                yield "H", (st["Hx"], st["Hy"], st["Hz"])
                if W is not None:                                  # poles back to J^{n+1/2}, P^n
                    cy.pole_update(st, W, dt, 1)
                    yield "JS", (st["JSX"], st["JSY"], st["JSZ"])
                rec.get(n, st, "H")                                # h^{n+1/2} on the record planes
                src = -float(cy.wave[n]) if a <= ks <= b else 0.0
                for name, arrs in cy.e_half_gen(st, n, S, XY, OD, W, g, -dt, src, -1, cx, pol, Pe=Pe, q=q):
                    if name == "g":                                # g of step n: exact on a-2..b+2
                        cy.clear_outside(a - 2, b + 2, g, (False, False, True))
                    else:
                        cy.clear_outside(a, b, F6, H6)
                    yield name, arrs
                yield from A.part2_gen(n, S, XY, g, q)
            self.drift = max(float(st[k].abs().max()) for k in (*_E, *_H)) if k == 0 and not getattr(self, "capturing", False) else None
        cy.last_drift = self.drift                                 # the initial state is zero
        for d in A.dS:                                              # exact for Sx, Sy, XY on node planes a..b and
            _clear_outside(d, a, b)                                # Sz on half planes a..b
        if A.dXY is not None:
            _clear_outside(A.dXY, a, b)
        if A.dOD is not None:
            _clear_outside(A.dOD, a, b)
        dW = (None, None, None)
        if W is not None:
            for d in A.dW:
                _clear_outside(d, a, b)
            dW = A.dW
        self.grads = (A.dS[0], A.dS[1], A.dS[2], A.dXY, A.dOD, *dW)
        self.final = self.rec = self.snaps = None


def _drive_plain(gen):
    for _ in gen:
        pass


def record_on_device(cy, B, trace):
    """The choice of _Record for trace ("device", "cpu", "auto"), made before any capture (it queries free memory)."""
    if trace != "auto":
        return trace == "device"
    shape = (cy.g.steps, 6, B, 2 * HALO, cy.ny, cy.nx)
    nbytes = int(np.prod(shape)) * torch.empty((), dtype=cy.dtype).element_size()
    free = torch.cuda.mem_get_info(cy.dev)[0] + torch.cuda.memory_reserved(cy.dev) - torch.cuda.memory_allocated(cy.dev)
    return nbytes < 0.4 * free


class GraphRun:
    """One RevRun (single GPU, record on the device, one segment) whose forward and backward time loops are captured
    as CUDA graphs and replayed, so the ~10^4 kernel launches of a pass cost no host time. The run reads its inputs
    from static tensors (set_inputs copies new values in) and writes acc, the final state, the record and the
    gradients into tensors owned by the graphs, so callers copy what they keep. The kernels and their arguments are
    those of the eager run. drive(gen) runs a pass generator (the mirror exchange of a quarter, or nothing)."""

    def __init__(self, cy, S, XY, OD, W, pol, interval, need, drive):
        st = lambda t: None if t is None else t.detach().clone().contiguous()
        self.cy, self.need, self.drive = cy, need, drive
        self.S, self.XY, self.OD = [st(t) for t in S], st(XY), st(OD)
        self.W = None if W is None else [st(t) for t in W]
        self.run = RevRun(cy, self.S, self.XY, self.OD, self.W, pol, interval, "device", need, 1)
        self.run.capturing = True
        self.fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fwd):
            drive(self.run.forward())
        self.acc, self.final, self.rec = self.run.acc, self.run.final, self.run.rec
        self.bwd, self.G, self.grads, self.pending = None, None, None, False

    def set_inputs(self, S, XY, OD, W):
        for d, s in zip(self.S, S):
            d.copy_(s)
        for d, s in ((self.XY, XY), (self.OD, OD)):
            if d is not None:
                d.copy_(s)
        if self.W is not None:
            for d, s in zip(self.W, W):
                d.copy_(s)

    def forward(self):
        self.fwd.replay()
        self.pending = self.need

    def backward(self, G):
        if self.bwd is None:
            self.G = torch.zeros_like(G)
            self.run.final, self.run.rec = self.final, self.rec
            self.bwd = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.bwd):
                self.drive(self.run.backward(self.G))
            self.grads = self.run.grads
        self.G.copy_(G)
        self.bwd.replay()
        self.pending = False
        self.cy.last_drift = max(float(self.final[k].abs().max()) for k in (*_E, *_H))   # the initial state is zero


def graph_run(cy, S, XY, OD, W, pol, interval, trace, need, segments, drive=_drive_plain):
    """The GraphRun of this configuration with its inputs set and its forward pass replayed, or None when the eager
    RevRun is used instead: graphs off (LH_CUDA_GRAPH), segments > 1, a record in host memory, the first call of a
    configuration (run eagerly, which warms up every kernel and allocation before the capture), or a gradient pass of
    this configuration still waiting for its backward."""
    if not GRAPH or segments != 1 or not record_on_device(cy, S[0].shape[0], trace):
        return None
    key = (S[0].shape, XY is None, OD is None, W is None, pol, tuple(interval), bool(need), cy.active, cy.nx, cy.ny)
    cache = cy.__dict__.setdefault("_graphs", {})
    if key not in cache:
        cache[key] = None                                     # seen once: eager now, captured on the next call
        return None
    gr = cache[key]
    if gr is not None and gr.pending:
        return None
    if gr is None:
        gr = cache[key] = GraphRun(cy, S, XY, OD, W, pol, interval, need, drive)
    gr.set_inputs(S, XY, OD, W)
    gr.forward()
    return gr


class _RunRev(torch.autograd.Function):
    """The same scheme and gradient as _Run, with the reverse reconstruction of the production adjoint (RevRun) in
    place of checkpoints."""

    @staticmethod
    def forward(ctx, Sx, Sy, Sz, XY, OD, Wx, Wy, Wz, cy: CudaYee, pol, interval, trace, segments):
        S = (Sx.contiguous(), Sy.contiguous(), Sz.contiguous())
        XY = None if XY is None else XY.contiguous()
        OD = None if OD is None else OD.contiguous()
        W = None if Wx is None else (Wx.contiguous(), Wy.contiguous(), Wz.contiguous())
        need = any(ctx.needs_input_grad[:8])
        gr = graph_run(cy, S, XY, OD, W, pol, interval, trace, need, segments)
        if gr is not None:
            ctx.run = gr
            return gr.acc.clone()
        run = RevRun(cy, S, XY, OD, W, pol, interval, trace, need, segments)
        for _ in run.forward():
            pass
        ctx.run = run
        return run.acc

    @staticmethod
    def backward(ctx, G):
        run, ctx.run = ctx.run, None
        if isinstance(run, GraphRun):
            run.backward(G.contiguous())
            return (*[None if g is None else g.clone() for g in run.grads], None, None, None, None, None)
        for _ in run.backward(G.contiguous()):
            pass
        return (*run.grads, None, None, None, None, None)


def plane_inputs(T):
    """(Sx, Sy, Sz, XY, OD) from plane tensors T (B, P, 4, 4, N, N) of an extruded layer (OD = None) or from
    octant tensors T (B, P, 8, 6, N, N) of a general 3D structure (XY = None, OD = its 12 edge-pair couplings);
    differentiable in torch."""
    from yee3d_torch import k_diagonals
    kx, ky, kz = k_diagonals(T)
    if T.shape[2] == 8:
        return kx.sqrt(), ky.sqrt(), kz.sqrt(), None, octant_pairs(T)
    return kx.sqrt(), ky.sqrt(), kz.sqrt(), T[:, :, :, 1].contiguous(), None


def octant_pairs(T):
    """(B, P, 12, N, N) edge-pair couplings of node (k, j, i): 1/8 of the octant xy, xz, yz entries summed over the
    bit the pair does not involve (octant o = bx + 2 by + 4 bz). Order: xy (bx + 2 by), xz (bx + 2 bz), yz (by + 2 bz)."""
    B, P, NY, N = T.shape[0], T.shape[1], T.shape[-2], T.shape[-1]
    o = T[:, :, :, 3:6].reshape(B, P, 2, 2, 2, 3, NY, N)                   # (bz, by, bx)
    xy = o[..., 0, :, :].sum(2).reshape(B, P, 4, NY, N)                      # (by, bx) -> bx + 2 by
    xz = o[..., 1, :, :].sum(3).reshape(B, P, 4, NY, N)                      # (bz, bx) -> bx + 2 bz
    yz = o[..., 2, :, :].sum(4).reshape(B, P, 4, NY, N)                      # (bz, by) -> by + 2 bz
    return (0.125 * torch.cat([xy, xz, yz], 2)).contiguous()



def run(cy: CudaYee, T, pol="x", reverse=None, trace="device", W=None, active=None, segments=1):
    """Exit-plane DFT (B, F, 2, N, N) complex, differentiable w.r.t. T. reverse=None: checkpointed adjoint;
    reverse="auto" or (a, b): reverse reconstruction of the interior node planes [a, b], with the interface record
    on the GPU (trace="device"), in pinned host memory (trace="cpu") or on the GPU when it fits (trace="auto").
    active=(k0, k1): node planes outside which the octant couplings and pole weights vanish (their kernels then skip
    the other planes); the gradients with respect to them are returned on these planes only. segments > 1: segmented
    record of the reverse reconstruction (RevRun)."""
    return run_planes(cy, *plane_inputs(T), pol=pol, reverse=reverse, trace=trace, W=W, active=active, segments=segments)


def run_planes(cy: CudaYee, Sx, Sy, Sz, XY, OD, pol="x", reverse=None, trace="device", W=None, active=None, segments=1):
    """run() from the solver inputs of plane_inputs (lets callers recompute the tensors in the backward pass)."""
    cy.active = None if active is None else (max(int(active[0]), 0), min(int(active[1]), cy.g.nz))
    Wx, Wy, Wz = (None, None, None) if W is None else W
    assert (W is None) == (cy.nq == 0), "pole weights W go with cy.set_poles"
    if reverse is None:
        acc = _Run.apply(Sx, Sy, Sz, XY, OD, Wx, Wy, Wz, cy, pol)
    else:
        interval = interior_interval(cy) if reverse == "auto" else tuple(reverse)
        acc = _RunRev.apply(Sx, Sy, Sz, XY, OD, Wx, Wy, Wz, cy, pol, interval, trace, segments)
    return torch.complex(acc[:, :, 0], acc[:, :, 1])


def run_volume(cy: CudaYee, T, k0, k1, pol="x"):
    """Forward only: DFT of Ex, Ey on node planes k0..k1 and Ez on half planes k0..k1-1 at every frequency.
    Returns complex (F, B, planes, N, N) arrays (Ex, Ey, Ez) and the exit-plane DFT (B, F, 2, N, N)."""
    with torch.no_grad():
        Sx, Sy, Sz, XY, OD = plane_inputs(T)
        S = (Sx.contiguous(), Sy.contiguous(), Sz.contiguous())
        XY = None if XY is None else XY.contiguous()
        OD = None if OD is None else OD.contiguous()
        B, N = Sx.shape[0], cy.nx
        st, buf = cy.new_state(B), cy.buffers(B)
        F = cy.dft.shape[1]
        acc = torch.zeros((B, F, 2, 2, cy.ny, N), device=cy.dev, dtype=cy.dtype)
        vol = [torch.zeros((2, F, B, k1 - k0 + (1 if c < 2 else 0), cy.ny, N), device=cy.dev, dtype=cy.dtype) for c in range(3)]
        for n in range(cy.g.steps):
            cy.step(st, n, S, XY, pol, acc, buf, OD=OD)
            w = cy.dft[n]                                            # (F, 2)
            for c, (name, hi) in enumerate((("Ex", k1 + 1), ("Ey", k1 + 1), ("Ez", k1))):
                e = st[name][None, :, k0:hi]                          # (1, B, planes, N, N)
                vol[c][0] += w[:, 0, None, None, None, None] * e
                vol[c][1] += w[:, 1, None, None, None, None] * e
        E = torch.complex(acc[:, :, 0], acc[:, :, 1])
        return [torch.complex(v[0], v[1]) for v in vol], E


def run_edges(cy: CudaYee, kx, ky, kz, pol="x", W=None, active=None):
    """Exit-plane DFT for a diagonal Hodge given per edge (kx, ky on node planes, kz on half planes, (B, planes, N, N)),
    with optional pole weights W (nonzero on the node planes `active` only); no octant tensors are formed."""
    cy.active = active
    Wx, Wy, Wz = (None, None, None) if W is None else W
    acc = _Run.apply(kx.sqrt(), ky.sqrt(), kz.sqrt(), None, None, Wx, Wy, Wz, cy, pol)
    return torch.complex(acc[:, :, 0], acc[:, :, 1])
