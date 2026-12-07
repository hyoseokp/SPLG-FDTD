# 3D Yee + component-dependent nonlocal Hodges on edges (K) and faces (N): both transverse branches.
import numpy as np
from scipy.optimize import least_squares

def ball(kmax, nr=24, nt=10, nphi=10):
    r = np.linspace(kmax/nr, kmax, nr); t = np.linspace(0.02, np.pi/2, nt); p = np.linspace(0.0, np.pi/4, nphi)
    R, T, P = np.meshgrid(r, t, p, indexing="ij")
    return np.stack([(R*np.sin(T)*np.cos(P)).ravel(), (R*np.sin(T)*np.sin(P)).ravel(), (R*np.cos(T)).ravel()], 1)

def poly(c, sp, sa, sb):  # along sp, transverse sa, sb (symmetric in sa, sb)
    st = sa + sb
    return 1 + c[0]*sp + c[1]*st + c[2]*sp**2 + c[3]*(sa**2+sb**2) + c[4]*sp*st + c[5]*sa*sb

def omegas(k, ck, cn, dt):
    s = (2*np.sin(k/2))**2; sg = 2*np.sin(k/2)
    sx, sy, sz = s[:, 0], s[:, 1], s[:, 2]
    fK = np.stack([poly(ck, sx, sy, sz), poly(ck, sy, sz, sx), poly(ck, sz, sx, sy)], 1)
    fN = np.stack([poly(cn, sx, sy, sz), poly(cn, sy, sz, sx), poly(cn, sz, sx, sy)], 1)
    x, y, z = sg[:, 0], sg[:, 1], sg[:, 2]
    C = np.zeros((len(k), 3, 3)); C[:, 0, 1], C[:, 0, 2], C[:, 1, 0], C[:, 1, 2], C[:, 2, 0], C[:, 2, 1] = -z, y, z, -x, -y, x
    fNp, fKp = np.maximum(fN, 1e-6), np.maximum(fK, 1e-6)
    M = np.einsum("ni,nij,nj,nkj,nk->nik", np.sqrt(fNp), C, fKp, C, np.sqrt(fNp))
    lam = np.linalg.eigvalsh(M)[:, 1:]                     # two transverse branches
    arg = np.sqrt(np.clip(lam, 0, None))*dt/2
    return 2/dt*np.arcsin(np.clip(arg, 0, 0.999999)), fK, fN, arg.max()

def fit(kmax, dt, rich=True):
    k = ball(kmax); kn = np.linalg.norm(k, axis=1)
    nk = 6
    def res(c):
        ck, cn = c[:nk], (c[nk:] if rich else np.zeros(nk))
        w, *_ = omegas(k, ck, cn, dt)
        return ((w/kn[:, None]) - 1).ravel()
    x0 = np.zeros(2*nk if rich else nk)
    sol = least_squares(lambda c: res(c), x0, method="lm", max_nfev=4000)
    # minimax refinement via p-norm surrogate
    for p in (4, 8):
        sol = least_squares(lambda c: np.abs(res(c))**(p/2), sol.x, max_nfev=3000)
    return sol.x

def check(c, dt, kmax, rich):
    nk = 6; ck, cn = c[:nk], (c[nk:] if rich else np.zeros(nk))
    k = ball(kmax, 40, 16, 16); kn = np.linalg.norm(k, axis=1)
    w, *_ = omegas(k, ck, cn, dt); err = np.abs(w/kn[:, None]-1).max()
    g = np.linspace(-np.pi, np.pi, 25); G = np.stack([a.ravel() for a in np.meshgrid(g, g, g, indexing="ij")], 1)
    _, fK, fN, amax = omegas(G, ck, cn, dt)
    return err, (fK.min() > 0 and fN.min() > 0 and amax < 0.99)

if __name__ == '__main__':
  for dt, lab in ((0.21, "SiN n=2 (dt_eff 0.21)"), (0.42, "vacuum (dt 0.42)")):
      print("==", lab)
      for ppw in (3.0, 3.5, 4.0, 5.0, 6.0, 8.0):
          km = 2*np.pi/ppw
          row = [f"ppw {ppw}:"]
          for rich in (False, True):
              c = fit(km, dt, rich); e, ok = check(c, dt, km, rich)
              row.append(f"{'K+N' if rich else 'K only'} max vp err {e:.1e}{'' if ok else ' (UNSTABLE/NONPOS)'}")
          print("  ".join(row), flush=True)
