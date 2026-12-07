"""Focal figure of merit at long focal lengths (design_lens_d4_dist): (1) lens_eval's Rayleigh-Sommerfeld sum for the
ideal lens field against the closed form n_sub |1 - dz / R' - i k dz ln(R' / dz)|^2 (R' = sqrt(R^2 + dz^2)), for f up
to 12.5 mm; (2) the folded focal weights W_q (sum(E_q W_q) over the quarter) against lens_eval's pipeline
(unfold -> orders -> pupil_field -> RS sum) on a random mirror-symmetric exit field, f = 9 um and 12.5 mm.
usage: python test_focal_weights.py"""
import math
import os

os.environ.setdefault("LH_PERIOD_NM", "8040")
os.environ.setdefault("LH_LAMBDAS_NM", "420,545,670")
import sin  # noqa: E402
sin.install(3840, 130.0)
import torch  # noqa: E402

import common as cm  # noqa: E402
import d4_yee as d4  # noqa: E402
import lens_eval as le  # noqa: E402

dev = "cpu"
print("(1) ideal lens: RS sum on a 20 nm grid vs closed form")
for D, f in ((6.0, 9.0), (50.0, 80.0), (50.0, 12500.0), (100.0, 12500.0)):
    for lam in (0.42, 0.67):
        dz, R = le.focal_dz(f), D / 2
        Rp, k = math.hypot(R, dz), 2 * math.pi / lam
        closed = cm.N_SIO2 * abs(complex(1 - dz / Rp, -k * dz * math.log(Rp / dz))) ** 2
        num = le.ideal_intensity(D, f, lam)
        print(f"   D {D:g} um f {f:g} um lambda {lam}: sum {num:.6e} closed {closed:.6e} rel {abs(num - closed) / closed:.1e}")

print("(2) folded focal weights vs lens_eval on a random symmetric exit field")
L_nm, N = 8040, 134
Nq, L_um = N // 2, L_nm * 1e-3
g = torch.Generator().manual_seed(0)
Eq = torch.complex(torch.randn(Nq + 1, Nq + 1, generator=g), torch.randn(Nq + 1, Nq + 1, generator=g)) * 0.3 + 1.0
Ef = d4.unfold(Eq[None], N, d4._E[0])[0]                                       # Ex of the full cell
for D, f in ((6.0, 9.0), (6.0, 12500.0)):
    dz, R = le.focal_dz(f), D / 2
    for lam in (0.42, 0.67):
        c = le.orders(torch.stack([Ef, torch.zeros_like(Ef)])[None], 0.06, L_um)[0]
        u = le.pupil_field(c[0], L_um, lam)
        ref = (u * le.rs_kernel(N, L_um, lam, dz, R, dev, u.dtype)).sum()
        k32 = le.kvec(N, L_um, dev)
        keep = (k32[None, :] ** 2 + k32[:, None] ** 2) < (2 * math.pi / lam) ** 2
        k64 = torch.fft.fftfreq(N, 1.0 / N, dtype=torch.float64) * 2 * math.pi / L_um
        px = torch.exp(1j * k64 * (0.5 * L_um / N)) * torch.exp(-1j * k64 * 0.5 * 0.06)
        py = torch.exp(1j * k64 * (0.5 * L_um / N))
        V = torch.fft.ifft2(le.rs_kernel(N, L_um, lam, dz, R, dev, torch.complex128)) * px[None, :] * py[:, None] * keep
        Wf = torch.fft.fft2(V)
        ix, sx = d4._unfold_idx(N, Nq, 1, 0, dev)
        iy, sy = d4._unfold_idx(N, Nq, 0, 0, dev)
        Wq = torch.zeros(Nq + 1, Nq + 1, dtype=Wf.dtype).index_add_(0, iy, torch.zeros(N, Nq + 1, dtype=Wf.dtype).index_add_(1, ix, Wf * sx) * sy[:, None])
        s = (Eq.to(torch.complex128) * Wq).sum()
        print(f"   D {D:g} um f {f:g} um lambda {lam}: lens_eval {complex(ref):.6e}  folded {complex(s):.6e}  rel {abs(s - ref) / abs(ref):.1e}")
