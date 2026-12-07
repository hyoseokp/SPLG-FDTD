"""TorchFDTD reference runs on the common layout (periodic patch, CPML along z, soft broadband plane source).

The diagonal permittivity follows the NCS convention: Ex, Ey on node planes take the in-plane anisotropic
average of their m x m window, Ez on half planes takes <eps> in the layer and the harmonic mean of its two
slabs on an interface plane."""
from __future__ import annotations

import numpy as np
import torch

import common as cm


def ref_spec(dx_nm: int) -> dict:
    """Reference grid (any dx dividing the layout). plane_mat per node plane: 0 sub, 1 layer, 2 air,
    3 sub/layer interface, 4 layer/air interface (interfaces on node planes occur for even ratios, e.g. 10 nm)."""
    nz = (cm.Z_HI_NM - cm.Z_LO_NM) // dx_nm
    z = cm.Z_LO_NM + dx_nm * np.arange(nz + 1)
    mat = np.where(z < 0, 0, np.where(z < cm.LAYER_NM, 1, 2))
    mat[z == 0] = 3
    mat[z == cm.LAYER_NM] = 4
    zh = z[:-1] + dx_nm / 2
    half_mat = np.where(zh < 0, 0, np.where(zh < cm.LAYER_NM, 1, 2))
    return dict(dx_nm=dx_nm, nx=cm.PERIOD_NM // dx_nm, nz=nz, z_nodes=z, plane_mat=mat, half_mat=half_mat,
                half_on_interface=np.isin(zh, [0, cm.LAYER_NM]), pml=cm.PML_NM // dx_nm,
                k_src=int((cm.SRC_Z_NM - cm.Z_LO_NM) // dx_nm), k_mon=int((cm.MON_Z_NM - cm.Z_LO_NM) // dx_nm))


def layer_maps(rho, dx_nm):
    """Diagonal NCS-convention layer maps (exx, eyy, ezz) for grid dx_nm from the 10 nm raster."""
    up = dx_nm // cm.PIX_NM
    if up % 2 == 0:
        return [m[0].numpy() for m in cm.diagonal_layer_eps(rho, up)]
    r5 = rho.repeat_interleave(2, -1).repeat_interleave(2, -2)            # 5 nm raster, same geometry
    return [m[0].numpy() for m in cm.diagonal_layer_eps(r5, 2 * up, n_sigma=2.0)]


def build(dx_nm: int, n_lat: int | None = None, nq: int | None = None):
    from torchfdtd import (Project, Region, Source, FieldMonitor, SpectrumSettings, Boundaries, BoundaryFace,
                           ReversibleCPMLPlaneSimulation, ReversibleCPMLOptions)
    spec = ref_spec(dx_nm)
    n = n_lat or spec["nx"]
    L = n * dx_nm * 1e-3
    H = (cm.Z_HI_NM - cm.Z_LO_NM) * 1e-3
    zc = 0.5 * (cm.Z_HI_NM + cm.Z_LO_NM)
    dt = 0.99 / np.sqrt(3) * dx_nm * 1e-9 / cm.C0
    steps = int(round(cm.T_PHYS_S / dt))
    freqs = sorted(cm.frequencies_hz())
    spec_set = SpectrumSettings(sampling="custom", custom_frequencies_hz=freqs, apodization="none")
    per = BoundaryFace(kind="periodic")
    p = Project(name="lh ref",
                region=Region(dimension="3d", size=(L, L, H), mesh=dx_nm * 1e-3, mesh_type="uniform",
                              mesh_auto_refine=False, boundaries=Boundaries(x_min=per, x_max=per, y_min=per, y_max=per),
                              steps=steps, pml_cells=spec["pml"], backend="cuda", precision="float32",
                              material_sampling="yee", interface_method="staircase", memory_mode="budgeted",
                              snapshot_interval=10000),
                structures=[],
                sources=[Source(name="plane", kind="plane", injection="soft", normal="z", direction="+",
                                center=(0, 0, (cm.SRC_Z_NM - zc) * 1e-3), size=(L, L, 0), component="Ex",
                                pulse="broadband", time_definition="wavelength", wavelength_start=0.40,
                                wavelength_stop=0.70)],
                monitors=[FieldMonitor(id="xy", name="exit", normal="z", center=(0, 0, (cm.MON_Z_NM - zc) * 1e-3),
                                       size=(L, L, 0), spectrum=spec_set, spatial_interpolation="specified",
                                       record_fields=["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"], record_poynting=[],
                                       record_flux=False)])
    p = Project.model_validate(p.model_dump())
    import os
    gib = float(os.environ.get("LH_TFD_GIB", "8"))
    host = float(os.environ.get("LH_TFD_HOST_GIB", str(2 * gib)))
    opts = ReversibleCPMLOptions(trace_storage=os.environ.get("LH_TFD_TRACE", "device"), trace_chunk_steps=32,
                                 resident_budget_bytes=int(gib * 1024 ** 3), host_budget_bytes=int(host * 1024 ** 3))
    nq = nq or n
    model = ReversibleCPMLPlaneSimulation(p, opts, quadrature_counts={"xy": (nq, nq)})
    ft = torch.tensor(freqs, dtype=torch.float32)
    model.plan(ft, device="cuda", material_components=3, block_size=32)
    return dict(project=p, model=model, freqs=ft, spec=spec, n=n, steps=steps, nq=nq)


def eps_array(spec, n, maps=None, eps_layer=None, eps_sub=cm.EPS_SIO2, eps_air=1.0):
    """(nx, ny, nz, 3) diagonal permittivity in TorchFDTD order [x, y, z, comp].
    maps: (exx, eyy, ezz) 2D layer maps (N, N) indexed [y, x]; or eps_layer for a uniform layer."""
    nz = spec["nz"]
    mats = spec["plane_mat"]
    out = np.empty((n, n, nz, 3), dtype=np.float32)
    lay = [np.full((n, n), eps_layer, np.float32)] * 3 if maps is None else [np.asarray(m, np.float32).T for m in maps]
    iso = {0: eps_sub, 2: eps_air}
    for k in range(nz):                      # Ex, Ey (tangential) at node plane k
        for c in (0, 1):
            m = mats[k]
            out[:, :, k, c] = (lay[c] if m == 1 else 0.5 * (eps_sub + lay[c]) if m == 3
                               else 0.5 * (lay[c] + eps_air) if m == 4 else iso[m])
    me = lambda mat: lay[2] if mat == 1 else iso[int(mat)]
    for k in range(nz):                      # Ez (normal) at half plane k+1/2
        if spec["half_on_interface"][k]:     # interface on this half plane: harmonic mean of the two slabs
            out[:, :, k, 2] = 2.0 / (1.0 / me(mats[k]) + 1.0 / me(mats[k + 1]))
        else:
            out[:, :, k, 2] = me(spec["half_mat"][k])
    return out


def run(ref, eps_np):
    eps = torch.tensor(eps_np, device="cuda").contiguous()
    with torch.no_grad():
        det = ref["model"](eps, ref["freqs"].cuda(), fixed_epsilon=eps, block_size=32)["xy"]
    f = det.fields.flip(0)                   # frequencies ascending -> wavelengths ascending
    pts = det.points_um
    return f.cpu().numpy(), (pts.cpu().numpy() if torch.is_tensor(pts) else np.asarray(pts))


def eps_array3d(spec, n, maps3d):
    """(nx, ny, nz, 3) diagonal permittivity of a volumetric structure: reference_maps of vol3d on the planes that
    overlap the slab, uniform silica and air elsewhere."""
    out = eps_array(spec, n, eps_layer=1.0)
    for c, comp in enumerate(("x", "y", "z")):
        for k, m in maps3d[comp].items():
            out[:, :, k, c] = np.asarray(m, np.float32).T
    return out
