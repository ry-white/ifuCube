#!/usr/bin/env python

"""
kernels.py
----------
The resampling operator: from fibres on a hexagonal lattice to pixels.

Two objects
-----------
K = number of fibres, P = ny * nx output pixels.

1. The RAW KERNEL WEIGHTS, W (P x K, sparse):

       W[p, k] = w(r_pk),   w(r) = exp(-r**2 / 2 sigma**2)  for r <= r_cap

   No normalization at all. Everything geometric about the resampling lives
   here, and it is built once per pointing (build_kernel_weights).

2. The OPERATOR, B (P x K, sparse), which turns fibre flux into SURFACE
   BRIGHTNESS directly, for every wavelength at once:

       S = B @ F        F : (K, L) fibre flux      S : (P, L) flux/arcsec**2

   B is W with one normalization applied (normalize_weights). The units of B
   are 1/arcsec**2, so nothing has to be divided by a pixel area afterwards
   and no second copy of the cube is ever made.

The two normalizations
----------------------
Write W_p = sum_k W[p,k] (row sums), N_k = sum_p W[p,k] (column sums),
A_ap = pi * r_fiber**2 the aperture area and Delta**2 the pixel area.

    norm="row" (default)    B[p,k] = W[p,k] / W_p  / A_ap
    norm="column"           B[p,k] = W[p,k] / N_k  / Delta**2

ROW: each pixel is a weighted average of fibre surface brightnesses
S_k = F_k / A_ap. For a uniform sky, S_k = S for every k, and

    S_p = sum_k (W[p,k] / W_p) S = S * (sum_k W[p,k]) / W_p = S

exactly, at every pixel any fibre reaches: the sky surface brightness, with
no ripple and no fill-factor deficit. The gaps between apertures (17.5% of
the sky for LVM) are interpolated, so the cube's total flux is the detected
flux divided by the fill factor -- an estimate of the SKY flux.

COLUMN: each fibre's flux is deposited over pixels with weights summing to 1,
so the cube's total flux equals the detected flux exactly. The price: a
uniform sky reads fill_factor * S (0.8255 for LVM), with a ~3% honeycomb
ripple, a pile-up just inside the footprint edge, and a dip wherever a fibre
is missing. Kept for anyone who needs a strict budget of DETECTED flux.

Two constraints on the kernel
-----------------------------
1. Every fibre needs at least one pixel CENTRE inside r_cap, or it gets an
   empty column and contributes nothing. Worst case a fibre sits at the
   corner of four pixels, so r_cap must exceed pixel_size / sqrt(2).
   build_kernel_weights counts and reports such fibres, and refuses to build
   if there are more than max_dropped_frac of them.
2. The kernel must be comparable to the fibre SPACING (~37" for LVM). A
   narrow kernel paints isolated spots with empty space between them however
   fine the grid. Set fwhm_arcsec from the spacing, not the pixel size.
"""

from __future__ import annotations
import warnings

import numpy as np
from scipy import sparse

NORMS = ("row", "column")


def _sigma_from_fwhm(fwhm: float) -> float:
    """Convert Gaussian FWHM to sigma. 2.3548 = 2*sqrt(2*ln 2)."""
    return float(fwhm) / 2.3548


def kernel_radius(fwhm_arcsec: float, r_sigma_mult: float = 3.0) -> float:
    """Truncation radius r_cap = r_sigma_mult * sigma, in arcsec."""
    return float(r_sigma_mult) * _sigma_from_fwhm(fwhm_arcsec)


def kernel_integral(fwhm_arcsec: float, r_sigma_mult: float = 3.0,
                    mode: str = "gauss") -> float:
    """
    Integral of the (truncated) kernel over the plane, in arcsec**2.

    Gaussian, in polar coordinates with u = r**2 / 2 sigma**2 (so
    du = r dr / sigma**2):

        int_0^rc exp(-r**2/2s**2) 2 pi r dr = 2 pi s**2 int_0^(rc**2/2s**2) e^-u du
                                            = 2 pi s**2 (1 - exp(-rc**2 / 2 s**2))

    Top-hat: the area of the disc, pi * rc**2.

    projection.coverage_plateau uses this to say what the row sum W_p of the
    raw weights should be in a well-sampled interior.
    """
    s = _sigma_from_fwhm(fwhm_arcsec)
    rc = r_sigma_mult * s
    if mode == "gauss":
        return float(2 * np.pi * s**2 * (1 - np.exp(-rc**2 / (2 * s**2))))
    if mode == "tophat":
        return float(np.pi * rc**2)
    raise ValueError("mode must be 'gauss' or 'tophat'")


def build_kernel_weights(
    x_arcsec: np.ndarray,
    y_arcsec: np.ndarray,
    xg: np.ndarray,
    yg: np.ndarray,
    inside_mask: np.ndarray,
    fwhm_arcsec: float,
    r_sigma_mult: float = 3.0,
    mode: str = "gauss",
    max_dropped_frac: float = 0.02,
    warn_undersampled: bool = True,
    verbose: bool = True,
) -> sparse.csr_matrix:
    """
    Raw, unnormalized kernel weights W (P x K, sparse csr).

        W[p, k] = exp(-0.5 * (r_pk / sigma)**2)     "gauss"
                = 1                                 "tophat"

    for pixel centres p inside `inside_mask` with r_pk <= r_cap, else 0.

    Parameters
    ----------
    x_arcsec, y_arcsec : (K,)
        Fibre centres in the tangent plane, arcsec.
    xg, yg : 1D, ascending
        Pixel-centre coordinates, arcsec.
    inside_mask : (ny, nx) bool
        True inside the IFU footprint. Weights outside it are not created,
        so nothing is ever extrapolated past the footprint.
    fwhm_arcsec : float
        Kernel FWHM. Set it from the fibre spacing; see the module docstring.
    r_sigma_mult : float
        Truncation radius in sigma.
    mode : {"gauss", "tophat"}
    max_dropped_frac : float
        Raise if more than this fraction of fibres land on no pixel centre
        (an empty column). Set to 1.0 to only warn.
    warn_undersampled : bool
        Warn when the FWHM is much smaller than the median fibre spacing.
    """
    x_arcsec = np.asarray(x_arcsec, float)
    y_arcsec = np.asarray(y_arcsec, float)
    xg = np.asarray(xg, float)
    yg = np.asarray(yg, float)
    inside_mask = np.asarray(inside_mask, bool)

    if x_arcsec.shape != y_arcsec.shape:
        raise ValueError("x_arcsec and y_arcsec must have the same shape")
    if mode not in ("gauss", "tophat"):
        raise ValueError("mode must be 'gauss' or 'tophat'")

    sigma = _sigma_from_fwhm(fwhm_arcsec)
    r_cap = r_sigma_mult * sigma
    if not (r_cap > 0.0 and sigma > 0.0):
        raise ValueError(f"non-positive kernel: fwhm={fwhm_arcsec}, r_cap={r_cap}")

    ny, nx = inside_mask.shape
    K = x_arcsec.size
    P = ny * nx
    ps = max(float(xg[1] - xg[0]) if xg.size > 1 else r_cap,
             float(yg[1] - yg[0]) if yg.size > 1 else r_cap)

    if warn_undersampled and K >= 4:
        from scipy.spatial import cKDTree
        pts = np.column_stack([x_arcsec, y_arcsec])
        spacing = float(np.median(cKDTree(pts).query(pts, k=2)[0][:, 1]))
        if spacing > 0 and fwhm_arcsec < 0.5 * spacing:
            warnings.warn(
                f"kernel FWHM {fwhm_arcsec:.2f}\" is much narrower than the "
                f"median fibre spacing {spacing:.2f}\": each fibre paints an "
                f"isolated spot and the gaps stay empty. Use fwhm_arcsec ~ "
                f"{spacing:.0f}.", RuntimeWarning, stacklevel=2)

    rows, cols, vals = [], [], []
    n_dropped = 0
    r_cap2 = r_cap * r_cap
    inv_two_sigma2 = 0.5 / (sigma * sigma)

    for k in range(K):
        # Only the window of the grid that can be within r_cap of this fibre.
        # xg/yg are ascending, so searchsorted finds it in O(log n) instead
        # of computing K*P distances, almost all of them discarded.
        i0 = int(np.searchsorted(xg, x_arcsec[k] - r_cap, side="left"))
        i1 = int(np.searchsorted(xg, x_arcsec[k] + r_cap, side="right"))
        j0 = int(np.searchsorted(yg, y_arcsec[k] - r_cap, side="left"))
        j1 = int(np.searchsorted(yg, y_arcsec[k] + r_cap, side="right"))
        if i0 >= i1 or j0 >= j1:
            n_dropped += 1
            continue
        dx = xg[i0:i1] - x_arcsec[k]
        dy = yg[j0:j1] - y_arcsec[k]
        rr2 = dy[:, None] ** 2 + dx[None, :] ** 2
        msk = (rr2 <= r_cap2) & inside_mask[j0:j1, i0:i1]
        jj, ii = np.nonzero(msk)
        if jj.size == 0:
            n_dropped += 1
            continue
        rows.append((jj + j0) * nx + (ii + i0))
        cols.append(np.full(jj.size, k, dtype=np.int64))
        vals.append(np.exp(-inv_two_sigma2 * rr2[jj, ii]) if mode == "gauss"
                    else np.ones(jj.size))

    if n_dropped:
        frac = n_dropped / max(K, 1)
        msg = (f"{n_dropped} of {K} fibres ({100*frac:.1f}%) reach no pixel "
               f"centre and are LOST. r_cap={r_cap:.2f}\" vs pixel size "
               f"{ps:.2f}\" (need r_cap > {ps/np.sqrt(2):.2f}\", and more for "
               f"margin at the footprint edge). Raise fwhm_arcsec or "
               f"r_sigma_mult, or use smaller pixels.")
        if frac > float(max_dropped_frac):
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if verbose:
            print(f"[warn] {msg}")

    if not rows:
        return sparse.csr_matrix((P, K))
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(P, K))


def normalize_weights(
    W: sparse.csr_matrix,
    norm: str,
    aperture_area_arcsec2: float,
    pixel_area_arcsec2: float,
) -> sparse.csr_matrix:
    """
    Turn raw weights into the surface-brightness operator B; see the module
    docstring for what each choice means.

        "row"    : B = diag(1 / W_p) @ W / A_ap        B @ F = weighted mean of F_k / A_ap
        "column" : B = W @ diag(1 / N_k) / Delta**2    B @ F = deposited flux / pixel area

    Rows (or columns) that are entirely zero stay zero.
    """
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    W = sparse.csr_matrix(W, dtype=float)
    if norm == "row":
        s = np.asarray(W.sum(axis=1)).ravel()
        inv = np.divide(1.0, s * float(aperture_area_arcsec2),
                        out=np.zeros_like(s), where=s > 0)
        return sparse.diags(inv) @ W
    s = np.asarray(W.sum(axis=0)).ravel()
    inv = np.divide(1.0, s * float(pixel_area_arcsec2),
                    out=np.zeros_like(s), where=s > 0)
    return (W @ sparse.diags(inv)).tocsr()


def build_projection_A(
    x_arcsec: np.ndarray,
    y_arcsec: np.ndarray,
    xg: np.ndarray,
    yg: np.ndarray,
    inside_mask: np.ndarray,
    fwhm_arcsec: float,
    fiber_radius_arcsec: float,
    r_sigma_mult: float = 3.0,
    mode: str = "gauss",
    norm: str = "row",
    max_dropped_frac: float = 0.02,
    warn_undersampled: bool = True,
    verbose: bool = True,
) -> sparse.csr_matrix:
    """
    The surface-brightness operator B in one call: build_kernel_weights then
    normalize_weights. The builders call those two separately because they
    also need the raw row sums (the coverage map); this is for using the
    operator on its own.
    """
    W = build_kernel_weights(x_arcsec, y_arcsec, xg, yg, inside_mask,
                             fwhm_arcsec, r_sigma_mult=r_sigma_mult, mode=mode,
                             max_dropped_frac=max_dropped_frac,
                             warn_undersampled=warn_undersampled,
                             verbose=verbose)
    dx = float(xg[1] - xg[0]) if len(xg) > 1 else 1.0
    dy = float(yg[1] - yg[0]) if len(yg) > 1 else 1.0
    return normalize_weights(W, norm, np.pi * float(fiber_radius_arcsec) ** 2,
                             abs(dx * dy))


def coverage_from_A(A: sparse.csr_matrix, ny: int, nx: int) -> np.ndarray:
    """
    Row sums of a (P x K) matrix, reshaped to (ny, nx).

    Applied to the RAW weights W this is the coverage map: how much kernel
    weight from real fibres reaches each pixel. It drops at the footprint
    edge and at every fibre the reduction removed -- which row normalization
    would otherwise hide, because it rescales every covered row to the same
    sum. projection.prepare_grid stores this, and coverage_norm divides it by
    its expected interior value.
    """
    return np.asarray(A.sum(axis=1)).ravel().reshape(ny, nx)


def neff_from_A(A: sparse.csr_matrix, ny: int, nx: int) -> np.ndarray:
    """
    Effective number of fibres per pixel (Kish):

        N_eff(p) = (sum_k B[p,k])**2 / sum_k B[p,k]**2

    Unchanged by scaling a row, so it is the same for W and for the
    row-normalized B. Under row normalization it is exact in a useful sense:
    with every fibre of variance V, Var(S_p) = sum_k (B[p,k] A_ap)**2 V
    = V / N_eff, so N_eff is literally how many fibres were averaged.

    Neighbouring pixels share fibres, so per-pixel IVAR does not describe
    the correlation between pixels; N_eff is the honest count.
    """
    wsum = np.asarray(A.sum(axis=1)).ravel()
    w2sum = np.asarray(A.multiply(A).sum(axis=1)).ravel()
    neff = np.divide(wsum * wsum, w2sum, out=np.zeros_like(wsum),
                     where=w2sum > 0)
    return neff.reshape(ny, nx)


def backproject(A: sparse.csr_matrix, cube: np.ndarray) -> np.ndarray:
    """
    The adjoint, A^T: (L, ny, nx) pixels -> (K, L) fibres.

    Not the inverse -- applying A then A^T does not return the input, because
    overlapping kernels mixed the fibres. It is the operation behind the
    adjoint dot-product test in diagnostics.py.
    """
    cube = np.asarray(cube, float)
    if cube.ndim != 3:
        raise ValueError(f"cube must be 3D (L, ny, nx), got {cube.shape}")
    L, ny, nx = cube.shape
    P, K = A.shape
    if P != ny * nx:
        raise ValueError(f"A.shape[0] ({P}) must equal ny*nx ({ny*nx})")
    return A.T @ cube.reshape(L, P).T


__all__ = ["NORMS", "kernel_radius", "kernel_integral", "build_kernel_weights",
           "normalize_weights", "build_projection_A", "coverage_from_A",
           "neff_from_A", "backproject"]
