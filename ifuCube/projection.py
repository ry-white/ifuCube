#!/usr/bin/env python

"""
projection.py
-------------
The two steps every builder shares: set up the operator (prepare_grid) and
apply it (project). build_cube and build_map differ only in what they do
around these -- a cube chunks ~12,000 planes and carries a 3D WCS, a map
carries line names and kinematics -- so the resampling, the error
propagation, the bad-value handling and the MASK are written once, here.

Bad values, and why they are handled the way they are
-----------------------------------------------------
There are two kinds.

1. Fibres the reduction rejected (fibstatus, not science) are dropped by the
   reader, so they have no column in the operator at all. Under row
   normalization the pixels around them become the weighted average of the
   surviving neighbours -- interpolated, with no dip -- and the only trace
   left is in the COVERAGE map: the raw kernel weight reaching a pixel falls
   from its interior value (~1.16 for LVM at FWHM 35") to ~0.25 at the
   centre of a missing fibre. coverage_norm = coverage / plateau measures
   that as a fraction of normal sampling.

2. Bad values inside good fibres -- a NaN, or ivar <= 0, at some planes (a
   cosmic ray, a bad column, a failed line fit). These are excluded plane by
   plane. With beta_p = sum_k B[p,k] bad_k / sum_k B[p,k] the fraction of
   pixel p's weight that came from bad values on this plane, and g_k = 1 for
   good values:

       S_p      = (sum_k B[p,k] g_k F_k) / (1 - beta_p)
       Var(S_p) = (sum_k B[p,k]**2 g_k V_k) / (1 - beta_p)**2

   Derivation: under row normalization S_p is a weighted mean, and the
   weights of the good fibres alone sum to (1 - beta_p) of the full row sum.
   Dividing by it re-normalizes the mean over the good fibres only. S_p is
   then linear in the F_k with coefficients B[p,k] g_k / (1 - beta_p), so its
   variance is the sum of those squared times V_k. With beta_p = 0 both
   reduce to the plain projection. (Under norm="column" there is no division:
   a bad value deposits nothing and the pixel reads low by beta_p.)

Both kinds end in ONE rule. The fraction of normal sampling that was actually
measured at voxel (p, plane) is

    measured = coverage_norm_p * (1 - beta_p)

and a voxel is usable when measured >= min_cov (default 0.5). Below that it
is flagged and its IVAR set to 0 (see `project`), so no inverse-variance
weighted analysis -- a fit, a mosaic, a HEALPix average -- can use it by
accident. The FLUX is kept, so a figure still looks like the sky.

What IVAR does and does not include. Var(S_p) above is the exact noise of
the weighted mean that was computed, so a voxel averaged from fewer fibres
correctly gets a larger error. It does NOT include interpolation error: the
assumption that the sky between the surviving fibres is as smooth as the
kernel. That error is zero for smooth emission and can be large on structure
finer than the fibre spacing, and no per-voxel number captures it. That is
why heavily interpolated voxels are cut rather than merely down-weighted.
"""

from __future__ import annotations
from typing import Any, Dict, Optional

import numpy as np
from astropy.wcs import WCS

from .io_readers import FiberSet
from .geometry import make_grid_from_points, fit_celestial_wcs
from .kernels import (build_kernel_weights, normalize_weights, kernel_integral,
                      coverage_from_A, neff_from_A, NORMS)
from .constants import (MASK_NOCOV, MASK_LOWCOV, MASK_BADFRAC,
                        MASK_DONOTUSE, DEFAULT_MIN_COV)


def prepare_grid(
    fibers: FiberSet,
    pixel_size_arcsec: float,
    fwhm_arcsec: float,
    fiber_radius_arcsec: float,
    r_sigma_mult: float = 3.0,
    kernel_mode: str = "gauss",
    norm: str = "row",
    wcs_strategy: str = "fit",
    max_dropped_frac: float = 0.02,
    dtype=float,
) -> Dict[str, Any]:
    """
    Grid, footprint mask, operator, coverage and celestial WCS.

    Parameters
    ----------
    fibers : FiberSet
        Input fibres. meta["ra_deg"], meta["dec_deg"] are needed for
        wcs_strategy="fit".
    pixel_size_arcsec : float
        Output pixel size.
    fwhm_arcsec : float
        Kernel FWHM. Set from the FIBRE SPACING (~37" for LVM), not the pixel
        size; see kernels.py.
    fiber_radius_arcsec : float
        Fibre aperture radius. Sets the aperture area A_ap = pi r**2 that
        turns a fibre flux into a surface brightness, and the grid padding.
    r_sigma_mult : float
        Kernel truncation radius in sigma.
    kernel_mode : {"gauss", "tophat"}
    norm : {"row", "column"}
        See kernels.py. "row" (default): pixels are weighted averages of
        fibre surface brightness. "column": fibre flux is deposited.
    wcs_strategy : {"fit", "none"}
    max_dropped_frac : float
        Refuse to build if more than this fraction of fibres reach no pixel.
    dtype : numpy dtype
        Precision of the scrubbed flux/ivar arrays.

    Returns
    -------
    dict with
        "flux", "ivar" : (K, L) scrubbed: 0 wherever "bad" is True
        "bad"          : (K, L) bool, non-finite flux/ivar or ivar <= 0
        "wave", "x", "y", "K"
        "xg", "yg", "inside", "ny", "nx"
        "A"            : (P, K) the surface-brightness operator B
        "norm", "pixel_area", "aperture_area"
        "coverage"     : (ny, nx) raw kernel weight per pixel (row sums of W)
        "cov_plateau"  : its expected value in a fully sampled interior
        "coverage_norm": coverage / cov_plateau, ~1 inside, 0 outside
        "neff"         : (ny, nx) Kish effective number of fibres
        "fiber_spacing": median nearest-neighbour distance, arcsec
        "wcs2d"        : celestial WCS or None
    """
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    dtype = np.dtype(dtype)

    wave = np.asarray(fibers.wave, float)
    x = np.asarray(fibers.x_arcsec, float)
    y = np.asarray(fibers.y_arcsec, float)

    # Which (fibre, plane) values are unusable. Computed BEFORE the scrub,
    # because nan_to_num makes a NaN and a real 0.0 indistinguishable.
    f_raw = np.asarray(fibers.flux)
    iv_raw = np.asarray(fibers.ivar)
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(f_raw) | ~np.isfinite(iv_raw) | ~(iv_raw > 0)

    # A bad value must contribute nothing: zero flux AND zero variance. The
    # projection is a matrix product, so a single NaN left in would spread to
    # every pixel in that fibre's kernel.
    flux = np.nan_to_num(np.asarray(f_raw, dtype), nan=0.0, posinf=0.0, neginf=0.0)
    ivar = np.nan_to_num(np.asarray(iv_raw, dtype), nan=0.0, posinf=0.0, neginf=0.0)
    flux[bad] = 0.0
    ivar[bad] = 0.0

    xg, yg, inside = make_grid_from_points(
        x_arcsec=x, y_arcsec=y, pixel_size_arcsec=pixel_size_arcsec,
        fiber_radius_arcsec=fiber_radius_arcsec)
    ny, nx = inside.shape

    W = build_kernel_weights(x, y, xg, yg, inside, fwhm_arcsec,
                             r_sigma_mult=r_sigma_mult, mode=kernel_mode,
                             max_dropped_frac=max_dropped_frac)
    pixel_area = float(pixel_size_arcsec) ** 2
    aperture_area = float(np.pi * fiber_radius_arcsec ** 2)
    B = normalize_weights(W, norm, aperture_area, pixel_area)

    spacing = _median_spacing(x, y)
    coverage = coverage_from_A(W, ny, nx)
    plateau = coverage_plateau(fwhm_arcsec, r_sigma_mult, kernel_mode, spacing)
    coverage_norm = coverage / plateau if plateau > 0 else np.zeros_like(coverage)

    wcs2d: Optional[WCS] = None
    if wcs_strategy == "fit" and "ra_deg" in fibers.meta and "dec_deg" in fibers.meta:
        # x0/y0 must be the grid origin, or the WCS is offset from the array
        # by about a third of a degree; see geometry.py.
        wcs2d = fit_celestial_wcs(
            x_arcsec=x, y_arcsec=y,
            ra_deg=np.asarray(fibers.meta["ra_deg"], float),
            dec_deg=np.asarray(fibers.meta["dec_deg"], float),
            pixel_size_arcsec=pixel_size_arcsec, x0_arcsec=xg[0], y0_arcsec=yg[0])

    return dict(x=x, y=y, flux=flux, ivar=ivar, wave=wave, bad=bad,
                xg=xg, yg=yg, inside=inside, ny=ny, nx=nx, K=int(flux.shape[0]),
                A=B, norm=norm, pixel_area=pixel_area, aperture_area=aperture_area,
                coverage=coverage, cov_plateau=float(plateau),
                coverage_norm=coverage_norm, neff=neff_from_A(B, ny, nx),
                fiber_spacing=spacing, wcs2d=wcs2d)


def _median_spacing(x, y) -> float:
    if x.size < 2:
        return float("nan")
    from scipy.spatial import cKDTree
    pts = np.column_stack([x, y])
    return float(np.median(cKDTree(pts).query(pts, k=2)[0][:, 1]))


def coverage_plateau(fwhm_arcsec: float, r_sigma_mult: float, kernel_mode: str,
                     fiber_spacing_arcsec: float) -> float:
    """
    The raw kernel weight a pixel receives in a fully sampled interior.

    Derivation. coverage(p) = sum_k w(r_p - r_k) is a sum over the fibre
    lattice. A lattice with one fibre per cell of area A_cell samples the
    plane uniformly, so the sum approximates an integral over the plane
    divided by the cell area:

        sum_k w(r_p - r_k)  ~  (1 / A_cell) * int w(r) d**2 r

    The integral is kernels.kernel_integral. For a hexagonal lattice of
    spacing d, A_cell = (sqrt(3)/2) d**2, and d is measured as the median
    nearest-neighbour distance -- which a few missing fibres do not move, so
    the plateau describes a COMPLETE lattice and a hole shows up as a drop.

    For LVM at FWHM 35", r_cap = 3 sigma: 2 pi (14.86)**2 (1 - e**-4.5) /
    1185.6 = 1.158. The sum also carries a ~4% honeycomb ripple about this
    value, which cancels in the row-normalized cube.

    Unlike the coverage of a column-normalized operator, this depends on
    neither the pixel size nor the number of pixels in the footprint, since
    it sums over fibres, not pixels.
    """
    if not np.isfinite(fiber_spacing_arcsec) or fiber_spacing_arcsec <= 0:
        return float("nan")
    a_cell = np.sqrt(3.0) / 2.0 * fiber_spacing_arcsec ** 2
    return kernel_integral(fwhm_arcsec, r_sigma_mult, kernel_mode) / a_cell


def spatial_mask_bits(coverage_norm, inside, min_cov: float = DEFAULT_MIN_COV) -> np.ndarray:
    """
    The plane-independent MASK bits, (ny, nx) uint8: NOCOV and LOWCOV.

    Kept separate from the per-plane BADFRAC bit so nothing stores L copies
    of something that does not change with wavelength.
    """
    cn = np.asarray(coverage_norm, float)
    m = np.zeros(cn.shape, np.uint8)
    nocov = ~np.asarray(inside, bool) | ~np.isfinite(cn) | (cn <= 0)
    m[nocov] |= MASK_NOCOV
    m[~nocov & (cn < min_cov)] |= MASK_LOWCOV
    return m


def project(
    g: Dict[str, Any],
    min_cov: float = DEFAULT_MIN_COV,
    dtype=np.float32,
    chunk_mb: float = 256.0,
    keep_beta: bool = False,
    verbose: bool = False,
):
    """
    Apply the operator from prepare_grid to every plane: surface brightness,
    its inverse variance, and the MASK, written straight into preallocated
    outputs. See the module docstring for the bad-value algebra and the rule
    behind the MASK.

    Memory: the three outputs are allocated once in `dtype`, and planes are
    processed in chunks so the transients stay near 3 x `chunk_mb`. Each
    chunk is written through a flat (L, P) view of the contiguous output, so
    the transpose back to (L, ny, nx) never copies a whole cube.

    Returns
    -------
    cube, ivar : (L, ny, nx) `dtype`. IVAR is 0 wherever MASK != 0.
    mask       : (L, ny, nx) uint8, constants.MASK_BITS.
    beta       : (L, ny, nx) float, only with keep_beta=True (a map's few
                 planes); otherwise None. For a cube it would be a third
                 full-size array.
    """
    B, flux, ivar, bad = g["A"], g["flux"], g["ivar"], g["bad"]
    ny, nx, norm = g["ny"], g["nx"], g["norm"]
    K, L = flux.shape
    P = ny * nx
    dtype = np.dtype(dtype)

    Bw = B.astype(dtype).tocsr()
    B2 = Bw.multiply(Bw).tocsr()
    rowsum = np.asarray(Bw.sum(axis=1), float).ravel()
    inv_rowsum = np.divide(1.0, rowsum, out=np.zeros_like(rowsum),
                           where=rowsum > 0).astype(dtype).reshape(P, 1)

    cn = np.asarray(g["coverage_norm"], float).reshape(P, 1)
    spatial = spatial_mask_bits(g["coverage_norm"], g["inside"], min_cov).reshape(P, 1)
    # measured = cn * (1 - beta) >= min_cov  <=>  (1 - beta) >= min_cov / cn,
    # so the per-plane test needs one (P, 1) threshold and no (P, c) float64.
    # Spatially flagged pixels are already out, so their threshold is moot.
    with np.errstate(divide="ignore"):
        good_thr = np.where(spatial == 0, min_cov / np.where(cn > 0, cn, 1.0),
                            0.0).astype(dtype)

    cube = np.empty((L, ny, nx), dtype)
    ivc = np.empty((L, ny, nx), dtype)
    mask = np.empty((L, ny, nx), np.uint8)
    beta_out = np.zeros((L, ny, nx), float) if keep_beta else None
    cube_f, ivc_f, mask_f = (a.reshape(L, P) for a in (cube, ivc, mask))
    beta_f = beta_out.reshape(L, P) if keep_beta else None

    chunk = int(max(1, min(L, (chunk_mb * 1e6) // (P * dtype.itemsize))))
    if verbose:
        print(f"[project] {L} planes in {int(np.ceil(L / chunk))} chunk(s) of "
              f"{chunk}, {dtype.name}, norm={norm}: output "
              f"{(2 * dtype.itemsize + 1) * L * P / 1e9:.2f} GB, transient "
              f"~{3 * chunk * P * dtype.itemsize / 1e9:.2f} GB")

    big = np.finfo(dtype).max
    for i0 in range(0, L, chunk):
        sl = slice(i0, min(i0 + chunk, L))
        num = Bw @ flux[:, sl].astype(dtype, copy=False)          # (P, c)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            iv = ivar[:, sl].astype(dtype, copy=False)
            var_in = np.divide(1.0, iv, out=np.zeros_like(iv), where=iv > 0)
        np.clip(var_in, None, big, out=var_in)
        var = B2 @ var_in                                         # (P, c)
        m = np.repeat(spatial, num.shape[1], axis=1)              # (P, c) uint8

        b = bad[:, sl]
        if b.any():
            good = Bw @ b.astype(dtype)                           # weight from bad values
            good *= inv_rowsum                                    # -> beta
            if keep_beta:
                beta_f[sl] = good.T
            np.subtract(1.0, good, out=good)                      # -> 1 - beta
            if norm == "row":
                # Re-normalize the mean over the good fibres only; divide the
                # variance twice rather than by good**2 to avoid a temporary.
                ok = good > 0
                np.divide(num, good, out=num, where=ok)
                np.divide(var, good, out=var, where=ok)
                np.divide(var, good, out=var, where=ok)
                num[~ok] = 0.0
                var[~ok] = 0.0
                del ok
            # One rule for usable: measured coverage >= min_cov.
            m[good < good_thr] |= MASK_BADFRAC
            del good
        m[m != 0] |= MASK_DONOTUSE

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            np.reciprocal(var, out=var)                           # 1/0 -> inf
        var[~np.isfinite(var) | (m != 0)] = 0.0

        cube_f[sl] = num.T
        ivc_f[sl] = var.T
        mask_f[sl] = m.T
        del num, var, m

    return cube, ivc, mask, beta_out


def mask_header_cards(min_cov: float):
    """Header cards that make a MASK extension readable without the code."""
    cards = [("MASKBITS", "NOCOV,LOWCOV,BADFRAC,DONOTUSE", "bit 0,1,2,3")]
    for i, name in enumerate(("NOCOV", "LOWCOV", "BADFRAC", "DONOTUSE")):
        cards.append((f"MASKB{i}", name, f"value {1 << i}"))
    cards.append(("MINCOV", float(min_cov),
                  "usable if COVERAGE/COVPLATE*(1-beta) >= this"))
    return cards


__all__ = ["prepare_grid", "project", "coverage_plateau", "spatial_mask_bits",
           "mask_header_cards"]
