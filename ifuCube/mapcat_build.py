#!/usr/bin/env python

"""
mapcat_build.py
---------------
Emission-line maps, kinematic maps and a per-fibre catalogue from a FiberSet
(normally a DAP file read with io_lvm.read_dap_multi).

    res = build_map(fibers)                       # flux maps, surface brightness
    kin = build_kinematic_map(res, quantity="vel")
    save_map_to_fits(res, "maps/helix.fits")

Units
-----
Flux maps are SURFACE BRIGHTNESS, built that way directly by the operator in
projection.prepare_grid, so the in-memory result, the file and read_map all
hold the same numbers -- nothing is converted anywhere. Under the default
row normalization a pixel is the weighted mean of fibre surface brightnesses
F_k / A_ap, i.e. the sky surface brightness; see kernels.py. Kinematic maps
are intensive (km/s, or Angstrom for DAP disp_*) and are written as they are.

Line ratios need nothing: both lines go through the same operator and the
same per-plane renormalization only where the two planes share bad values,
so units cancel.
"""

from __future__ import annotations
from typing import Optional, Dict, Any, Sequence

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .io_readers import FiberSet
from .projection import prepare_grid, project
from .constants import (DEFAULT_PIXEL_ARCSEC, DEFAULT_FWHM_ARCSEC,
                        DEFAULT_FIBER_RADIUS_ARCSEC, DEFAULT_NORM,
                        DEFAULT_MIN_COV)
from . import _fitsio


def build_map(
    fibers: FiberSet,
    pixel_size_arcsec: float = DEFAULT_PIXEL_ARCSEC,
    fwhm_arcsec: float = DEFAULT_FWHM_ARCSEC,
    fiber_radius_arcsec: float = DEFAULT_FIBER_RADIUS_ARCSEC,
    norm: str = DEFAULT_NORM,
    min_cov: float = DEFAULT_MIN_COV,
    r_sigma_mult: float = 3.0,
    kernel_mode: str = "gauss",
    wcs_strategy: str = "fit",
    max_dropped_frac: float = 0.02,
) -> Dict[str, Any]:
    """
    Build surface-brightness emission-line maps from a FiberSet.

    Same parameters as cube_build.build_cube (pixel 9", FWHM 35", fibre
    radius 17.65", norm="row", min_cov=0.5 by default); see there. Maps are
    computed in float64, since there are a handful of planes rather than
    ~12,000.

    Returns
    -------
    dict with
        "map", "ivar" : (N_lines, ny, nx), or (ny, nx) for one line. Surface
                        brightness and inverse variance; IVAR = 0 wherever
                        MASK != 0
        "mask"        : same shape, uint8, constants.MASK_BITS
        "beta"        : same shape, fraction of each pixel's weight that came
                        from bad values on that plane (a failed line fit)
        "coverage", "coverage_norm", "cov_plateau", "neff" : (ny, nx)
        "A"           : (P, K) the operator
        "norm", "min_cov", "bunit", "pixel_area", "aperture_area"
        "xg", "yg", "inside", "wcs2d", "wave", "line_names",
        "pixel_size_arcsec", "flux_in"
        "fibercat", "fibermask", "mask_info", "kinematics_source"
    """
    g = prepare_grid(fibers, pixel_size_arcsec=pixel_size_arcsec,
                     fwhm_arcsec=fwhm_arcsec,
                     fiber_radius_arcsec=fiber_radius_arcsec,
                     r_sigma_mult=r_sigma_mult, kernel_mode=kernel_mode,
                     norm=norm, wcs_strategy=wcs_strategy,
                     max_dropped_frac=max_dropped_frac, dtype=float)
    emap, eivar, mask, beta = project(g, min_cov=min_cov, dtype=np.float64,
                                      keep_beta=True)
    if emap.shape[0] == 1:                    # one line -> (ny, nx)
        emap, eivar, mask, beta = emap[0], eivar[0], mask[0], beta[0]

    return dict(
        map=emap, ivar=eivar, mask=mask, beta=beta,
        coverage=g["coverage"], coverage_norm=g["coverage_norm"],
        cov_plateau=g["cov_plateau"], neff=g["neff"],
        A=g["A"], norm=g["norm"], min_cov=float(min_cov),
        bunit=f"{fibers.meta.get('bunit', 'flux')}/arcsec**2",
        pixel_area=g["pixel_area"], aperture_area=g["aperture_area"],
        xg=g["xg"], yg=g["yg"], inside=g["inside"], wcs2d=g["wcs2d"],
        wave=g["wave"], line_names=fibers.meta.get("line_names"),
        pixel_size_arcsec=float(pixel_size_arcsec), flux_in=g["flux"],
        fibercat=fibers.meta.get("fibercat"),
        fibermask=fibers.meta.get("fibermask"),
        mask_info=fibers.meta.get("mask_info"),
        kinematics_source=fibers.meta.get("kinematics_source"),
    )


_KIN_ALIASES = {
    "vel":  ("vel", "velocity", "v", "vgas", "vel_gas"),
    "disp": ("disp", "sigma", "sig", "vdisp", "disp_gas"),
}


def _find_kin_column(cat, quantity: str, line: str, err_prefix: str = "e_"):
    """
    Locate the value and error columns for one quantity of one line.

    Why this is a search and not an f-string: DAP column spellings move
    between releases and between the maps/cube products ('vel_Halpha',
    'Halpha_vel', 'VEL_HA'), and an f-string that guesses wrong raises a
    KeyError three functions deep. This tries every ordering of every alias
    case-insensitively, then reports what it DID find so the message is
    actionable.

    Returns (value_column_name, error_column_name_or_None).
    """
    names = list(cat.keys())
    low = {n.lower(): n for n in names}
    stems = _KIN_ALIASES.get(quantity, (quantity,))
    ln = str(line)

    val = None
    for st in stems:
        for cand in (f"{st}_{ln}", f"{ln}_{st}", f"{st}{ln}", f"{ln}{st}"):
            if cand.lower() in low:
                val = low[cand.lower()]
                break
        if val:
            break
    if val is None:
        near = [n for n in names if ln.lower() in n.lower()]
        raise KeyError(
            f"no {quantity!r} column for line {line!r}. Tried stems "
            f"{stems} in both orders. Columns mentioning {line!r}: "
            f"{near or 'none'}")

    # The error column: same spelling, with the error marker bolted on in
    # whichever of the two usual places.
    err = None
    for cand in (f"{err_prefix}{val}", f"{val}_err", f"{val}_error",
                 f"{val}_e", f"e{val}"):
        if cand.lower() in low:
            err = low[cand.lower()]
            break
    return val, err


def build_kinematic_map(
    result: Dict[str, Any],
    quantity: str = "vel",
    lines: Optional[Sequence[str]] = None,
    weighting: str = "ivar",
    min_weight_frac: float = 0.05,
    err_prefix: str = "e_",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Build a kinematic map by reusing an existing build_map() result.

    THE SAME KIND OF AVERAGE AS build_map, WITH PER-FIBRE WEIGHTS
    ============================================================
    Velocity is intensive -- it does not add up -- so it must be averaged,
    never deposited. Under the default row normalization build_map already
    averages: a flux pixel is a weighted mean of fibre surface brightnesses.
    A velocity pixel is the same mean with an extra per-fibre weight w_k:

        W_p      = sum_k A[p,k] * w_k                       (the normaliser)
        v_p      = (1/W_p) * sum_k A[p,k] * w_k * v_k
        Var(v_p) = (1/W_p**2) * sum_k (A[p,k] * w_k)**2 * Var(v_k)

    Scaling a row of A cancels between numerator and normaliser, so this is
    the same average whichever normalization built A. The weights enter the
    variance SQUARED. Reusing result["A"] puts the velocity map on exactly
    the grid and WCS of the flux map.

    MASKED FIBERS ARE ZEROED IN THE WEIGHTS, NOT IN THE VALUES
    ==========================================================
    0 km/s is a valid velocity, so a dead fibre scrubbed to zero would drag
    its whole kernel toward zero. Instead a fibre with a non-finite value, a
    non-finite error, or a zero/negative error gets w_k = 0, which removes it
    from both the numerator and the normaliser -- the pixel is then the
    average of its surviving neighbours. (build_map does the same for flux,
    plane by plane; see projection.py.)

    Parameters
    ----------
    result : dict
        Output of build_map(). Must still carry "A", "fibercat", "inside".
    quantity : {"vel", "disp"} or any column stem present in the catalog
        Aliases are resolved case-insensitively and in either word order.
    lines : sequence of str, optional
        Which lines to build. Default: every line in result["line_names"]
        that has a column for this quantity.
    weighting : {"ivar", "equal"}
        "ivar": w_k = 1/sigma_k**2 from the error column -- the minimum
        variance choice, and the one that automatically down-weights the
        faint-line fits that dominate DAP kinematic scatter. "equal": w_k = 1
        for every usable fiber, which is what you want if you suspect the
        reported errors are wrong.
    min_weight_frac : float
        Pixels whose normaliser W_p falls below this fraction of the
        footprint median are set NaN. These are the edge pixels fed by a
        single far-off fiber, where the "average" is one noisy number
        stretched over many pixels. 0.05 is loose; raise it to 0.2 for a
        figure.
    err_prefix : str
        Prefix marking the error column ("e_vel_Halpha").

    Returns
    -------
    dict with
        "map"        : (n_lines, ny, nx) weighted-average maps, NaN where
                       unsampled. Units are the catalog's units -- km/s for
                       vel; for DAP `disp_*` this is ANGSTROM, not km/s.
        "ivar"       : matching inverse variance, 0 where map is NaN
        "err"        : 1/sqrt(ivar), for convenience
        "weight_sum" : (n_lines, ny, nx) the normaliser W_p
        "neff_kin"   : (n_lines, ny, nx) Kish effective fiber count,
                       (sum w)**2 / sum w**2, using the SAME weights as the
                       average -- so this is the honest independent-sample
                       count for these maps, not result["neff"]
        "lines"      : list of line names actually built
        "quantity", "weighting" : echoed
        plus "xg", "yg", "inside", "wcs2d", "pixel_size_arcsec" copied from
        `result`, so this dict can go straight to save_map_to_fits().
    """
    A = result.get("A")
    if A is None:
        raise ValueError("result has no 'A'; pass the dict build_map returned")

    # A is sparse (build_projection_A returns csr_matrix) and must STAY
    # sparse: at 2" pixels a dense (P, K) would be hundreds of GB, and
    # np.asarray() on it silently produces a 0-d object array that only
    # fails later with an unreadable message. Everything below is written
    # against a tiny shim so the same arithmetic runs either way.
    import scipy.sparse as _sp
    _issparse = _sp.issparse(A)
    if not _issparse:
        A = np.asarray(A, float)

    cat = result.get("fibercat")
    if not cat:
        raise ValueError(
            "result has no 'fibercat'. Kinematics live in the per-fiber "
            "catalog, so read the DAP with a reader that builds one "
            "(read_dap_multi(..., ) populates meta['fibercat']).")

    inside = np.asarray(result["inside"], bool)
    ny, nx = inside.shape
    P, K = A.shape
    if P != ny * nx:
        raise ValueError(f"A has {P} rows but the grid has {ny*nx} pixels; "
                         "this A was built for a different grid")

    # Which lines to do. Default to every line that actually HAS a column,
    # silently skipping the rest -- a DAP file commonly fits kinematics for
    # the bright lines only, and failing the whole call because [OI]6300 has
    # no velocity would be unhelpful.
    if lines is None:
        avail = result.get("line_names") or []
        lines = []
        for ln in avail:
            try:
                _find_kin_column(cat, quantity, ln, err_prefix)
                lines.append(ln)
            except KeyError:
                pass
        if not lines:
            raise KeyError(
                f"no line in {list(avail)} has a {quantity!r} column. "
                f"Catalog columns: {sorted(cat.keys())[:30]}")
    lines = [str(l) for l in lines]

    out = np.full((len(lines), ny, nx), np.nan)
    oiv = np.zeros((len(lines), ny, nx))
    wsum = np.zeros((len(lines), ny, nx))
    nkin = np.zeros((len(lines), ny, nx))

    flat_inside = inside.ravel()

    for i, ln in enumerate(lines):
        vcol, ecol = _find_kin_column(cat, quantity, ln, err_prefix)
        v = np.asarray(cat[vcol], float).ravel()
        if v.size != K:
            raise ValueError(
                f"column {vcol!r} has {v.size} rows but A has {K} fibers. "
                "The catalog must be the fibers that built this map, in the "
                "same order -- did the map come from a different read?")

        if ecol is not None:
            e = np.asarray(cat[ecol], float).ravel()
        else:
            e = np.full(K, np.nan)

        # Usable fibers. Note the error test is part of the usability test:
        # a velocity with no error is not a measurement we can weight.
        good = np.isfinite(v)
        if weighting == "ivar":
            good &= np.isfinite(e) & (e > 0)
            w = np.where(good, 1.0 / np.maximum(e, 1e-30) ** 2, 0.0)
        elif weighting == "equal":
            w = good.astype(float)
        else:
            raise ValueError(f"weighting must be 'ivar' or 'equal', got {weighting!r}")

        # Zero the WEIGHT, and zero the value only where its weight is
        # already zero -- so a NaN can never enter the matrix product.
        vz = np.where(good, v, 0.0)
        var = np.where(good & np.isfinite(e) & (e > 0), e ** 2, 0.0)

        # Aw[p,k] = A[p,k] * w_k, and Aw2 is that squared ELEMENTWISE (not a
        # matrix square). For sparse A, .multiply() is elementwise and keeps
        # the sparsity pattern; `A * w` would be a matrix product.
        if _issparse:
            Aw = A.multiply(w[None, :]).tocsr()
            Aw2 = Aw.multiply(Aw)
            W = np.asarray(Aw.sum(axis=1)).ravel()
            s2 = np.asarray(Aw2.sum(axis=1)).ravel()
        else:
            Aw = A * w[None, :]
            Aw2 = Aw ** 2
            W = Aw.sum(axis=1)
            s2 = Aw2.sum(axis=1)

        num = Aw @ vz                       # (P,)

        with np.errstate(divide="ignore", invalid="ignore"):
            vmap = num / W
            # Var = (1/W^2) * sum_k (A[p,k] w_k)^2 Var(v_k)
            vvar = (Aw2 @ var) / W ** 2
            # Kish N_eff on the SAME weights that formed the average
            neff_k = np.where(s2 > 0, W ** 2 / s2, 0.0)

        # Drop pixels whose normaliser is a small fraction of the typical
        # interior value: one distant fiber smeared over many pixels.
        Win = W[flat_inside]
        med = np.nanmedian(Win[Win > 0]) if np.any(Win > 0) else 0.0
        bad = (~np.isfinite(vmap)) | (W <= min_weight_frac * med) | (~flat_inside)

        vmap = np.where(bad, np.nan, vmap)
        ivm = np.where(bad | ~np.isfinite(vvar) | (vvar <= 0), 0.0, 1.0 / vvar)

        out[i] = vmap.reshape(ny, nx)
        oiv[i] = ivm.reshape(ny, nx)
        wsum[i] = W.reshape(ny, nx)
        nkin[i] = np.where(bad, 0.0, neff_k).reshape(ny, nx)

        if verbose:
            fin = np.isfinite(out[i]) & inside
            print(f"[kin] {ln:10s} {quantity}: col={vcol!r} err={ecol!r} "
                  f"{int(good.sum())}/{K} fibers usable, "
                  f"{int(fin.sum())}/{int(inside.sum())} pixels filled, "
                  f"median={np.nanmedian(out[i][fin]):+.2f} "
                  f"median err={np.nanmedian(1/np.sqrt(oiv[i][fin])):.2f} "
                  f"median Neff={np.nanmedian(nkin[i][fin]):.2f}")

    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.where(oiv > 0, 1.0 / np.sqrt(oiv), np.nan)

    return dict(
        map=out, ivar=oiv, err=err, weight_sum=wsum, neff_kin=nkin,
        lines=lines, quantity=quantity, weighting=weighting,
        # Copied through so this dict is accepted by save_map_to_fits().
        neff=result.get("neff"), coverage=result.get("coverage"),
        coverage_norm=result.get("coverage_norm"),
        cov_plateau=result.get("cov_plateau"),
        xg=result.get("xg"), yg=result.get("yg"), inside=inside,
        wcs2d=result.get("wcs2d"), line_names=lines,
        wave=np.asarray(result.get("wave", np.arange(len(lines))), float)[:len(lines)]
             if np.size(result.get("wave", [])) >= len(lines)
             else np.arange(len(lines), dtype=float),
        pixel_size_arcsec=result.get("pixel_size_arcsec"),
        fibercat=None, fibermask=None, mask_info=result.get("mask_info"),
        kinematics_source=result.get("kinematics_source"),
        norm=result.get("norm"), pixel_area=result.get("pixel_area"),
        aperture_area=result.get("aperture_area"), min_cov=result.get("min_cov"),
    )


def save_map_to_fits(
    result: Dict[str, Any],
    path: str,
    extra_header: Optional[Dict[str, Any]] = None,
    overwrite: bool = True,
) -> None:
    """
    Write a build_map or build_kinematic_map result to FITS, as it is.

    Layout
    ------
        PRIMARY
        FLUX      (N_lines, ny, nx) or (ny, nx), 2D WCS on the last two axes
        IVAR      same shape; 0 wherever MASK != 0
        NEFF      (ny, nx)
        LINES     table: LINE_NAME, WAVE
        COVERAGE  (ny, nx) raw kernel weight; divide by COVPLATE
        MASK      same shape as FLUX, uint8 bit flags (flux maps only)
        FIBERMASK, FIBERCAT  tables, when the reader supplied them

    A kinematic result (it carries a "quantity" key) is written with BUNIT
    km/s (vel) or Angstrom (disp) and KINEMAT = T.
    """
    M = np.asarray(result["map"], float)
    IV = np.asarray(result["ivar"], float)
    if M.shape != IV.shape:
        raise ValueError("map and ivar must have the same shape")
    if M.ndim == 2:
        M, IV = M[None], IV[None]
    n_lines = M.shape[0]
    wcs2d: Optional[WCS] = result.get("wcs2d")

    primary = fits.PrimaryHDU()
    for k, v in (extra_header or {}).items():
        primary.header[k] = v

    map_hdr = wcs2d.to_header(relax=True) if wcs2d is not None else fits.Header()
    quantity = result.get("quantity")
    if quantity is not None:
        unit = {"vel": "km/s", "disp": "Angstrom"}.get(str(quantity), str(quantity))
        _fitsio.apply_cards(map_hdr, [
            ("BUNIT", unit, f"weighted-average {quantity}; intensive"),
            ("KINEMAT", True, "from build_kinematic_map"),
            ("NORM", str(result.get("norm") or "row"), "operator the average reused")])
        if result.get("kinematics_source"):
            map_hdr["KINSRC"] = (str(result["kinematics_source"])[:8],
                                 "DAP estimator: pek/pe parametric, np moments")
        map_hdr.add_comment(f"A {quantity} map: a weighted average over fibres. Do "
                            "not sum pixels. NEFF is the Kish count on the same weights.")
        ivar_unit = f"1/({unit})**2"
    else:
        _fitsio.apply_cards(map_hdr, _fitsio.operator_cards(result),
                            _fitsio.OPERATOR_COMMENTS)
        ivar_unit = f"1/({result.get('bunit', 'flux/arcsec**2')})**2"
    _fitsio.add_provenance(map_hdr, result)
    ivar_hdr = map_hdr.copy()
    ivar_hdr["BUNIT"] = (ivar_unit, "inverse variance of FLUX")
    aux_hdr = wcs2d.to_header(relax=True) if wcs2d is not None else fits.Header()

    names = result.get("line_names") or [f"LINE{i}" for i in range(n_lines)]
    wave = np.asarray(result["wave"], float)
    if wave.size != n_lines:
        raise ValueError(f"wave.size ({wave.size}) != n_lines ({n_lines})")
    lines_hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name="LINE_NAME", format="32A", array=np.asarray(names, "U32")),
         fits.Column(name="WAVE", format="E", unit="Angstrom", array=wave.astype("f4"))],
        name="LINES")

    hdus = [primary,
            fits.ImageHDU(M.astype("f4"), header=map_hdr, name="FLUX"),
            fits.ImageHDU(IV.astype("f4"), header=ivar_hdr, name="IVAR"),
            fits.ImageHDU(np.asarray(result["neff"], "f4"), header=aux_hdr, name="NEFF"),
            lines_hdu]
    if result.get("coverage") is not None:
        hdus.append(fits.ImageHDU(np.asarray(result["coverage"], "f4"),
                                  header=aux_hdr, name="COVERAGE"))
    mask = result.get("mask")
    if mask is not None:
        mk = np.asarray(mask, np.uint8)
        mk = mk[None] if mk.ndim == 2 else mk
        if mk.shape != M.shape:
            raise ValueError(f"mask shape {mk.shape} != map shape {M.shape}")
        hdus.append(_fitsio.mask_hdu(mk, aux_hdr, result.get("min_cov", DEFAULT_MIN_COV)))
    hdus.extend(_fitsio.fiber_tables(result))

    _fitsio.make_parent(path)
    fits.HDUList(hdus).writeto(path, overwrite=overwrite)



def _plane_index(name: str, names) -> int:
    """
    Plane number of a line, by name, case-insensitively.

    Exists so nobody has to write names.index(...) and get a bare ValueError
    when the spelling is off; this says what IS in the file.
    """
    want = str(name).strip()
    if want in names:
        return names.index(want)
    low = [n.lower() for n in names]
    if want.lower() in low:
        return low.index(want.lower())
    raise KeyError(f"line {name!r} is not in this map. Available: {names}")



def read_map(path: str, hdu: str = "FLUX") -> Dict[str, Any]:
    """
    Read a map written by save_map_to_fits.

    Returns
    -------
    dict with
        "data", "ivar" : (N_lines, ny, nx), or (ny, nx) for one line
        "mask", "mask_header" : uint8 bit flags and their header, or None
        "coverage"     : (ny, nx) raw kernel weight, or None
        "wcs", "bunit", "header", "fibercat", "line_names", "wave"
        "index"        : callable, m["index"]("Halpha") -> plane number

    A map written before surface brightness became the stored unit is
    converted on the way in, with a warning. Kinematic maps come back as
    stored.
    """
    from astropy.table import Table

    with fits.open(path) as hdul:
        hdr = hdul[hdu].header.copy()
        data = np.asarray(hdul[hdu].data, float)
        ivar = np.asarray(hdul["IVAR"].data, float) if "IVAR" in hdul else None
        cat = Table.read(hdul["FIBERCAT"]) if "FIBERCAT" in hdul else None
        mask = np.asarray(hdul["MASK"].data, np.uint8) if "MASK" in hdul else None
        mask_hdr = hdul["MASK"].header.copy() if "MASK" in hdul else None
        cov = np.asarray(hdul["COVERAGE"].data, float) if "COVERAGE" in hdul else None
        names, waves = [], []
        if "LINES" in hdul:
            names = [str(s).strip() for s in hdul["LINES"].data["LINE_NAME"]]
            waves = np.asarray(hdul["LINES"].data["WAVE"], float)
    wcs2d = WCS(hdr).celestial
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
        ivar = ivar[0] if ivar is not None else None
        mask = mask[0] if mask is not None else None

    if not bool(hdr.get("KINEMAT", False)):
        f = _fitsio.legacy_sb_factor(hdr)
        if f is not None:
            data = data * f
            ivar = ivar / f**2 if ivar is not None else None
            hdr["BUNIT"] = "flux/arcsec**2"

    return dict(data=data, ivar=ivar, mask=mask, mask_header=mask_hdr,
                coverage=cov, wcs=wcs2d,
                bunit=str(hdr.get("BUNIT", "")).strip(), header=hdr,
                fibercat=cat, line_names=names, wave=np.asarray(waves, float),
                index=lambda name, _n=names: _plane_index(name, _n))


# ---------------------------------------------------------------------------
# Command line
#
#   python -m ifuCube.mapcat_build --dap dap-rsp108-sn20-00004297.dap.fits \
#       --output mapcats/helix.fits --kinematics vel disp --check
#
# Kinematic maps go to sibling files (mapcats/helix_vel.fits, ...) and reuse
# the flux map's operator, so they share its grid and WCS exactly.
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    import argparse
    from pathlib import Path
    from ._cli import add_grid_args, add_common_args, grid_kwargs

    ap = argparse.ArgumentParser(
        prog="python -m ifuCube.mapcat_build",
        description="Build surface-brightness emission-line maps, and "
                    "optionally kinematic maps, from an LVM DAP file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--dap", required=True, metavar="FITS", help="input DAP file")
    ap.add_argument("--output", "-o", required=True, metavar="FITS",
                    help="output map path; parent directories are created")

    g = ap.add_argument_group("line selection")
    g.add_argument("--lines", nargs="+", default=None, metavar="NAME",
                   help="emission lines to map (default: every line the reader "
                        "finds). Order sets the plane order; read_map() gives "
                        "index('Halpha') so nothing has to count planes")
    g.add_argument("--extra-cols", nargs="+", default=None, metavar="COL",
                   help="additional DAP columns for FIBERCAT; names or "
                        "wildcards such as 'vel_*'")
    g.add_argument("--no-kinematics", action="store_true",
                   help="do not read per-line velocity and dispersion columns "
                        "into FIBERCAT")
    g.add_argument("--slitmap", default=None, metavar="FITS",
                   help="file supplying the fibre mask; defaults to the DAP "
                        "file itself, whose PT extension carries one")

    add_grid_args(ap)

    g = ap.add_argument_group("kinematic maps")
    g.add_argument("--kinematics", nargs="+", default=None,
                   choices=["vel", "disp"], metavar="QTY",
                   help="also build weighted-average maps of these, written to "
                        "<output>_<qty>.fits")
    g.add_argument("--kin-weighting", choices=["ivar", "equal"], default="ivar",
                   help="per-fibre weighting for the kinematic average")
    g.add_argument("--kin-min-weight-frac", type=float, default=0.05,
                   metavar="FRAC",
                   help="blank kinematic pixels whose weight sum falls below "
                        "this fraction of the footprint median")
    add_common_args(ap)
    args = ap.parse_args(argv)

    from .io_lvm import read_dap_multi
    verbose = not args.quiet
    overwrite = not args.no_overwrite

    fibers = read_dap_multi(args.dap, lines=args.lines, extra_cols=args.extra_cols,
                            kinematics=not args.no_kinematics,
                            slitmap_path=args.slitmap or args.dap, verbose=verbose)
    result = build_map(fibers, **grid_kwargs(args))
    if args.check:
        from .diagnostics import run_all_checks
        run_all_checks(result)
    save_map_to_fits(result, args.output, overwrite=overwrite)
    if verbose:
        print(f"[map] wrote {args.output}  lines={result.get('line_names')}  "
              f"({result['bunit']}, norm={result['norm']})")

    for qty in (args.kinematics or []):
        kin = build_kinematic_map(result, quantity=qty, weighting=args.kin_weighting,
                                  min_weight_frac=args.kin_min_weight_frac,
                                  verbose=verbose)
        out = Path(args.output)
        kin_path = out.with_name(f"{out.stem}_{qty}{out.suffix}")
        save_map_to_fits(kin, str(kin_path), overwrite=overwrite)
        if verbose:
            print(f"[kin] wrote {kin_path}  ({qty}, {args.kin_weighting}-weighted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
