#!/usr/bin/env python

"""
cube_build.py
-------------
3D cubes from a FiberSet.

    from ifuCube.io_lvm import read_lvm_sframe
    from ifuCube.cube_build import build_cube, save_cube_to_fits, read_cube

    cube = build_cube(read_lvm_sframe("lvmSFrame-00004297.fits"))
    save_cube_to_fits(cube, "cubes/helix.fits")

Units
-----
The cube is SURFACE BRIGHTNESS from the start: the operator built in
projection.prepare_grid has units of 1/arcsec**2, so `cube = B @ F` needs no
conversion afterwards, and saving writes the arrays as they are -- no second
copy of the cube, no in-place option. Under the default row normalization
the values are the sky surface brightness itself (see kernels.py). BUNIT
carries the fibre flux unit; read_lvm_sframe rescales LVM spectra to
1e-17 erg/s/cm2/A so that the inverse variance fits in float32.

Memory
------
A cube is L x ny x nx values for FLUX and IVAR (float32) plus MASK (uint8),
so it is memory-bound long before it is compute-bound. At L = 12401 and 9"
pixels (176 x 203 for the full IFU) that is ~4 GB; the projection works in
wavelength chunks, so the transient on top of it stays near 3 x chunk_mb.
Pixel count goes as 1/pixel_size**2: a 2" cube holds ~20x more pixels than a
9" one and no more information, since the kernel FWHM is set by the ~37"
fibre spacing.
"""

from __future__ import annotations
from typing import Optional, Dict, Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .io_readers import FiberSet
from .geometry import make_wcs3d
from .projection import prepare_grid, project
from .constants import (DEFAULT_PIXEL_ARCSEC, DEFAULT_FWHM_ARCSEC,
                        DEFAULT_FIBER_RADIUS_ARCSEC, DEFAULT_NORM,
                        DEFAULT_MIN_COV)
from . import _fitsio


def build_cube(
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
    dtype=np.float32,
    chunk_mb: float = 256.0,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Build a surface-brightness cube from a FiberSet.

    Parameters
    ----------
    fibers : FiberSet
    pixel_size_arcsec : float
        Output pixel size (default 9").
    fwhm_arcsec : float
        Kernel FWHM (default 35"). Set it from the fibre SPACING, not the
        pixel size -- see kernels.py.
    fiber_radius_arcsec : float
        Fibre aperture radius (default 17.65" for LVM).
    norm : {"row", "column"}
        "row" (default): each pixel is a weighted average of fibre surface
        brightnesses -- the sky surface brightness. "column": fibre flux is
        deposited, so totals equal the detected flux exactly and smooth
        emission reads APERFILL x sky. See kernels.py.
    min_cov : float
        A voxel is usable when the fraction of normal sampling actually
        measured there, coverage_norm * (1 - beta), is at least this. Below
        it the voxel is flagged in MASK and its IVAR set to 0.
        See projection.py.
    r_sigma_mult, kernel_mode, wcs_strategy, max_dropped_frac
        Kernel truncation (sigma), shape, WCS fitting, and the guard against
        fibres that reach no pixel.
    dtype, chunk_mb
        Working/output precision and the per-chunk memory budget. Neither
        changes the result beyond float rounding.

    Returns
    -------
    dict with
        "cube", "ivar" : (L, ny, nx) surface brightness and its inverse
                         variance; IVAR = 0 wherever MASK != 0
        "mask"         : (L, ny, nx) uint8, constants.MASK_BITS
        "coverage", "coverage_norm", "cov_plateau", "neff" : (ny, nx)
        "A"            : (P, K) the operator; cube plane = A @ fibre flux
        "norm", "min_cov", "bunit", "pixel_area", "aperture_area"
        "xg", "yg", "inside", "wcs2d", "wcs3d", "wave", "pixel_size_arcsec"
        "flux_in"      : (K, L) scrubbed fibre flux, for diagnostics
        "fibercat", "fibermask", "mask_info" : provenance from the reader
    """
    g = prepare_grid(fibers, pixel_size_arcsec=pixel_size_arcsec,
                     fwhm_arcsec=fwhm_arcsec,
                     fiber_radius_arcsec=fiber_radius_arcsec,
                     r_sigma_mult=r_sigma_mult, kernel_mode=kernel_mode,
                     norm=norm, wcs_strategy=wcs_strategy,
                     max_dropped_frac=max_dropped_frac, dtype=dtype)

    cube, ivar, mask, _ = project(g, min_cov=min_cov, dtype=dtype,
                                  chunk_mb=chunk_mb, verbose=verbose)

    wcs2d: Optional[WCS] = g["wcs2d"]
    flux_unit = fibers.meta.get("bunit", "flux")
    return dict(
        cube=cube, ivar=ivar, mask=mask,
        coverage=g["coverage"], coverage_norm=g["coverage_norm"],
        cov_plateau=g["cov_plateau"], neff=g["neff"],
        A=g["A"], norm=g["norm"], min_cov=float(min_cov),
        bunit=f"{flux_unit}/arcsec**2",
        pixel_area=g["pixel_area"], aperture_area=g["aperture_area"],
        xg=g["xg"], yg=g["yg"], inside=g["inside"],
        wcs2d=wcs2d, wcs3d=make_wcs3d(wcs2d, g["wave"]) if wcs2d is not None else None,
        wave=g["wave"], pixel_size_arcsec=float(pixel_size_arcsec),
        flux_in=g["flux"],
        fibercat=fibers.meta.get("fibercat"),
        fibermask=fibers.meta.get("fibermask"),
        mask_info=fibers.meta.get("mask_info"),
    )


def save_cube_to_fits(
    result: Dict[str, Any],
    path: str,
    extra_header: Optional[Dict[str, Any]] = None,
    overwrite: bool = True,
) -> None:
    """
    Write a build_cube result to FITS, as it is -- nothing is converted.

    Layout
    ------
        PRIMARY
        FLUX      (L, ny, nx) float32 surface brightness, 3D WCS
        IVAR      (L, ny, nx) float32, 0 wherever MASK != 0
        NEFF      (ny, nx)
        WAVE      table, the exact wavelength grid
        COVERAGE  (ny, nx) raw kernel weight; divide by COVPLATE
        MASK      (L, ny, nx) uint8 bit flags
        FIBERMASK, FIBERCAT  tables, when the reader supplied them
    """
    cube, ivar = result["cube"], result["ivar"]
    if np.shape(cube) != np.shape(ivar):
        raise ValueError("cube and ivar must have the same shape")
    wcs3d: Optional[WCS] = result.get("wcs3d")
    wcs2d: Optional[WCS] = result.get("wcs2d")

    primary = fits.PrimaryHDU()
    for k, v in (extra_header or {}).items():
        primary.header[k] = v

    flux_hdr = wcs3d.to_header(relax=True) if wcs3d is not None else fits.Header()
    _fitsio.apply_cards(flux_hdr, _fitsio.operator_cards(result),
                        _fitsio.OPERATOR_COMMENTS)
    _fitsio.add_provenance(flux_hdr, result)
    ivar_hdr = flux_hdr.copy()
    ivar_hdr["BUNIT"] = (f"1/({result.get('bunit', 'flux/arcsec**2')})**2",
                         "inverse variance of FLUX")
    aux_hdr = wcs2d.to_header(relax=True) if wcs2d is not None else fits.Header()

    # astype(copy=False) is a no-op for the float32 arrays build_cube returns.
    hdus = [primary,
            fits.ImageHDU(np.asarray(cube).astype("f4", copy=False), header=flux_hdr, name="FLUX"),
            fits.ImageHDU(np.asarray(ivar).astype("f4", copy=False), header=ivar_hdr, name="IVAR"),
            fits.ImageHDU(np.asarray(result["neff"], "f4"), header=aux_hdr, name="NEFF"),
            fits.BinTableHDU.from_columns(
                [fits.Column(name="WAVE", format="E", unit="Angstrom",
                             array=np.asarray(result["wave"], "f4"))], name="WAVE")]
    if result.get("coverage") is not None:
        hdus.append(fits.ImageHDU(np.asarray(result["coverage"], "f4"),
                                  header=aux_hdr, name="COVERAGE"))
    if result.get("mask") is not None:
        if np.shape(result["mask"]) != np.shape(cube):
            raise ValueError("mask and cube must have the same shape")
        hdus.append(_fitsio.mask_hdu(result["mask"], flux_hdr,
                                     result.get("min_cov", DEFAULT_MIN_COV)))
    hdus.extend(_fitsio.fiber_tables(result))

    _fitsio.make_parent(path)
    fits.HDUList(hdus).writeto(path, overwrite=overwrite)


def read_cube(
    path: str,
    hdu: str = "FLUX",
    wave_range: Optional[tuple] = None,
    planes: Optional[slice] = None,
    with_ivar: bool = True,
) -> Dict[str, Any]:
    """
    Read a cube written by save_cube_to_fits.

    Parameters
    ----------
    wave_range : (lo, hi), optional
        Wavelengths in Angstrom. Only the matching planes are read off disk
        (memory-mapped slice), so an H-alpha window of a 4 GB cube costs a
        few MB.
    planes : slice, optional
        Plane indices, as an alternative to wave_range.
    with_ivar : bool
        Read IVAR too.

    Returns
    -------
    dict with data, ivar, mask, wave, wcs3d, wcs2d, bunit, header,
    plane_slice. A file written before surface brightness became the stored
    unit is converted on the way in, with a warning.
    """
    with fits.open(path, memmap=True) as hdul:
        if hdu not in hdul:
            raise ValueError(f"HDU {hdu!r} not found. Available: "
                             f"{[h.name for h in hdul]}")
        hdr = hdul[hdu].header.copy()
        wave_all = (np.asarray(hdul["WAVE"].data["WAVE"], float) if "WAVE" in hdul
                    else np.arange(hdul[hdu].shape[0], dtype=float))
        if wave_range is not None:
            lo, hi = float(wave_range[0]), float(wave_range[1])
            idx = np.nonzero((wave_all >= lo) & (wave_all <= hi))[0]
            if idx.size == 0:
                raise ValueError(f"no planes between {lo} and {hi} A; the cube "
                                 f"spans {wave_all.min():.1f} to {wave_all.max():.1f}")
            sl = slice(int(idx[0]), int(idx[-1]) + 1)
        else:
            sl = planes if planes is not None else slice(None)

        data = np.array(hdul[hdu].data[sl], dtype=np.float32)
        ivar = (np.array(hdul["IVAR"].data[sl], dtype=np.float32)
                if (with_ivar and "IVAR" in hdul) else None)
        mask = np.array(hdul["MASK"].data[sl], dtype=np.uint8) if "MASK" in hdul else None
        wcs3d = WCS(hdr)
        wcs2d = wcs3d.celestial if wcs3d.naxis >= 2 else None

    f = _fitsio.legacy_sb_factor(hdr)
    if f is not None:
        data *= np.float32(f)
        if ivar is not None:
            ivar /= np.float32(f) ** 2
        hdr["BUNIT"] = "flux/arcsec**2"

    return dict(data=data, ivar=ivar, mask=mask, wave=wave_all[sl], wcs3d=wcs3d,
                wcs2d=wcs2d, bunit=str(hdr.get("BUNIT", "")).strip(),
                header=hdr, plane_slice=sl)


# ---------------------------------------------------------------------------
# Command line
#
#   python -m ifuCube.cube_build --sframe lvmSFrame-00004297.fits -o cubes/helix.fits
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    import argparse
    from ._cli import add_grid_args, add_common_args, grid_kwargs

    ap = argparse.ArgumentParser(
        prog="python -m ifuCube.cube_build",
        description="Build a surface-brightness cube from an LVM sframe.",
        epilog="Size at L=12401 planes, full science IFU (FLUX+IVAR+MASK): "
               "15\" -> 1.4 GB, 9\" -> 4 GB, 6\" -> 9 GB, 2\" -> 80 GB.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--sframe", required=True, metavar="FITS",
                    help="input lvmSFrame row-stacked-spectra file")
    ap.add_argument("--output", "-o", required=True, metavar="FITS",
                    help="output cube path; parent directories are created")
    add_grid_args(ap)
    g = ap.add_argument_group("memory")
    g.add_argument("--chunk-mb", type=float, default=256.0, metavar="MB",
                   help="wavelength chunk budget per temporary; changes peak "
                        "memory only, never the result")
    add_common_args(ap)
    args = ap.parse_args(argv)

    from .io_lvm import read_lvm_sframe
    verbose = not args.quiet
    fibers = read_lvm_sframe(args.sframe, verbose=verbose)
    result = build_cube(fibers, chunk_mb=args.chunk_mb, verbose=verbose,
                        **grid_kwargs(args))
    if args.check:
        from .diagnostics import run_all_checks
        run_all_checks(result)
    save_cube_to_fits(result, args.output, overwrite=not args.no_overwrite)
    if verbose:
        nb = result["cube"].nbytes
        print(f"[cube] wrote {args.output}  shape={result['cube'].shape} "
              f"({nb / 1024 ** 3:.2f} GB per array, {result['bunit']}, "
              f"norm={result['norm']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
