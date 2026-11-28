#!/usr/bin/env python

"""
_cli.py
-------
Argument groups shared by the cube_build and mapcat_build command lines,
declared once so the two cannot drift apart. The defaults themselves live in
constants.py, where the Python API reads them too.

Internal: the leading underscore marks this as package plumbing, not API.
"""

from __future__ import annotations
from typing import Any, Dict

from .constants import (DEFAULT_PIXEL_ARCSEC, DEFAULT_FWHM_ARCSEC,
                        DEFAULT_FIBER_RADIUS_ARCSEC, DEFAULT_NORM,
                        DEFAULT_MIN_COV)


def add_grid_args(ap) -> None:
    """Grid, kernel and quality-cut parameters, forwarded to the builder."""
    g = ap.add_argument_group("grid and kernel")
    g.add_argument("--pixel", type=float, default=DEFAULT_PIXEL_ARCSEC,
                   metavar="ARCSEC",
                   help="output pixel size. Size goes as the SQUARE of this, "
                        "so 2\" is ~20x the bytes of 9\" for no extra "
                        "information at LVM's ~35\" resolution")
    g.add_argument("--fwhm", type=float, default=DEFAULT_FWHM_ARCSEC,
                   metavar="ARCSEC",
                   help="kernel FWHM. Set it from the FIBRE SPACING (~37\"), "
                        "not the pixel size")
    g.add_argument("--fiber-radius", type=float,
                   default=DEFAULT_FIBER_RADIUS_ARCSEC, metavar="ARCSEC",
                   help="fibre aperture radius: sets the aperture area and "
                        "the grid padding")
    g.add_argument("--norm", choices=["row", "column"], default=DEFAULT_NORM,
                   help="row: pixels are weighted averages of fibre surface "
                        "brightness (the sky SB). column: fibre flux is "
                        "deposited, conserving detected flux exactly, and "
                        "smooth emission reads ~0.83x the sky")
    g.add_argument("--min-cov", type=float, default=DEFAULT_MIN_COV,
                   metavar="FRAC",
                   help="flag voxels (MASK, IVAR=0) where less than this "
                        "fraction of normal sampling was actually measured")
    g.add_argument("--kernel", choices=["gauss", "tophat"], default="gauss",
                   help="kernel shape")
    g.add_argument("--r-sigma-mult", type=float, default=3.0, metavar="N",
                   help="kernel truncation radius in sigma")
    g.add_argument("--max-dropped-frac", type=float, default=0.02,
                   metavar="FRAC",
                   help="refuse to build if more than this fraction of fibres "
                        "reach no pixel")


def add_common_args(ap) -> None:
    """Flags every builder CLI has."""
    ap.add_argument("--check", action="store_true",
                    help="run diagnostics.run_all_checks on the result")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="suppress progress output")
    ap.add_argument("--no-overwrite", action="store_true",
                    help="fail instead of replacing an existing output file")


def grid_kwargs(args) -> Dict[str, Any]:
    """The subset of `args` that build_map and build_cube both accept."""
    return dict(
        pixel_size_arcsec=args.pixel,
        fwhm_arcsec=args.fwhm,
        fiber_radius_arcsec=args.fiber_radius,
        norm=args.norm,
        min_cov=args.min_cov,
        kernel_mode=args.kernel,
        r_sigma_mult=args.r_sigma_mult,
        max_dropped_frac=args.max_dropped_frac,
    )


__all__ = ["add_grid_args", "add_common_args", "grid_kwargs"]
