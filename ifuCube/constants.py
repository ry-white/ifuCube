#!/usr/bin/env python

"""
constants.py
------------
Instrument facts for the SDSS-V Local Volume Mapper science IFU.

This module exists so that nothing else has to own these numbers. It was
previously `LVM_FILL_FACTOR` defined in mapcat_build.py and imported by
cube_build.py inside a try/except with a hardcoded fallback -- which meant
two copies of the same constant that could silently disagree, and a cube
module that depended on the map module for no other reason.

Imports numpy and nothing else, so any module in the package can import it
without creating a cycle.

Reference: Drory et al. 2024, AJ 168, 198 (the LVM instrument paper).
"""

from __future__ import annotations

import numpy as np

# --- Science IFU geometry ---------------------------------------------------

#: Projected diameter of one science fiber on the sky.
LVM_FIBER_DIAMETER_ARCSEC = 35.3

#: Center-to-center spacing of the hexagonal fiber lattice.
LVM_FIBER_PITCH_ARCSEC = 37.0

#: Number of science fibers in the IFU (25 rings of a hex lattice, fed to
#: three spectrographs through three rhombic slit segments).
N_SCIENCE_FIBERS = 1801

#: Total fibers including the sky and standard-star fibers that flank each
#: slit block. A DAP table with this many rows has NOT been cut to science.
N_ALL_FIBERS = 1944


# --- Derived ----------------------------------------------------------------

def _fill_factor(diameter_arcsec: float, pitch_arcsec: float) -> float:
    """
    Fraction of the sky actually covered by fiber apertures.

    One fiber of diameter d has area pi*(d/2)**2. On a hexagonal lattice of
    pitch p, each fiber owns a hexagonal cell whose area is

        A_cell = (sqrt(3)/2) * p**2

    (a regular hexagon of center-to-center spacing p; equivalently
    (3*sqrt(3)/2) * s**2 for side s = p/sqrt(3)). The ratio is therefore

        f = pi * (d/2)**2 / ((sqrt(3)/2) * p**2)

    For the LVM numbers above this is 0.825477: about 17.5% of the sky
    between the fibers is never measured.

    Where it matters depends on the normalization (kernels.py):

    - norm="row" (the default) divides each fibre's flux by its APERTURE
      area, so a pixel is the sky surface brightness itself and this factor
      never enters. The gaps between apertures are interpolated, which is
      why the total flux of a row-normalized cube is the detected flux
      divided by this factor -- the estimated SKY flux over the footprint.
    - norm="column" spreads each fibre's flux over its whole CELL, so smooth
      emission reads this factor times the true sky surface brightness.
      Recorded as APERFILL in the header of such files.
    """
    aperture = np.pi * (diameter_arcsec / 2.0) ** 2
    cell = (np.sqrt(3.0) / 2.0) * pitch_arcsec ** 2
    return float(aperture / cell)


#: Aperture fill factor, 0.825477 for the nominal LVM geometry.
LVM_FILL_FACTOR = _fill_factor(LVM_FIBER_DIAMETER_ARCSEC,
                               LVM_FIBER_PITCH_ARCSEC)

#: Radius, for callers that want it instead of the diameter.
LVM_FIBER_RADIUS_ARCSEC = LVM_FIBER_DIAMETER_ARCSEC / 2.0


# --- Builder defaults -------------------------------------------------------
#
# One place, so the Python API and both command lines cannot drift apart.
# 9" pixels give ~4 per 35" FWHM, comfortably Nyquist; the FWHM is set from
# the FIBRE SPACING (37"), not the pixel size.

DEFAULT_PIXEL_ARCSEC = 9.0
DEFAULT_FWHM_ARCSEC = 35.0
DEFAULT_FIBER_RADIUS_ARCSEC = LVM_FIBER_RADIUS_ARCSEC
#: "row": each pixel is a weighted average of fibre surface brightnesses.
#: "column": each fibre's flux is deposited over pixels (the old default).
DEFAULT_NORM = "row"
#: A voxel is usable when at least this fraction of the normal interior
#: sampling was actually measured there (see projection.project).
DEFAULT_MIN_COV = 0.5

# --- Flux units ---------------------------------------------------------------
#
# LVM SFrames are in erg/s/cm**2/A per fibre, ~1e-17 to 1e-14. As a surface
# brightness that is ~1e-20 per arcsec**2 with an inverse variance ~1e40,
# past the float32 maximum of 3.4e38, so a float32 cube cannot hold it.
# read_lvm_sframe therefore rescales the fibre spectra once, on read (a
# (K, L) array, ~20x smaller than the cube), and every product carries the
# scaled unit in BUNIT -- the convention MaNGA uses.

LVM_FLUX_UNIT = 1e-17
LVM_FLUX_UNIT_STR = "1e-17 erg/s/cm2/Angstrom"


__all__ = [
    "LVM_FIBER_DIAMETER_ARCSEC",
    "LVM_FIBER_RADIUS_ARCSEC",
    "LVM_FIBER_PITCH_ARCSEC",
    "LVM_FILL_FACTOR",
    "N_SCIENCE_FIBERS",
    "N_ALL_FIBERS",
    "DEFAULT_PIXEL_ARCSEC",
    "DEFAULT_FWHM_ARCSEC",
    "DEFAULT_FIBER_RADIUS_ARCSEC",
    "DEFAULT_NORM",
    "DEFAULT_MIN_COV",
    "LVM_FLUX_UNIT",
    "LVM_FLUX_UNIT_STR",
]


# --- Output pixel quality bits (the MASK extension) --------------------------
#
# One integer per output pixel (per plane, for cubes and multi-line maps).
# Each flag is a power of two, so it owns one bit and any combination fits in
# a single uint8; test a flag with `mask & MASK_BADFRAC`. Bits, not a single
# good/bad boolean, so a later step can relax one cut and keep the others.

# Every flagged voxel also has IVAR = 0 on disk, so an inverse-variance
# weighted analysis ignores it without having to read the MASK. The FLUX
# value is kept, for display.

#: Outside the IFU footprint, or no fibre's kernel reaches the pixel.
MASK_NOCOV = 1
#: coverage_norm < MINCOV: too few fibres near this pixel at ALL planes --
#: the holes left by fibres the reduction dropped, and the ragged edge.
MASK_LOWCOV = 2
#: Enough fibres nearby, but on THIS plane so many of them were bad (a NaN or
#: zero-ivar value in an otherwise good fibre: a cosmic ray, a bad column, a
#: failed line fit) that the measured coverage, coverage_norm * (1 - beta),
#: fell below MINCOV. Per plane.
MASK_BADFRAC = 4
#: Any of the above. The one bit to test if you just want "skip it".
MASK_DONOTUSE = 8

MASK_BITS = {"NOCOV": MASK_NOCOV, "LOWCOV": MASK_LOWCOV,
             "BADFRAC": MASK_BADFRAC, "DONOTUSE": MASK_DONOTUSE}
