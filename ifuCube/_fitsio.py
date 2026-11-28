#!/usr/bin/env python

"""
_fitsio.py
----------
FITS bookkeeping shared by the cube and map savers and readers, so the two
products always carry the same cards and are read back the same way.
"""

from __future__ import annotations
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from astropy.io import fits

from .constants import LVM_FILL_FACTOR
from .projection import mask_header_cards


def operator_cards(result: Dict[str, Any]) -> List[tuple]:
    """BUNIT and how the values were made: the cards every product carries."""
    norm = result.get("norm", "row")
    cards = [
        ("BUNIT", result.get("bunit", "flux/arcsec**2"), "surface brightness"),
        ("SBCONV", True, "values are surface brightness"),
        ("NORM", norm, "row: weighted mean; column: deposition"),
    ]
    if result.get("pixel_area") is not None:
        cards.append(("PIXAR_A2", float(result["pixel_area"]),
                      "pixel solid angle [arcsec**2]"))
    if result.get("aperture_area") is not None:
        cards.append(("APERAREA", float(result["aperture_area"]),
                      "fibre aperture area [arcsec**2]"))
    plateau = result.get("cov_plateau")
    if plateau is not None and np.isfinite(plateau):
        cards.append(("COVPLATE", float(plateau),
                      "interior COVERAGE; COVERAGE/COVPLATE ~ 1"))
    cards.append(("MINCOV", float(result.get("min_cov", 0.5)),
                  "voxels below this measured coverage have IVAR=0"))
    if norm == "column":
        cards.append(("APERFILL", round(float(LVM_FILL_FACTOR), 4),
                      "column norm: smooth emission reads APERFILL x sky"))
    return cards


OPERATOR_COMMENTS = (
    "FLUX is surface brightness. IVAR is 0 wherever MASK != 0, so any",
    "inverse-variance weighting skips flagged voxels automatically; the",
    "FLUX there is kept for display only. COVERAGE is the raw kernel weight",
    "from real fibres; COVERAGE/COVPLATE is ~1 in a fully sampled interior",
    "and drops at the edge and at fibres the reduction removed.",
)


def apply_cards(header: fits.Header, cards, comments=()) -> None:
    for k, v, c in cards:
        header[k] = (v, c)
    for line in comments:
        header.add_comment(line)


def mask_hdu(mask: np.ndarray, base_header: fits.Header, min_cov: float) -> fits.ImageHDU:
    hdr = base_header.copy()
    for key in ("BUNIT", "SBCONV", "NORM", "APERFILL", "APERAREA", "COVPLATE"):
        hdr.remove(key, ignore_missing=True, remove_all=True)
    hdr.remove("COMMENT", ignore_missing=True, remove_all=True)
    apply_cards(hdr, mask_header_cards(min_cov))
    hdr.add_comment("Bit flags per voxel; 0 = good. (MASK & 8) == 0 for usable. "
                    "IVAR is already 0 where MASK != 0.")
    return fits.ImageHDU(np.asarray(mask, np.uint8), header=hdr, name="MASK")


def add_provenance(header: fits.Header, result: Dict[str, Any]) -> None:
    """Which mask said which fibres were usable -- traceable without the input."""
    mi = result.get("mask_info") or {}
    if not mi:
        return
    for key, val, com in (
        ("MASKSRC", str(mi.get("source", "unknown"))[:60], "source of targettype/fibstatus"),
        ("MASKFSRC", str(mi.get("fibstatus_source", "unknown"))[:60], "source of fibstatus specifically"),
        ("MASKEXT", str(mi.get("extname") or "")[:60], "FITS extension the mask came from"),
        ("MASKTCOL", str(mi.get("targettype_col", ""))[:60], "targettype column used"),
        ("MASKSCOL", str(mi.get("fibstatus_col") or "")[:60], "health flag column used"),
        ("MASKKIND", str(mi.get("health_kind", ""))[:60], "fibstatus | quality | none"),
        ("NFIBTOT", int(mi.get("n_total", 0)), "fibers in input file"),
        ("NFIBUSED", int(mi.get("n_keep", 0)), "fibers used in FLUX"),
        ("NNOTSCI", int(mi.get("n_not_science", 0)), "rejected: not science"),
        ("NBADSTAT", int(mi.get("n_bad_status", 0)), "rejected: fibstatus"),
    ):
        header[key] = (val, com)


def fiber_tables(result: Dict[str, Any]) -> List[fits.BinTableHDU]:
    from astropy.table import Table
    hdus = []
    fm = result.get("fibermask")
    if fm is not None and len(fm):
        h = fits.table_to_hdu(Table(fm))
        h.name = "FIBERMASK"
        h.header.add_comment("Every fiber in the input file, kept or not. keep=F "
                             "fibers are absent from FLUX and FIBERCAT.")
        hdus.append(h)
    fc = result.get("fibercat")
    if fc is not None and len(fc):
        h = fits.table_to_hdu(Table(fc))
        h.name = "FIBERCAT"
        h.header.add_comment("One row per fiber used to build FLUX, in the order "
                             "of the columns of the operator A.")
        hdus.append(h)
    return hdus


def make_parent(path) -> None:
    """Create the output directory rather than failing after the work is done."""
    parent = Path(path).parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


def legacy_sb_factor(hdr) -> Optional[float]:
    """
    For files written before this package stored surface brightness: the
    factor that converts their FLUX to it (1 / PIXAR_A2), else None.

    Two generations of older file exist, and both are column-normalized, so
    on smooth emission they read APERFILL (~0.83) x the sky:
      - BUNIT 'flux/pixel', SBCONV absent or False: converted here;
      - SBCONV True but no NORM card: already surface brightness, returned
        unchanged, with a warning.
    Rebuild either for row-normalized values.
    """
    if bool(hdr.get("KINEMAT", False)):
        return None
    if bool(hdr.get("SBCONV", False)):
        if "NORM" not in hdr:
            warnings.warn("this file predates row normalization (no NORM card): it "
                          "is column-normalized, so smooth emission reads "
                          f"{LVM_FILL_FACTOR:.3f}x the sky. Rebuild it for "
                          "row-normalized values.", RuntimeWarning, stacklevel=3)
        return None
    if str(hdr.get("BUNIT", "")).strip() != "flux/pixel":
        return None
    area = hdr.get("PIXAR_A2")
    if not area:
        raise ValueError("legacy flux/pixel file without PIXAR_A2: cannot convert "
                         "it to surface brightness")
    warnings.warn("reading a legacy flux-per-pixel file (column-normalized); "
                  "converted to surface brightness, which on smooth emission "
                  f"reads {LVM_FILL_FACTOR:.3f}x the sky. Rebuild it for "
                  "row-normalized values.", RuntimeWarning, stacklevel=3)
    return 1.0 / float(area)
