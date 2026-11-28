#!/usr/bin/env python

"""
plotting.py
-----------
Quick-look figures for maps, cubes and fibre catalogs.

WHY THIS IS ITS OWN MODULE. matplotlib is an optional dependency of this
package -- healpix_build imports it inside the one function that needs it,
precisely so that building a map on a headless machine does not require a
plotting stack. Putting `import matplotlib.pyplot` at the top of
mapcat_build.py or cube_build.py would make matplotlib mandatory for
`python -m ifuCube.mapcat_build`, which is the wrong trade for a server job
that writes FITS and never draws anything. Keeping the figures here means
only code that wants a picture pays for one.

The same argument answers "one copy or two": maps and cubes want the same
2D panel, so it lives here once rather than in both builders.

ORIENTATION. Every image here is drawn with origin="lower", without
exception. Array row 0 is the SOUTH edge of the field, and matplotlib's
default origin="upper" puts row 0 at the top -- i.e. upside down, with Dec
increasing downward. astropy's WCSAxes quietly forces origin="lower" for
you, so a function that omits it is correct when handed a WCS and flipped
when not, which is worse than being consistently wrong: the same call gives
two different pictures depending on an argument that has nothing to do with
orientation.
"""

from __future__ import annotations
from typing import Any, Dict, Optional

import numpy as np
import warnings

import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, LogNorm


__all__ = ["show_map", "show_planes", "show_fibers", "show_wave",
           "good_pixels"]


# ---------------------------------------------------------------------------
# masking helper
# ---------------------------------------------------------------------------

def good_pixels(result: Dict[str, Any], min_coverage: float = 0.5,
                min_neff: Optional[float] = None,
                plane: Optional[int] = None) -> np.ndarray:
    """
    The mask you actually want: inside the footprint AND well sampled.

    `min_coverage` is a fraction of the coverage PLATEAU -- the raw kernel
    weight a pixel receives in a fully sampled interior (COVPLATE in the
    header; see projection.coverage_plateau). coverage_norm = coverage /
    plateau is ~1 inside, ~0.25 at the centre of a fibre the reduction
    removed, and falls to 0 at the edge, at any pixel size and kernel width.
    min_coverage=0.5 means "at least half the normal sampling".

    Under row normalization a missing fibre does not show up as a dark spot
    -- its pixels are interpolated from the neighbours and look like sky --
    so this cut, not the image, is what tells you a pixel was not measured.
    The same cut was applied at build time (MINCOV), where it also set IVAR
    to 0; this function lets a figure use a stricter one.

    Parameters
    ----------
    result : dict
        From build_map / build_cube (uses "coverage_norm" or "coverage" +
        "cov_plateau", and "inside"), or from read_map / read_cube (falls
        back to COVERAGE / COVPLATE in the header).
    min_coverage : float
        Threshold on coverage_norm. 0.5 is a reasonable default; 0.8 for a
        publication figure; 0.0 keeps the whole footprint.
    min_neff : float, optional
        Additionally require this many effective fibres per pixel. Useful
        when you care about independence rather than sampling -- a pixel with
        neff ~ 1 carries one fibre's information however well covered it is.
    plane : int, optional
        For a multi-plane result (a cube, or a multi-line map), which plane's
        MASK to apply. With no plane, a pixel must be clean on EVERY plane.
        Ignored when the result has no mask or a 2D one.

    Returns
    -------
    (ny, nx) bool array, True where the pixel is usable.

    The MASK extension
    ------------------
    When the result carries "mask" (build_map / build_cube, or read_map /
    read_cube on a file that has a MASK HDU), pixels with NOCOV or BADFRAC
    set are also removed. The LOWCOV bit is deliberately NOT used here: it
    was fixed at build time with whatever min_cov was chosen then, and
    honouring it would silently override a stricter min_coverage asked for
    now. The coverage cut above is the live version of that bit. Only when
    no coverage is available at all (a file read with read_map, which does
    not return COVERAGE) does the mask's DONOTUSE bit stand in for it.
    """
    from .constants import MASK_NOCOV, MASK_BADFRAC, MASK_DONOTUSE

    mask = result.get("mask")
    if mask is not None:
        mask = np.asarray(mask)
        if mask.ndim == 3:
            if plane is not None:
                mask = mask[plane]
            else:
                mask = np.bitwise_or.reduce(mask, axis=0)

    have_cov = (result.get("coverage_norm") is not None
                or result.get("coverage") is not None)
    if not have_cov and mask is not None:
        m = (mask & MASK_DONOTUSE) == 0
        inside = result.get("inside")
        if inside is not None:
            m &= np.asarray(inside, bool)
        return m

    cn = result.get("coverage_norm")
    if cn is None:
        cov = result.get("coverage")
        if cov is None:
            raise KeyError(
                "result has neither 'coverage_norm' nor 'coverage'. For a "
                "file read back from disk, pass the header's COVERAGE HDU "
                "and COVPLATE, or re-read with read_map/read_cube.")
        plateau = result.get("cov_plateau")
        if plateau is None:
            hdr = result.get("header") or {}
            plateau = hdr.get("COVPLATE")
        if plateau is None or not np.isfinite(plateau) or plateau == 0:
            raise KeyError(
                "no cov_plateau / COVPLATE available, so raw COVERAGE cannot "
                "be normalised. Thresholding raw COVERAGE is what masks the "
                "whole map -- see the docstring.")
        with np.errstate(divide="ignore", invalid="ignore"):
            cn = np.asarray(cov, float) / float(plateau)

    m = np.isfinite(cn) & (cn > min_coverage)
    inside = result.get("inside")
    if inside is not None:
        m &= np.asarray(inside, bool)
    if min_neff is not None:
        neff = result.get("neff")
        if neff is None:
            raise KeyError("min_neff given but result has no 'neff'")
        m &= np.asarray(neff, float) >= min_neff
    if mask is not None:
        m &= (mask & (MASK_NOCOV | MASK_BADFRAC)) == 0
    return m


# ---------------------------------------------------------------------------
# one 2D plane
# ---------------------------------------------------------------------------

def show_map(data, wcs=None, ax=None, label="", title=None, pct=(1, 99.5),
             log=False, stretch=None, mask=None, footprint=None,
             cmap="inferno", grid=True, colorbar=True, east_left=True, **kw):
    """
    One 2D plane with an optional WCS grid, percentile stretch and colorbar.

    Parameters
    ----------
    data : (ny, nx) array
        The plane. A 3D array raises rather than silently plotting a slice.
    wcs : astropy WCS, optional
        Celestial WCS. When given, the axes get RA/Dec ticks.
    ax : matplotlib Axes, optional
        Draw here instead of making a figure. Must already have the right
        projection if you want WCS ticks.
    pct : (lo, hi)
        Percentile clip for the colour limits, computed over finite pixels
        only (and over positive pixels only when log=True).
    log : bool
        Shorthand for stretch="log". Kept for compatibility.
    stretch : {"linear", "log", "asinh"}, optional
        How to map values to colour. Overrides `log` when given.

        "log" MASKS every non-positive pixel -- matplotlib's LogNorm cannot
        place them, so they render as the axes background and look like holes
        in the data. On an emission-line map that is a trap rather than a
        nicety: line fits in the faint outskirts scatter about zero and a
        good fraction come out slightly negative, so the holes appear exactly
        where the signal is weakest, and worst in the faintest line. Nothing
        is missing from the map.

        "asinh" is the fix, and the usual astronomical answer. It is linear
        near zero and logarithmic at large values, so it spans the same
        dynamic range while placing negative pixels instead of discarding
        them. Prefer it over "log" for anything with noise near zero.

        show_map counts the non-positive pixels before applying "log" and
        warns if they are more than 1% of the field.
    mask : (ny, nx) bool array, optional
        True where the pixel should be SHOWN. Build it with good_pixels(),
        which thresholds coverage as a fraction of its interior plateau;
        raw coverage has no fixed scale.
    footprint : (ny, nx) bool array, optional
        Outline this region. Pass result["inside"] whenever `mask` has
        removed pixels for a quality reason: without the outline a reader
        cannot tell sky that was never observed from sky that was observed
        but failed the cut, and a ragged mask boundary then reads as broken
        data rather than as a deliberate threshold.
    colorbar : bool
        Attach one. Set False when you are managing a shared colorbar.
    east_left : bool
        Keep East on the left, the usual orientation for a sky image.

        Maps built since radec_to_tangent_arcsec started returning x
        increasing West are already in that orientation natively: CD1_1 < 0,
        column index increases West, and the array drawn with origin="lower"
        needs no help. For those this flag does nothing.

        It exists for files written under the OLD convention (CD1_1 > 0, RA
        increasing with column). Those are self-consistent and read back
        correctly, but drawn as stored they are mirrored. With east_left=True
        the axis is flipped for exactly those, so an old map and a new one
        of the same field look the same way round. Detection is from the
        WCS determinant, so it costs nothing and cannot misfire on a map
        with no WCS. Set False to see the array exactly as stored.

    Returns
    -------
    The Axes.
    """
    d = np.asarray(data, float)
    if d.ndim != 2:
        raise ValueError(
            f"show_map wants a 2D plane, got shape {d.shape}. For a cube or a "
            "multi-line map, pick a plane (res['map'][res['index']('Halpha')]) "
            "or use show_planes / show_wave.")

    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != d.shape:
            raise ValueError(f"mask shape {mask.shape} != data shape {d.shape}")
        # Copy only now that we must: np.asarray above avoids a copy of a
        # large plane in the common unmasked case.
        d = np.where(mask, d, np.nan)

    finite = d[np.isfinite(d)]
    if finite.size == 0:
        raise ValueError(
            "nothing finite to plot. If you passed a mask, this is usually a "
            "raw-coverage threshold: use good_pixels(result, 0.5), which "
            "divides by the coverage plateau, instead of result['coverage'] > x.")

    if stretch is None:
        stretch = "log" if log else "linear"
    if stretch not in ("linear", "log", "asinh"):
        raise ValueError(f"stretch must be linear, log or asinh, got {stretch!r}")

    if stretch == "log":
        pos = finite[finite > 0]
        if pos.size == 0:
            raise ValueError("stretch='log' but no positive values")
        n_bad = finite.size - pos.size
        if n_bad > 0.01 * finite.size:
            warnings.warn(
                f"{n_bad:,} of {finite.size:,} pixels "
                f"({100*n_bad/finite.size:.1f}%) are <= 0 and a log stretch "
                "cannot place them, so they will render as blank holes -- "
                "usually in the faint outskirts, where line fits scatter "
                "about zero. The data is intact. Pass stretch='asinh' to "
                "show them.", RuntimeWarning, stacklevel=2)
        vmin, vmax = np.percentile(pos, pct)
        kw["norm"] = LogNorm(vmin=max(vmin, pos.min()), vmax=vmax)
    elif stretch == "asinh":
        vmin, vmax = np.percentile(finite, pct)
        # Soften around the noise: linear below roughly the positive 25th
        # percentile, logarithmic above it.
        pos = finite[finite > 0]
        lin = float(np.percentile(pos, 25)) if pos.size else 1.0
        span = max(vmax - vmin, 1e-30)
        kw["norm"] = AsinhNorm(linear_width=max(lin, span * 1e-3),
                               vmin=vmin, vmax=vmax)
    else:
        kw.setdefault("vmin", np.percentile(finite, pct[0]))
        kw.setdefault("vmax", np.percentile(finite, pct[1]))

    if ax is None:
        fig = plt.figure(figsize=(5.4, 4.6))
        ax = (fig.add_subplot(projection=wcs) if wcs is not None
              else fig.add_subplot())

    # origin="lower" ALWAYS -- see the module docstring. Without it the
    # no-WCS path is flipped vertically while the WCS path is not.
    im = ax.imshow(d, cmap=cmap, origin="lower", **kw)

    if footprint is not None:
        fp = np.asarray(footprint, bool)
        if fp.shape != d.shape:
            raise ValueError(f"footprint shape {fp.shape} != data shape {d.shape}")
        # One contour at the half level traces the boundary of the boolean
        # region without filling it.
        ax.contour(fp.astype(float), levels=[0.5], colors="0.35",
                   linewidths=0.8, linestyles="-")

    if colorbar:
        # ax.figure.colorbar, not plt.colorbar: the latter goes through the
        # pyplot "current figure", which is the wrong one as soon as the
        # caller is building several figures or working in a notebook cell
        # that already made one.
        ax.figure.colorbar(im, ax=ax, label=label, fraction=0.046, pad=0.04)
    if title:
        ax.set_title(title, fontsize=10)
    if wcs is not None:
        ax.set_xlabel("RA"); ax.set_ylabel("Dec")
        if grid:
            ax.grid(color="w", alpha=0.25, ls=":")
    else:
        ax.set_xlabel("x [pixels]"); ax.set_ylabel("y [pixels]")

    # East-left is now the NATIVE orientation: radec_to_tangent_arcsec puts
    # x increasing West, so the array column index increases West and a map
    # drawn as stored already has North up and East left. Nothing to flip.
    #
    # Files written BEFORE that change have the opposite handedness
    # (CD1_1 > 0). Their own WCS says so, so flip only when the WCS reports
    # a positive determinant -- that way an old cube and a new one drawn
    # side by side show the same field the same way round.
    if east_left and wcs is not None and _wcs_is_east_right(wcs):
        lo, hi = ax.get_xlim()
        if hi > lo:
            ax.invert_xaxis()
    return ax


def _wcs_is_east_right(wcs) -> bool:
    """True if this WCS has RA increasing with column (the old convention)."""
    try:
        return bool(np.linalg.det(wcs.celestial.pixel_scale_matrix) > 0)
    except Exception:
        return False


def show_planes(cube, names=None, wcs=None, ncols=3, label="",
                figsize_per=(5.0, 4.3), **kw):
    """
    One panel per plane, each with its own stretch and colorbar.

    `cube` may be (N, ny, nx) or a bare (ny, nx) -- read_map squeezes a
    single-line map to 2D, so accepting both is the difference between this
    working and a TypeError about "Invalid shape".

    names : sequence of str, optional
        Panel titles. Defaults to plane indices. If shorter than the cube,
        only that many planes are drawn, which is the usual way to plot the
        first few lines.
    """
    arr = np.asarray(cube, float)
    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim != 3:
        raise ValueError(f"expected (N, ny, nx) or (ny, nx), got {arr.shape}")

    if names is None:
        names = [f"plane {i}" for i in range(arr.shape[0])]
    names = list(names)
    n = min(len(names), arr.shape[0])
    if n == 0:
        raise ValueError("no planes to plot")

    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows))
    for i in range(n):
        ax = (fig.add_subplot(nrows, ncols, i + 1, projection=wcs)
              if wcs is not None else fig.add_subplot(nrows, ncols, i + 1))
        show_map(arr[i], wcs=wcs, ax=ax, title=names[i], label=label, **kw)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# wavelength slices out of a cube
# ---------------------------------------------------------------------------

def show_wave(src, waves, width: float = 0.0, combine: str = "mean",
              ncols: int = 3, label: Optional[str] = None, hdu: str = "FLUX",
              mask=None, **kw):
    """
    Plot one or more wavelengths out of a cube (or named lines out of a map).

    Parameters
    ----------
    src : str, Path, or dict
        A cube/map FITS path, or a result dict from build_cube / build_map /
        read_cube / read_map. Passing a PATH is much cheaper: only the
        wavelength windows you asked for are read off disk, so a 3.3 GB cube
        costs a few MB. Passing a dict uses what is already in memory.
    waves : float or sequence of float
        Wavelengths in Angstrom. The nearest plane is used, and the panel
        title reports the wavelength actually found -- so a 0.4 A miss is
        visible rather than silent.
    width : float
        Window width in Angstrom. 0 (default) plots the single nearest
        plane. A real spectral cube plane is noisy, so a few Angstrom
        averaged across the line is usually a better picture; width=0 is
        right for a map, whose "planes" are already integrated line fluxes.
    combine : {"mean", "sum"}
        How to collapse the window. "mean" keeps the surface-brightness
        units of a single plane; "sum" integrates over the window, which
        changes the units to per-window and is what you want for a
        narrow-band flux image.
    mask : (ny, nx) bool array, optional
        Passed to show_map. Build it with good_pixels().

    Returns
    -------
    The Figure.
    """
    waves = np.atleast_1d(np.asarray(waves, float))
    if waves.size == 0:
        raise ValueError("no wavelengths given")
    if combine not in ("mean", "sum"):
        raise ValueError(f"combine must be 'mean' or 'sum', got {combine!r}")

    planes, titles, wcs2d, bunit = [], [], None, ""

    if isinstance(src, dict):
        data = src.get("data")
        if data is None:                      # a builder result, not a reader
            data = src.get("cube", src.get("map"))
        if data is None:
            raise KeyError("dict has none of 'data', 'cube', 'map'")
        data = np.asarray(data, float)
        if data.ndim == 2:
            data = data[None, ...]
        wave_all = np.asarray(src.get("wave"), float)
        wcs2d = src.get("wcs2d") or src.get("wcs")
        bunit = src.get("bunit", "")
        names = src.get("line_names") or []
        for w in waves:
            i, lo, hi = _window(wave_all, w, width)
            planes.append(_collapse(data[lo:hi + 1], combine))
            titles.append(_title(w, wave_all, i, lo, hi, names))
    else:
        from astropy.io import fits
        from .cube_build import read_cube
        with fits.open(src) as h:
            is_cube = "WAVE" in h and np.asarray(h[hdu].data).ndim == 3
        if is_cube:
            for w in waves:
                # Read only the window: this is why passing a path beats
                # loading the whole cube first.
                half = max(width / 2.0, 1e-6)
                r = read_cube(src, hdu=hdu,
                              wave_range=(w - half - 5.0, w + half + 5.0),
                              with_ivar=False)
                wsub = np.asarray(r["wave"], float)
                d = np.asarray(r["data"], float)
                if d.ndim == 2:
                    d = d[None, ...]
                i, lo, hi = _window(wsub, w, width)
                planes.append(_collapse(d[lo:hi + 1], combine))
                titles.append(_title(w, wsub, i, lo, hi, []))
                wcs2d, bunit = r.get("wcs2d"), r.get("bunit", "")
        else:
            from .mapcat_build import read_map
            m = read_map(src, hdu=hdu)
            d = np.asarray(m["data"], float)
            if d.ndim == 2:
                d = d[None, ...]
            wave_all = np.asarray(m["wave"], float)
            wcs2d, bunit = m["wcs"], m.get("bunit", "")
            names = m.get("line_names") or []
            for w in waves:
                i, lo, hi = _window(wave_all, w, 0.0)
                planes.append(d[i])
                titles.append(_title(w, wave_all, i, lo, hi, names))

    return show_planes(np.stack(planes), titles, wcs=wcs2d, ncols=ncols,
                       label=(bunit if label is None else label),
                       mask=mask, **kw)


def _window(wave, target, width):
    """Nearest-plane index, plus the inclusive window around it."""
    wave = np.asarray(wave, float)
    if wave.ndim != 1 or wave.size == 0:
        raise ValueError("no usable wavelength array")
    i = int(np.argmin(np.abs(wave - target)))
    if width <= 0:
        return i, i, i
    sel = np.nonzero(np.abs(wave - target) <= width / 2.0)[0]
    if sel.size == 0:
        return i, i, i
    return i, int(sel[0]), int(sel[-1])


def _collapse(block, combine):
    if block.shape[0] == 1:
        return block[0]
    return (np.nanmean(block, axis=0) if combine == "mean"
            else np.nansum(block, axis=0))


def _title(target, wave, i, lo, hi, names):
    got = float(wave[i])
    name = names[i] if (names and i < len(names)) else None
    base = f"{name} " if name else ""
    if hi > lo:
        return (f"{base}{target:.1f} A  "
                f"[{wave[lo]:.1f}-{wave[hi]:.1f}, {hi - lo + 1} planes]")
    miss = abs(got - target)
    return (f"{base}{got:.2f} A" if miss < 0.05
            else f"{base}{got:.2f} A (asked {target:.2f})")


# ---------------------------------------------------------------------------
# the fibres themselves
# ---------------------------------------------------------------------------

def show_fibers(cat, c, label="", s=16, cmap="RdBu_r", pct=(2, 98), ax=None,
                colorbar=True, east_left=True, vmin=None, vmax=None, **kw):
    """
    The fibres themselves, in tangent-plane arcsec -- no resampling.

    Use this rather than a map whenever you want the DATA instead of a
    picture of it: a BPT diagram, a histogram, a fit. At 9" pixels a 35"
    kernel puts each fibre on roughly 15 pixels, so a per-pixel scatter plot
    shows every measurement ~15 times over, with neighbouring points
    correlated. Density contours and mixture models fitted to that are
    overconfident by about sqrt(15). The fibre catalog has one independent
    row per measurement.

    Parameters
    ----------
    cat : mapping with "x_arcsec" and "y_arcsec"
        A FIBERCAT dict or astropy Table (result["fibercat"], or
        read_map(...)["fibercat"]).
    c : (K,) array
        The quantity to colour by. Non-finite entries are dropped.
    vmin, vmax : float, optional
        Explicit colour limits; each overrides the matching `pct` bound. Pass
        both, symmetric about zero, for a signed quantity on a diverging
        colormap -- a velocity relative to systemic, say -- so that the
        neutral colour sits at zero rather than wherever the percentiles
        happen to put it. Use the same limits as the matching show_map call
        so the fibres and the map can be compared colour for colour.
    """
    for key in ("x_arcsec", "y_arcsec"):
        if key not in getattr(cat, "colnames", cat):
            raise KeyError(
                f"fibre catalog has no {key!r}. Available: "
                f"{list(getattr(cat, 'colnames', cat))[:12]}")

    v = np.asarray(c, float)
    xs = np.asarray(cat["x_arcsec"], float)
    ys = np.asarray(cat["y_arcsec"], float)
    if not (v.shape == xs.shape == ys.shape):
        raise ValueError(
            f"length mismatch: values {v.shape}, x {xs.shape}, y {ys.shape}. "
            "The catalog must be the fibres that produced these values.")

    good = np.isfinite(v)
    if not good.any():
        raise ValueError("no finite values to plot")

    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.6))
    lo, hi = np.percentile(v[good], pct)
    if vmin is not None:
        lo = vmin
    if vmax is not None:
        hi = vmax
    sc = ax.scatter(xs[good], ys[good], c=v[good], s=s, cmap=cmap,
                    vmin=lo, vmax=hi, **kw)
    if colorbar:
        ax.figure.colorbar(sc, ax=ax, label=label, fraction=0.046, pad=0.04)
    ax.set_xlabel("x [arcsec]")
    ax.set_ylabel("y [arcsec]")
    ax.set_aspect("equal")

    # x_arcsec now increases WEST, so plotting it directly already puts East
    # on the left and no inversion is wanted. A catalog written before that
    # change has x increasing East and does need one. Rather than guess, ask
    # the catalog: if it carries `ra`, the sign of the x-RA correlation says
    # which convention it uses. Without `ra`, assume the current one.
    if east_left and _cat_is_east_right(cat, xs):
        lo, hi = ax.get_xlim()
        if hi > lo:
            ax.invert_xaxis()
    return ax


def _cat_is_east_right(cat, xs) -> bool:
    """True if this catalog's x_arcsec increases with RA (the old convention).

    Uses the correlation rather than a flag because old FIBERCAT tables carry
    no version marker -- but they do carry `ra`, and the relationship between
    the two columns is the convention.
    """
    names = getattr(cat, "colnames", None) or list(cat)
    if "ra" not in names:
        return False
    ra = np.asarray(cat["ra"], float)
    g = np.isfinite(ra) & np.isfinite(xs)
    if g.sum() < 3:
        return False
    ra_u = np.unwrap(np.radians(ra[g]), period=2 * np.pi)
    if np.ptp(ra_u) == 0 or np.ptp(xs[g]) == 0:
        return False
    return bool(np.corrcoef(ra_u, xs[g])[0, 1] > 0)
