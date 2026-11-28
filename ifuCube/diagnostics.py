#!/usr/bin/env python

"""
diagnostics.py
--------------
Validation for anything build_map / build_cube produce. The quick version:

    from ifuCube.diagnostics import run_all_checks
    run_all_checks(result)

The result records which normalization built it (result["norm"]), and the
checks follow from that; nobody has to choose them. Notation as in
kernels.py: W raw weights, B the operator (cube = B @ F), A_ap the aperture
area, Delta**2 the pixel area.

What is exact, and therefore pass/fail
--------------------------------------
1. The OPERATOR's defining normalization.
       row    : A_ap * sum_k B[p,k] = 1 on every covered pixel
       column : Delta**2 * sum_p B[p,k] = 1 for every fibre
   The row version is the same statement as "a uniform sky comes back
   exactly": with F_k = S A_ap for every fibre,
       S_p = sum_k B[p,k] S A_ap = S * (A_ap sum_k B[p,k]) = S.
   The column version is "every fibre deposits exactly its flux".
2. The ADJOINT identity <B x, y> = <x, B^T y>. It holds for any matrix, so
   it tests the implementation (index order, flattening), not the method.
3. MASK and IVAR agree: IVAR = 0 wherever MASK != 0.
4. No fibre was dropped (an empty column of B: it reached no pixel centre).

What is information
-------------------
5. FLUX BUDGET, total cube flux / total fibre flux. Exactly 1 for column.
   For row the cube estimates the SKY flux over the footprint, including the
   17.5% between apertures and the cells of fibres the reduction removed, so
   for smooth emission it should be close to
       expected = footprint area / (K * A_ap)
   (1/APERFILL = 1.21 for a complete LVM bundle; more with missing fibres).
6. READ-BACK. Re-observe the cube with each fibre's own kernel and compare
   with what the fibre measured. With C = W normalized by column (each
   fibre's kernel, summing to 1 over pixels) and R = W normalized by row,
       S_hat_k = sum_p C[p,k] S_p = sum_j (sum_p C[p,k] R[p,j]) S_j = sum_j M[k,j] S_j
   and every row of M sums to 1 (sum over j first using sum_j R[p,j] = 1,
   then sum_p C[p,k] = 1). So S_hat_k is a weighted average of fibre k and
   its neighbours: exactly S_k for a constant or linear field, and on a
   structured source its spread measures the SOURCE (~0.3 on a ring), not a
   fault. Use it to find fibres on steep gradients or wild outliers.
"""

from __future__ import annotations
from typing import Any, Dict, Optional

import numpy as np
from scipy import sparse

from .kernels import backproject      # noqa: F401  (re-exported for users)


def _as_operator(A, where: str = "this check"):
    """Refuse anything that is not the sparse (pixels x fibres) operator."""
    if not sparse.issparse(A):
        raise TypeError(f"{where}: A must be the sparse operator from "
                        f"build_map/build_cube (result['A']), got {type(A).__name__}")
    if A.ndim != 2 or A.shape[0] < A.shape[1]:
        raise ValueError(f"{where}: A has shape {A.shape}; the operator is "
                         "(n_pixels, n_fibers) -- transposed or the wrong matrix?")
    return sparse.csr_matrix(A)


def _data(result):
    data = result.get("cube", result.get("map"))
    if data is None:
        raise KeyError("result must contain 'cube' or 'map'")
    data = np.asarray(data)
    return data[None] if data.ndim == 2 else data


def operator_check(result: Dict[str, Any], rtol: float = 1e-10) -> Dict[str, Any]:
    """Check 1 and 4: the defining normalization, and dropped fibres."""
    B = _as_operator(result["A"], "operator_check")
    norm = result.get("norm", "row")
    cols = np.asarray(B.sum(axis=0)).ravel()
    out = dict(norm=norm, n_fibers=int(cols.size),
               n_dropped=int(np.count_nonzero(cols == 0)))
    if norm == "row":
        rows = np.asarray(B.sum(axis=1)).ravel() * float(result["aperture_area"])
        cov = rows > 0
        err = float(np.max(np.abs(rows[cov] - 1.0))) if cov.any() else np.nan
        out.update(n_covered=int(cov.sum()), max_err=err)
    else:
        cs = cols * float(result["pixel_area"])
        nz = cs > 0
        err = float(np.max(np.abs(cs[nz] - 1.0))) if nz.any() else np.nan
        out.update(n_covered=int(nz.sum()), max_err=err)
    out["ok"] = bool(np.isfinite(err) and err < rtol)
    return out


def adjoint_dot_product_test(A, fiber_n: int, wave_n: int = 3, trials_n: int = 2,
                             rng_seed: int = 42, verbose: bool = False) -> float:
    """Check 2. Largest relative mismatch of <A X, Y> vs <X, A^T Y>."""
    A = _as_operator(A, "adjoint_dot_product_test")
    P, K = A.shape
    if K != fiber_n:
        raise ValueError(f"A.shape[1] ({K}) must equal fiber_n ({fiber_n})")
    rng = np.random.default_rng(rng_seed)
    worst = 0.0
    for t in range(trials_n):
        X = rng.normal(size=(K, wave_n))
        Y = rng.normal(size=(P, wave_n))
        left = float(np.sum((A @ X) * Y))
        right = float(np.sum(X * (A.T @ Y)))
        rel = abs(left - right) / max(1.0, abs(left), abs(right))
        worst = max(worst, rel)
        if verbose:
            print(f"[adjoint {t+1}/{trials_n}] relative mismatch = {rel:.3e}")
    return worst


def mask_ivar_check(result: Dict[str, Any]) -> Dict[str, Any]:
    """Check 3, plus how much of the footprint each bit removes."""
    mask, ivar = result.get("mask"), result.get("ivar")
    if mask is None or ivar is None:
        return dict(ok=True, note="no mask")
    mask = np.asarray(mask)
    mask = mask[None] if mask.ndim == 2 else mask
    ivar = np.asarray(ivar)
    ivar = ivar[None] if ivar.ndim == 2 else ivar
    inside = np.asarray(result.get("inside", np.ones(mask.shape[1:], bool)), bool)
    n_in = max(1, int(inside.sum()) * mask.shape[0])
    frac = {name: float(((mask & bit) > 0)[:, inside].sum() / n_in)
            for name, bit in (("LOWCOV", 2), ("BADFRAC", 4), ("DONOTUSE", 8))}
    leaked = int(np.count_nonzero((mask != 0) & (ivar != 0)))
    return dict(ok=leaked == 0, n_leaked=leaked, footprint_frac=frac)


def flux_budget(result: Dict[str, Any], flux_fib: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Check 5: total flux in the cube over total fibre flux."""
    data = _data(result)
    F = np.asarray(result["flux_in"] if flux_fib is None else flux_fib, float)
    area = float(result.get("pixel_area", result.get("pixel_size_arcsec", 1.0) ** 2))
    tot_in = float(np.sum(F, dtype=np.float64))
    tot_out = float(np.sum(data, dtype=np.float64)) * area
    ratio = tot_out / tot_in if tot_in else np.nan
    out = dict(ratio=ratio)
    if result.get("coverage") is not None and result.get("aperture_area"):
        n_cov = int(np.count_nonzero(np.asarray(result["coverage"]) > 0))
        out["expected_row"] = n_cov * area / (F.shape[0] * float(result["aperture_area"]))
    return out


def readback_ratio(result: Dict[str, Any], flux_fib: Optional[np.ndarray] = None,
                   planes: Optional[slice] = None) -> np.ndarray:
    """
    Check 6. Per fibre: (cube re-observed through the fibre's kernel) /
    (the fibre's own surface brightness), summed over `planes` (default all).
    See the module docstring for why this is a neighbourhood average.
    """
    B = _as_operator(result["A"], "readback_ratio")
    data = _data(result)
    sl = planes if planes is not None else slice(None)
    F = np.asarray(result["flux_in"] if flux_fib is None else flux_fib, float)
    Sb_fib = F[:, sl].sum(axis=1) / float(result["aperture_area"])       # (K,)
    Sb_pix = np.sum(data[sl], axis=0, dtype=np.float64).ravel()           # (P,)

    # Each fibre's kernel, normalized over pixels. For row, recover W from B
    # with the stored coverage (W = diag(coverage * A_ap) @ B); for column
    # B * Delta**2 already is that.
    if result.get("norm", "row") == "row":
        cov = np.asarray(result["coverage"], float).ravel()
        W = sparse.diags(cov * float(result["aperture_area"])) @ B
    else:
        W = B * float(result["pixel_area"])
    n = np.asarray(W.sum(axis=0)).ravel()
    C = W @ sparse.diags(np.divide(1.0, n, out=np.zeros_like(n), where=n > 0))
    S_hat = np.asarray(C.T @ Sb_pix).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(Sb_fib != 0, S_hat / Sb_fib, np.nan)


def per_fibre_residuals(flux_fib: np.ndarray, flux_hat: np.ndarray) -> np.ndarray:
    """Per-fibre integrated ratio sum(F_hat) / sum(F_true) over wavelength."""
    flux_fib = np.asarray(flux_fib, float)
    flux_hat = np.asarray(flux_hat, float)
    if flux_fib.shape != flux_hat.shape:
        raise ValueError(f"shapes {flux_fib.shape} and {flux_hat.shape} differ")
    a, b = np.nansum(flux_fib, axis=1), np.nansum(flux_hat, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a != 0, b / a, np.nan)


def run_all_checks(result: Dict[str, Any], verbose: bool = True) -> Dict[str, Any]:
    """Run every check above on a build_map / build_cube result."""
    norm = result.get("norm", "row")
    data = _data(result)
    F = np.asarray(result["flux_in"])
    K, L = F.shape

    op = operator_check(result)
    adj = adjoint_dot_product_test(result["A"], fiber_n=K, wave_n=min(L, 3))
    mk = mask_ivar_check(result)
    bud = flux_budget(result)
    rb = readback_ratio(result)
    # Fibres with near-zero integrated flux make the ratio meaningless, so
    # summarize over the brighter half; the full array is still returned.
    fb = np.abs(np.asarray(result["flux_in"], float).sum(axis=1))
    fin = np.isfinite(rb) & (fb >= np.median(fb))
    rb_stats = ((float(np.median(rb[fin])), *map(float, np.percentile(rb[fin], [5, 95])))
                if fin.any() else (np.nan, np.nan, np.nan))
    neff = np.asarray(result.get("neff", np.array([np.nan])), float)
    inside = np.asarray(result.get("inside", np.ones_like(neff, bool)), bool)
    nin = neff[inside] if neff.shape == inside.shape else neff.ravel()

    budget_ok = abs(bud["ratio"] - 1) < 1e-5 if norm == "column" else True
    passed = bool(op["ok"] and adj < 1e-9 and mk["ok"] and budget_ok
                  and op["n_dropped"] == 0)

    if verbose:
        bar = "=" * 66
        print(bar, "ifuCube validation", bar, sep="\n")
        print(f"  norm={norm}  fibers K={K}  planes L={L}  grid "
              f"{data.shape[2]} x {data.shape[1]}  A.nnz={result['A'].nnz:,}")
        what = ("A_ap * row sums = 1  (uniform sky exact)" if norm == "row"
                else "pixel area * column sums = 1  (flux deposited exactly)")
        print(f"  1. operator   {what}: max error {op['max_err']:.1e}   "
              f"{'OK' if op['ok'] else 'FAIL'}")
        print(f"  2. adjoint    worst mismatch {adj:.1e}   "
              f"{'OK' if adj < 1e-9 else 'FAIL -- operator/transpose inconsistent'}")
        print(f"  3. mask/ivar  IVAR = 0 wherever MASK != 0: "
              f"{'OK' if mk['ok'] else 'FAIL (%d voxels)' % mk.get('n_leaked', 0)}")
        if "footprint_frac" in mk:
            ff = mk["footprint_frac"]
            print(f"                flagged in footprint: {100*ff['DONOTUSE']:.2f}% "
                  f"(LOWCOV {100*ff['LOWCOV']:.2f}%, BADFRAC {100*ff['BADFRAC']:.2f}%)")
        print(f"  4. fibres     {op['n_dropped']} of {op['n_fibers']} reach no pixel   "
              f"{'OK' if op['n_dropped'] == 0 else 'FAIL -- flux lost'}")
        if norm == "column":
            print(f"  5. budget     total out / in = {bud['ratio']:.9f}   "
                  f"{'OK' if budget_ok else 'FAIL -- flux is being lost'}")
        else:
            print(f"  5. budget     total out / in = {bud['ratio']:.4f}; smooth-field "
                  f"expectation footprint/(K A_ap) = {bud.get('expected_row', np.nan):.4f}   info")
            print("                (the cube is SKY flux: it includes the gaps between "
                  "apertures and missing fibres)")
        print(f"  6. read-back  median {rb_stats[0]:.4f}, 5-95% {rb_stats[1]:.4f}.."
              f"{rb_stats[2]:.4f} (brighter half of fibres)   info: spread = "
              f"source structure")
        print(f"     N_eff in footprint: median {np.nanmedian(nin):.2f}")
        print(bar, f"  {'ALL CHECKS PASSED' if passed else 'CHECKS FAILED -- see above'}",
              bar, sep="\n")

    return dict(norm=norm, operator=op, adjoint_worst=adj, mask_ivar=mk,
                budget=bud, readback=rb, readback_median=rb_stats[0],
                readback_5=rb_stats[1], readback_95=rb_stats[2],
                neff_median=float(np.nanmedian(nin)), passed=passed)


__all__ = ["operator_check", "adjoint_dot_product_test", "mask_ivar_check",
           "flux_budget", "readback_ratio", "per_fibre_residuals",
           "run_all_checks", "backproject"]
