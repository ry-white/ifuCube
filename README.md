# ifuCube

A Python pipeline that turns row-stacked fibre spectra into surface-brightness data cubes and emission-line maps. It was written for the SDSS-V Local Volume Mapper, but nothing about the method is specific to LVM and it should work for any fibre IFU.

## How it works

LVM observes with 1801 fibres of 35.3 arcsec diameter on a 37 arcsec hexagonal lattice. The fibres do not tile the sky — they cover about 83 per cent of it — and they are not on a rectangular grid, so turning fibre spectra into an image is a resampling problem.

Each fibre is given a Gaussian kernel, and the kernel weights from every fibre to every nearby pixel go into one sparse matrix. By default each pixel's weights are normalised to sum to one, so a pixel is a **weighted average of the surface brightness of the fibres around it** — each fibre's flux divided by its aperture area. That makes the value in a pixel the sky surface brightness itself: a uniform sky comes back exactly, at every pixel, with no ripple and no correction for the gaps between fibres, and the gaps are interpolated rather than left as a deficit. Because the matrix already has units of one over square arcseconds, a cube is surface brightness the moment it is built; nothing is converted afterwards and no second copy of a cube is ever made.

The alternative normalisation, `norm="column"`, is still available: it deposits each fibre's flux over pixels so that the total flux in the cube equals the detected flux exactly, at the price of reading about 0.83 of the true sky brightness on smooth emission. Use it only if you need a strict budget of detected flux.

## Bad fibres and the mask

Two kinds of bad data are handled the same way. Fibres the reduction rejected are left out, and the pixels around them become the average of the surviving neighbours. Bad values inside good fibres — a cosmic ray, a dead column, a failed line fit — are left out plane by plane, and the average is renormalised over the good fibres only. Either way the pixel looks like sky, so an image alone no longer tells you that something was missing. The coverage map does: it records how much real fibre weight reached each pixel, and divided by its interior value it is close to one across the field and drops to about a quarter at the centre of a missing fibre.

The rule for what is usable is one number. A voxel is flagged in the `MASK` extension when less than half of its normal sampling was actually measured there (`min_cov=0.5`), and **its inverse variance is set to zero on disk**. Any inverse-variance weighted step — a fit, a mosaic, a HEALPix average — therefore skips it automatically; the flux value is kept so figures still look like the sky. The errors of everything that is kept are the exact errors of the average that was computed, so a pixel averaged from fewer fibres correctly comes out noisier. What the errors cannot include is interpolation error on structure finer than the fibre spacing, which is why heavily interpolated voxels are cut rather than just down-weighted.

## Units and conventions

Cubes and maps are surface brightness, in flux per square arcsecond, in memory and on disk, so the values do not depend on the pixel size. LVM spectra are rescaled on read to units of 10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹, so that their inverse variance fits in float32, and `BUNIT` says so. To get the flux in a region, sum surface brightness times the pixel area (`PIXAR_A2`). Velocity and dispersion maps are averages too, with each fibre weighted by its own velocity error, and come out on exactly the same grid.

Maps and cubes come out in the standard sky orientation, North up and East left.

Pixels share fibres — at 9 arcsec pixels each fibre reaches about fifteen of them — so neighbouring pixels are correlated. `NEFF`, the effective number of fibres averaged into each pixel, is the honest count; use the per-fibre catalogue for statistics.

## What is in the package

Reading and representing the data:

- **io_readers** — the FiberSet container that everything else speaks: fluxes, inverse variances, wavelengths, fibre positions, and a metadata dictionary for anything else you want to carry along.
- **io_lvm** — readers for LVM reduced spectra and DAP files. These work out which fibres are science fibres and which are healthy from the file itself, so a map does not depend on an external fibre map that may have changed since the exposure. Every fibre in the input is recorded as kept or rejected, and the headers note which column supplied the decision.
- **constants** — the instrument numbers, in one place so nothing else has to own them.

Building:

- **geometry** — the pixel grid, the inside-the-field mask, and the celestial WCS.
- **kernels** — the kernel weights and the two normalisations, and the effective number of fibres per pixel.
- **projection** — what both builders share: the setup, the projection itself, the bad-value handling and the mask.
- **cube_build** — three-dimensional cubes.
- **mapcat_build** — emission-line maps, kinematic maps, and a per-fibre catalogue written alongside them.

Afterwards:

- **ratio** — line-ratio maps with propagated errors.
- **regions** — pick fibres out by circle or polygon and coadd their spectra.
- **mosaic** — combine overlapping pointings onto a common grid.
- **healpix_build** — move maps and cubes onto a HEALPix grid, and merge and plot the results.
- **diagnostics** — a validation suite to run on anything the builders produce. It checks the defining property of the operator (a uniform sky comes back exactly), that the operator and its adjoint agree, that no fibre was lost and that every flagged voxel has zero inverse variance, and reports the flux budget.
- **plotting** — quick-look figures for maps, cubes and fibre catalogues.

The two builders can also be run from the command line.

## Layout

The package itself lives in the `ifuCube` directory. A worked tutorial on the
Helix Nebula, from downloading the data through to maps, ratios, kinematics
and a cube, is in `notebooks`. It runs on the public LVM preview released with
SDSS DR20, and its second section fetches the data for you, so there is nothing
to arrange beforehand.

## Installing

Clone the repository and, from its root, install it in editable mode with
`pip install -e .` — after that the package imports from anywhere, and changes
to the source take effect without reinstalling. The optional dependency groups
below can be added with `pip install -e ".[all]"`.

## Requirements

NumPy, SciPy and Astropy are needed. Reading LVM files additionally needs polars and PyYAML, and reading DAP files in particular needs the LVM DAP package, which is not on PyPI — install it with `pip install --no-deps git+https://github.com/sdss/lvmdap.git`. Use `--no-deps`, because it pins an exact older matplotlib and pulls a long chain of fitting libraries the file reader does not use. Nothing else in the package needs it: reduced spectra, building, diagnostics and plotting all work without it. Plotting needs matplotlib, the HEALPix step needs astropy-healpix, and mosaicking needs reproject. All of these are imported only where they are used, so a machine that just builds cubes and writes FITS does not need a plotting stack.

## Known issues

A footprint centroid is computed as a plain mean of longitudes in the HEALPix crossmatch, which is wrong for a field straddling RA = 0. The mosaic coadd reopens every input file once per wavelength plane, which is far more reads than necessary and worth fixing before running a large mosaic.

## Licence

MIT, so you are free to use, modify and redistribute it, including in your own
pipeline. If it is useful in published work, `CITATION.cff` gives a citation and
GitHub's "Cite this repository" button will format it for you.

## Reference

Drory et al. 2024, AJ 168, 198, for the LVM instrument.
