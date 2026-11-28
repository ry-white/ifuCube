# ifuCube

A Python pipeline that turns row-stacked fiber spectra into surface-brightness data cubes and emission-line maps. It was written for the SDSS-V Local Volume Mapper, but nothing about the method is specific to LVM and it should work for any fiber IFU.

## How it works

LVM observes with 1801 fibers of 35.3 arcsec diameter on a 37 arcsec hexagonal lattice. The fibers cover only about 83 per cent of the sky and are not on a rectangular grid, so turning fiber spectra into an image is a resampling problem.

Each fiber is given a Gaussian kernel, and the weights from every fiber to every nearby pixel go into one sparse matrix. By default each pixel's weights sum to one, so a pixel is a weighted average of the surface brightness of the fibers around it (each fiber's flux divided by its aperture area). The value in a pixel is therefore the sky surface brightness itself. A uniform sky comes back exactly, the gaps between fibers are interpolated rather than left dark, and there is no fill-factor correction to apply.

The older normalization is still available with `norm="column"`. It spreads each fiber's flux over pixels so the cube's total equals the detected flux exactly, but it reads about 0.83 of the true brightness on smooth emission. Use it only if you need an exact flux budget.

## Bad fibers and the mask

Fibers the reduction rejected are left out, and the pixels around them become the average of the surviving neighbors. Bad values inside good fibers (a cosmic ray, a dead column, a failed line fit) are left out plane by plane, and the average is taken over the good fibers only.

Because the result always looks like sky, the image alone does not show where data was missing. The coverage map does: it records how much real fiber weight reached each pixel, and it drops to about a quarter at the center of a missing fiber.

A voxel is flagged in the `MASK` extension when less than half of its normal sampling was actually measured (`min_cov=0.5`), and its inverse variance is set to zero on disk. Any inverse-variance-weighted step, such as a fit, a mosaic or a HEALPix average, then skips it automatically. The flux value is kept so figures still look right. The header names each mask bit.

## Units and conventions

- Cubes and maps are surface brightness, in flux per square arcsecond, both in memory and on disk.
- LVM spectra are rescaled on read to units of 10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹, so the inverse variance fits in float32. `BUNIT` records this.
- To get the flux in a region, sum surface brightness times the pixel area (`PIXAR_A2`).
- Velocity and dispersion maps are averages too, with each fiber weighted by its velocity error, on the same grid.
- Images come out North up, East left.
- Neighboring pixels share fibers, so they are correlated. `NEFF` gives the effective number of fibers in each pixel; use the per-fiber catalogue for statistics.

## What is in the package

Reading the data:

- **io_readers**: the FiberSet container that everything else uses.
- **io_lvm**: readers for LVM reduced spectra and DAP files. They decide which fibers are good science fibers from the file itself, and record every fiber as kept or rejected.
- **constants**: instrument numbers and mask bits.

Building:

- **geometry**: the pixel grid, the footprint mask and the WCS.
- **kernels**: the kernel weights, the two normalizations, and the effective number of fibers per pixel.
- **projection**: the steps both builders share, including bad-value handling and the mask.
- **cube_build**: 3D cubes.
- **mapcat_build**: emission-line maps, kinematic maps, and a per-fiber catalogue.

Afterwards:

- **ratio**: line-ratio maps with propagated errors.
- **regions**: select fibers by circle or polygon and coadd their spectra.
- **mosaic**: combine overlapping pointings onto one grid.
- **healpix_build**: move maps and cubes onto HEALPix, merge them, and plot the results.
- **diagnostics**: checks for anything the builders produce. They confirm that a uniform sky comes back exactly, that the operator and its adjoint agree, that no fiber was lost, and that every flagged voxel has zero inverse variance. They also report the flux budget.
- **plotting**: quick-look figures for maps, cubes and fiber catalogues.

The two builders can also be run from the command line.

## Layout

The package is in `ifuCube`. A worked tutorial on the Helix Nebula, from downloading the data through maps, line ratios, kinematics and a cube, is in `notebooks`. It uses the public LVM data released with SDSS DR20 and downloads it for you.

## Installing

Clone the repository and run `pip install -e .` from its root. The package then imports from anywhere, and changes to the source take effect without reinstalling. Use `pip install -e ".[all]"` to add the optional dependencies.

## Requirements

NumPy, SciPy and Astropy are required. Reading LVM files also needs polars and PyYAML. Reading DAP files needs the LVM DAP package, which is not on PyPI; install it with `pip install --no-deps git+https://github.com/sdss/lvmdap.git`. The `--no-deps` matters, because it otherwise pins an old matplotlib and installs fitting libraries the reader does not use. Plotting needs matplotlib, the HEALPix step needs astropy-healpix, and mosaicking needs reproject. Each is imported only where it is used.

## Known issues

- The HEALPix crossmatch takes a plain mean of longitudes for a footprint's center, which is wrong for a field that crosses RA = 0.
- The mosaic coadd reopens every input file once per wavelength plane, which is slow for large mosaics.

## Licence

MIT. If you use it in published work, `CITATION.cff` gives a citation, and GitHub's "Cite this repository" button formats it for you.

## Reference

Drory et al. 2024, AJ 168, 198, for the LVM instrument.
