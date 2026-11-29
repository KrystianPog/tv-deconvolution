# Total Variation Deconvolution using Split Bregman

A NumPy/SciPy implementation of Total Variation (TV) image deconvolution solved with the
Split Bregman method, with data-fidelity terms for **Laplace** (L1) and **Poisson** noise. It is
based on the IPOL article
[Total Variation Deconvolution using Split Bregman](https://www.ipol.im/pub/art/2012/g-tvdc/).

![Example result](docs/images/example.png)

Given a blurred and noisy image `f` and a known blur kernel `K`, the solver minimizes

```
TV(u) + lamb * F(K u, f)
```

with the constraints `d = grad u` and `z = K u` handled by Split Bregman. The `u` subproblem is
solved exactly in the Fourier domain (with symmetric extension, i.e. reflective boundaries), and the
`d` and `z` subproblems have closed-form shrinkage solutions.

## Installation

```bash
git clone https://github.com/KrystianPog/tv-deconvolution
cd tv-deconvolution
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Requires Python 3.10+.

## Quick start

Run Python from the repository root (the package is not installed, it is imported from the current folder):

```python
from tvdc import degrade, disk_kernel, psnr, tv_deconvolve
from tvdc.io import load_grayscale

image = load_grayscale("data/test_images/my_image.png")   # float array in [0, 255]
kernel = disk_kernel(radius=7)

observed = degrade(image, kernel, noise="laplace", seed=0)   # blur + noise
restored = tv_deconvolve(observed, kernel, lamb=60, noise="laplace")

print(psnr(image, observed), "->", psnr(image, restored))
```

For access to the convergence history use the class directly:

```python
from tvdc import TVDeconvolution

solver = TVDeconvolution(observed, kernel, lamb=60, noise="laplace", max_iter=200)
restored = solver.solve()
print(solver.n_iter, solver.converged, solver.history[-1])
```

A guided walkthrough is in [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

## Parameters

| Parameter | Default | Meaning |
| --------- | ------- | ------- |
| `lamb` | required | Weight of the data term. Larger values smooth less. |
| `noise` | `"laplace"` | Data model of the solver: `"laplace"` (L1, robust to outliers) or `"poisson"`. |
| `tol` | `‖f‖₂ / 1000` | Stop when `‖u_k − u_{k−1}‖₂ < tol`. |
| `max_iter` | `100` | Maximum number of iterations. |
| `gamma_1` | `5.0` | Penalty weight of `d = grad u`. |
| `gamma_2` | `8.0` | Penalty weight of `z = K u`. |


### Choosing `lamb`

The two models have different fidelity terms, so they need very different values of `lamb`, and
the best value also depends on the noise level. As a starting point, these values worked well on
a test image with a 15×15 blur, `Laplace(scale=2)` noise, Poisson noise (pixel values as means)
and 10% random-valued impulse noise:

| Noise in the data | `noise="laplace"` | `noise="poisson"` |
| ----------------- | ----------------- | ----------------- |
| Laplace           | ~60               | ~500              |
| Poisson           | ~15               | ~200              |
| Impulse           | ~160              | ~50               |

The Laplace (L1) model is the right choice for impulse noise; the Poisson model does not remove
it. Treat these numbers as starting points and tune them for your data.

## Reproducing the experiments

Put test images in `data/test_images/`:

```bash
python -m examples.run_experiments            # every image x {disk, motion} x {laplace, poisson, impulse}
python -m examples.run_experiments --tune     # oracle search for lamb (uses the clean image)
python -m examples.run_experiments --example  # writes docs/images/example.png for this README
```

Figures and a `metrics.csv` (PSNR and SSIM for every run) are written to `results/`.

## Project layout

```
tvdc/
    kernels.py       disk and motion blur kernels
    operators.py     gradient, divergence, symmetric padding, Laplacian in Fourier domain
    solver.py        TVDeconvolution class and tv_deconvolve()
    degradation.py   blur + Laplace / Poisson / impulse noise (seeded)
    metrics.py       PSNR and SSIM
    io.py            image loading helpers
    plotting.py      comparison figure
examples/run_experiments.py
notebooks/demo.ipynb
```
