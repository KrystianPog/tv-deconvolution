"""Run TV deconvolution on every test image for several kernels and noise types.

Run from the repository root:

    python -m examples.run_experiments                 # all images, all scenarios
    python -m examples.run_experiments --example       # one figure for the README
    python -m examples.run_experiments --tune          # pick lambda per image/scenario
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tvdc import (
    degrade,
    disk_kernel,
    motion_blur_kernel,
    psnr,
    ssim,
    tv_deconvolve,
)
from tvdc.io import list_images, load_grayscale
from tvdc.plotting import plot_comparison

KERNELS = {"disk": disk_kernel, "motion": motion_blur_kernel}
NOISES = ("laplace", "poisson", "impulse")
MODELS = ("laplace", "poisson")

# Default lambda for each (noise in the data, noise model of the solver).
LAMBDAS = {
    ("laplace", "laplace"): 60.0,
    ("laplace", "poisson"): 500.0,
    ("poisson", "laplace"): 15.0,
    ("poisson", "poisson"): 200.0,
    ("impulse", "laplace"): 160.0,
    ("impulse", "poisson"): 50.0,
}
TUNE_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)


def restore(observed, truth, kernel, noise, model, tune):
    """Deconvolve ``observed``; returns ``(restored, lambda_used)``."""
    base = LAMBDAS[(noise, model)]
    if not tune:
        return tv_deconvolve(observed, kernel, base, noise=model), base

    candidates = [
        (psnr(truth, u), lamb, u)
        for lamb in (base * factor for factor in TUNE_FACTORS)
        for u in [tv_deconvolve(observed, kernel, lamb, noise=model)]
    ]
    _, lamb, u = max(candidates, key=lambda c: c[0])

    return u, lamb


def run_scenario(image, name, kernel_name, noise, out_dir, seed, tune):
    """Run one image/kernel/noise combination; return the metrics rows."""
    kernel = KERNELS[kernel_name]()
    observed = degrade(image, kernel, noise, seed=seed)

    restored, rows = {}, []
    rows.append(
        dict(
            image=name,
            kernel=kernel_name,
            noise=noise,
            model="observed",
            lamb="",
            psnr=psnr(image, observed),
            ssim=ssim(image, observed),
        )
    )
    for model in MODELS:
        u, lamb = restore(observed, image, kernel, noise, model, tune)
        restored[f"{model.capitalize()} model, lambda={lamb:g}"] = u
        rows.append(
            dict(
                image=name,
                kernel=kernel_name,
                noise=noise,
                model=model,
                lamb=lamb,
                psnr=psnr(image, u),
                ssim=ssim(image, u),
            )
        )

    fig = plot_comparison(
        image,
        observed,
        restored,
        observed_title=f"{kernel_name} blur + {noise} noise",
    )
    fig.savefig(out_dir, dpi=120)
    plt.close(fig)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--images", type=Path, default=Path("data/test_images"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tune", action="store_true", help="oracle search for lambda")
    parser.add_argument(
        "--example",
        action="store_true",
        help="only run the first image (disk blur, Laplace noise) and "
        "save it as docs/images/example.png",
    )
    args = parser.parse_args()

    paths = list_images(args.images)
    if not paths:
        raise SystemExit(
            f"No images found in {args.images}. See data/test_images/README.md."
        )

    if args.example:
        path = paths[0]
        target = Path("docs/images/example.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        image = load_grayscale(path)
        run_scenario(image, path.stem, "disk", "laplace", target, args.seed, args.tune)
        print(f"Saved {target}")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for path in paths:
        image = load_grayscale(path)
        for kernel_name in KERNELS:
            for noise in NOISES:
                target = args.out / f"{path.stem}_{kernel_name}_{noise}.png"
                rows = run_scenario(
                    image, path.stem, kernel_name, noise, target, args.seed, args.tune
                )
                all_rows.extend(rows)
                summary = ", ".join(f"{r['model']}: {r['psnr']:.2f} dB" for r in rows)
                print(f"{path.stem:12s} {kernel_name:6s} {noise:8s} {summary}")

    with open(args.out / "metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image", "kernel", "noise", "model", "lamb", "psnr", "ssim"],
        )
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Wrote figures and metrics to {args.out}/")


if __name__ == "__main__":
    main()
