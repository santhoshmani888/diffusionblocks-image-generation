"""Paired evaluation across saved training checkpoints. No model updates."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REGIONS = ("high", "mid", "low")
EPOCHS = (10, 60, 100)
MODELS = ("baseline", *REGIONS)


def metrics(means):
    """Last axis contains baseline, high, mid and low specialist means."""
    rows = []
    for i in range(3):
        row = means[..., i, :]
        assigned = row[..., i + 1]
        other = np.delete(row[..., 1:], i, axis=-1).min(axis=-1)
        rows.append(np.stack((100 * (1 - assigned / row[..., 0]),
                              100 * (1 - assigned / other)), axis=-1))
    return np.stack(rows, axis=-2)


def summarize(losses, out, repeats=2000):
    """Axes: checkpoint, evaluation seed, region, image, predictor."""
    x = losses.astype(np.float64).mean(axis=1)
    if not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("Losses must be finite and positive")
    means = x.mean(axis=2)
    point = metrics(means)
    # Sample image IDs jointly, keeping the entire paired trajectory together.
    rng = np.random.default_rng(1701)
    n = x.shape[2]
    draws = []
    for start in range(0, repeats, 100):
        size = min(100, repeats - start)
        weights = rng.multinomial(n, np.full(n, 1/n), size=size) / n
        draws.append(metrics(np.einsum("bi,erim->berm", weights, x)))
    draws = np.concatenate(draws)
    ci = np.percentile(draws, (2.5, 97.5), axis=0)
    delta = draws[:, -1] - draws[:, 0]
    change_ci = np.percentile(delta, (2.5, 97.5), axis=0)
    with (out / "summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["epoch_label", "region", *MODELS, "gain_pct", "gain_lo",
                    "gain_hi", "margin_pct", "margin_lo", "margin_hi"])
        for e, epoch in enumerate(EPOCHS):
            for r, region in enumerate(REGIONS):
                gain, margin = point[e, r]
                w.writerow([epoch, region, *means[e, r], gain, *ci[:, e, r, 0],
                            margin, *ci[:, e, r, 1]])
                print(f"{epoch:3} {region:4} gain {gain:+.2f}% "
                      f"[{ci[0,e,r,0]:+.2f}, {ci[1,e,r,0]:+.2f}] "
                      f"margin {margin:+.2f}%")
    with (out / "changes.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["region", "metric", "change_100_minus_10_pp", "lo", "hi"])
        for r, region in enumerate(REGIONS):
            for j, name in enumerate(("gain", "margin")):
                w.writerow([region, name, point[-1,r,j] - point[0,r,j],
                            *change_ci[:,r,j]])
    return means, point, ci


def plot(out, from_csv=False):
    out = Path(out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if from_csv:
        with (out / "summary.csv").open() as stream:
            rows = {(int(row["epoch_label"]), row["region"]): row
                    for row in csv.DictReader(stream)}

        def read_fields(fields):
            return np.array([[[float(rows[e, r][k]) for k in fields]
                              for r in REGIONS] for e in EPOCHS])

        means = read_fields(MODELS)
        point = read_fields(("gain_pct", "margin_pct"))
        ci = np.stack([read_fields(("gain_lo", "margin_lo")),
                       read_fields(("gain_hi", "margin_hi"))])
    else:
        with np.load(out / "losses.npz") as data:
            means, point, ci = summarize(data["losses"], out)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for ax, epoch, matrix in zip(axes, EPOCHS, means.transpose(0, 2, 1)):
        im = ax.imshow(matrix, vmin=0, vmax=means.max(), cmap="Blues")
        ax.set(xticks=range(3), xticklabels=REGIONS, yticks=range(4),
               yticklabels=MODELS, title=f"Checkpoint {epoch}", xlabel="Noise region")
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, f"{v:.4f}", ha="center", va="center",
                    color="white" if v > means.max() * .6 else "black")
    fig.colorbar(im, ax=axes, label="Weighted EDM loss")
    fig.savefig(out / "loss.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for j, ax in enumerate(axes):
        ax.axhline(0, color="gray", lw=.8)
        for r, name in enumerate(REGIONS):
            positions = np.array(EPOCHS) + (r-1)*1.4
            line, = ax.plot(positions, point[:,r,j], "o-", label=name)
            ax.vlines(positions, *ci[:,:,r,j], color=line.get_color())
        ax.set(xticks=EPOCHS, xlabel="Checkpoint label", ylabel="Percent",
               title=("Gain over baseline", "Margin over best other specialist")[j])
        ax.legend()
    fig.savefig(out / "trajectory.png", dpi=180)
    plt.close(fig)


def evaluate(args):
    import torch
    from dblocks.data import get_cifar10_loader
    from dblocks.edm import edm_training_loss
    from dblocks.export_samples import load_denoiser
    from dblocks.noise import equal_probability_boundaries, sample_truncated_lognormal
    from dblocks.train import get_device

    paths = [[args.root / f"{mode}_{epoch}epochs.pt" for mode in ("baseline", "blocks")]
             for epoch in EPOCHS]
    for pair in paths:
        for path in pair:
            if not path.is_file():
                raise FileNotFoundError(path)
    args.out.mkdir(parents=True, exist_ok=False)
    device = get_device()
    n = args.images
    dataset = get_cifar10_loader(train=False).dataset
    ids = np.random.default_rng(731).permutation(len(dataset))[:n]
    images, labels = zip(*(dataset[int(i)] for i in ids))
    clean, labels = torch.stack(images), torch.tensor(labels)
    bounds = equal_probability_boundaries(3)
    intervals = list(zip(bounds, bounds[1:]))[::-1]
    losses = np.empty((3, len(args.seeds), 3, n, 4), dtype=np.float32)
    sigma_log = np.empty((len(args.seeds), 3, n), dtype=np.float32)
    manifest = dict(epochs=EPOCHS, regions=REGIONS, models=MODELS, seeds=args.seeds,
                    images=n, batch=args.batch, torch=str(torch.__version__),
                    numpy=np.__version__, device=str(device), intervals=intervals,
                    dataset="CIFAR-10 test", selection_seed=731, checkpoints=[],
                    input_sha256={})
    with torch.inference_mode():
        for e, pair in enumerate(paths):
            loaded = [load_denoiser(mode, path, device)
                      for mode, path in zip(("baseline", "blocks"), pair)]
            models = [loaded[0][0], *loaded[1][0].blocks.denoisers]
            for path, (_, _, step) in zip(pair, loaded):
                with path.open("rb") as f:
                    checksum = hashlib.file_digest(f, "sha256").hexdigest()
                manifest["checkpoints"].append(dict(file=path.name, step=step, sha256=checksum))
                print(path.name, "step", step, flush=True)
            for k, seed in enumerate(args.seeds):
                for r, (lo, hi) in enumerate(intervals):
                    # Draw once on CPU before batching. Replay identically at each epoch.
                    torch.default_generator.manual_seed(3*seed + r)
                    sigma = sample_truncated_lognormal(n, lo, hi, device="cpu")
                    eps = torch.randn_like(clean)
                    sigma_log[k,r] = sigma.numpy()
                    h = hashlib.sha256()
                    for tensor in (clean, labels, sigma, eps):
                        h.update(tensor.numpy().tobytes())
                    key = f"{seed}/{REGIONS[r]}"
                    if manifest["input_sha256"].setdefault(key, h.hexdigest()) != h.hexdigest():
                        raise RuntimeError(f"Unpaired inputs for {key}")
                    for start in range(0, n, args.batch):
                        sl = slice(start, start + args.batch)
                        x, y, s, z = [v[sl].to(device) for v in (clean, labels, sigma, eps)]
                        values = torch.stack([
                            edm_training_loss(model.eval(), x, y, sigmas=s,
                                              epsilon=z, reduction="none")
                            for model in models], dim=1)
                        losses[e,k,r,sl] = values.cpu().numpy()
                print(f"Checkpoint {EPOCHS[e]} seed {seed} complete", flush=True)
            del models, loaded
    np.savez_compressed(args.out / "losses.npz", losses=losses, image_ids=ids,
                        labels=labels.numpy(), sigmas=sigma_log)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summarize(losses, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--images", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 47, 71, 97])
    plots = parser.add_mutually_exclusive_group()
    plots.add_argument("--plot-only", action="store_true")
    plots.add_argument("--plot-summary", action="store_true",
                       help="Draw figures from summary.csv without running inference")
    args = parser.parse_args()
    if args.plot_only or args.plot_summary:
        plot(args.out, from_csv=args.plot_summary)
    elif (not args.root or not 1 <= args.images <= 10000 or args.batch < 1
          or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0):
        parser.error("Supply --root, 1-10000 images, positive batch and unique nonnegative seeds")
    else:
        evaluate(args)
