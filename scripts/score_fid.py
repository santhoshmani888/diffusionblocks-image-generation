"""Score an existing CIFAR-10 export in the dedicated Clean-FID environment."""
import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path


def validate(folder):
    data = json.loads((folder / "metadata.json").read_text())
    if data["num_images"] != 50000 or data["class_counts"] != [5000] * 10:
        raise ValueError("Expected a class-balanced 50k export")
    if data["mode"] not in ("baseline", "blocks"):
        raise ValueError("Unknown model mode")
    files = [f for f in folder.rglob("*") if f.is_file() and f.name != "metadata.json"]
    if len(files) != 50000 or any(f.parent != folder or f.suffix != ".png" for f in files):
        raise ValueError("Use a folder containing only metadata.json and 50,000 PNGs")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--split", choices=["train", "test"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke:
        if not (args.folder and args.split and args.out):
            parser.error("Supply a folder, --split and --out, or use --smoke")
        if args.out.exists() or args.out.resolve().is_relative_to(args.folder.resolve()):
            parser.error("Choose a new output file outside the image folder")
        data = validate(args.folder)
        args.out.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from cleanfid import fid
    from cleanfid.features import build_feature_extractor

    device = torch.device("cpu")
    if not callable(getattr(torch.jit, "load", None)):
        parser.error("Missing torch.jit.load. See environments/README.md")
    if args.smoke:
        build_feature_extractor(mode="clean", device=device, use_dataparallel=False)
        print("Inception load: PASS")
        return
    score = float(fid.compute_fid(
        str(args.folder), dataset_name="cifar10", dataset_res=32,
        dataset_split=args.split, mode="clean", device=device, batch_size=32,
        num_workers=0, use_dataparallel=False,
    ))
    if not math.isfinite(score):
        raise ValueError("Non-finite Clean-FID")
    result = {key: data[key] for key in
              ("num_images", "checkpoint_step", "seed", "schedule", "num_steps", "cfg_scale")}
    result.update(model=data["mode"], dataset="cifar10", reference_split=args.split,
                  mode="clean", device="cpu", fid=score,
                  versions={p: version(p) for p in
                            ("clean-fid", "torch", "torchvision", "numpy", "scipy")})
    for key in ("input_protocol", "input_sha256"):
        if key in data:
            result[key] = data[key]
    print(f"{args.split} Clean-FID: {score:.6f}")
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
