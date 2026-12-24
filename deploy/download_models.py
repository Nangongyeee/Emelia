#!/usr/bin/env python3
"""Download Emelia deployment checkpoints from Hugging Face Hub."""
import argparse
from pathlib import Path

DEPLOY_DIR = Path(__file__).resolve().parent
DEFAULT_REPO = "yeager1225/Emelia"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=DEFAULT_REPO, help=f"Hugging Face repo ID (default: {DEFAULT_REPO})")
    p.add_argument("--out", type=Path, default=DEPLOY_DIR / "models", help="Local destination folder")
    args = p.parse_args()

    from huggingface_hub import hf_hub_download

    args.out.mkdir(parents=True, exist_ok=True)
    try:
        hf_hub_download(repo_id=args.repo, filename="config.json")
    except Exception:
        pass

    for rel in ["checkpoints/emelia_g1_policy.onnx"]:
        try:
            local = hf_hub_download(
                repo_id=args.repo,
                filename=rel,
                local_dir=str(args.out.parent),
                local_dir_use_symlinks=False,
            )
            dst = args.out / Path(rel).name
            if Path(local).resolve() != dst.resolve():
                import shutil
                shutil.copy2(local, dst)
            print(f"Downloaded: {dst}")
        except Exception as e:
            if rel.endswith(".onnx"):
                raise
            print(f"Optional file skipped ({rel}): {e}")


if __name__ == "__main__":
    main()
