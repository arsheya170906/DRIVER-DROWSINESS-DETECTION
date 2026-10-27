"""Train an eye-state classifier.

    python scripts/train.py --arch eyenet --name eyenet
    python scripts/train.py --arch eyenet --name eyenet_nophoto --no-photometric
    python scripts/train.py --arch baseline --name baseline --no-photometric
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drowsy import data, train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arch", choices=["baseline", "eyenet"], default="eyenet")
ap.add_argument("--name", required=True)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--seed", type=int, default=42, help="training seed (the person-level split is fixed separately)")
ap.add_argument("--no-photometric", action="store_true",
                help="geometric augmentation only (like the reference repo)")
a = ap.parse_args()

data.build_cache()
train.train(a.arch, a.name, photometric=not a.no_photometric, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed)
