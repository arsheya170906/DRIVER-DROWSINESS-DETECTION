"""MRL Eye Dataset loading, caching and subject-independent splitting."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config

# MRL filename: sSSSS_IIIII_gender_glasses_eyestate_reflections_lighting_sensor.png
# gender 0 male/1 female | glasses 0 no/1 yes | eyestate 0 closed/1 open
# reflections 0 none/1 low/2 high | lighting 0 bad/1 good | sensor 01/02/03
META_FIELDS = ("subject", "gender", "glasses", "reflections", "lighting", "sensor")


def parse_name(name: str) -> dict:
    p = Path(name).stem.split("_")
    if len(p) != 8:
        raise ValueError(f"Not an MRL filename: {name}")
    return dict(
        subject=int(p[0][1:]), gender=int(p[2]), glasses=int(p[3]), label=int(p[4]),
        reflections=int(p[5]), lighting=int(p[6]), sensor=int(p[7]),
    )


def _load_one(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Cannot read {path}")
    return cv2.resize(img, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)


def build_cache(dataset_dir: Path = config.DATASET_DIR, out: Path = config.CACHE_FILE,
                force: bool = False) -> Path:
    """Read every PNG once, resize, and store as one compressed npz (images + metadata)."""
    if out.exists() and not force:
        return out
    files = sorted(p for p in Path(dataset_dir).rglob("*.png"))
    if not files:
        raise FileNotFoundError(f"No PNG files under {dataset_dir}. Set MRL_DATASET_DIR.")
    metas = [parse_name(p.name) for p in files]
    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs = list(ex.map(_load_one, files))
    arrays = {k: np.array([m[k] for m in metas], dtype=np.int16) for k in ("label", *META_FIELDS)}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=np.stack(imgs).astype(np.uint8), **arrays)
    return out


@dataclass
class Dataset:
    X: np.ndarray            # (N, S, S) uint8
    y: np.ndarray            # (N,) 0 closed / 1 open
    meta: dict               # field -> (N,) int array

    def subset(self, idx: np.ndarray) -> "Dataset":
        return Dataset(self.X[idx], self.y[idx], {k: v[idx] for k, v in self.meta.items()})

    def __len__(self) -> int:
        return len(self.y)


def load_cache(path: Path = config.CACHE_FILE) -> Dataset:
    z = np.load(path)
    return Dataset(z["X"], z["label"].astype(np.int64), {k: z[k] for k in META_FIELDS})


def make_splits(subjects: np.ndarray, seed: int = config.SEED) -> dict:
    """Split by *person*: no subject appears in more than one split."""
    uniq = np.unique(subjects)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    nt, nv = config.N_TEST_SUBJECTS, config.N_VAL_SUBJECTS
    return {
        "test": sorted(int(s) for s in uniq[:nt]),
        "val": sorted(int(s) for s in uniq[nt:nt + nv]),
        "train": sorted(int(s) for s in uniq[nt + nv:]),
    }


def get_splits(ds: Dataset, path: Path = config.SPLIT_FILE) -> dict[str, Dataset]:
    if path.exists():
        sp = json.loads(path.read_text())
    else:
        sp = make_splits(ds.meta["subject"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sp, indent=2))
    return {k: ds.subset(np.where(np.isin(ds.meta["subject"], v))[0]) for k, v in sp.items()}
