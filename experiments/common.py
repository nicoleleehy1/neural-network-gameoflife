"""Shared bits for the experiment runners: parallel training and json output."""

import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from life.model import train  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
WEIGHTS = os.path.join(ROOT, "weights")


def _run(kw):
    return train(**kw)


def run_all(jobs, workers=None):
    """Train one network per job dict, in parallel."""
    workers = workers or min(os.cpu_count() or 2, 8)
    with Pool(workers) as pool:
        return pool.map(_run, jobs)


def save(name, payload, folder=RESULTS):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {os.path.relpath(path, ROOT)}")
    return path


def load(name, folder=RESULTS):
    with open(os.path.join(folder, name)) as fh:
        return json.load(fh)


def strip_weights(results):
    """Results without the weight lists, for the summary files the site reads."""
    return [{k: v for k, v in r.items() if k != "weights"} for r in results]
