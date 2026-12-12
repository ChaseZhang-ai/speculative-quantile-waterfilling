"""CPU checks for the public release. Run with python -B verify.py [--refit]."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data/archive"
E004 = ROOT / "results/e004"


def run(*args):
    return subprocess.check_output([sys.executable, "-B", *args], cwd=ROOT, text=True)


def check_archive():
    import numpy as np
    sys.path.insert(0, str(E004))
    import b8_reference

    bank = json.loads((ARCHIVE / "prompts_160.json").read_text())
    fit = [i for i, p in enumerate(bank) if p["split"] == "pilot"]
    test = [i for i, p in enumerate(bank) if p["split"] == "formal"]
    with (E004 / "replay_prompt_scores.csv").open(newline="") as f:
        expected = {(r["family"], r["regime"], r["policy"], int(r["prompt_idx"])):
                    float(r["overlap_sum"]) for r in csv.DictReader(f)
                    if r["panel"] == "formal" and r["policy"] in ("EQWF B8", "KL-Mean B8")}
    for pair in ("qwen25", "qwen3", "r1_qwen", "olmo2"):
        for regime, temp in (("t05", 0.5), ("t10", 1.0)):
            ref = b8_reference.rebuild(ARCHIVE / f"{pair}_corpus.npz", fit, test,
                                       temp, 64, 1e-12, 1e-10)
            for arm, name in (("eq", "EQWF B8"), ("kl", "KL-Mean B8")):
                sums = np.bincount(ref["keys"][:, 0], weights=ref["overlap"][arm])
                np.testing.assert_allclose(sums[test], [expected[pair, regime, name, i]
                                                        for i in test], rtol=0, atol=1e-8)
            print("B8 reference passed", pair, regime, flush=True)
            del ref


def check_fresh():
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        for file in (ROOT / "data/fresh").iterdir():
            if file.suffix in (".npz", ".json"):
                shutil.copyfile(file, Path(folder) / file.name)
        run("experiments/run_fresh_replication.py", "--mode", "analyze",
            "--archive-prompts", ARCHIVE / "prompts_160.json", "--out-dir", folder)
        for name in ("fresh_frozen_fits.json", "fresh_prompt_scores.csv"):
            if (Path(folder) / name).read_bytes() != (ROOT / "results/fresh" / name).read_bytes():
                raise ValueError(f"{name} differs. Check NumPy, platform and floating-point precision.")
        print("Fresh fits and prompt scores match byte for byte.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path}")
    actual = run("paper/reproduce_tables.py", "results/e004", "--fresh", "results/fresh")
    if actual != (ROOT / "results/tables.txt").read_text():
        raise ValueError("Table output differs from results/tables.txt")
    print("Release checksums and all printed table values match.", flush=True)
    if args.refit:
        check_fresh()
        check_archive()
