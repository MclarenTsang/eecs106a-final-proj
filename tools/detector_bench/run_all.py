"""Run every adapter variant through run_bench.py, one process at a time.

    python run_all.py --sets reachy overhead --devices cpu cuda

Reads FAMILY, VENV and VARIANTS from each adapters/*.py with ast (no import),
picks that adapter's interpreter and runs run_bench.py once per
variant x device x set. Adapters whose name starts with "_" are skipped unless
--only matches them. Existing results are kept unless --force. Each run's
output goes to DATA/results/<set>/logs/; failed runs are listed with the last
30 lines of their log in DATA/results/<set>/failures.json.
"""
import argparse
import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common  # noqa: E402


def read_adapter(path):
    """FAMILY, VENV and VARIANTS of an adapter file, read as literals."""
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        else:
            continue
        if isinstance(target, ast.Name) and target.id in ("FAMILY", "VENV", "VARIANTS"):
            found[target.id] = ast.literal_eval(node.value)
    missing = {"FAMILY", "VENV", "VARIANTS"} - set(found)
    if missing:
        raise ValueError(f"missing {sorted(missing)}")
    return found


def interpreter(venv):
    if venv == "shared":
        return common.DATA / "venv" / "Scripts" / "python.exe"
    return common.DATA / "venvs" / venv / "Scripts" / "python.exe"


def tail(path, n=30):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-n:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", default=["reachy", "overhead"])
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda"], choices=["cpu", "cuda"])
    parser.add_argument("--only", help="run only adapter/variant names containing this")
    parser.add_argument("--force", action="store_true", help="rerun results that exist")
    parser.add_argument("--timeout", type=float, default=900, help="seconds per run")
    parser.add_argument("--labels-dir", default=str(HERE / "labels"))
    args = parser.parse_args()

    for name in args.sets:
        if not (common.DATA / "frames" / name).is_dir():
            sys.exit(f"no frame set {common.DATA / 'frames' / name}")

    runs = []  # (adapter, variant, family, python) or (adapter, None, None, error)
    for path in sorted((HERE / "adapters").glob("*.py")):
        name = path.stem
        if name.startswith("_") and not (args.only and args.only in name):
            continue
        try:
            spec = read_adapter(path)
        except (SyntaxError, ValueError) as exc:
            runs.append((name, None, None, f"cannot read adapter: {exc}"))
            continue
        for variant in spec["VARIANTS"]:
            if args.only and args.only not in f"{name}/{variant}":
                continue
            runs.append((name, variant, spec["FAMILY"], interpreter(spec["VENV"])))

    env = dict(os.environ, DETBENCH_DATA=str(common.DATA), PYTHONIOENCODING="utf-8")
    failures = {}
    for name in args.sets:
        path = common.DATA / "results" / name / "failures.json"
        failures[name] = json.loads(path.read_text()) if path.exists() else {}

    jobs = [(r, device, name) for r in runs for device in args.devices for name in args.sets]
    for i, ((adapter, variant, family, python), device, set_name) in enumerate(jobs, 1):
        key = f"{adapter}__{variant}__{device}"
        out_dir = common.DATA / "results" / set_name
        result = out_dir / f"{key}.json"
        head = f"[{i}/{len(jobs)}] {adapter}/{variant} {device} {set_name}:"
        if variant is None:
            failures[set_name][f"{adapter}__{device}"] = {"reason": python, "tail": []}
            print(f"{head} FAILED {python}", flush=True)
            continue
        if result.exists() and not args.force:
            failures[set_name].pop(key, None)
            print(f"{head} skip (result exists)", flush=True)
            continue
        if not python.exists():
            failures[set_name][key] = {"reason": f"interpreter not found: {python}", "tail": []}
            print(f"{head} FAILED interpreter not found: {python}", flush=True)
            continue
        result.unlink(missing_ok=True)  # a failed rerun must not leave the old result behind
        log = out_dir / "logs" / f"{key}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(python), str(HERE / "run_bench.py"), "--adapter", adapter, "--variant", variant,
               "--set", set_name, "--device", device, "--labels-dir", args.labels_dir]
        start = time.perf_counter()
        with open(log, "w", encoding="utf-8") as fh:
            fh.write(" ".join(cmd) + "\n")
            fh.flush()
            try:
                code = subprocess.run(cmd, cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                      timeout=args.timeout).returncode
                reason = None if code == 0 else f"exit code {code}"
            except subprocess.TimeoutExpired:
                reason = f"timeout after {args.timeout:.0f} s"
        took = time.perf_counter() - start
        if result.exists():
            # run_bench writes the result last, in one rename: if it is there, the run finished.
            note = f" (then {reason})" if reason else ""
            failures[set_name].pop(key, None)
            timing = json.loads(result.read_text())["timing_ms"]
            print(f"{head} ok in {took:.0f} s, median {timing['median']:.1f} ms/frame{note}", flush=True)
            continue
        reason = reason or "exit code 0 but no result file"
        failures[set_name][key] = {"family": family, "reason": reason, "log": str(log), "tail": tail(log)}
        print(f"{head} FAILED {reason} ({took:.0f} s), log {log}", flush=True)

    for name, entries in failures.items():
        path = common.DATA / "results" / name / "failures.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries, indent=1))
    print(f"failures: {sum(len(f) for f in failures.values())} "
          f"(see DATA/results/<set>/failures.json)")


if __name__ == "__main__":
    main()
