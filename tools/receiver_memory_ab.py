#!/usr/bin/env python3
"""Compare frozen v9 receiver logic with a bounded-memory research variant.

Replays the SAME already-unpacked XBL1 payload into fresh receiver stores in
separate processes. Measures receiver import, file reconstruction and final
verification only; it does not claim a full transport or inference speedup.
"""
from __future__ import annotations

import argparse
import json
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtx_memorylink_v9_bench import (ExactStore, FORMAT, StageTimer,
                                    file_sha, reconstruct_exact, sha)


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def stream_equal(left: Path, right: Path, block_size: int = 65536) -> bool:
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as a, right.open("rb") as b:
        while True:
            x = a.read(block_size)
            y = b.read(block_size)
            if x != y:
                return False
            if not x:
                return True


def input_paths(source: Path, trial: Path, max_bytes: int):
    sender = trial / "sender"
    extracted = trial / "extracted"
    manifest_path = sender / "bundle-manifest.json"
    received_manifest = extracted / manifest_path.name
    if not manifest_path.is_file() or not received_manifest.is_file():
        raise ValueError("trial must retain sender and extracted XBL1 artifacts")
    if not stream_equal(manifest_path, received_manifest):
        raise ValueError("XBL1 control manifest differs from sender manifest")
    receipts = list((trial / "drop").glob("*.xbl1"))
    metrics = json.loads((trial / "trial-metrics.json").read_text())
    if len(receipts) != 1 or not (metrics.get("xmt4_native")
                                  and metrics.get("byte_exact_restore")
                                  and metrics.get("mode") == "full"):
        raise ValueError("trial is not a retained, successful full-mode XMT4 run")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != FORMAT or manifest.get("algo") != "cdc-c":
        raise ValueError("expected frozen v9 cdc-c manifest")
    records = manifest.get("source_files", [])
    if not records or sum(row["size"] for row in records) > max_bytes:
        raise ValueError("source size exceeds the bounded replay budget")
    names = []
    seen = set()
    for row in records:
        name = row["name"]
        if name.startswith("/") or ".." in Path(name).parts:
            raise ValueError("unsafe source name")
        original = source / name
        if not original.is_file() or original.stat().st_size != row["size"]:
            raise ValueError(f"source file absent or size mismatch: {name}")
        for chunk in row["chunks"]:
            h = chunk["sha256"]
            if h not in seen:
                names.append((h, chunk["size"]))
                seen.add(h)
    if not names:
        raise ValueError("manifest has no chunks")
    for h, size in names:
        p = extracted / (h + ".bin")
        if not p.is_file() or p.stat().st_size != size:
            raise ValueError(f"received chunk absent or wrong size: {h}")
    return manifest, sender, extracted, names, metrics


def run_worker(args) -> int:
    manifest, sender, extracted, names, metrics = input_paths(
        args.source, args.trial, args.max_mib << 20)
    start_rss = peak_rss_bytes()
    with tempfile.TemporaryDirectory(prefix="receiver-ab-", dir=args.out) as temporary:
        work = Path(temporary)
        receiver = ExactStore(work / "receiver")
        clock = StageTimer()
        began = time.perf_counter()
        # Baseline mirrors frozen v9's staged-list validation and admission.
        # Candidate retains only names between validation and admission.
        if args.arm == "baseline":
            staged = []
            with clock.timing("import_verify_ms"):
                for h, size in names:
                    p = extracted / (h + ".bin")
                    data = p.read_bytes()
                    if len(data) != size or sha(data) != h or data != (sender / "objects" / p.name).read_bytes():
                        raise ValueError("received object verification failed")
                    staged.append((h, data))
                for h, data in staged:
                    receiver.add(h, data)
                receiver.save()
            # Keep the list live until import completes, as in frozen v9.
            del staged
        else:
            with clock.timing("import_verify_ms"):
                for h, size in names:
                    p = extracted / (h + ".bin")
                    data = p.read_bytes()
                    if len(data) != size or sha(data) != h or not stream_equal(
                            p, sender / "objects" / p.name):
                        raise ValueError("received object verification failed")
                # Nothing is admitted until every XBL1 object has passed.
                for h, _ in names:
                    receiver.add(h, (extracted / (h + ".bin")).read_bytes())
                receiver.save()
        restored = work / "restored"
        reconstruct_exact(manifest, receiver, restored, clock)
        with clock.timing("final_source_compare_ms"):
            for row in manifest["source_files"]:
                original = args.source / row["name"]
                received = restored / row["name"]
                if args.arm == "baseline":
                    equal = received.read_bytes() == original.read_bytes()
                else:
                    equal = stream_equal(received, original)
                if not equal or file_sha(received) != row["sha256"]:
                    raise ValueError(f"final file mismatch: {row['name']}")
        wall_ms = (time.perf_counter() - began) * 1000
        record = {"arm": args.arm, "receiver_wall_ms": round(wall_ms, 3),
                  "peak_rss_bytes": peak_rss_bytes(), "starting_peak_rss_bytes": start_rss,
                  "stage_ms": clock.data(), "source_bytes": sum(r["size"] for r in manifest["source_files"]),
                  "objects": len(names), "source_sha256":
                  {r["name"]: r["sha256"] for r in manifest["source_files"]},
                  "byte_exact": True, "xmt4_receipt_native": metrics["xmt4_native"]}
        if args.retain_restored is not None:
            destination = args.retain_restored.resolve()
            if destination.exists() or destination == restored or work in destination.parents:
                raise ValueError("retained restore destination must be new and outside worker scratch")
            shutil.copytree(restored, destination)
    print(json.dumps(record))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="source directory from a retained private native-oracle run")
    parser.add_argument("--trial", type=Path, required=True,
                        help="trial directory retaining sender, drop and extracted artifacts")
    parser.add_argument("--out", type=Path, required=True,
                        help="new private output directory for aggregate measurements")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-mib", type=int, default=64)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=("baseline", "bounded"), help=argparse.SUPPRESS)
    parser.add_argument("--retain-restored", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.trial = args.trial.resolve()
    args.out = args.out.resolve()
    if args.worker:
        if args.arm is None:
            parser.error("internal worker arm missing")
        return run_worker(args)
    if args.out.exists():
        parser.error("--out must be a new path; this tool never overwrites a run")
    if args.repeats < 1 or args.repeats > 20 or args.max_mib < 1:
        parser.error("repeats must be 1..20 and max-mib must be positive")
    _, _, _, names, _ = input_paths(args.source, args.trial, args.max_mib << 20)
    args.out.mkdir(parents=True)
    samples = []
    for repeat in range(args.repeats):
        order = ("baseline", "bounded") if repeat % 2 == 0 else ("bounded", "baseline")
        for arm in order:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                       "--arm", arm, "--source", str(args.source), "--trial", str(args.trial),
                       "--out", str(args.out), "--max-mib", str(args.max_mib)]
            process = subprocess.run(command, capture_output=True, text=True, check=False)
            if process.returncode:
                raise RuntimeError(f"{arm} receiver failed: {process.stderr[-3000:]}")
            row = json.loads(process.stdout)
            row["repeat"] = repeat + 1
            samples.append(row)
    summary = {arm: {"median_peak_rss_mib": round(statistics.median(
                   row["peak_rss_bytes"] for row in samples if row["arm"] == arm) / (1 << 20), 3),
                   "median_receiver_wall_ms": round(statistics.median(
                   row["receiver_wall_ms"] for row in samples if row["arm"] == arm), 3)}
               for arm in ("baseline", "bounded")}
    corruption_rejected = {}
    with tempfile.TemporaryDirectory(prefix="corrupt-probe-", dir=args.out) as temporary:
        fake_trial = Path(temporary) / "trial"
        fake_trial.mkdir()
        for name in ("sender", "drop", "trial-metrics.json"):
            (fake_trial / name).symlink_to(args.trial / name,
                                            target_is_directory=name != "trial-metrics.json")
        fake_extracted = fake_trial / "extracted"
        fake_extracted.mkdir()
        target_name = names[0][0] + ".bin"
        for item in (args.trial / "extracted").iterdir():
            destination = fake_extracted / item.name
            if item.name == target_name:
                corrupt = bytearray(item.read_bytes())
                corrupt[0] ^= 1
                destination.write_bytes(corrupt)
            else:
                destination.symlink_to(item)
        for arm in ("baseline", "bounded"):
            command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                       "--arm", arm, "--source", str(args.source), "--trial", str(fake_trial),
                       "--out", str(args.out), "--max-mib", str(args.max_mib)]
            process = subprocess.run(command, capture_output=True, text=True, check=False)
            corruption_rejected[arm] = (process.returncode != 0 and
                                         "received object verification failed" in process.stderr)
    result = {"format": "rtx-receiver-memory-ab-v1", "scope": "receiver-only replay of one XBL1 payload",
              "repeats": args.repeats, "all_byte_exact": all(x["byte_exact"] for x in samples),
              "corruption_rejected": corruption_rejected,
              "summary": summary, "samples": samples}
    (args.out / "receiver-memory-ab.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"all_byte_exact": result["all_byte_exact"],
                      "corruption_rejected": corruption_rejected, "summary": summary,
                      "private_result": str(args.out / "receiver-memory-ab.json")}, indent=2))
    return 0 if result["all_byte_exact"] and all(corruption_rejected.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
