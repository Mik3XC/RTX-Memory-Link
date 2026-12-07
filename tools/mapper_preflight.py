#!/usr/bin/env python3
"""Check mapper-evaluation inputs without loading model weights or changing a pack.

This is an input gate, not AitherKVCache acceptance or a model-quality result.
Requires ``transformers`` and access to the source/target tokenizers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

SUFFIXES = {".md", ".py", ".txt"}


def files(root: Path, suffixes: set[str]) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in suffixes else []
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def word_shingles(text: str, width: int = 10) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.casefold())
    return {tuple(words[i:i + width]) for i in range(max(0, len(words) - width + 1))}


def substantial_overlap(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> bool:
    """Conservative screen; manual source-family review remains necessary."""
    if not a or not b:
        return False
    shared = len(a & b)
    return shared >= 20 and shared / min(len(a), len(b)) >= 0.15


def tokenizers(source: str, target: str, offline: bool):
    from transformers import AutoTokenizer

    src = AutoTokenizer.from_pretrained(source, local_files_only=offline, use_fast=True)
    tgt = AutoTokenizer.from_pretrained(target, local_files_only=offline, use_fast=True)
    if not src.is_fast or not tgt.is_fast:
        raise RuntimeError("fast tokenizers are required for exact fact spans")
    return src, tgt


def recall(args, src, tgt) -> int:
    tasks = json.loads(args.tasks_file.read_text(encoding="utf-8"))
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("tasks file must map prompt filenames to question/expect records")
    limit = args.max_tokens - args.source_generate
    if limit < 16:
        raise ValueError("captured prompt prefix must allow at least 16 tokens")
    bad = 0
    print(f"Captured prompt prefix: first {limit} tokens; source-generated tokens: {args.source_generate}")
    for name, task in sorted(tasks.items()):
        path = args.prompts_dir / name
        if not path.is_file():
            print(f"FAIL {name}: prompt file missing")
            bad += 1
            continue
        fact = task.get("expect") if isinstance(task, dict) else None
        if not isinstance(fact, str) or not fact:
            print(f"FAIL {name}: expected fact missing")
            bad += 1
            continue
        prompt = path.read_text(encoding="utf-8")
        encoded = src(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        target_ids = tgt(prompt, add_special_tokens=False)["input_ids"]
        at = prompt.find(fact)
        matched = [i for i, (start, end) in enumerate(offsets)
                   if at >= 0 and end > at and start < at + len(fact)]
        first = min(matched) if matched else -1
        last = max(matched) if matched else -1
        # Source capture uses ids[:limit] with add_special_tokens=False.
        covered = (bool(matched) and last < limit and
                   offsets[first][0] <= at and offsets[last][1] >= at + len(fact))
        same_ids = ids == target_ids
        ok = covered and same_ids
        print(f"{'PASS' if ok else 'FAIL'} {name}: total={len(ids)} "
              f"fact_tokens={first}:{last + 1} in_prefix={covered} "
              f"source_target_ids_equal={same_ids}")
        bad += not ok
    print(f"Recall preflight: {len(tasks) - bad}/{len(tasks)} passed")
    return 1 if bad else 0


def acceptance(args, src, tgt) -> int:
    cuts = sorted(set(args.cuts))
    if not cuts or min(cuts) < 2 or max(cuts) >= args.seq_len:
        raise ValueError("every cut must be in [2, seq_len)")
    if args.min_positions < 384:
        raise ValueError("do not lower the upstream 384-position acceptance floor")
    calibration = files(args.calibration_dir, SUFFIXES)
    evaluation = files(args.eval_dir, SUFFIXES)
    if not calibration or not evaluation:
        raise ValueError("both calibration and evaluation corpora need text files")
    calibration_hashes = {digest(p) for p in calibration}
    calibration_shingles = [word_shingles(p.read_text(encoding="utf-8"))
                            for p in calibration]
    seen: set[str] = set()
    seen_shingles: list[set[tuple[str, ...]]] = []
    eligible = 0
    too_short_text = 0
    too_short_tokens = 0
    overlap = duplicate = near_overlap = token_mismatch = 0
    for path in evaluation:
        h = digest(path)
        if h in calibration_hashes:
            overlap += 1
            continue
        if h in seen:
            duplicate += 1
            continue
        seen.add(h)
        text = path.read_text(encoding="utf-8")
        # Upstream gather_corpus() ignores documents shorter than 2,000 chars.
        if len(text) < 2000:
            too_short_text += 1
            continue
        current_shingles = word_shingles(text)
        if any(substantial_overlap(current_shingles, other)
               for other in calibration_shingles + seen_shingles):
            near_overlap += 1
            continue
        source_ids = src(text, add_special_tokens=False)["input_ids"]
        target_ids = tgt(text, add_special_tokens=False)["input_ids"]
        if source_ids != target_ids:
            token_mismatch += 1
            continue
        if len(source_ids) < args.seq_len:
            too_short_tokens += 1
            continue
        seen_shingles.append(current_shingles)
        eligible += 1
    # The proposed acceptance command scores at most min_docs sequences.
    positions = min(eligible, args.min_docs) * len(cuts)
    ok = (eligible >= args.min_docs and positions >= args.min_positions
          and overlap == duplicate == near_overlap == token_mismatch == 0)
    print(f"{'PASS' if ok else 'FAIL'} acceptance corpus preflight: "
          f"calibration_files={len(calibration)} eval_files={len(evaluation)} "
          f"eligible_independent_docs={eligible}/{args.min_docs} "
          f"possible_positions={positions}/{args.min_positions} "
          f"too_short_text={too_short_text} too_short_tokens={too_short_tokens} "
          f"overlap={overlap} duplicates={duplicate} near_overlap={near_overlap} "
          f"token_mismatch={token_mismatch}")
    print("The 10-word-shingle screen flags shared text; review document origins and passages manually. "
          "Upstream evaluation and factual-recall controls remain required.")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--target-model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--offline", action="store_true", help="use cached tokenizers only")
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("recall", help="check each fact lies in the captured prefix")
    rec.add_argument("--prompts-dir", type=Path, required=True)
    rec.add_argument("--tasks-file", type=Path, required=True)
    rec.add_argument("--max-tokens", type=int, default=128)
    rec.add_argument("--source-generate", type=int, default=4)
    acc = sub.add_parser("acceptance", help="check disjoint, token-aligned eval inputs")
    acc.add_argument("--calibration-dir", type=Path, required=True)
    acc.add_argument("--eval-dir", type=Path, required=True)
    acc.add_argument("--seq-len", type=int, default=160)
    acc.add_argument("--cuts", nargs="+", type=int, default=[32, 64, 96, 128])
    acc.add_argument("--min-docs", type=int, default=96)
    acc.add_argument("--min-positions", type=int, default=384)
    args = parser.parse_args()
    source, target = tokenizers(args.source_model, args.target_model, args.offline)
    return recall(args, source, target) if args.command == "recall" else acceptance(args, source, target)


if __name__ == "__main__":
    raise SystemExit(main())
