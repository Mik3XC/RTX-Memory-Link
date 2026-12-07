#!/usr/bin/env python3
"""Live, fail-closed Qwen memory handoff through frozen XMT4 and bounded restore.

Same model: inject restored KV directly. Different models: transport source KV
and token IDs, then recompute target-native KV from verified token IDs. The
cross-model mode preserves context but makes no KV-mapper or speedup claim.
All prompts, tensors and answers remain in a caller-supplied private directory.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtx_memorylink_v9_bench import (ExactStore, ManifestCache, NativeChunkers,
                                    file_sha, run_trial)
from native_kv_oracle import cached_logit, generate_recall, make_cache, quality
from receiver_memory_ab import stream_equal


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def timed_generation(fn, torch, device: str):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    answer = fn()
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    return answer, round((time.perf_counter() - started) * 1000, 3)


def fact_spans(prompt: str, expected: str, offsets, limit: int):
    spans = []
    at = prompt.find(expected)
    while at >= 0:
        end = at + len(expected)
        overlap = [i for i, (a, b) in enumerate(offsets[:limit]) if a < end and b > at]
        if overlap and offsets[overlap[-1]][1] >= end:
            spans.append([overlap[0], overlap[-1] + 1])
        at = prompt.find(expected, end)
    return spans


def replay_receiver(arm: str, source: Path, trial: Path, out: Path) -> dict:
    destination = out / f"{arm}-restored"
    cmd = [sys.executable, str(Path(__file__).with_name("receiver_memory_ab.py")),
           "--worker", "--arm", arm, "--source", str(source), "--trial", str(trial),
           "--out", str(out), "--retain-restored", str(destination)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode:
        raise RuntimeError(f"{arm} receiver failed: {proc.stderr[-4000:]}")
    row = json.loads(proc.stdout)
    if not row["byte_exact"] or not row["xmt4_receipt_native"]:
        raise RuntimeError(f"{arm} receiver did not verify the live XMT4 payload")
    return row


def load_layers(path: Path, manifest: dict):
    expected = manifest["field_sha256"]
    layers = []
    with np.load(path, allow_pickle=False) as blob:
        if set(blob.files) != set(expected):
            raise ValueError("restored KV field set differs from source capture")
        for i in range(manifest["layers"]):
            pair = []
            for role in ("k", "v"):
                name = f"{role}_{i}"
                array = blob[name].copy()
                if array.dtype != np.float16 or sha(array.tobytes()) != expected[name]:
                    raise ValueError(f"restored KV field differs: {name}")
                pair.append(array)
            if pair[0].shape != pair[1].shape or pair[0].shape[2] != len(manifest["token_ids"]):
                raise ValueError(f"restored KV shape differs at layer {i}")
            layers.append(tuple(pair))
    return layers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--tasks", type=Path,
                        help="lab tasks JSON keyed by prompt filename")
    parser.add_argument("--question", help="question for an ordinary handoff")
    parser.add_argument("--expect", help="optional exact fact to score with --question")
    parser.add_argument("--redtail", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="new PRIVATE directory; contains raw KV and token IDs")
    parser.add_argument("--source-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--target-model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    parser.add_argument("--prefix-tokens", type=int,
                        help="capture cap; defaults to 128 for scored labs, 256 for ordinary questions")
    parser.add_argument("--recall-tokens", type=int,
                        help="generation cap; defaults to 32 for fixture labs, 64 for ordinary questions")
    parser.add_argument("--latency-repeats", type=int, default=1,
                        help="paired native/delivered generation repeats; default 1")
    args = parser.parse_args()
    args.prompt = args.prompt.resolve()
    if args.tasks is not None:
        args.tasks = args.tasks.resolve()
    args.redtail = args.redtail.resolve()
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error("--out must be a new path")
    if not args.prompt.is_file() or not args.redtail.is_file() or (args.tasks is not None and not args.tasks.is_file()):
        parser.error("prompt, original Redtail script and optional tasks file must exist")
    if args.prefix_tokens is None:
        args.prefix_tokens = 128 if args.tasks is not None else 256
    if args.recall_tokens is None:
        args.recall_tokens = 32 if args.tasks is not None else 64
    if (not 16 <= args.prefix_tokens <= 256 or not 1 <= args.recall_tokens <= 64
            or not 1 <= args.latency_repeats <= 10):
        parser.error("use a 16..256 token prefix cap, 1..64 generated tokens, and 1..10 repeats")
    if bool(args.tasks) == bool(args.question):
        parser.error("provide either --tasks for a scored lab or --question for an ordinary handoff")
    if args.tasks is not None:
        tasks = json.loads(args.tasks.read_text())
        task = tasks[args.prompt.name]
        expected = str(task["expect"])
        question = str(task["question"])
    else:
        expected = str(args.expect or "")
        question = str(args.question)
    if not question.strip() or (args.tasks is not None and not expected):
        parser.error("question must be nonempty; lab task also needs expect")
    scored = bool(expected)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils.hub import cached_file
    from aither_kvcache.kvtransfer.capture import _extract_kv

    torch.manual_seed(20261207)
    source_tok = AutoTokenizer.from_pretrained(args.source_model, local_files_only=True)
    target_tok = AutoTokenizer.from_pretrained(args.target_model, local_files_only=True)
    source_config_path = Path(cached_file(args.source_model, "config.json", local_files_only=True))
    target_config_path = Path(cached_file(args.target_model, "config.json", local_files_only=True))
    source_tokenizer_path = Path(cached_file(args.source_model, "tokenizer.json", local_files_only=True))
    target_tokenizer_path = Path(cached_file(args.target_model, "tokenizer.json", local_files_only=True))
    provenance = {"source_checkpoint_revision": source_config_path.parent.name,
                  "target_checkpoint_revision": target_config_path.parent.name,
                  "source_tokenizer_sha256": file_sha(source_tokenizer_path),
                  "target_tokenizer_sha256": file_sha(target_tokenizer_path)}
    prompt = args.prompt.read_text()
    encoded = source_tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    source_ids = encoded["input_ids"][:args.prefix_tokens]
    target_ids = target_tok(prompt, add_special_tokens=False)["input_ids"][:args.prefix_tokens]
    if len(source_ids) < 16 or source_ids != target_ids:
        parser.error("need at least 16 prompt tokens with identical source/target token IDs")
    n_prefix = len(source_ids)
    spans = fact_spans(prompt, expected, encoded["offset_mapping"], n_prefix) if scored else []
    if scored and not spans:
        parser.error("expected fact is absent from the captured prefix")

    args.out.mkdir(parents=True)
    source = args.out / "source"
    (source / "blobs").mkdir(parents=True)
    stage_ms = {}
    started = time.perf_counter()
    source_model = AutoModelForCausalLM.from_pretrained(
        args.source_model, dtype=torch.float16, attn_implementation="eager",
        local_files_only=True).to(args.device).eval()
    with torch.inference_mode():
        captured = source_model(input_ids=torch.tensor([source_ids], device=args.device),
                                use_cache=True)
        source_pairs = _extract_kv(captured.past_key_values)
        fields = {f"{role}_{i}": tensor.cpu().numpy().copy()
                  for i, pair in enumerate(source_pairs)
                  for role, tensor in zip(("k", "v"), pair)}
    del captured, source_pairs, source_model
    gc.collect()
    if args.device == "mps":
        torch.mps.empty_cache()
    elif args.device == "cuda":
        torch.cuda.empty_cache()
    stage_ms["source_capture_and_unload"] = round((time.perf_counter() - started) * 1000, 3)
    if not fields or any(a.dtype != np.float16 or a.shape[2] != n_prefix for a in fields.values()):
        raise RuntimeError("source KV capture has unexpected dtype or shape")
    started = time.perf_counter()
    blob = source / "blobs" / "source-kv.npz"
    np.savez(blob, **fields)
    manifest = {"format": "rtx-live-verified-handoff-v1", "source_model": args.source_model,
                "target_model": args.target_model, "token_ids": source_ids,
                "total_prompt_tokens": len(encoded["input_ids"]),
                "prompt_sha256": sha(args.prompt.read_bytes()), "fact_token_spans": spans,
                "kv_sha256": file_sha(blob), "layers": len(fields) // 2,
                "field_sha256": {name: sha(value.tobytes()) for name, value in fields.items()},
                "provenance": provenance}
    (source / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    del fields
    gc.collect()
    stage_ms["source_serialize"] = round((time.perf_counter() - started) * 1000, 3)

    started = time.perf_counter()
    transport = run_trial(source, args.redtail, args.out / "trial", "cdc-c", "full",
                          "live-verified-handoff", ExactStore(args.out / "frozen-receiver"),
                          ManifestCache(args.out / "manifest-cache"), NativeChunkers(),
                          skip_xmt=False, keep_artifacts=True, max_bytes=64 << 20)
    stage_ms["frozen_xmt4_and_restore"] = round((time.perf_counter() - started) * 1000, 3)
    if not transport["xmt4_native"] or not transport["byte_exact_restore"]:
        raise RuntimeError("fresh XMT4 transport did not restore byte for byte")
    started = time.perf_counter()
    baseline = replay_receiver("baseline", source, args.out / "trial", args.out)
    stage_ms["baseline_receiver_process"] = round((time.perf_counter() - started) * 1000, 3)
    started = time.perf_counter()
    bounded = replay_receiver("bounded", source, args.out / "trial", args.out)
    stage_ms["bounded_receiver_process"] = round((time.perf_counter() - started) * 1000, 3)
    name = "blobs/source-kv.npz"
    frozen_blob = args.out / "trial" / "restored" / name
    baseline_blob = args.out / "baseline-restored" / name
    bounded_blob = args.out / "bounded-restored" / name
    if not all(stream_equal(blob, x) for x in (frozen_blob, baseline_blob, bounded_blob)):
        raise RuntimeError("receiver arms did not restore identical NPZ bytes")
    received_manifest = json.loads((args.out / "bounded-restored" / "manifest.json").read_text())
    if received_manifest != manifest or received_manifest["kv_sha256"] != file_sha(bounded_blob):
        raise RuntimeError("received token IDs or KV provenance differs")
    restored_layers = load_layers(bounded_blob, received_manifest)

    started = time.perf_counter()
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model, dtype=torch.float16, attn_implementation="eager",
        local_files_only=True).to(args.device).eval()
    stage_ms["target_load"] = round((time.perf_counter() - started) * 1000, 3)
    same_model = args.source_model == args.target_model
    cuts = []
    if same_model:
        installed = _extract_kv(make_cache(restored_layers, n_prefix, torch, args.device))
        if len(installed) != len(restored_layers):
            raise RuntimeError("installed target cache layer count differs")
        for i, (gpu_pair, cpu_pair) in enumerate(zip(installed, restored_layers)):
            for role, gpu, cpu in zip(("k", "v"), gpu_pair, cpu_pair):
                if gpu.dtype != torch.float16 or not np.array_equal(gpu.cpu().numpy(), cpu):
                    raise RuntimeError(f"installed KV differs: {role}_{i}")
        eval_cuts = sorted(set([p for p in (32, 64, 96, 128) if p <= n_prefix] + [n_prefix]))
        with torch.inference_mode():
            full = target_model(input_ids=torch.tensor([source_ids], device=args.device),
                                use_cache=True)
            native_layers = [(k.cpu().numpy().copy(), v.cpu().numpy().copy())
                             for k, v in _extract_kv(full.past_key_values)]
            full_logits = {p: full.logits[0, p - 1].float().cpu().numpy().copy()
                           for p in eval_cuts}
        del full
        for p in eval_cuts:
            reference = cached_logit(target_model, native_layers, source_ids, p, torch, args.device)
            candidate = cached_logit(target_model, restored_layers, source_ids, p, torch, args.device)
            cuts.append({"cut": p, "restored_vs_native_cache": quality(reference, candidate),
                         "restored_vs_full_prefill": quality(full_logits[p], candidate)})
    suffix = "\n\nQuestion: " + question.strip() + "\nAnswer:"
    suffix_ids = target_tok(suffix, add_special_tokens=False)["input_ids"]
    if not suffix_ids or len(suffix_ids) > 128:
        raise RuntimeError("question suffix must tokenize to 1..128 tokens")
    mode = "direct_same_model_kv" if same_model else "verified_token_replay_target_recompute"
    def native_call():
        return generate_recall(target_model, target_tok, source_ids, suffix_ids,
                               None, args.recall_tokens, torch, args.device)
    def delivered_call():
        # Different checkpoints use the target's own prefill, never source KV.
        return generate_recall(target_model, target_tok,
                               received_manifest["token_ids"], suffix_ids,
                               restored_layers if same_model else None,
                               args.recall_tokens, torch, args.device)
    if args.latency_repeats > 1:
        warmup_answer, stage_ms["target_full_generation_warmup"] = timed_generation(
            native_call, torch, args.device)
    else:
        warmup_answer = None
    answers = {"native": [], "delivered": []}
    latency_samples = {"native": [], "delivered": []}
    for repeat in range(args.latency_repeats):
        order = ("native", "delivered") if repeat % 2 == 0 else ("delivered", "native")
        for arm in order:
            answer, ms = timed_generation(native_call if arm == "native" else delivered_call,
                                          torch, args.device)
            answers[arm].append(answer)
            latency_samples[arm].append(ms)
    if any(len(set(answers[arm])) != 1 for arm in answers):
        raise RuntimeError("greedy output changed across paired latency repetitions")
    native_answer = answers["native"][0]
    delivered_answer = answers["delivered"][0]
    if warmup_answer is not None and warmup_answer != native_answer:
        raise RuntimeError("warm-up and measured native greedy outputs differ")
    for arm in ("native", "delivered"):
        stage_ms[f"target_{arm}_generation_median"] = round(statistics.median(latency_samples[arm]), 3)
    if scored:
        no_context_answer, stage_ms["target_no_context_generation"] = timed_generation(
            lambda: generate_recall(target_model, target_tok, [], suffix_ids,
                                    None, args.recall_tokens, torch, args.device),
            torch, args.device)
    else:
        no_context_answer = None
    native_pass = expected.casefold() in native_answer.casefold() if scored else None
    delivered_pass = expected.casefold() in delivered_answer.casefold() if scored else None
    no_context_pass = expected.casefold() in no_context_answer.casefold() if scored else None
    answer_parity = delivered_answer == native_answer
    concise_answer = next((part.strip() for part in delivered_answer.split("\n\n")
                           if part.strip()), "")
    if same_model:
        logits_pass = all(row["restored_vs_native_cache"]["top1_agrees"] and
                          row["restored_vs_native_cache"]["max_abs_logit_diff"] <= 0.05 and
                          row["restored_vs_native_cache"]["kl_reference_to_candidate_nats"] <= 0.001
                          for row in cuts)
    else:
        logits_pass = True  # No cross-model KV logits are claimed in replay mode.
    if scored:
        status = "pass" if (native_pass and delivered_pass and not no_context_pass
                            and answer_parity and logits_pass) else "fail"
    else:
        status = "delivered" if answer_parity and logits_pass and concise_answer else "fail"
    result = {"format": "rtx-live-verified-handoff-v1", "status": status,
              "mode": mode, "source_model": args.source_model, "target_model": args.target_model,
              "source_kv_transported": True, "source_kv_used_for_target_inference": same_model,
              "target_kv_recomputed_from_verified_token_ids": not same_model,
              "token_ids_identical": source_ids == received_manifest["token_ids"],
              "captured_tokens": n_prefix,
              "truncated_prompt_tokens": len(encoded["input_ids"]) - n_prefix,
              "generation_cap": args.recall_tokens,
              "source_kv_sha256": manifest["kv_sha256"],
              "source_kv_fields": len(restored_layers) * 2,
              "provenance": provenance,
              "transport": transport, "baseline_receiver": baseline, "bounded_receiver": bounded,
              "cuts": cuts, "stage_ms": stage_ms,
              "latency_samples_ms": latency_samples,
              "latency_scope": "paired warm target prefill+question+greedy decode; >1 repeats perform a full native warm-up; excludes model load and transport",
              "recall": {"question": question, "expected": expected if scored else None,
                         "native": native_answer,
                         "delivered": delivered_answer, "no_context": no_context_answer,
                         "native_pass": native_pass, "delivered_pass": delivered_pass,
                         "no_context_pass": no_context_pass,
                         "delivered_equals_native": answer_parity},
              "packages": {"torch": torch.__version__, "transformers": transformers.__version__}}
    (args.out / "live-handoff-private.json").write_text(json.dumps(result, indent=2) + "\n")
    brief = {"status": status, "mode": mode,
                      "transport_exact": transport["byte_exact_restore"],
                      "bounded_receiver_exact": bounded["byte_exact"],
                      "source_kv_fields": result["source_kv_fields"],
                      "captured_tokens": n_prefix,
                      "truncated_prompt_tokens": result["truncated_prompt_tokens"],
                      "generation_cap": args.recall_tokens,
                      "target_native_generation_median_ms": stage_ms["target_native_generation_median"],
                      "target_delivered_generation_median_ms": stage_ms["target_delivered_generation_median"],
                      "native_recall": native_pass,
                      "delivered_recall": delivered_pass, "no_context_recall": no_context_pass,
                      "answer_parity": answer_parity,
                      "private_result": str(args.out / "live-handoff-private.json")}
    if not scored:
        brief["answer"] = concise_answer
    print(json.dumps(brief, indent=2))
    return 0 if status in ("pass", "delivered") else 1


if __name__ == "__main__":
    raise SystemExit(main())
