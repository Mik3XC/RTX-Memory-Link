#!/usr/bin/env python3
"""Target-native KV round-trip oracle for the frozen v9 transport.

Writes raw KV and prompt-derived results only beneath a caller-supplied private
output directory. Uses the original Redtail implementation without changing it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtx_memorylink_v9_bench import ExactStore, ManifestCache, NativeChunkers, run_trial


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def quality(reference: np.ndarray, candidate: np.ndarray) -> dict:
    ref = reference.astype(np.float64)
    got = candidate.astype(np.float64)
    r = ref - np.max(ref)
    c = got - np.max(got)
    r -= np.log(np.exp(r).sum())
    c -= np.log(np.exp(c).sum())
    prob = np.exp(r)
    return {
        "max_abs_logit_diff": float(np.max(np.abs(reference - candidate))),
        "kl_reference_to_candidate_nats": float(max(0, np.sum(prob * (r - c)))),
        "top1_agrees": bool(np.argmax(reference) == np.argmax(candidate)),
    }


def make_cache(layers, length, torch, device):
    from aither_kvcache.kvtransfer.transfer import _to_cache
    return _to_cache([(k[:, :, :length, :], v[:, :, :length, :])
                      for k, v in layers], torch, device, torch.float16)


def cached_logit(model, layers, ids, cut, torch, device):
    cache = make_cache(layers, cut - 1, torch, device)
    with torch.inference_mode():
        out = model(input_ids=torch.tensor([[ids[cut - 1]]], device=device),
                    past_key_values=cache, use_cache=True,
                    attention_mask=torch.ones((1, cut), dtype=torch.long, device=device),
                    cache_position=torch.arange(cut - 1, cut, device=device))
        logits = out.logits[0, -1].float().cpu().numpy().copy()
    return logits


def generate_recall(model, tokenizer, prefix, suffix, layers, steps, torch, device):
    from aither_kvcache.kvtransfer.capture import _extract_kv
    n = len(prefix)
    if layers is None:
        input_ids = prefix + suffix
        kw = {"input_ids": torch.tensor([input_ids], device=device), "use_cache": True}
    else:
        kw = {"input_ids": torch.tensor([suffix], device=device),
              "past_key_values": make_cache(layers, n, torch, device),
              "use_cache": True,
              "attention_mask": torch.ones((1, n + len(suffix)), dtype=torch.long, device=device),
              "cache_position": torch.arange(n, n + len(suffix), device=device)}
    generated = []
    with torch.inference_mode():
        out = model(**kw)
        for i in range(steps):
            token = int(out.logits[0, -1].argmax().item())
            generated.append(token)
            if token == tokenizer.eos_token_id or i == steps - 1:
                break
            position = n + len(suffix) + i
            out = model(input_ids=torch.tensor([[token]], device=device),
                        past_key_values=out.past_key_values, use_cache=True,
                        attention_mask=torch.ones((1, position + 1), dtype=torch.long, device=device),
                        cache_position=torch.arange(position, position + 1, device=device))
    return tokenizer.decode(generated, skip_special_tokens=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True,
                        help="JSON keyed by prompt filename, each with question and expect")
    parser.add_argument("--redtail", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="New PRIVATE directory; raw tensors and recall text are saved here")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    parser.add_argument("--cuts", type=int, nargs="+", default=(32, 64, 96, 128))
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--recall-tokens", type=int, default=24)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new path to avoid overwriting an oracle run")
    if not args.prompt.is_file() or not args.redtail.is_file() or not args.tasks.is_file():
        parser.error("prompt, tasks, and original Redtail script must all exist")
    if args.repeat < 2 or args.recall_tokens < 1 or not args.cuts or min(args.cuts) < 2 or max(args.cuts) > 128:
        parser.error("need >=2 repeats, positive recall tokens, and cuts within 2..128")
    tasks = json.loads(args.tasks.read_text())
    task = tasks[args.prompt.name]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from aither_kvcache.kvtransfer.capture import _extract_kv

    torch.manual_seed(20261207)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt_text = args.prompt.read_text()
    encoded = tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"][:128]
    if len(ids) < max(args.cuts):
        parser.error(f"prompt has only {len(ids)} target tokens")
    expected = str(task["expect"])
    spans = []
    position = prompt_text.find(expected)
    while position >= 0:
        end = position + len(expected)
        overlap = [i for i, (a, b) in enumerate(encoded["offset_mapping"][:128])
                   if a < end and b > position]
        if overlap and encoded["offset_mapping"][overlap[-1]][1] >= end:
            spans.append((overlap[0], overlap[-1] + 1))
        position = prompt_text.find(expected, end)
    if not spans:
        parser.error("expected recall fact is absent from the captured 128-token prefix")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, attn_implementation="eager",
        local_files_only=True).to(args.device).eval()
    args.out.mkdir(parents=True)
    source = args.out / "source"
    (source / "blobs").mkdir(parents=True)
    with torch.inference_mode():
        full = model(input_ids=torch.tensor([ids], device=args.device), use_cache=True)
        native_logits = {p: full.logits[0, p - 1].float().cpu().numpy().copy()
                         for p in args.cuts}
        captured = _extract_kv(full.past_key_values)
        layers = [(k.cpu().numpy().copy(), v.cpu().numpy().copy()) for k, v in captured]
    del full, captured
    if any(k.dtype != np.float16 or v.dtype != np.float16 or k.shape[2] != 128
           or v.shape != k.shape for k, v in layers):
        raise RuntimeError("captured target KV has unexpected shape or dtype")
    fields = {f"{role}_{i}": array for i, pair in enumerate(layers)
              for role, array in zip(("k", "v"), pair)}
    blob = source / "blobs" / "target-native-kv.npz"
    np.savez(blob, **fields)
    metadata = {"model": args.model, "token_ids": ids,
                "fact_token_spans": [list(span) for span in spans],
                "field_sha256": {name: digest(array.tobytes()) for name, array in fields.items()},
                "field_shape": {name: list(array.shape) for name, array in fields.items()}}
    (args.out / "capture-private.json").write_text(json.dumps(metadata, indent=2) + "\n")

    repeat_logits = {p: [cached_logit(model, layers, ids, p, torch, args.device)
                         for _ in range(args.repeat)] for p in args.cuts}
    transport = run_trial(source, args.redtail, args.out / "trial", "cdc-c", "full",
                          "target-native-oracle", ExactStore(args.out / "receiver"),
                          ManifestCache(args.out / "manifest-cache"), NativeChunkers(),
                          skip_xmt=False, keep_artifacts=True, max_bytes=64 << 20)
    if not transport["xmt4_native"] or not transport["byte_exact_restore"]:
        raise RuntimeError("frozen v9 XMT4 round trip did not run and restore exactly")
    restored_blob = args.out / "trial" / "restored" / "blobs" / blob.name
    if restored_blob.read_bytes() != blob.read_bytes():
        raise RuntimeError("restored NPZ differs from captured NPZ")
    with np.load(restored_blob, allow_pickle=False) as restored:
        if set(restored.files) != set(fields):
            raise RuntimeError("restored KV field set differs")
        restored_layers = []
        for i in range(len(layers)):
            pair = (restored[f"k_{i}"].copy(), restored[f"v_{i}"].copy())
            for role, array in zip(("k", "v"), pair):
                if not np.array_equal(array, fields[f"{role}_{i}"]):
                    raise RuntimeError(f"restored KV field differs: {role}_{i}")
            restored_layers.append(pair)
    installed = _extract_kv(make_cache(restored_layers, 128, torch, args.device))
    if len(installed) != len(restored_layers):
        raise RuntimeError("installed target cache has wrong layer count")
    for i, (gpu_pair, cpu_pair) in enumerate(zip(installed, restored_layers)):
        for role, gpu_array, cpu_array in zip(("k", "v"), gpu_pair, cpu_pair):
            if gpu_array.dtype != torch.float16 or not np.array_equal(
                    gpu_array.cpu().numpy(), cpu_array):
                raise RuntimeError(f"CPU-to-device field mismatch: {role}_{i}")
    rows = []
    logits_private = {}
    for p in args.cuts:
        reference = repeat_logits[p][0]
        repeat_quality = [quality(reference, x) for x in repeat_logits[p][1:]]
        repeat_abs = max(q["max_abs_logit_diff"] for q in repeat_quality)
        repeat_kl = max(q["kl_reference_to_candidate_nats"] for q in repeat_quality)
        abs_cap = min(0.05, max(0.001, 2 * repeat_abs))
        kl_cap = min(0.001, max(0.00001, 2 * repeat_kl))
        restored_logit = cached_logit(model, restored_layers, ids, p, torch, args.device)
        logits_private[f"full_{p}"] = native_logits[p]
        logits_private[f"in_memory_repeats_{p}"] = np.stack(repeat_logits[p])
        logits_private[f"restored_{p}"] = restored_logit
        versus_cache = quality(reference, restored_logit)
        versus_full = quality(native_logits[p], restored_logit)
        rows.append({"cut": p, "repeat_max_abs": repeat_abs, "repeat_max_kl": repeat_kl,
                     "max_abs_cap": abs_cap, "kl_cap": kl_cap,
                     "roundtrip_vs_cache": versus_cache,
                     "roundtrip_vs_full_prefill": versus_full,
                     "status": ("inconclusive" if repeat_abs > 0.05 or repeat_kl > 0.001
                                else "pass" if versus_cache["max_abs_logit_diff"] <= abs_cap
                                and versus_cache["kl_reference_to_candidate_nats"] <= kl_cap
                                and versus_cache["top1_agrees"] else "fail")})
    np.savez(args.out / "logits-private.npz", **logits_private)
    suffix = "\n\nQuestion: " + str(task["question"]).strip() + "\nAnswer:"
    suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
    native_answer = generate_recall(model, tokenizer, ids, suffix_ids, None,
                                    args.recall_tokens, torch, args.device)
    restored_answer = generate_recall(model, tokenizer, ids, suffix_ids, restored_layers,
                                      args.recall_tokens, torch, args.device)
    native_pass = expected.casefold() in native_answer.casefold()
    restored_pass = expected.casefold() in restored_answer.casefold()
    result = {"format": "rtx-target-native-oracle-v1", "model": args.model,
              "prompt_sha256": digest(args.prompt.read_bytes()), "npz_sha256": digest(blob.read_bytes()),
              "transport": transport, "cuts": rows,
              "recall": {"expected": expected, "native_answer": native_answer,
                         "restored_answer": restored_answer,
                         "native_pass": native_pass, "restored_pass": restored_pass},
              "status": ("pass" if all(x["status"] == "pass" for x in rows)
                         and (not native_pass or restored_pass) else "fail")}
    (args.out / "oracle-private.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "cuts": [x["status"] for x in rows],
                      "native_recall": native_pass, "restored_recall": restored_pass,
                      "private_result": str(args.out / "oracle-private.json")}, indent=2))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
