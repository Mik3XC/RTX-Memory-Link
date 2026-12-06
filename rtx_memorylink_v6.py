#!/usr/bin/env python3
"""RTX MemoryLink v6 — experimental cross-model KV-cache handoff.

RESEARCH PROTOTYPE / NOT PRODUCTION SOFTWARE

Purpose
-------
Demonstrate whether a small Qwen3 model's live transformer KV state can be:
(1) captured and published in a content-addressed manifest, (2) sent intact
through the ORIGINAL Redtail XMT4 authenticated TCP / XBL1 BLOB pipeline,
(3) mapped to a second model using Aitherium KVTransfer, and (4) injected
into the receiving model for autoregressive continuation.

The primary scientific question is whether *transferred* cache state produces
predictions similar to the target model's own full-context prefill, while
outperforming a wrong-document cache control. Successful injection is not
proof of semantic fidelity or a runtime speedup.

Architecture
------------
Live Qwen3-0.6B -> captured, de-RoPE'd K/V -> RTX SHA-256 prefix manifest
  -> original Redtail redtail.py (XMT4, XBL1 --blob, optional GF(256) SPF3,
     RS4+2 and omitted-shard recovery on local TCP)
  -> verified source bytes -> Aitherium KVTransfer mapper (research-only)
  -> persistent translated blocks -> Qwen3-1.7B live generation.

On an ~8 GB Apple Silicon Mac, source and target load SEQUENTIALLY. This is
same-invocation live execution, NOT concurrent GPU-to-GPU or remote-host
transfer. The default lab run uses <=128 context tokens, with a hard cap of
256 in live-handoff. The v6 measured mapper is not Aitherium-accepted.

Scope and non-goals
-------------------
* No polynomial canonizer. SHA-256 is the byte-exact identity authority;
  polynomial-index and XOR-delta tests elsewhere in this file are exploratory.
* HUNTSPF and RS4+2 add field/shard redundancy, not compression. XBL1 BLOB is
  an uncompressed container. XMT4 --drop is genuine TCP over localhost.
* The regular Ollama API cannot read/write raw KV tensors. Raw capture uses
  Hugging Face Transformers + PyTorch and Aitherium's geometry/mapper APIs.
* Persisted translated cache reuse is not equivalent to an in-GPU cache hit.
* Source tokens and KV payloads can reveal prompt content. Do not commit
  generated manifests, raw KV blobs, checkpoint weights, or experiment logs
  containing private prompts to a public repository.

Reproduce
---------
See README.md for installation, calibration and exact v6 command; see
RESULTS.md for favorable AND unfavorable results and methodological caveats.

Scientific provenance
---------------------
Redtail XMT4: https://github.com/Mik3XC/Redtail
Aitherium AitherKVCache: https://aitherium.github.io/aitherkvcache/
This integration experiment is separate from those upstream projects.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import shutil
import subprocess
import time
from types import SimpleNamespace
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

# On-disk schema version. Keep stable across v1-v6 for backward-compatible
# manifests; future schema changes require explicit versioning/migrations.
FORMAT = "rtx-memorylink-0.1"  # Existing persisted-KV format retained for backward compatibility


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def manifest_key_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def tokens_as_bytes(ids: np.ndarray) -> bytes:
    # Little-endian int32, independent of host platform.
    if ids.ndim != 1 or np.any(ids < 0) or np.any(ids > 2**31 - 1):
        raise ValueError("token IDs must be a 1-D array of nonnegative int32 values")
    return np.asarray(ids, dtype="<i4").tobytes()


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.savez_compressed(f, **arrays)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def publish(ids: np.ndarray, keys: np.ndarray, values: np.ndarray, out: Path,
            source: dict, block: int) -> Path:
    """Persist the source model's position-aligned, de-RoPE'd KV snapshot.

    Prefix digests enforce the attention-causality constraint: a block at the
    same token offset is not reusable if *any preceding token* differs.
    Payload digests verify exact serialized bytes; neither a numerical-near
    match nor polynomial-candidate collision can authorize reuse.
    """
    if block < 1:
        raise ValueError("block must be positive")
    if len(ids) == 0 or keys.ndim != 2 or values.ndim != 2:
        raise ValueError("expected tokens and 2-D K/V arrays")
    if keys.shape != values.shape or keys.shape[0] != len(ids):
        raise ValueError("K and V must have identical (tokens, flat_width) shape")
    if source.get("flat_width") is not None and int(source["flat_width"]) != keys.shape[1]:
        raise ValueError("source KV width disagrees with declared model geometry")
    if not source.get("model_id") or not source.get("tokenizer_sha256"):
        raise ValueError("source model identity/tokenizer digest required")
    out.mkdir(parents=True, exist_ok=True)
    stream = tokens_as_bytes(ids)
    blocks = []
    for start in range(0, len(ids), block):
        end = min(start + block, len(ids))
        raw = io.BytesIO()
        np.savez_compressed(raw, k=np.asarray(keys[start:end]),
                            v=np.asarray(values[start:end]))
        payload = raw.getvalue()
        blob_hash = digest(payload)
        blob_path = out / "blobs" / (blob_hash + ".npz")
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        if not blob_path.exists():
            blob_path.write_bytes(payload)
        prefix = digest(stream[:end * 4])
        # A KV block is only safely reusable for the SAME *preceding* tokens.
        blocks.append({"start": start, "end": end,
                       "prefix_sha256": prefix,
                       "blob_sha256": blob_hash})
    manifest = {
        "format": FORMAT,
        "source": source,
        "representation": "flat_k_unrotated_v_raw",  # Aitherium capture convention
        "tokens": len(ids),
        "token_sha256": digest(stream),
        "token_bytes_zlib_base64": base64.b64encode(zlib.compress(stream)).decode("ascii"),
        "block_tokens": block,
        "blocks": blocks,
    }
    path = out / "manifest.json"
    write_json(path, manifest)
    return path


def read_manifest(path: Path):
    """Validate version, token stream, contiguous ranges, and prefix hashes.

    This is an integrity check against inadvertent changes, not a signature.
    A remote/untrusted manifest additionally needs a trusted signing context.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != FORMAT or data.get("representation") != "flat_k_unrotated_v_raw":
        raise ValueError("unknown manifest format or KV representation")
    stream = zlib.decompress(base64.b64decode(data["token_bytes_zlib_base64"]))
    if len(stream) != data["tokens"] * 4 or digest(stream) != data["token_sha256"]:
        raise ValueError("token stream does not match manifest")
    expected_start = 0
    for b in data["blocks"]:
        s, e = b["start"], b["end"]
        if s != expected_start or not (s < e <= data["tokens"]):
            raise ValueError("noncontiguous or invalid blocks")
        if digest(stream[:e * 4]) != b["prefix_sha256"]:
            raise ValueError("token-prefix hash mismatch")
        expected_start = e
    if expected_start != data["tokens"]:
        raise ValueError("manifest does not cover all tokens")
    return data


def load_validated_pack(pack_dir: Path, source_model: str, target_model: str, *, research: bool = False):
    """Use Aitherium's own safety gates; do not override acceptance checks."""
    from transformers import AutoConfig, AutoTokenizer
    from aither_kvcache.kvtransfer import KVGeometry, load_pack
    src_tok = AutoTokenizer.from_pretrained(source_model)
    tgt_tok = AutoTokenizer.from_pretrained(target_model)
    live_src = KVGeometry.from_hf(source_model, AutoConfig.from_pretrained(source_model),
                                  src_tok, "float16")
    live_tgt = KVGeometry.from_hf(target_model, AutoConfig.from_pretrained(target_model),
                                  tgt_tok, "float16")
    pack = load_pack(pack_dir, live_source=live_src, live_target=live_tgt,
                     require_acceptance=not research)
    if pack.alignment is not None:
        raise ValueError("this first prototype handles only positional/same-tokenizer packs; "
                         "span-aligned packs need translate_span and offset manifests")
    return pack, live_src


def sync(manifest_file: Path, dest: Path, *, exact: bool = False,
         pack_dir: Path | None = None, source_model: str | None = None,
         target_model: str | None = None, research: bool = False):
    """Reuse verified persisted blocks or translate missing source blocks.

    The destination key binds the source geometry, target model, mapper pack,
    token prefix and serialized block hash; unaccepted research mappers must
    not be silently substituted for Aitherium-accepted production mappings.
    This operation writes *disk files*, not a live GPU cache.
    """
    manifest = read_manifest(manifest_file)
    source = manifest["source"]
    src_store = manifest_file.parent / "blobs"
    dest.mkdir(parents=True, exist_ok=True)
    pack = None
    pack_identity = None
    if not exact:
        if not (pack_dir and source_model and target_model):
            raise ValueError("cross-model sync requires --pack, --source-model, --target-model")
        pack, live_src = load_validated_pack(pack_dir, source_model, target_model, research=research)
        if (source["model_id"] != source_model or
                source["tokenizer_sha256"] != live_src.tokenizer_sha256 or
                int(source["flat_width"]) != live_src.flat_width):
            raise ValueError("source manifest does not match the live mapper source")
        pack_identity = digest(
            (file_digest(pack_dir / "mapper.npz") +
             file_digest(pack_dir / "mapper.manifest.json")).encode("ascii"))
    reused = transferred = bytes_read = 0
    for block in manifest["blocks"]:
        # Target-cache lookup includes model, mapping version, and full token prefix.
        cache_identity = {
            "source_model": source["model_id"],
            "source_tokenizer": source["tokenizer_sha256"],
            "target_model": source["model_id"] if exact else target_model,
            "pack_sha256": "exact" if exact else pack_identity,
            "start": block["start"], "end": block["end"],
            "prefix_sha256": block["prefix_sha256"],
            "source_blob_sha256": block["blob_sha256"],
        }
        cache_key = digest(manifest_key_bytes(cache_identity))
        dst = dest / (cache_key + ".npz")
        checksum = dest / (cache_key + ".sha256")
        if dst.is_file() and checksum.is_file() and checksum.read_text().strip() == file_digest(dst):
            reused += 1
            continue
        blob = src_store / (block["blob_sha256"] + ".npz")
        if not blob.is_file() or file_digest(blob) != block["blob_sha256"]:
            raise RuntimeError(f"source KV block {block['start']}:{block['end']} missing/corrupt")
        bytes_read += blob.stat().st_size
        if exact:
            shutil.copyfile(blob, dst)
        else:
            # The source blocks are EXACTLY the form expected by translate_cache:
            # 2-D flat arrays and keys with source RoPE already stripped.
            from aither_kvcache.kvtransfer.transfer import translate_cache
            with np.load(blob, allow_pickle=False) as data:
                k = np.asarray(data["k"], dtype=np.float32)
                v = np.asarray(data["v"], dtype=np.float32)
            if (k.shape != v.shape or k.shape[0] != block["end"] - block["start"]
                    or k.shape[1] != pack.source.flat_width):
                raise ValueError("source tensor shape mismatch")
            positions = np.arange(block["start"], block["end"], dtype=np.int64)
            target_layers = translate_cache(k, v, pack, positions)
            arrays = {}
            for i, (tk, tv) in enumerate(target_layers):
                arrays[f"k_{i}"] = tk.astype(np.float16)
                arrays[f"v_{i}"] = tv.astype(np.float16)
            save_npz(dst, **arrays)
        checksum.write_text(file_digest(dst), encoding="ascii")
        transferred += 1
    print(f"Model 1: {manifest['tokens']:,} tokens / {len(manifest['blocks'])} blocks")
    print(f"Model 2: {reused} already present; {transferred} newly transferred/translated")
    print(f"Source data fetched: {bytes_read:,} bytes")
    print("Mode:", "byte-exact same-model copy" if exact else ("Aitherium KVTransfer / RESEARCH, UNACCEPTED MAPPER" if research else "Aitherium KVTransfer / ACCEPTED MAPPER"))
    print("Output: persisted KV block files, NOT yet injected into a live model")
    return {"reused": reused, "transferred": transferred, "source_payload_bytes": bytes_read,
            "blocks": len(manifest["blocks"]), "mode": "exact" if exact else "aitherium-kvtransfer"}


def capture(args):
    if not 1 <= args.max_tokens <= 512:
        raise ValueError("v3 safety cap for 8 GB Macs: --max-tokens must be 1..512")
    if not 1 <= args.prefill_chunk <= 256:
        raise ValueError("v3 safety cap: --prefill-chunk must be 1..256")
    # Real (non-MLA) HuggingFace prefill, using Aitherium's capture code.
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from aither_kvcache.kvtransfer import KVGeometry
    from aither_kvcache.kvtransfer.capture import _extract_kv, _stack_layers

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device != "cpu" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    geom = KVGeometry.from_hf(args.model, cfg, tok, "float16" if device != "cpu" else "float32")
    if geom.is_latent:
        raise ValueError("this prototype cannot capture MLA: Aitherium uses LatentCapturer")
    text = args.text.read_text(encoding="utf-8")
    ids = np.asarray(tok(text, add_special_tokens=False)["input_ids"][:args.max_tokens],
                     dtype=np.int32)
    if not len(ids):
        raise ValueError("text tokenized to an empty context")
    if getattr(cfg, "max_position_embeddings", None) and len(ids) > cfg.max_position_embeddings:
        raise ValueError("input context exceeds model's advertised max_position_embeddings")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation="eager").to(device).eval()
    past = None
    print(f"Capturing {len(ids):,} tokens from {args.model} on {device} ...")
    with torch.inference_mode():
        for start in range(0, len(ids), args.prefill_chunk):
            end = min(start + args.prefill_chunk, len(ids))
            batch = torch.tensor(ids[start:end].astype(np.int64),
                                 device=device).unsqueeze(0)
            kwargs = {"input_ids": batch, "use_cache": True,
                      "attention_mask": torch.ones((1, end), dtype=torch.long, device=device),
                      "cache_position": torch.arange(start, end, device=device)}
            if past is not None:
                kwargs["past_key_values"] = past
            past = model(**kwargs).past_key_values
    print("Flattening and stripping RoPE with Aitherium's _stack_layers...")
    k, v = _stack_layers(_extract_kv(past), geom,
                         np.arange(len(ids), dtype=np.int64))
    source = {**geom.to_dict(), "flat_width": geom.flat_width}
    path = publish(ids, k, v, args.out, source, args.block)
    print(f"Wrote {path} ({len(ids):,} tokens, {len(range(0, len(ids), args.block))} blocks)")


def demo(args):
    """Test manifest-first zero-transfer logic WITHOUT claiming model accuracy."""
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    n = args.tokens
    rng = np.random.default_rng(42)
    # Simulated token IDs and tiny fake KV tensors: transport test only.
    ids = rng.integers(0, 32000, size=n, dtype=np.int32)
    k = rng.standard_normal((n, 8)).astype(np.float16)
    v = rng.standard_normal((n, 8)).astype(np.float16)
    src = {"model_id": "SIMULATED_MODEL", "tokenizer_sha256": "demo-only", "flat_width": 8}
    manifest = publish(ids, k, v, root / "model1", src, args.block)
    print(f"DEMO ONLY: {n:,}-token manifest and fake KV blocks; no actual LLM was run.")
    print("First transfer:")
    sync(manifest, root / "model2", exact=True)
    print("Second transfer (manifest-first lookup):")
    sync(manifest, root / "model2", exact=True)
    print(f"Manifest: {manifest}")


# ---------------------------------------------------------
# Ollama integration (safe for small, sequential local models)
# ---------------------------------------------------------
# This deliberately does NOT claim that Ollama exposes or imports raw KV tensors.
# The manifests below describe *text-level* handoff packets. Real tensor capture
# and validated Aitherium KVTransfer remain available through capture/sync above.

def ollama_request(base_url: str, path: str, payload=None, timeout: int = 120):
    """Tiny standard-library Ollama client; no separate Python SDK needed."""
    from urllib import error, request

    url = base_url.rstrip("/") + path
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=body,
                          headers={"Content-Type": "application/json"},
                          method="POST" if payload is not None else "GET")
    try:
        with request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except error.HTTPError as exc:
        detail = exc.read(600).decode("utf-8", "replace")
        raise RuntimeError(f"Ollama HTTP {exc.code} on {path}: {detail}") from exc
    except error.URLError as exc:
        raise RuntimeError("Cannot reach Ollama at " + base_url +
                           ". Launch the Ollama application or run `ollama serve`.") from exc


def ollama_unload(base_url: str, model: str):
    # Official unload request: same endpoint, with keep_alive=0 and empty prompt.
    ollama_request(base_url, "/api/generate",
                   {"model": model, "prompt": "", "keep_alive": 0, "stream": False},
                   timeout=90)


def report_ollama_result(label: str, result: dict):
    ns_to_ms = lambda k: (f"{result[k]/1_000_000:,.1f} ms"
                          if isinstance(result.get(k), (int, float)) else "not reported")
    cached = result.get("prompt_eval_cached_count")
    print(f"{label}:")
    print(f"  prompt tokens: {result.get('prompt_eval_count', 'not reported')}")
    print(f"  cached prompt tokens: {cached if cached is not None else 'not reported by Ollama'}")
    print(f"  prompt evaluation: {ns_to_ms('prompt_eval_duration')}")
    print(f"  total time: {ns_to_ms('total_duration')}")
    print(f"  output tokens: {result.get('eval_count', 'not reported')}")


def text_handoff_manifest(note: str, root: Path, source_model: str,
                          block_bytes: int = 256):
    """Content-addressed TEXT blocks, not transformer keys/values."""
    payload = note.encode("utf-8")
    src = root / "source" / "blocks"
    src.mkdir(parents=True, exist_ok=True)
    blocks = []
    for start in range(0, len(payload), block_bytes):
        chunk = payload[start:start + block_bytes]
        sha = digest(chunk)
        f = src / (sha + ".bin")
        if f.exists() and file_digest(f) != sha:
            raise RuntimeError("Existing source block corrupt: " + str(f))
        if not f.exists():
            f.write_bytes(chunk)
        blocks.append({"start_byte": start, "byte_size": len(chunk), "sha256": sha})
    manifest = {
        "format": "rtx-memorylink-text-handoff-v2",
        "warning": "Text packet only: not a KV-cache or cross-model KV transfer",
        "source_model": source_model,
        "content_sha256": digest(payload),
        "content_bytes": len(payload),
        "blocks": blocks,
    }
    mf = root / "source" / "handoff-manifest.json"
    write_json(mf, manifest)
    return mf


def receive_text_manifest(manifest_file: Path, receiver_dir: Path):
    """Manifest-first lookup, then fetch only missing *text* blocks."""
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("format") != "rtx-memorylink-text-handoff-v2":
        raise ValueError("Unsupported text manifest")
    src = manifest_file.parent / "blocks"
    dst = receiver_dir / "blocks"
    dst.mkdir(parents=True, exist_ok=True)
    reused = sent = sent_bytes = 0
    chunks = []
    cursor = 0
    for block in manifest["blocks"]:
        sha = block["sha256"]
        expected = block["byte_size"]
        if block["start_byte"] != cursor or expected <= 0:
            raise ValueError("Noncontiguous text manifest")
        target = dst / (sha + ".bin")
        if target.is_file() and file_digest(target) == sha and target.stat().st_size == expected:
            reused += 1
        else:
            origin = src / (sha + ".bin")
            if not origin.is_file() or file_digest(origin) != sha or origin.stat().st_size != expected:
                raise RuntimeError("Source text block missing/corrupt: " + sha)
            shutil.copyfile(origin, target)
            sent += 1
            sent_bytes += expected
        chunks.append(target.read_bytes())
        cursor += expected
    reconstructed = b"".join(chunks)
    if len(reconstructed) != manifest["content_bytes"] or digest(reconstructed) != manifest["content_sha256"]:
        raise ValueError("Received text does not match manifest hash")
    return reconstructed.decode("utf-8"), {"reused": reused, "transferred": sent,
                                           "payload_bytes": sent_bytes}


def ollama_test(args):
    """Actual Ollama requests + text-level manifest transfer, never hidden KV injection."""
    from urllib.parse import urlsplit
    host = urlsplit(args.url).hostname
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("For safety, this prototype connects only to LOCAL Ollama")
    if args.num_ctx < 512 or args.num_ctx > 2048:
        raise ValueError("8 GB safety limit: use --num-ctx between 512 and 2048")
    if not 16 <= args.num_predict <= 128:
        raise ValueError("8 GB safety limit: --num-predict must be 16..128")
    if args.block_bytes < 32:
        raise ValueError("--block-bytes must be at least 32")
    if args.model1 == args.model2:
        raise ValueError("Choose two different Qwen models for this handoff test")

    default_brief = (
        "This is a test of AI memory handoff, not a real deployment. "
        "Project name: AURORA HARBOR. The exact codeword is COBALT-PEBBLE-731. "
        "The rollout window is Wednesday morning. "
        "The goal is to preserve this fact in a short message from Model One to Model Two. "
        "The receiving model must answer using only the transferred message."
    )
    brief = args.text.read_text(encoding="utf-8") if args.text else default_brief
    # We cannot know the exact tokenization before sending; bound input bytes as a
    # conservative, easy-to-understand cap for the two small local models.
    if len(brief.encode("utf-8")) > 2600:
        raise ValueError("Text > 2600 bytes. For 8 GB safety use a short test document first.")

    print("RTX MemoryLink v2 / Ollama sequential handoff")
    print("WARNING: This transfers text and manifests, NOT real Ollama KV tensors.")
    print(f"Models: {args.model1} -> {args.model2}; per-request num_ctx={args.num_ctx}")

    tags = ollama_request(args.url, "/api/tags")
    installed = {m.get("name") for m in tags.get("models", [])}
    for model in (args.model1, args.model2):
        if model not in installed:
            raise RuntimeError(f"Missing Ollama model {model}. Install with `ollama pull {model}`")
    before = ollama_request(args.url, "/api/ps").get("models", [])
    other = [m.get("name", "?") for m in before if m.get("name") not in (args.model1, args.model2)]
    if other:
        raise RuntimeError("For your 8 GB limit, unload other models before testing: " +
                           ", ".join(other))

    # Explicit per-request controls work even when the launchctl variables have
    # not been inherited by an already-running Ollama server.
    options = {"num_ctx": args.num_ctx, "num_predict": args.num_predict,
               "temperature": 0, "seed": 42}
    source_prompt = (
        "Read this context and create a very short memory note for another AI. "
        "Preserve the EXACT project name, codeword, and rollout time if present. "
        "Write only the note, no explanation.\n\nCONTEXT:\n" + brief
    )
    print("\n[1] Model One: create memory note (and test same-model prompt reuse)")
    first = second = None
    try:
        # Starting cold avoids conflating earlier interactive Ollama sessions.
        ollama_unload(args.url, args.model1)
        ollama_unload(args.url, args.model2)
        first = ollama_request(args.url, "/api/generate", {
            "model": args.model1, "prompt": source_prompt,
            "think": False, "stream": False, "keep_alive": "45s",
            "options": options,
        }, timeout=240)
        report_ollama_result("  Model One first call", first)
        # Reuse probe: same source model, same prompt, still resident.
        second = ollama_request(args.url, "/api/generate", {
            "model": args.model1, "prompt": source_prompt,
            "think": False, "stream": False, "keep_alive": 0,
            "options": options,
        }, timeout=240)
        report_ollama_result("  Model One repeat", second)
        note = first.get("response", "").strip()
        if not note:
            raise RuntimeError("Model One returned an empty memory note")
        if len(note.encode("utf-8")) > 8000:
            raise RuntimeError("Unexpectedly long memory note; refusing to pass to Model Two")
        print("\nModel One handoff note:\n" + note)
    finally:
        # Never leave Model One in memory while Model Two is running.
        ollama_unload(args.url, args.model1)

    print("\n[2] RTX manifest: publish note, search receiver, fetch missing blocks")
    out = args.out
    manifest_file = text_handoff_manifest(note, out, args.model1, args.block_bytes)
    received, stats1 = receive_text_manifest(manifest_file, out / "receiver")
    _, stats2 = receive_text_manifest(manifest_file, out / "receiver")
    print("  First lookup:", stats1)
    print("  Second lookup:", stats2)
    print("  These bytes are LOCAL TEXT-PACKET transport, not saved GPU prefill bytes.")

    print("\n[3] Model Two: answer using ONLY Model One's transferred note")
    target_prompt = (
        "Another AI handed you this memory note. Answer the question using ONLY "
        "the note. If unknown, say UNKNOWN. Reply in one sentence.\n\n"
        "MEMORY NOTE:\n" + received + "\n\nQUESTION:\n" + args.question
    )
    try:
        result = ollama_request(args.url, "/api/generate", {
            "model": args.model2, "prompt": target_prompt,
            "think": False, "stream": False, "keep_alive": 0,
            "options": options,
        }, timeout=240)
        report_ollama_result("  Model Two handoff call", result)
        answer = result.get("response", "").strip()
        print("\nModel Two answer:\n" + answer)
        expected = args.expect if args.expect is not None else (
            "COBALT-PEBBLE-731" if args.text is None else None)
        if expected is not None:
            print("Expected phrase present:", "YES" if expected.casefold() in answer.casefold() else "NO")
        manifest_summary = {
            "type": "ollama-text-handoff-only",
            "models": {"source": args.model1, "target": args.model2},
            "parameters": options,
            "source_prompt_sha256": digest(source_prompt.encode("utf-8")),
            "memory_note_sha256": digest(received.encode("utf-8")),
            "manifest": str(manifest_file),
            "transfer_first": stats1, "transfer_second": stats2,
            "source_first": {k: first.get(k) for k in ("prompt_eval_count", "prompt_eval_cached_count",
                                                 "prompt_eval_duration", "total_duration", "eval_count")},
            "source_repeat": {k: second.get(k) for k in ("prompt_eval_count", "prompt_eval_cached_count",
                                                  "prompt_eval_duration", "total_duration", "eval_count")},
            "target": {k: result.get(k) for k in ("prompt_eval_count", "prompt_eval_cached_count",
                                               "prompt_eval_duration", "total_duration", "eval_count")},
            "target_answer": answer,
            "expected_phrase": expected,
        }
        write_json(out / "ollama-test-results.json", manifest_summary)
        print("\nWrote", out / "ollama-test-results.json")
    finally:
        ollama_unload(args.url, args.model2)
    loaded = ollama_request(args.url, "/api/ps").get("models", [])
    print("Models still loaded:", [m.get("name") for m in loaded] or "none")
    print("STATUS: Real Ollama model-to-model TEXT handoff complete; raw KV handoff NOT tested.")


# ---------------------------------------------------------
# v3: real cross-model KV handoff (Hugging Face runtime)
# ---------------------------------------------------------
# Notes:
# * Ollama's API does not expose raw KV. The model checkpoints below are HF weights,
#   downloaded separately from Ollama GGUF weights.
# * The source model runs only during 'capture'. Target model runs only during
#   'kv-real-test'. No two model-weight sets need to coexist in GPU memory.
# * The 'research' flag allows upstream's own pre-acceptance evaluation path;
#   it is NEVER an acceptance / production bypass.


def doctor_v3():
    import importlib.util
    import platform
    print('RTX MemoryLink v3 / prerequisites (local diagnostic)')
    print('Machine:', platform.platform())
    for name in ('numpy', 'torch', 'transformers', 'aither_kvcache', 'huggingface_hub'):
        found = importlib.util.find_spec(name)
        print(f'  {name}:', 'installed' if found else 'MISSING')
    try:
        import torch
        print('  torch:', torch.__version__, 'MPS:', torch.backends.mps.is_available(),
              'CUDA:', torch.cuda.is_available())
    except ImportError:
        pass
    print('\nOllama weights are NOT usable for raw KV capture. HF FP16 downloads are separate.')
    print('Default v3 source capture: <=512 tokens, 128 recommended.')
    print('IMPORTANT: Aitherium standard fit uses a full D×D source Gram matrix.')
    print('Qwen3-0.6B D=28×8×128=28,672; float64 D×D alone is ~6.1 GiB.')
    print('Use fit-lite (experimental per-layer ridge) on an 8GB machine, not standard full fit.')


def _dual_ridge_v3(x_train, y_train, lam_rel):
    """Memory-limited dual ridge: n×n kernel, not input-width×input-width Gram."""
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc = x - mx
    yc = y - my
    kernel = xc @ xc.T
    scale = float(np.trace(kernel)) / max(1, x.shape[1])
    if not np.isfinite(scale) or scale <= 1e-15:
        raise ValueError('capture contains degenerate source activations')
    # Equal to upstream's relative ridge scale: trace(X^T X)/num_columns.
    alpha = np.linalg.solve(kernel + (lam_rel * scale) * np.eye(len(kernel)), yc)
    w = xc.T @ alpha
    b = my - mx @ w
    return w.astype(np.float32), b.astype(np.float32)


def _validation_r2_v3(y_true, y_pred, nheads, head_dim):
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mean = yt.mean(axis=0, keepdims=True)
    ss_tot = np.sum((yt - mean) ** 2, axis=0)
    ss_res = np.sum((yt - yp) ** 2, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = np.where(ss_tot > 1e-12, 1 - ss_res / ss_tot, np.nan)
    if not np.isfinite(r2).any():
        raise ValueError('validation R² undefined (held-out source data is degenerate)')
    per_head = [float(np.nanmean(r2[h*head_dim:(h+1)*head_dim]))
                for h in range(nheads)]
    return float(np.nanmean(r2)), per_head


def fit_lite_v3(args):
    """Experimental top-1 index-aligned mapper. NOT equivalent to Aitherium's full fit.

    Directly reuse Aitherium CaptureManifest, Geometry, LayerMap and write_pack.
    Full acceptance still must be earned via downstream independent evaluation.
    """
    import time
    from aither_kvcache.kvtransfer.capture import CaptureManifest
    from aither_kvcache.kvtransfer.geometry import KVGeometry, check_pair
    from aither_kvcache.kvtransfer.mapper import LayerMap
    from aither_kvcache.kvtransfer.pack import write_pack

    if not 0 < args.lambda_rel <= 10:
        raise ValueError('--lambda-rel must be in (0,10]')
    cap = CaptureManifest.read(args.capture)
    if cap.alignment is not None:
        raise ValueError('fit-lite supports only same-tokenizer positional captures')
    src, tgt = KVGeometry.from_dict(cap.source), KVGeometry.from_dict(cap.target)
    check_pair(src, tgt).raise_if_blocked()
    if src.is_latent or tgt.is_latent:
        raise ValueError('fit-lite supports only ordinary K/V, not MLA')
    if src.tokenizer_sha256 != tgt.tokenizer_sha256:
        raise ValueError('source/target tokenizer digest mismatch')
    block_s, block_t = src.per_layer_width, tgt.per_layer_width
    data = {}
    for split in ('train', 'val'):
        for side in ('src', 'tgt'):
            for role in ('k', 'v'):
                path = args.capture / f'{split}_{side}_{role}.npy'
                data[(split, side, role)] = np.load(path, mmap_mode='r')
    n_train = data[('train', 'src', 'k')].shape[0]
    n_val = data[('val', 'src', 'k')].shape[0]
    if not (64 <= n_train <= 4096 and n_val >= 32):
        raise ValueError(f'capture has train={n_train}, val={n_val} rows; require 64..4096 train and >=32 val')
    print('Experimental RAM-safe top-1 aligned-layer fit. NOT upstream top-k search.')
    print(f'Training rows: {n_train}, held-out rows: {n_val}, source width: {src.flat_width}')
    maps = {'k': [], 'v': []}
    for role in ('k', 'v'):
        source_train = data[('train', 'src', role)]
        source_val = data[('val', 'src', role)]
        target_train = data[('train', 'tgt', role)]
        target_val = data[('val', 'tgt', role)]
        for t in range(tgt.n_layers):
            # This fixed relative-depth selection avoids an O(D^2) global Gram.
            # It is intentionally a weaker baseline than upstream's learned top-k.
            s = round(t * (src.n_layers - 1) / max(1, tgt.n_layers - 1))
            sls, slt = slice(s*block_s, (s+1)*block_s), slice(t*block_t, (t+1)*block_t)
            x, y = source_train[:, sls], target_train[:, slt]
            w, b = _dual_ridge_v3(x, y, args.lambda_rel)
            pred = source_val[:, sls].astype(np.float32) @ w + b
            score, per_head = _validation_r2_v3(target_val[:, slt], pred,
                                                 tgt.n_kv_heads, tgt.head_dim)
            lm = LayerMap(target_layer=t, role=role, source_layers=[s],
                          lam_rel=float(args.lambda_rel), weight=w, bias=b,
                          val_r2_mean=score, val_r2_per_head=per_head,
                          candidate_r2={s: score})
            maps[role].append(lm)
            print(f'  {role.upper()} layer {t+1:02d}/{tgt.n_layers}: source {s:02d}, held-out R²={score:+.3f}', flush=True)
    pack = write_pack(args.out, maps, source=src, target=tgt, top_k=1,
                      regime_flags=cap.regime_flags, train_tokens=cap.n_train_tokens,
                      val_tokens=cap.n_val_tokens, corpus_sha256=cap.corpus_sha256,
                      created_at=time.time(), weight_dtype='float16')
    print(f'Wrote research mapper {args.out}: held-out R² K={pack.val_r2_k:+.4f}, V={pack.val_r2_v:+.4f}')
    print('UNVALIDATED. Official load_pack() WILL REFUSE it until sufficient downstream acceptance is recorded.')
    print('You may run kv-real-test --research for an exploratory one-case test. Do not deploy it.')


def _choose_device_v3(want):
    import torch
    if want == 'auto':
        return 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    if want == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS not available in this Python/PyTorch environment')
    if want == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available')
    return want


def _cache_key_v3(manifest, block, model_target, pack_hash):
    source = manifest['source']
    return digest(manifest_key_bytes({
        'source_model': source['model_id'],
        'source_tokenizer': source['tokenizer_sha256'],
        'target_model': model_target,
        'pack_sha256': pack_hash,
        'start': block['start'], 'end': block['end'],
        'prefix_sha256': block['prefix_sha256'],
        'source_blob_sha256': block['blob_sha256'],
    }))


def _assemble_target_layers_v3(manifest, dest, pack, pack_sha, max_tokens):
    """Stitch fully translated RTX blocks into Hugging Face per-layer K/V tensors."""
    n = manifest['tokens']
    if not 2 <= n <= max_tokens:
        raise ValueError(f'captured {n} tokens; 8GB test cap {max_tokens}. Recapture with shorter --max-tokens.')
    all_k = [[] for _ in range(pack.target.n_layers)]
    all_v = [[] for _ in range(pack.target.n_layers)]
    for block in manifest['blocks']:
        h = _cache_key_v3(manifest, block, pack.target.model_id, pack_sha)
        path = dest / (h + '.npz')
        check = dest / (h + '.sha256')
        if not (path.is_file() and check.is_file() and file_digest(path) == check.read_text().strip()):
            raise RuntimeError(f'RTX receiver blob missing/corrupt: {h[:12]}')
        with np.load(path, allow_pickle=False) as b:
            for t in range(pack.target.n_layers):
                k, v = np.asarray(b[f'k_{t}']), np.asarray(b[f'v_{t}'])
                expected = (1, pack.target.n_kv_heads, block['end'] - block['start'], pack.target.head_dim)
                if k.shape != expected or v.shape != expected:
                    raise ValueError(f'translated block geometry error layer {t}: {k.shape} != {expected}')
                all_k[t].append(k)
                all_v[t].append(v)
    result = [(np.concatenate(all_k[t], axis=2), np.concatenate(all_v[t], axis=2))
              for t in range(pack.target.n_layers)]
    for k, v in result:
        if k.shape[2] != n or v.shape[2] != n or not (np.isfinite(k).all() and np.isfinite(v).all()):
            raise ValueError('translated cache has wrong length or non-finite entries')
    return result


def _synchronize_v3(torch, device):
    if device == 'cuda':
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()


def _run_logits_v3(model, ids, torch, device, cache=None, n_prefix=0):
    """One honest next-token comparison: reference full n vs translated first n-1 + last token."""
    if cache is None:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        kw = {'input_ids': x, 'use_cache': False,
              'attention_mask': torch.ones((1, len(ids)), dtype=torch.long, device=device)}
    else:
        x = torch.tensor([[ids[-1]]], dtype=torch.long, device=device)
        kw = {'input_ids': x, 'past_key_values': cache, 'use_cache': True,
              'attention_mask': torch.ones((1, n_prefix+1), dtype=torch.long, device=device),
              'cache_position': torch.arange(n_prefix, n_prefix+1, device=device)}
    _synchronize_v3(torch, device)
    t = __import__('time').perf_counter()
    with torch.inference_mode():
        out = model(**kw)
        lg = out.logits[0, -1, :].float().cpu()
    _synchronize_v3(torch, device)
    elapsed = (__import__('time').perf_counter() - t) * 1000
    return lg, elapsed


def _quality_v3(ref, cand, torch):
    # Distribution divergence, not an accuracy claim or upstream acceptance.
    r = torch.log_softmax(ref, dim=-1)
    c = torch.log_softmax(cand, dim=-1)
    p = r.exp()
    return {
        'top1_matches_target_reference': bool(int(ref.argmax()) == int(cand.argmax())),
        'reference_top1_id': int(ref.argmax()), 'candidate_top1_id': int(cand.argmax()),
        'kl_reference_to_candidate_nats': float((p * (r - c)).sum()),
        'logit_cosine': float(torch.nn.functional.cosine_similarity(ref[None], cand[None]).item()),
    }


def kv_real_test_v3(args):
    import gc
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from aither_kvcache.kvtransfer.transfer import _to_cache  # upstream's own receiver bridge

    device = _choose_device_v3(args.device)
    if not 2 <= args.max_tokens <= 512:
        raise ValueError('--max-tokens must be 2..512 on this 8GB safety profile')
    manifest = read_manifest(args.manifest)
    if manifest['source'].get('model_id') != args.source_model:
        raise ValueError('captured source model does not match --source-model')
    n = manifest['tokens']
    if n > args.max_tokens:
        raise ValueError(f'context {n} exceeds --max-tokens {args.max_tokens}; use shorter capture')
    ids = np.frombuffer(zlib.decompress(base64.b64decode(manifest['token_bytes_zlib_base64'])), dtype='<i4').astype(np.int64)
    if len(ids) != n:
        raise ValueError('manifest token count differs from decoded stream')

    print('RTX MemoryLink v3 / ACTUAL raw-KV HF experiment')
    print(f'{args.source_model} => {args.target_model}; device={device}; tokens={n}')
    print('No Ollama API is used here. These are Hugging Face checkpoints.')
    print('Acceptance policy:', 'RESEARCH ONLY (unaccepted allowed)' if args.research else 'STRICT: approved mapper only')
    print('[1] Loading upstream Aitherium mapper with its geometry and checksum checks...')
    pack, src_geom = load_validated_pack(args.pack, args.source_model, args.target_model,
                                         research=args.research)
    if pack.target.model_id != args.target_model:
        raise ValueError('target model ID differs from mapper target')
    if manifest['source']['tokenizer_sha256'] != src_geom.tokenizer_sha256:
        raise ValueError('tokenizer mismatch: unsafe to reuse cache positions')
    pack_hash = digest((file_digest(args.pack/'mapper.npz') +
                        file_digest(args.pack/'mapper.manifest.json')).encode('ascii'))
    print('[2] RTX manifest lookup; translating ONLY missing blocks...')
    t = time.perf_counter()
    first = sync(args.manifest, args.dest, pack_dir=args.pack,
                 source_model=args.source_model, target_model=args.target_model,
                 research=args.research)
    sync_ms = (time.perf_counter()-t)*1000
    t = time.perf_counter()
    layers = _assemble_target_layers_v3(manifest, args.dest, pack, pack_hash, args.max_tokens)
    stitch_ms = (time.perf_counter()-t)*1000
    layers_prefix = [(k[:, :, :-1, :], v[:, :, :-1, :]) for k, v in layers]
    del layers

    # Explicit matching of tokenizer input IDs against the registered target tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    if int(ids.min()) < 0 or int(ids.max()) >= len(tokenizer):
        raise ValueError('token IDs outside target tokenizer vocabulary')
    print('[3] Loading ONLY target model (source model exited after earlier capture)...')
    dtype = torch.float16 if device != 'cpu' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.target_model, dtype=dtype, attn_implementation='eager').to(device).eval()
    try:
        print('[4] Reference prefill vs ACTUAL injected target KV; scrambled-cache sanity control...')
        base, base_ms = _run_logits_v3(model, ids.tolist(), torch, device)
        injected = _to_cache(layers_prefix, torch, device, dtype)
        candidate, candidate_ms = _run_logits_v3(model, ids.tolist(), torch, device,
                                                  cache=injected, n_prefix=n-1)
        del injected
        # A scrambled cache is a sanity check ONLY, not Aitherium's official
        # different-document negative control used for mapper acceptance.
        bad_layers = [(np.roll(k, 1, axis=2), np.roll(v, 1, axis=2)) for k, v in layers_prefix]
        bad_cache = _to_cache(bad_layers, torch, device, dtype)
        bad, bad_ms = _run_logits_v3(model, ids.tolist(), torch, device,
                                     cache=bad_cache, n_prefix=n-1)
        del bad_cache, bad_layers
        nocontxt, nocontxt_ms = _run_logits_v3(model, [int(ids[-1])], torch, device)
        quality = _quality_v3(base, candidate, torch)
        wrong_quality = _quality_v3(base, bad, torch)
        floor_quality = _quality_v3(base, nocontxt, torch)
        ref_token = tokenizer.decode([quality['reference_top1_id']])
        recv_token = tokenizer.decode([quality['candidate_top1_id']])
        print('  Target reference next token:', repr(ref_token))
        print('  Injected-cache next token:', repr(recv_token))
        print('  Top-1 match:', 'YES' if quality['top1_matches_target_reference'] else 'NO')
        print('  KL divergence (nats):', f"{quality['kl_reference_to_candidate_nats']:.5f}")
        print('  Scrambled-control KL:', f"{wrong_quality['kl_reference_to_candidate_nats']:.5f}")
        print('  No-context KL:', f"{floor_quality['kl_reference_to_candidate_nats']:.5f}")
        print('  Total baseline target prefill:', f'{base_ms:.2f} ms')
        print('  RTX lookup + transfer/translation:', f'{sync_ms:.2f} ms')
        print('  Restore/stitch time:', f'{stitch_ms:.2f} ms')
        print('  Target final-token decode:', f'{candidate_ms:.2f} ms')
        print('  Note: single-run timings include cold-start/kernel overhead; no speedup established.')
        report = {
            'type': 'actual-hf-tensor-injection-single-sample-v3',
            'source_model': args.source_model, 'target_model': args.target_model,
            'device': device, 'tokens': n,
            'mapper_approved': not args.research,
            'quality': quality,
            'scrambled_cache_control': wrong_quality,
            'no_context_control': floor_quality,
            'timing_ms': {'reference_full_prefill': base_ms, 'rtx_manifest_sync': sync_ms,
                          'stitch_target_cache': stitch_ms, 'injected_one_token_forward': candidate_ms,
                          'scrambled_control': bad_ms, 'no_context': nocontxt_ms,
                          'end_to_end_handoff_excl_model_mapper_loading': sync_ms + stitch_ms + candidate_ms},
            'rtx_first_lookup': first,
            'limitations': [
                'One-token, one-document exploratory comparison cannot establish model-quality retention',
                'Scrambled-cache control is not an independent-document control',
                'Even a top-1 match cannot satisfy upstream 384-position acceptance gate',
                'No erasure coding is performed; RTX currently supplies hash-verified storage/dedup',
                'Sync uses local files; transfer bytes measure disk payload, not a network or GPU link',
            ],
        }
        write_json(args.out, report)
        print('Wrote', args.out)
        print('STATUS: REAL cross-model KV injection EXECUTED; quality not established by this single test.')
    finally:
        del model
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()
        if device == 'cuda':
            torch.cuda.empty_cache()


def self_test_v3():
    import tempfile
    root = Path(tempfile.mkdtemp(prefix='rtx-memorylink-v3-selftest-'))
    try:
        ids = np.arange(35, dtype=np.int32)
        k = np.arange(35*6, dtype=np.float32).reshape(35, 6)
        v = -k
        mf = publish(ids, k, v, root/'model1',
                     {'model_id': 'LOCAL_FAKE', 'tokenizer_sha256': 'local-test', 'flat_width': 6},
                     block=16)
        a = sync(mf, root/'receiver', exact=True)
        b = sync(mf, root/'receiver', exact=True)
        assert a['transferred'] == 3 and b['reused'] == 3 and b['source_payload_bytes'] == 0
        m = read_manifest(mf)
        assert len(m['blocks']) == 3
        m['blocks'][0]['prefix_sha256'] = '0'*64
        altered = root/'bad.json'
        write_json(altered, m)
        try:
            read_manifest(altered)
            raise AssertionError('tampered manifest was accepted')
        except ValueError as exc:
            assert 'prefix' in str(exc)
        rng = np.random.default_rng(5)
        x = rng.normal(size=(45, 8)).astype(np.float32)
        y = x @ rng.normal(size=(8, 6)).astype(np.float32)
        w, bias = _dual_ridge_v3(x, y, 0.01)
        score, heads = _validation_r2_v3(y, x @ w + bias, nheads=2, head_dim=3)
        assert score > 0.90, score
        print('SELF-TEST PASS: block dedup; SHA manifest tamper detection; bounded dual-ridge shape/reconstruction.')
        print('No model weights were loaded. This is NOT a live KVTransfer quality test.')
    finally:
        shutil.rmtree(root)


# ===========================================================================
# v4 RESEARCH TOOLS: polynomial field candidate indexing, bit-exact reversible
# delta codec and warm-cache comparison. All preserve raw tensor bits.
# Sources: Redtail XMT4 GF(256) 0x11d; DarkRock byte-exact storage invariants.
# RTX XMT4 polynomial arms are NOT a deduplication or compression algorithm.
# ===========================================================================

def _gf_mul2_v4(b: bytes) -> bytes:
    # XMT4 field polynomial 0x11d; multiplication by x in GF(2^8).
    return bytes((((v << 1) ^ (0x1d if v & 0x80 else 0)) & 0xff) for v in b)


def _xor_bytes_v4(left: bytes, right: bytes) -> bytes:
    if len(left) != len(right):
        raise ValueError('bit-delta requires equal-length fields')
    # Vectorized bitwise XOR leaves *every* float bit untouched on reconstruction.
    return np.bitwise_xor(np.frombuffer(left, dtype=np.uint8),
                          np.frombuffer(right, dtype=np.uint8)).tobytes()


def _field_codec_v4(fields, *, level=3):
    """Lossless field-level candidate dedup + XOR delta evaluation.

    This is a NEW, experimental KV adapter inspired by RedTail's field-level
    GF(256) design, NOT a port/claim of a 'polynomial dedup' algorithm from XMT4.
    A GF(2) polynomial CRC only hunts candidates; a byte-exact check authorizes reuse.
    No canonicalizer, tensor rounding, NaN normalization or zero elimination.
    """
    import time
    t0 = time.perf_counter()
    seen = {}  # (CRC32, byte length) -> list[(raw bytes, packed id)]
    preceding = {}  # (role, layer, head) -> previous *raw* field
    raw_total = baseline_total = selected_payload_total = 0
    refs = deltas = normals = zero_fields = collisions = 0
    n_fields = gf_checks = 0
    # fields yields (unique field name, reuse lane, exact raw bytes)
    for name, lane, raw in fields:
        n_fields += 1
        raw_total += len(raw)
        baseline = zlib.compress(raw, level)
        baseline_total += min(len(raw), len(baseline))
        # CRC32 is an actual polynomial fingerprint, NOT proof of identity.
        p = (zlib.crc32(raw), len(raw))
        prev = seen.get(p, [])
        if len(raw) == 0:
            zero_fields += 1
        is_duplicate = False
        for old, _old_name in prev:
            if old == raw:
                is_duplicate = True
                break
            collisions += 1
        if is_duplicate:
            refs += 1
            # No payload, exact identity independently verified.
        else:
            if len(prev) >= 8:
                raise ValueError('too many polynomial collisions: refuse unsafe candidate index')
            seen.setdefault(p, []).append((raw, name))
            best_size = min(len(raw), len(baseline))
            chosen_delta = None
            if lane in preceding and len(preceding[lane]) == len(raw):
                delta = _xor_bytes_v4(raw, preceding[lane])
                packed = zlib.compress(delta, level)
                if len(packed) < best_size:
                    # Strict bit-perfect reconstruction test for the chosen method.
                    if _xor_bytes_v4(zlib.decompress(packed), preceding[lane]) != raw:
                        raise AssertionError('GF(2) XOR delta did not reconstruct exactly')
                    chosen_delta = packed
                    best_size = len(packed)
            if chosen_delta is None:
                normals += 1
            else:
                deltas += 1
            selected_payload_total += best_size
        preceding[lane] = raw
        # XMT4 0x11d sample check. These deterministic arms are derived redundancy,
        # never counted as byte savings or transferred in this benchmark.
        if raw:
            c0 = raw[:64]
            c1 = _gf_mul2_v4(c0)
            c2 = _gf_mul2_v4(c1)
            c3 = _gf_mul2_v4(c2)
            if len(c1) != len(c0) or len(c2) != len(c0) or len(c3) != len(c0):
                raise AssertionError('XMT4 field arm geometry failure')
            gf_checks += 1
    # Explicitly exclude cost of persistence metadata, checksums, and refs from
    # byte claims: this is a codec potential benchmark, not a storage win.
    return {
        'method': 'bit-exact-field-experiment-not-the-XMT4-transport-codec',
        'canonizer': False,
        'polynomial': 'GF(2) CRC32 candidates; GF(256) 0x11d TX arms verified as controls',
        'field_count': n_fields,
        'raw_bytes': raw_total,
        'baseline_raw_or_zlib_bytes': baseline_total,
        'candidate_payload_bytes_excluding_metadata': selected_payload_total,
        'exact_field_refs': refs,
        'xor_delta_fields': deltas,
        'raw_or_zlib_fields': normals,
        'crc_collisions_rejected_by_exact_comparison': collisions,
        'gf256_tx_arm_samples_verified': gf_checks,
        'estimated_payload_saving_vs_baseline_percent':
            100.0 * (baseline_total - selected_payload_total) / baseline_total if baseline_total else 0.,
        'elapsed_ms': (time.perf_counter()-t0)*1000,
        'limitations': [
            'No canonicalizer. Reversible delta uses exact XOR on raw bytes, not float math.',
            'Candidate polynomial fingerprints never authorize deletion without raw-byte equality.',
            'This measures codec payload potential, not protected bytes or end-to-end transfer speed.',
            'Redtail XMT4 SPF3/SPF4 and RS42 are redundancy/transport modes, not polynomial dedup.',
            'No bit-level encoding or RTX TX transport change is active in kv-real-test.',
        ],
    }


def _source_field_generator_v4(manifest_file: Path):
    manifest = read_manifest(manifest_file)
    src = manifest['source']
    width = int(src['flat_width'])
    # Geometry from Aitherium capture manifest, not inferred from float distribution.
    layers = int(src['n_layers'])
    heads = int(src['n_kv_heads'])
    head_dim = int(src['head_dim'])
    if layers*heads*head_dim != width:
        raise ValueError('source manifest geometry missing/inconsistent: cannot scan fields')
    for block in manifest['blocks']:
        path = manifest_file.parent/'blobs'/f"{block['blob_sha256']}.npz"
        if file_digest(path) != block['blob_sha256']:
            raise ValueError('corrupt source blob in field scan')
        with np.load(path, allow_pickle=False) as arr:
            for role in ('k','v'):
                a=np.asarray(arr[role])
                if a.ndim != 2 or a.shape[1] != width:
                    raise ValueError('source field scan geometry mismatch')
                for layer in range(layers):
                    for head in range(heads):
                        sl=slice((layer*heads+head)*head_dim, (layer*heads+head+1)*head_dim)
                        raw=np.ascontiguousarray(a[:,sl]).tobytes()
                        lane=(role,layer,head)
                        yield (f"{block['start']}:{block['end']}:{role}:{layer}:{head}",lane,raw)


def field_scan_v4(args):
    stats = _field_codec_v4(_source_field_generator_v4(args.manifest), level=args.zlib_level)
    write_json(args.out, stats)
    print('RTX v4 / noncanonized FIELD + BIT exactness scan')
    print('Fields:', stats['field_count'], 'CRC collisions checked:', stats['crc_collisions_rejected_by_exact_comparison'])
    print('Exact references:', stats['exact_field_refs'], 'XOR-delta fields:', stats['xor_delta_fields'])
    print('TX GF256 0x11d arms sampled:', stats['gf256_tx_arm_samples_verified'])
    print('Raw bytes:', f"{stats['raw_bytes']:,}")
    print('Raw-or-zlib control:', f"{stats['baseline_raw_or_zlib_bytes']:,}")
    print('Chosen payload bytes (excludes headers/index):', f"{stats['candidate_payload_bytes_excluding_metadata']:,}")
    print('Potential delta vs baseline: %.2f%% (NOT measured end-to-end speedup)' % stats['estimated_payload_saving_vs_baseline_percent'])
    print('Time:', '%.1f ms' % stats['elapsed_ms'])
    print('Wrote', args.out)


def _stats_v4(values):
    import statistics
    s=sorted(values)
    return {'median_ms':float(statistics.median(s)),
            'p95_ms':float(s[max(0,int(np.ceil(len(s)*.95))-1)]),
            'all_ms':[round(x,3) for x in values]}


def kv_bench_v4(args):
    """Warm, sequential, matched device context benchmark with explicit limitations."""
    import gc, time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from aither_kvcache.kvtransfer.transfer import _to_cache
    if not 2 <= args.max_tokens <= 512 or not 2 <= args.repeats <= 10:
        raise ValueError('8GB safety: tokens 2..512, repeats 2..10')
    device=_choose_device_v3(args.device)
    manifest=read_manifest(args.manifest)
    n=int(manifest['tokens'])
    if n > args.max_tokens: raise ValueError('manifest token count exceeds safety limit')
    ids=np.frombuffer(zlib.decompress(base64.b64decode(manifest['token_bytes_zlib_base64'])),dtype='<i4').astype(np.int64).tolist()
    pack, src=load_validated_pack(args.pack,args.source_model,args.target_model,research=args.research)
    if manifest['source']['model_id'] != args.source_model or src.tokenizer_sha256 != manifest['source']['tokenizer_sha256']:
        raise ValueError('source identity/tokenizer mismatch')
    pack_hash=digest((file_digest(args.pack/'mapper.npz')+file_digest(args.pack/'mapper.manifest.json')).encode('ascii'))
    # Measure *both* cold and warm content-store lookup, separately from model timing.
    t=time.perf_counter()
    first=sync(args.manifest,args.dest,pack_dir=args.pack,source_model=args.source_model,
               target_model=args.target_model,research=args.research)
    first_ms=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    second=sync(args.manifest,args.dest,pack_dir=args.pack,source_model=args.source_model,
                target_model=args.target_model,research=args.research)
    hit_ms=(time.perf_counter()-t)*1000
    t=time.perf_counter()
    layers=_assemble_target_layers_v3(manifest,args.dest,pack,pack_hash,args.max_tokens)
    prefix=[(k[:,:,:-1,:],v[:,:,:-1,:]) for k,v in layers]
    del layers
    stitch_ms=(time.perf_counter()-t)*1000
    dtype=torch.float16 if device!='cpu' else torch.float32
    tokenizer=AutoTokenizer.from_pretrained(args.target_model)
    if int(np.max(ids))>=len(tokenizer): raise ValueError('token id outside target vocab')
    print(f'RTX v4 / WARM comparisons: {args.source_model} -> {args.target_model}, {n} tokens, {device}')
    model=AutoModelForCausalLM.from_pretrained(args.target_model,dtype=dtype,attn_implementation='eager').to(device).eval()
    try:
        # Warm both modes once to avoid timing first MPS kernel initialization against a hot mode.
        _run_logits_v3(model,ids,torch,device)
        cache=_to_cache(prefix,torch,device,dtype)
        _run_logits_v3(model,ids,torch,device,cache=cache,n_prefix=n-1)
        del cache
        reference_times=[]; candidate_times=[]; restore_times=[]
        reference_logits=[]; candidate_logits=[]
        for _ in range(args.repeats):
            r,tr=_run_logits_v3(model,ids,torch,device)
            _synchronize_v3(torch,device)
            t=time.perf_counter()
            cache=_to_cache(prefix,torch,device,dtype)
            _synchronize_v3(torch,device)
            restore_times.append((time.perf_counter()-t)*1000)
            c,tc=_run_logits_v3(model,ids,torch,device,cache=cache,n_prefix=n-1)
            del cache
            reference_times.append(tr); candidate_times.append(tc)
            reference_logits.append(r);candidate_logits.append(c)
        qualities=[_quality_v3(r,c,torch) for r,c in zip(reference_logits,candidate_logits)]
        ref_s=_stats_v4(reference_times); cand_s=_stats_v4(candidate_times); restore_s=_stats_v4(restore_times)
        warm_total=hit_ms+stitch_ms+restore_s['median_ms']+cand_s['median_ms']
        report={
            'type':'warm-hf-crossmodel-kv-benchmark-v4',
            'warning':'Mapper is unaccepted' if args.research else 'Strict mapper acceptance gate',
            'model_pair':[args.source_model,args.target_model], 'tokens':n,
            'repeat_trials':args.repeats, 'device':device,
            'original_full_prefill':ref_s,
            'injected_one_token_forward_only':cand_s,
            'gpu_cache_restore':restore_s,
            'manifest_first_sync_ms':first_ms,'manifest_repeat_lookup_ms':hit_ms,
            'stitch_npz_to_ram_ms':stitch_ms,
            'first_lookup':first,'repeat_lookup':second,
            'warm_handoff_total_ms_including_manifest_repeat_and_restore':warm_total,
            'warm_speed_ratio_baseline_over_handoff':ref_s['median_ms']/warm_total if warm_total else None,
            'warm_reduction_percent':100*(1-warm_total/ref_s['median_ms']) if ref_s['median_ms'] else None,
            'quality':{'top1_agreement_trials':sum(q['top1_matches_target_reference'] for q in qualities),
                       'trials':len(qualities),
                       'median_kl_nats':float(__import__('statistics').median(q['kl_reference_to_candidate_nats'] for q in qualities))},
            'exclusions':['source HF capture and load','mapper fitting','model load','mapper geometry/load',
                          'persistent network transfer','concurrent model serving','RS42 parity'],
            'methodology':'Sequential warm same target model; repeated full prefill and injected KV forward.',
            'caveat':'First decode at n-1 prefix is not a direct equivalent of normal n-token prefill for arbitrary tasks; quality and total system economics need more testing.',
        }
        write_json(args.out,report)
        print('Warm median full prefill:',f"{ref_s['median_ms']:.2f}ms")
        print('Warm median injected forward:',f"{cand_s['median_ms']:.2f}ms")
        print('Warm lookup + CPU stitch + GPU cache + forward:',f'{warm_total:.2f}ms')
        print('Warm speedup vs prefill:',f"{report['warm_speed_ratio_baseline_over_handoff']:.3f}x",
              'saving:',f"{report['warm_reduction_percent']:+.2f}%")
        print('Top-1 matches:',report['quality']['top1_agreement_trials'],'/',len(qualities))
        print('Wrote',args.out)
    finally:
        del model
        gc.collect()
        if device=='mps':torch.mps.empty_cache()
        if device=='cuda':torch.cuda.empty_cache()


def self_test_v4():
    raw=b'\x00\x80\x00\x7f'*100
    base=b'\x00\x80\x00\x7e'*100
    assert _xor_bytes_v4(_xor_bytes_v4(raw,base),base)==raw
    c1=_gf_mul2_v4(bytes(range(256)))
    assert c1[0]==0 and c1[1]==2 and c1[128]==0x1d
    inputs=[('f0',('k',0,0),raw),('f1',('k',0,0),raw),('f2',('k',0,0),base)]
    report=_field_codec_v4(inputs)
    assert report['exact_field_refs']==1
    assert report['field_count']==3
    assert report['estimated_payload_saving_vs_baseline_percent']>=0
    print('v4 SELF-TEST PASS: no canonizer, GF(256) 0x11d, exact polynomial candidate indexing, reversible XOR bits')




# ------------------------------------------------------------------------------
# v5: original XMT4 tool, NOT a copy/reimplementation of Redtail's transport.
# The caller obtains the genuine script from https://github.com/Mik3XC/Redtail.
# XMT4 transports BYTES. Aitherium alone performs the model-specific KV mapping.
# ------------------------------------------------------------------------------

def _xmt_original_script_v5(requested: Path | None) -> Path:
    options = ([requested] if requested else []) + [
        Path('Redtail/redtail.py'), Path('redtail.py'), Path('../Redtail/redtail.py'),
    ]
    for option in options:
        if option and option.is_file():
            script = option.resolve()
            # Safety/identity check, not a hash pin. Source is user-provided.
            src = script.read_text(encoding='utf-8', errors='replace')[:9000]
            if 'XMT4' not in src or 'BLOB_MAGIC' not in src:
                raise ValueError(f'{script} does not look like the original RTX XMT4 redtail.py')
            return script
    raise FileNotFoundError('Redtail XMT4 script not found. Run `git clone '
                            'https://github.com/Mik3XC/Redtail.git` then set '
                            '`--redtail Redtail/redtail.py` (pip install cryptography).')


def _xmt_validate_flags_v5(args):
    if args.rs42 and args.spf in (1, 2):
        raise ValueError('native XMT4 rejects SPF1/SPF2 + RS42; use --spf 3 or 4')
    if len(set(args.drop_shards)) != len(args.drop_shards):
        raise ValueError('--drop-shards must not repeat a shard index')
    if any(not 0 <= x <= 5 for x in args.drop_shards) or len(args.drop_shards) > 2:
        raise ValueError('RS4+2 permits at most two omitted shard IDs, each 0..5')
    if args.drop_shards and not args.rs42:
        raise ValueError('--drop-shards requires --rs42')
    if not 1 <= args.streams <= 4:
        raise ValueError('--streams must be between 1 and 4 on this 8GB lab profile')
    if args.inject and args.exact:
        raise ValueError('injection test needs cross-model --pack, not --exact')
    if not args.exact and not args.pack:
        raise ValueError('cross-model XMT needs --pack for Aitherium translation')


def _xmt_missing_v5(manifest: dict, target_store: Path, target_id: str,
                    pack_digest: str, exact: bool):
    missing, reused = [], 0
    for b in manifest['blocks']:
        key = _cache_key_v3(manifest, b, target_id, 'exact' if exact else pack_digest)
        dst = target_store / (key + '.npz')
        check = target_store / (key + '.sha256')
        if dst.is_file() and check.is_file() and file_digest(dst) == check.read_text().strip():
            reused += 1
        else:
            missing.append(b)
    return missing, reused


def _xmt_run_v5(argv: list[str], *, title: str) -> tuple[str, float]:
    # Call Redtail's original implementation as a subprocess; deliberately do
    # not reimplement its XMT4 wire protocol, GF(256), or RS4+2 codec here.
    print(f'  {title}:', ' '.join(argv[:3]), '...')
    t = time.perf_counter()
    proc = subprocess.run(argv, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False)
    ms = (time.perf_counter() - t) * 1000
    if proc.stdout:
        print(proc.stdout.strip()[-5000:])
    if proc.returncode:
        raise RuntimeError(f'{title} failed (exit {proc.returncode}); see output above')
    return proc.stdout or '', ms


def _xmt_atomic_copy_v5(source: Path, dest: Path, *, expected_digest: str):
    if file_digest(source) != expected_digest:
        raise ValueError(f'XMT4 BLOB extracted bytes do not match sender hash: {source.name}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and file_digest(dest) == expected_digest:
        return False
    with tempfile.NamedTemporaryFile(prefix='.rtx-incoming-',
                                     dir=dest.parent, delete=False) as staging:
        staged = Path(staging.name)
    try:
        shutil.copyfile(source, staged)
        if file_digest(staged) != expected_digest:
            raise RuntimeError('intermediate KV staging copy failed hash verification')
        staged.replace(dest)
    finally:
        staged.unlink(missing_ok=True)
    return True


def xmt_test_v5(args):
    """Native XMT4 authenticated BLOB file transfer, selective RTX KV ingest,
    followed by Aitherium tensor mapping and optionally live HF KV injection.

    All traffic here traverses Redtail's real TCP loopback --drop receiver.
    This is a *local* test: don't call its measurement a remote-network speedup.
    """
    _xmt_validate_flags_v5(args)
    redtail = _xmt_original_script_v5(args.redtail)
    manifest = read_manifest(args.manifest)
    source_id = manifest['source']['model_id']
    if not args.exact and source_id != args.source_model:
        raise ValueError('manifest source differs from --source-model')
    if args.inject and manifest['tokens'] > args.max_tokens:
        raise ValueError('context exceeds --max-tokens for live 8GB receiver test')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target_store = out / 'receiver-kv'
    receiver_source = out / 'received-source'
    target_id = source_id if args.exact else args.target_model
    pack_digest = 'exact' if args.exact else digest(
        (file_digest(args.pack / 'mapper.npz') +
         file_digest(args.pack / 'mapper.manifest.json')).encode('ascii'))
    # Transport only source blocks absent from the receiver's translated
    # store. A cold first run still sends all blocks; repeated runs can reuse
    # files, but GPU residency is not retained across process executions.
    missing, reused_before = _xmt_missing_v5(
        manifest, target_store, target_id, pack_digest, args.exact)
    inputs = [args.manifest.resolve()]
    for b in missing:
        blob = args.manifest.parent / 'blobs' / (b['blob_sha256'] + '.npz')
        if not blob.is_file() or file_digest(blob) != b['blob_sha256']:
            raise ValueError(f'source KV block corrupt or missing: {blob}')
        inputs.append(blob.resolve())
    if len(set(path.name for path in inputs)) != len(inputs):
        raise ValueError('conflicting source BLOB entry basenames')
    selected_source_bytes = sum(p.stat().st_size for p in inputs[1:])
    print('RTX MemoryLink v5 / ORIGINAL REDTAIL XMT4 + BLOB')
    print(f'  {source_id} -> {target_id} / {manifest["tokens"]} tokens')
    print(f'  Existing translated blocks: {reused_before}; missing: {len(missing)}')
    print(f'  SOURCE KV bytes selected for transport: {selected_source_bytes:,}')
    print('  No canonizer; original Redtail GF(256) and XMT4 framing are used.')
    print('  XMT4 transfers original source blobs, NOT pretranslated tensors.')
    # XMT4 by itself does not authenticate the REMOTE peer's identity. We keep
    # transport on local loopback for this 8GB lab test and verify every file.
    with tempfile.TemporaryDirectory(prefix='rtx-xmt4-', dir=out) as tmpstr:
        tmp = Path(tmpstr)
        receiver_drop = tmp / 'drop'
        receiver_drop.mkdir()
        extracted = tmp / 'extracted'
        extracted.mkdir()
        cmd = [sys.executable, str(redtail), 'send', *[str(p) for p in inputs],
               '--drop', str(receiver_drop), '--blob', '--mode', args.mode,
               '--curve', args.curve, '--cipher', args.cipher,
               '--streams', str(args.streams)]
        if args.spf:
            cmd.append('--HUNTSPF' if args.spf == 1 else f'--HUNTSPF{args.spf}')
        if args.rs42:
            cmd.append('--RS42')
        if args.drop_shards:
            cmd.extend(['--drop-shards', *map(str, args.drop_shards)])
        print('[1] Native XMT4 authenticated TCP loopback + --blob delivery')
        xmt_stdout, send_ms = _xmt_run_v5(cmd, title='XMT4 send')
        received = sorted(receiver_drop.glob('redtail-blob-*.xbl1'))
        if len(received) != 1:
            raise RuntimeError(f'expected exactly one native XMT4 XBL1 result; got {len(received)}')
        container = received[0]
        blob_container_bytes = container.stat().st_size
        print('[2] Native XMT4 unpack-blob and SHA256 verification')
        _, unpack_ms = _xmt_run_v5(
            [sys.executable, str(redtail), 'unpack-blob', str(container),
             '--out', str(extracted)], title='XBL1 unpack')
        expected_names = {p.name for p in inputs}
        observed_names = {p.name for p in extracted.iterdir() if p.is_file()}
        if observed_names != expected_names or any(p.is_dir() for p in extracted.iterdir()):
            raise ValueError('XMT4 extraction inventory differs from sent manifest/blocks')
        t_verify = time.perf_counter()
        for inp in inputs:
            if file_digest(inp) != file_digest(extracted / inp.name):
                raise RuntimeError(f'XMT4 blob content hash mismatch: {inp.name}')
        verify_ms = (time.perf_counter() - t_verify) * 1000
        t_import = time.perf_counter()
        _xmt_atomic_copy_v5(extracted / 'manifest.json', receiver_source / 'manifest.json',
                            expected_digest=file_digest(args.manifest))
        for b in missing:
            fname = b['blob_sha256'] + '.npz'
            _xmt_atomic_copy_v5(extracted / fname, receiver_source / 'blobs' / fname,
                                expected_digest=b['blob_sha256'])
        import_ms = (time.perf_counter() - t_import) * 1000
        if args.keep_blob:
            kept = out / 'xmt-artifacts'
            kept.mkdir(exist_ok=True)
            import uuid
            keep = kept / (uuid.uuid4().hex[:12] + '.xbl1')
            shutil.copyfile(container, keep)
            print('  Preserved original XMT4 XBL1 container:', keep)
        else:
            keep = None
    print('[3] Original Aitherium KVTransfer maps any truly missing target blocks')
    t_translate = time.perf_counter()
    translation = sync(receiver_source / 'manifest.json', target_store,
                       exact=args.exact, pack_dir=args.pack,
                       source_model=None if args.exact else args.source_model,
                       target_model=None if args.exact else args.target_model,
                       research=args.research)
    translate_ms = (time.perf_counter() - t_translate) * 1000
    all_ms = send_ms + unpack_ms + verify_ms + import_ms + translate_ms
    report = {
        'type': 'rtx-v5-native-xmt4-blob-transport',
        'xmt4_script': str(redtail), 'xmt4_script_sha256': file_digest(redtail),
        'source_model': source_id, 'target_model': target_id,
        'tokens': manifest['tokens'], 'source_manifest_sha256': file_digest(args.manifest),
        'settings': {'blob': True, 'local_tcp_loopback': True,
                     'spf': args.spf, 'rs42': args.rs42,
                     'dropped_shards': list(args.drop_shards), 'mode': args.mode,
                     'cipher': args.cipher, 'curve': args.curve, 'streams': args.streams},
        'reuse_before_transport': {'receiver_translated_blocks_reused': reused_before,
                                   'missing_source_blocks': len(missing)},
        'transport': {'source_kv_payload_bytes_selected': selected_source_bytes,
                      'manifest_bytes': args.manifest.stat().st_size,
                      'xbl1_container_bytes': blob_container_bytes,
                      'xbl1_overhead_bytes': blob_container_bytes - sum(p.stat().st_size for p in inputs),
                      'remote_wire_bytes': None,
                      'xmt4_send_ms': send_ms, 'xmt4_unpack_ms': unpack_ms,
                      'hash_verify_ms': verify_ms, 'receiver_import_ms': import_ms,
                      'original_xbl1_retained': str(keep) if keep else None,
                      'source_payload_zero_transfer': selected_source_bytes == 0},
        'aitherium': {'translation': translation, 'translation_ms': translate_ms,
                      'mapper_acceptance_required': not args.research},
        'total_transport_unpack_verify_translate_ms': all_ms,
        'received_manifest': str(receiver_source / 'manifest.json'),
        'limitations': [
            'XMT4 --drop is real TCP over localhost, not a remote network benchmark',
            'XMT4 --blob is an uncompressed XBL1 container, not polynomial deduplication',
            'HUNTSPF3/4 + RS42 add redundant field/shard bytes; they do not compress',
            'Result counts persistently stored source or translated blocks, not GPU KV residency',
            'Aitherium mapper quality not established until independent downstream acceptance',
            'Remote receiver identity not authenticated by XMT4 ECDH alone',
            'No canonizer or RedTail-X polynomial canonical storage format used',
        ],
    }
    write_json(out / 'xmt-v5-results.json', report)
    print('  XMT4 BLOB bytes:', f'{blob_container_bytes:,}',
          '/ matched source payload:', f'{selected_source_bytes:,}')
    print('  Transport+unpack+verify+translation:', f'{all_ms:.2f} ms')
    print('  Saved:', out / 'xmt-v5-results.json')
    if args.inject:
        print('[4] HF target model: inject translated KV and compare predictions')
        if args.exact:
            raise RuntimeError('internal: exact injection forbidden')
        kargs = SimpleNamespace(manifest=receiver_source / 'manifest.json',
                                pack=args.pack, dest=target_store,
                                source_model=args.source_model, target_model=args.target_model,
                                research=args.research, max_tokens=args.max_tokens,
                                device=args.device, out=out / 'xmt-v5-kv-quality.json')
        kv_real_test_v3(kargs)
        print('  KV quality result:', kargs.out)
    print('STATUS: native Redtail XMT4 + XBL1 transfer complete; mapper remains research-only'
          if args.research else 'STATUS: native XMT4 + XBL1 transfer complete')

# ------------------------------------------------------------------ v6 LIVE HF-to-HF
# v6 is an end-to-end, SAME INVOCATION experiment. Both actual HF models run,
# but NEVER concurrently in GPU RAM on an 8-GB Mac. No Ollama API is involved.
# The cross-model mapper is Aitherium's, NOT a promise of semantic fidelity.


def _v6_timed_stage(torch, device, work):
    """Time a synchronous GPU operation, including outstanding MPS/CUDA work."""
    _synchronize_v3(torch, device)
    start = time.perf_counter()
    result = work()
    _synchronize_v3(torch, device)
    return result, (time.perf_counter() - start) * 1000.0


def _v6_source_live(args, device: str, source_out: Path) -> dict:
    """Run the source checkpoint NOW, generate tokens, and persist its real K/V."""
    import gc
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from aither_kvcache.kvtransfer import KVGeometry
    from aither_kvcache.kvtransfer.capture import _extract_kv, _stack_layers

    if not args.prompt_file.is_file():
        raise FileNotFoundError(f'live prompt file not found: {args.prompt_file}')
    prompt = args.prompt_file.read_text(encoding='utf-8')
    if not prompt.strip():
        raise ValueError('live prompt is empty; supply real input for Model One')
    if not 32 <= args.max_tokens <= 256:
        raise ValueError('--max-tokens must be 32..256 for the 8 GB v6 safety profile')
    if not 0 <= args.source_generate <= 8:
        raise ValueError('--source-generate must be 0..8 on the 8 GB safety profile')
    if not 8 <= args.prefill_chunk <= 128:
        raise ValueError('--prefill-chunk must be 8..128')
    if not 8 <= args.block <= 128:
        raise ValueError('--block must be 8..128')
    if args.max_tokens - args.source_generate < 16:
        raise ValueError('max-tokens too small for source generated continuation')

    print('\n[1/3] LIVE Model One: load checkpoint, prefill, generate continuation, capture KV', flush=True)
    model = None
    past = None
    out = None
    k = v = None
    dtype = torch.float32 if device == 'cpu' else torch.float16
    try:
        tok = AutoTokenizer.from_pretrained(args.source_model)
        config = AutoConfig.from_pretrained(args.source_model)
        geom = KVGeometry.from_hf(args.source_model, config, tok,
                                  'float32' if device == 'cpu' else 'float16')
        if geom.is_latent:
            raise ValueError('v6 source cannot use latent-attention checkpoints')
        token_stream = tok(prompt, add_special_tokens=False)['input_ids']
        limit = args.max_tokens - args.source_generate
        input_ids = list(map(int, token_stream[:limit]))
        if len(input_ids) < 16:
            raise ValueError('source prompt must contain at least 16 tokens')
        if len(token_stream) > limit:
            print(f'  NOTE: truncated prompt to first {limit} tokens from {len(token_stream)}.', flush=True)
        print(f'  Input tokens: {len(input_ids)}; planned source generation: {args.source_generate}', flush=True)

        _synchronize_v3(torch, device)
        model_load_start = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            args.source_model, dtype=dtype, attn_implementation='eager').to(device).eval()
        _synchronize_v3(torch, device)
        model_load_ms = (time.perf_counter() - model_load_start) * 1000.0

        generated_ids = []
        _synchronize_v3(torch, device)
        prefill_start = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(input_ids), args.prefill_chunk):
                end = min(start + args.prefill_chunk, len(input_ids))
                kw = {
                    'input_ids': torch.tensor([input_ids[start:end]], dtype=torch.long, device=device),
                    'attention_mask': torch.ones((1, end), dtype=torch.long, device=device),
                    'cache_position': torch.arange(start, end, device=device),
                    'use_cache': True,
                }
                if past is not None:
                    kw['past_key_values'] = past
                out = model(**kw)
                past = out.past_key_values
            _synchronize_v3(torch, device)
            prefill_ms = (time.perf_counter() - prefill_start) * 1000.0
            gen_start = time.perf_counter()
            eos_ids = getattr(tok, 'eos_token_id', None)
            eos_ids = {int(eos_ids)} if eos_ids is not None else set()
            logits = out.logits[0, -1, :]
            for _ in range(args.source_generate):
                next_id = int(torch.argmax(logits).item())
                if next_id in eos_ids:
                    break
                # Feed the newly generated token INTO the source cache before
                # publishing: every manifest token corresponds to real cached KV.
                idx = len(input_ids)
                out = model(input_ids=torch.tensor([[next_id]], dtype=torch.long, device=device),
                            past_key_values=past, use_cache=True,
                            cache_position=torch.arange(idx, idx + 1, device=device),
                            attention_mask=torch.ones((1, idx + 1), dtype=torch.long, device=device))
                past = out.past_key_values
                logits = out.logits[0, -1, :]
                generated_ids.append(next_id)
                input_ids.append(next_id)
            _synchronize_v3(torch, device)
            source_generation_ms = (time.perf_counter() - gen_start) * 1000.0

        if len(input_ids) > args.max_tokens:
            raise RuntimeError('source captured more tokens than allowed by memory cap')
        print(f'  Captured tokens: {len(input_ids)} (generated {len(generated_ids)} live)', flush=True)
        print('  Model One generated:', repr(tok.decode(generated_ids, skip_special_tokens=True)), flush=True)
        # The Aitherium _stack_layers path removes source RoPE before storage.
        positions = np.arange(len(input_ids), dtype=np.int64)
        k, v = _stack_layers(_extract_kv(past), geom, positions)
        source = {**geom.to_dict(), 'flat_width': geom.flat_width}
        manifest_path = publish(np.asarray(input_ids, dtype=np.int32), k, v,
                                source_out, source, args.block)
        print('  Real KV manifest:', manifest_path, flush=True)
        return {
            'manifest': str(manifest_path), 'total_tokens': len(input_ids),
            'input_tokens': len(input_ids) - len(generated_ids),
            'source_generated_token_ids': generated_ids,
            'source_generated_text': tok.decode(generated_ids, skip_special_tokens=True),
            'checkpoint_load_ms': round(model_load_ms, 3),
            'prefill_ms': round(prefill_ms, 3),
            'generation_ms': round(source_generation_ms, 3),
        }
    finally:
        del model, past, out, k, v
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()
        elif device == 'cuda':
            torch.cuda.empty_cache()
        print('  Source checkpoint unloaded from Python/MPS; target can load.', flush=True)


def _v6_token_forward(model, token_id, past, n_prefix, torch, device):
    """Advance one token with the correct position and cache length."""
    kw = {
        'input_ids': torch.tensor([[int(token_id)]], dtype=torch.long, device=device),
        'past_key_values': past, 'use_cache': True,
        'attention_mask': torch.ones((1, n_prefix + 1), dtype=torch.long, device=device),
        'cache_position': torch.arange(n_prefix, n_prefix + 1, device=device),
    }
    with torch.inference_mode():
        return model(**kw)


def _v6_decode(model, ids: list[int], tok, torch, device: str,
               steps: int, prefix_cache=None):
    """One deterministic, live generation: native prefill OR translated prefix.

    Target receives NO text summary from Model One: only cached tensors plus
    the final token ID from the authenticated source manifest.
    """
    if prefix_cache is None:
        with torch.inference_mode():
            result = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device),
                           attention_mask=torch.ones((1, len(ids)), dtype=torch.long, device=device),
                           use_cache=True)
    else:
        result = _v6_token_forward(model, ids[-1], prefix_cache, len(ids) - 1, torch, device)
    next_logits = result.logits[0, -1, :].float().cpu().clone()
    past = result.past_key_values
    outputs = []
    eos = getattr(tok, 'eos_token_id', None)
    for i in range(steps):
        next_id = int(torch.argmax(result.logits[0, -1, :]).item())
        outputs.append(next_id)
        if eos is not None and next_id == int(eos):
            break
        if i + 1 < steps:
            result = _v6_token_forward(model, next_id, past, len(ids) + i, torch, device)
            past = result.past_key_values
    _synchronize_v3(torch, device)
    return {'first_logits': next_logits, 'tokens': outputs,
            'text': tok.decode(outputs, skip_special_tokens=True)}


def _v6_wrong_ids(tok, length: int) -> list[int]:
    """Independent, unrelated text for a target-model wrong-document control."""
    sample = 'Blue whales migrate through deep ocean currents. The tides and winds shape marine ecosystems. '
    tokens = list(tok(sample, add_special_tokens=False)['input_ids'])
    if not tokens:
        raise RuntimeError('failed to tokenize wrong-document control')
    return [int(t) for t in (tokens * ((length // len(tokens)) + 1))[:length]]


def _v6_target_live(args, target_store: Path, received_manifest: Path,
                    device: str, out: Path) -> dict:
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from aither_kvcache.kvtransfer.transfer import _to_cache

    manifest = read_manifest(received_manifest)
    ids = np.frombuffer(zlib.decompress(base64.b64decode(manifest['token_bytes_zlib_base64'])),
                        dtype='<i4').astype(np.int64).tolist()
    if manifest['source']['model_id'] != args.source_model:
        raise ValueError('received source model identifier is wrong')
    if len(ids) != manifest['tokens'] or len(ids) > args.max_tokens or len(ids) < 16:
        raise ValueError('received token stream out of supported bounds')

    print('\n[3/3] LIVE Model Two: accept Aitherium KV, continue generation, compare to reference', flush=True)
    pack, live_source = load_validated_pack(args.pack, args.source_model,
                                           args.target_model, research=args.research)
    if pack.target.model_id != args.target_model:
        raise ValueError('Aitherium target model mismatch')
    if manifest['source']['tokenizer_sha256'] != live_source.tokenizer_sha256:
        raise ValueError('Aitherium mapper/tokenizer mismatch')
    pack_hash = digest((file_digest(args.pack / 'mapper.npz') +
                        file_digest(args.pack / 'mapper.manifest.json')).encode('ascii'))
    start = time.perf_counter()
    layers = _assemble_target_layers_v3(manifest, target_store, pack, pack_hash,
                                        args.max_tokens)
    stitch_ms = (time.perf_counter() - start) * 1000.0
    # Keep only the first N-1 transferred positions: forward() must ingest
    # the final token at its own cache_position=N-1 to obtain next-token logits.
    # Feeding N tokens after an N-token cache would double-count the last one.
    prefix_layers = [(k[:, :, :-1, :], v[:, :, :-1, :]) for k, v in layers]
    del layers
    dtype = torch.float32 if device == 'cpu' else torch.float16
    tok = AutoTokenizer.from_pretrained(args.target_model)
    if min(ids) < 0 or max(ids) >= len(tok):
        raise ValueError('token stream contains invalid target token IDs')
    model = None
    cache = None
    print(f'  Target checkpoint: {args.target_model}; {len(ids)} cached context tokens', flush=True)
    try:
        _synchronize_v3(torch, device)
        t = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            args.target_model, dtype=dtype, attn_implementation='eager').to(device).eval()
        _synchronize_v3(torch, device)
        model_load_ms = (time.perf_counter() - t) * 1000.0

        # Matched reference: full self-prefill. Unload its temporary cache after
        # generation before injecting mapped tensors, to avoid GPU memory spikes.
        ref, ref_ms = _v6_timed_stage(
            torch, device,
            lambda: _v6_decode(model, ids, tok, torch, device, args.target_generate))
        print('  Native target continuation:', repr(ref['text']), flush=True)

        _synchronize_v3(torch, device)
        t = time.perf_counter()
        cache = _to_cache(prefix_layers, torch, device, dtype)
        _synchronize_v3(torch, device)
        gpu_cache_ms = (time.perf_counter() - t) * 1000.0
        del prefix_layers
        candidate, candidate_ms = _v6_timed_stage(
            torch, device,
            lambda: _v6_decode(model, ids, tok, torch, device,
                               args.target_generate, prefix_cache=cache))
        print('  RTX transferred continuation:', repr(candidate['text']), flush=True)
        del cache
        cache = None

        # Context-sensitive negative control: a same-length, unrelated cache
        # should not predict the original context as faithfully as true KV.
        # Still only ONE document/position: not an acceptance-quality dataset.
        wrong_ids = _v6_wrong_ids(tok, len(ids) - 1)
        with torch.inference_mode():
            wrong_prefill = model(input_ids=torch.tensor([wrong_ids], dtype=torch.long, device=device),
                                  use_cache=True)
        wrong_cache = wrong_prefill.past_key_values
        wrong, wrong_ms = _v6_timed_stage(
            torch, device,
            lambda: _v6_decode(model, ids, tok, torch, device,
                               1, prefix_cache=wrong_cache))
        del wrong_cache, wrong_prefill
        baseline_first = ref['first_logits']
        injected_quality = _quality_v3(baseline_first, candidate['first_logits'], torch)
        wrong_quality = _quality_v3(baseline_first, wrong['first_logits'], torch)
        print('  Native vs transferred KL:', f"{injected_quality['kl_reference_to_candidate_nats']:.6f}", flush=True)
        print('  Native vs wrong-document KL:', f"{wrong_quality['kl_reference_to_candidate_nats']:.6f}", flush=True)
        print('  Native vs transferred first-token match:', injected_quality['top1_matches_target_reference'], flush=True)
        print('  Native vs transferred full continuation match:',
              ref['tokens'] == candidate['tokens'], flush=True)

        return {
            'target_model_load_ms': round(model_load_ms, 3),
            'restore_cpu_ms': round(stitch_ms, 3),
            'restore_gpu_ms': round(gpu_cache_ms, 3),
            'reference_generate_ms': round(ref_ms, 3),
            'injected_generate_ms': round(candidate_ms, 3),
            'wrong_document_forward_ms': round(wrong_ms, 3),
            'target_reference_continuation': ref['text'],
            'target_transferred_continuation': candidate['text'],
            'target_reference_token_ids': ref['tokens'],
            'target_transferred_token_ids': candidate['tokens'],
            'full_generation_exact_match': ref['tokens'] == candidate['tokens'],
            'first_next_token_quality': injected_quality,
            'wrong_document_control_quality': wrong_quality,
            'injected_beats_wrong_document_kl':
                injected_quality['kl_reference_to_candidate_nats'] <
                wrong_quality['kl_reference_to_candidate_nats'],
        }
    finally:
        del model, cache
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()
        elif device == 'cuda':
            torch.cuda.empty_cache()


def live_handoff_v6(args):
    """One Python invocation: source live inference -> XMT4 BLOB -> target live inference."""
    if not args.prompt_file.is_file():
        raise FileNotFoundError(f'Missing --prompt-file {args.prompt_file}')
    if not args.pack.is_dir():
        raise FileNotFoundError(f'Missing --pack directory {args.pack}')
    if not 1 <= args.target_generate <= 32:
        raise ValueError('target-generate must be 1..32 for this 8 GB experiment')
    if args.source_model == args.target_model:
        raise ValueError('live-handoff requires two distinct models')
    # Verify transport program/flags BEFORE potentially loading multi-GB models.
    _xmt_original_script_v5(args.redtail)
    # v6 deliberately reuses v5's native XMT4/BLOB code path rather than
    # introduce a second transport implementation or an incompatible format.
    xmt_args = SimpleNamespace(
        rs42=args.rs42, spf=args.spf, drop_shards=args.drop_shards,
        streams=args.streams, inject=False, exact=False, pack=args.pack,
        manifest=None, source_model=args.source_model, target_model=args.target_model,
        redtail=args.redtail, out=args.out,
        research=args.research, max_tokens=args.max_tokens,
        mode='record', cipher='aes256gcm', curve='x25519',
        keep_blob=args.keep_blob, device=args.device,
    )
    _xmt_validate_flags_v5(xmt_args)
    device = _choose_device_v3(args.device)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print('RTX MemoryLink v6 / LIVE SOURCE -> ORIGINAL XMT4 BLOB -> LIVE TARGET')
    print(f'  Qwen pair: {args.source_model} -> {args.target_model}, device={device}')
    print('  No canonizer; native XMT4 --blob, SPF/RS4+2; sequential model loading.')
    print('  Accuracy: unvalidated research mapper' if args.research else
          '  Accuracy: upstream accepted mapper REQUIRED')
    t = time.perf_counter()
    source = _v6_source_live(args, device, out / 'live-source')
    xmt_args.manifest = Path(source['manifest'])
    print('\n[2/3] ORIGINAL Redtail XMT4: send real source KV BLOB and translate via Aitherium', flush=True)
    xmt_test_v5(xmt_args)
    transport_report = json.loads((out / 'xmt-v5-results.json').read_text('utf-8'))
    target = _v6_target_live(args, out / 'receiver-kv',
                             out / 'received-source' / 'manifest.json', device, out)
    total_ms = (time.perf_counter() - t) * 1000.0
    # Research timing definition: receiver-side transport, disk verification,
    # translation, cache restoration and continuation. Model checkpoint loads
    # and source inference are excluded, so this is not a deployment SLA.
    handoff_hot_ms = (transport_report['total_transport_unpack_verify_translate_ms'] +
                      target['restore_cpu_ms'] + target['restore_gpu_ms'] +
                      target['injected_generate_ms'])
    ref_ms = target['reference_generate_ms']
    report = {
        'type': 'rtx-v6-live-real-hf-cross-model-continuation',
        'source': source, 'target': target,
        'xmt4': transport_report,
        'timing_ms': {
            'whole_invocation_excl_process_start': round(total_ms, 3),
            'receiver_handoff_excl_source_and_model_loading': round(handoff_hot_ms, 3),
            'warm_target_native_generation': ref_ms,
            'handoff_over_native_ratio': round(handoff_hot_ms / ref_ms, 4) if ref_ms else None,
        },
        'claims': {
            'both_models_ran_in_one_invocation': True,
            'models_loaded_concurrently': False,
            'real_source_kv_tensors_transported': True,
            'target_generated_from_injected_kv': True,
            'mapping_quality_accepted': not args.research,
            'actual_network_remote_host': False,
            'no_canonizer': True,
            'rtx_xmt4_blob': True,
        },
        'limitations': [
            'Sequential live model execution, not two simultaneously resident GPUs',
            'XMT4 TCP loopback on one Mac, not a separate remote model host',
            'The mapper may not preserve meaning; compare to unrelated-document control',
            'Single context and first-token KL do not satisfy Aitherium acceptance gate',
            'HUNTSPF and RS redundancy add bytes, not compression',
            'Hot-path comparison excludes model-loading cost but includes transport and restore',
            'Raw token IDs and model-internal K/V are sensitive; protect manifests and local BLOB',
        ],
    }
    write_json(out / 'RESULTS-v6.json', report)
    print('\nRESULT:', out / 'RESULTS-v6.json')
    print('  Full continuation equal:', target['full_generation_exact_match'])
    print('  Injected better than unrelated cache by KL:', target['injected_beats_wrong_document_kl'])
    print('  Receiver handoff / native generation: %.2fx' % (handoff_hot_ms / ref_ms))
    print('  Research result only. A matched next token does NOT validate KV fidelity.')


def self_test_v6():
    # Stable sample of original v3 manifest semantics with distinct, ephemeral
    # source and target identities (no real LLM runtime in the self-test).
    with tempfile.TemporaryDirectory(prefix='rtx-v6-offline-test-') as tmp:
        p = Path(tmp)
        ids = np.arange(32, dtype=np.int32) + 17
        k = np.arange(32*8, dtype=np.float32).reshape(32, 8)
        source = {'model_id': 'model-one', 'tokenizer_sha256': 'fake-hash', 'flat_width': 8}
        mf = publish(ids, k, k+1, p/'source', source, 16)
        parsed = read_manifest(mf)
        assert parsed['tokens'] == 32 and len(parsed['blocks']) == 2
        for b in parsed['blocks']:
            expected = p/'source'/'blobs'/f"{b['blob_sha256']}.npz"
            assert file_digest(expected) == b['blob_sha256']
        assert len(_v6_wrong_ids(_FakeTokenizerV6(), 31)) == 31
    print('v6 SELF-TEST PASS: manifest fidelity, full source-KV block verification, independent-control token sizing.')


class _FakeTokenizerV6:
    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [len(word)+1 for word in text.split()]}

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="simulated 20K-token exact-cache transfer")
    d.add_argument("--tokens", type=int, default=20000)
    d.add_argument("--block", type=int, default=256)
    d.add_argument("--out", type=Path, default=Path("memorylink-demo"))
    c = sub.add_parser("capture", help="capture real source-model KV (resource-intensive)")
    c.add_argument("--model", required=True)
    c.add_argument("--text", type=Path, required=True)
    c.add_argument("--out", type=Path, default=Path("model1"))
    c.add_argument("--max-tokens", type=int, default=128)
    c.add_argument("--block", type=int, default=64)
    c.add_argument("--prefill-chunk", type=int, default=128)
    c.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    s = sub.add_parser("sync", help="find matching persisted blocks; move missing only")
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--dest", type=Path, required=True)
    s.add_argument("--exact", action="store_true", help="same-model block copy only")
    s.add_argument("--pack", type=Path, help="Aitherium acceptance-validated mapper pack")
    s.add_argument("--source-model", help="HuggingFace source ID")
    s.add_argument("--target-model", help="HuggingFace target ID")
    o = sub.add_parser("ollama-test", help="sequential REAL Ollama text-memory handoff (NOT raw KV)")
    o.add_argument("--model1", default="qwen3:0.6b")
    o.add_argument("--model2", default="qwen3:1.7b")
    o.add_argument("--url", default="http://127.0.0.1:11434")
    o.add_argument("--text", type=Path, help="optional short UTF-8 source text; <=2600 bytes")
    o.add_argument("--question", default="What is the exact project codeword?")
    o.add_argument("--expect", help="optional exact phrase to check in Model Two's response")
    o.add_argument("--out", type=Path, default=Path("memorylink-ollama-v2"))
    o.add_argument("--block-bytes", type=int, default=256)
    o.add_argument("--num-ctx", type=int, default=1024, help="API context; safety cap 2048")
    o.add_argument("--num-predict", type=int, default=96, help="generation cap 16..128")
    # v3: genuine tensor capture -> format-compatible mapper -> target HF inference.
    dr = sub.add_parser("doctor", help="check local dependencies and explain memory limits")
    fl = sub.add_parser("fit-lite", help="RAM-bounded experimental mapper fit from Aitherium capture files")
    fl.add_argument("--capture", type=Path, required=True, help="directory from Aitherium capture command")
    fl.add_argument("--out", type=Path, default=Path("rtx-v3/mapper"))
    fl.add_argument("--lambda-rel", type=float, default=0.1)
    rt = sub.add_parser("kv-real-test", help="ACTUAL HF target inference from Aitherium-translated RTX KV")
    rt.add_argument("--manifest", type=Path, required=True)
    rt.add_argument("--pack", type=Path, required=True)
    rt.add_argument("--dest", type=Path, default=Path("rtx-v3/receiver-kv"))
    rt.add_argument("--source-model", default="Qwen/Qwen3-0.6B")
    rt.add_argument("--target-model", default="Qwen/Qwen3-1.7B")
    rt.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    rt.add_argument("--max-tokens", type=int, default=128)
    rt.add_argument("--research", action="store_true", help="allow unaccepted mapper for exploratory QUALITY TEST ONLY, never production")
    rt.add_argument("--out", type=Path, default=Path("rtx-v3/real-test-results.json"))
    fs = sub.add_parser("field-scan", help="read real source KV fields and measure bit-exact polynomial-index/delta codec potential")
    fs.add_argument("--manifest", type=Path, required=True)
    fs.add_argument("--zlib-level", type=int, choices=range(1,10), default=3)
    fs.add_argument("--out", type=Path, default=Path("rtx-v4/field-scan.json"))
    b4 = sub.add_parser("kv-bench", help="WARM repeated full-prefill vs transferred-KV timing comparison")
    b4.add_argument("--manifest", type=Path, required=True)
    b4.add_argument("--pack", type=Path, required=True)
    b4.add_argument("--dest", type=Path, default=Path("rtx-v3/receiver-kv"))
    b4.add_argument("--source-model", default="Qwen/Qwen3-0.6B")
    b4.add_argument("--target-model", default="Qwen/Qwen3-1.7B")
    b4.add_argument("--device", default="auto", choices=["auto","cpu","mps","cuda"])
    b4.add_argument("--max-tokens", type=int, default=128)
    b4.add_argument("--repeats", type=int, default=5)
    b4.add_argument("--research", action="store_true")
    b4.add_argument("--out", type=Path, default=Path("rtx-v4/warm-results.json"))
    x5 = sub.add_parser('xmt-test', help='original Redtail XMT4 --blob + RS42/HUNTSPF transport + Aitherium translation')
    x5.add_argument('--manifest', type=Path, required=True, help='source capture manifest from v3/v4/v5')
    x5.add_argument('--pack', type=Path, help='existing Aitherium mapper; required unless --exact')
    x5.add_argument('--source-model', default='Qwen/Qwen3-0.6B')
    x5.add_argument('--target-model', default='Qwen/Qwen3-1.7B')
    x5.add_argument('--redtail', type=Path, default=None, help='path to ORIGINAL Redtail/redtail.py')
    x5.add_argument('--out', type=Path, default=Path('rtx-v5'))
    x5.add_argument('--exact', action='store_true', help='same-model bytes only; does not invoke mapper')
    x5.add_argument('--research', action='store_true', help='allow unaccepted mapper for lab test')
    x5.add_argument('--inject', action='store_true', help='perform real target-HF KV injection after transfer')
    x5.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    x5.add_argument('--max-tokens', type=int, default=128, help='live target cap, 2..512 tokens')
    x5.add_argument('--rs42', action='store_true', help='native XMT4 systematic Reed-Solomon 4+2')
    x5.add_argument('--spf', type=int, choices=[0,1,2,3,4], default=3,
                    help='native HUNTSPF field arms (3 or 4 when RS42 enabled)')
    x5.add_argument('--drop-shards', type=int, nargs='*', default=[],
                    help='with RS42, omit up to two 0..5 for real erasure recovery')
    x5.add_argument('--mode', choices=['record','stream'], default='record')
    x5.add_argument('--cipher', choices=['aes256gcm','chacha20'], default='aes256gcm')
    x5.add_argument('--curve', choices=['x25519','p256'], default='x25519')
    x5.add_argument('--streams', type=int, default=1)
    x5.add_argument('--keep-blob', action='store_true', help='retain the authenticated XBL1 receiver container')
    live = sub.add_parser('live-handoff', help='ONE INVOCATION: live Qwen3 source -> XMT4 BLOB -> live Qwen3 target continuation')
    live.add_argument('--prompt-file', type=Path, required=True, help='UTF-8 text to process NOW through source model')
    live.add_argument('--pack', type=Path, default=Path('rtx-v3/mapper'), help='existing Aitherium fitted mapper pack')
    live.add_argument('--redtail', type=Path, default=Path('Redtail/redtail.py'), help='original Redtail XMT4 transport implementation')
    live.add_argument('--source-model', default='Qwen/Qwen3-0.6B')
    live.add_argument('--target-model', default='Qwen/Qwen3-1.7B')
    live.add_argument('--device', default='auto', choices=['auto','mps','cpu','cuda'])
    live.add_argument('--max-tokens', type=int, default=128, help='safe maximum 32..256 including generated tokens')
    live.add_argument('--source-generate', type=int, default=4, help='greedy source-generated tokens 0..8; cached before XMT')
    live.add_argument('--target-generate', type=int, default=12, help='live target continuation tokens 1..32')
    live.add_argument('--block', type=int, default=64)
    live.add_argument('--prefill-chunk', type=int, default=64)
    live.add_argument('--research', action='store_true', help='lab-only mode for unaccepted mapper (NO deployment)')
    live.add_argument('--rs42', action='store_true')
    live.add_argument('--spf', type=int, choices=[0,1,2,3,4], default=3)
    live.add_argument('--drop-shards', type=int, nargs='*', default=[])
    live.add_argument('--streams', type=int, default=1)
    live.add_argument('--keep-blob', action='store_true')
    live.add_argument('--out', type=Path, default=Path('rtx-v6'))
    st = sub.add_parser("self-test", help="offline RTX manifest and safety logic checks; no LLM models")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            demo(args)
        elif args.command == "capture":
            capture(args)
        elif args.command == "sync":
            sync(args.manifest, args.dest, exact=args.exact, pack_dir=args.pack,
                 source_model=args.source_model, target_model=args.target_model)
        elif args.command == "ollama-test":
            ollama_test(args)
        elif args.command == "doctor":
            doctor_v3()
        elif args.command == "fit-lite":
            fit_lite_v3(args)
        elif args.command == "kv-real-test":
            kv_real_test_v3(args)
        elif args.command == "field-scan":
            field_scan_v4(args)
        elif args.command == "kv-bench":
            kv_bench_v4(args)
        elif args.command == 'live-handoff':
            live_handoff_v6(args)
        elif args.command == 'xmt-test':
            xmt_test_v5(args)
        elif args.command == "self-test":
            self_test_v3()
            self_test_v4()
            self_test_v6()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
