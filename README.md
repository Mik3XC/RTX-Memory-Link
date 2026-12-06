# RTX MemoryLink

**Research prototype — live cross-model transformer KV-cache handoff, using Redtail XMT4 transport and Aitherium KVTransfer.**

RTX MemoryLink explores whether one model's already-computed **key/value (KV) attention cache** can be transferred to a different model instead of making the receiver recompute the complete input context. The v6 experiment ran **Qwen3-0.6B → Qwen3-1.7B** in a single invocation, with both models loaded **sequentially** on an Apple Silicon Mac with an approximately 8 GB memory budget.

**Status (6 December 2026): transport and live injection demonstrated; cross-model accuracy and end-to-end speed advantage *not* established.** See [RESULTS.md](RESULTS.md) for evidence, successes, failures, and measurement boundaries.

## How it works

```text
Qwen3 0.6B (live source prefill + 4 generated tokens)
   │ real K/V tensors; source RoPE removed by Aitherium capture
   ▼
RTX content-addressed manifest + serialized KV blocks
   │ manifest + missing source blocks only
   ▼
Original Redtail XMT4 (AES-256-GCM, X25519, --blob/XBL1)
   │ optional HUNTSPF3 GF(256) arms + RS4+2, two simulated lost shards
   ▼
Verify unpacked BLOB and source block SHA-256 hashes
   ▼
Aitherium KVTransfer (research mapper; translate missing blocks)
   ▼
Persistent translated KV blocks → receiver cache restoration
   ▼
Qwen3 1.7B (live continuation from injected mapped cache)
   │
   ├─ compare to target's own native full prefill
   └─ compare to wrong-document KV control
```

The **manifest is a lookup aid**, not the cache itself. If a receiver is missing source/translated blocks, those bytes still have to move or be recomputed. Cache-block keys include token prefix and model/mapper identity, because attention memory depends on previous tokens.

### Boundaries and terminology

- **Real model-to-model test:** two genuine Hugging Face Qwen models executed in one Python process, one after the other; the target generated from translated source K/V. Not GPU-to-GPU peer transmission or Ollama raw-KV transfer.
- **Real original transport:** `Redtail/redtail.py` is called as a subprocess. XMT4 uses authenticated TCP **loopback** (`--drop`) in this experiment; no remote host or remote wire-speed claim.
- **BLOB:** XBL1 packages the manifest and missing files into one session; **it does not compress**.
- **Field transforms and erasure:** `HUNTSPF3` + RS4+2 protect/test recovery; deliberate shard omissions are a controlled erasure experiment, not IP packet loss.
- **No canonizer.** Exact identity is checked using SHA-256. v4's polynomial candidate indexing and XOR-delta measurements do not replace byte-exact verification and were not integrated into v6 transport.
- **Research-only mapper:** `--research` allows an *unaccepted* Aitherium mapping for experiments. It must not be deployed based on this single output.

## Repository contents

| File | Purpose |
|---|---|
| `rtx_memorylink_v6.py` | One Python file containing versions 1–6 test commands, original XMT4 invocation and the live handoff; commented for technical review. |
| `README.md` | Architecture, commands, limitations, and attribution. |
| `RESULTS.md` | Measured positive and negative trials through v6. |
| `.gitignore` | Excludes virtual environments, model checkpoints, captured KV, manifests/results containing prompts, and XBL1 artifacts. |

This repository does **not** vendor or modify the upstream Aitherium or Redtail implementation.

## Reproduce on an ~8 GB Apple Silicon Mac

Use a Python virtual environment; first tests should stay at **128 total context tokens**. You will need network access and disk space for Hugging Face model checkpoints, which are **separate from the earlier Ollama downloads**. Avoid concurrently running Ollama models or other memory-intensive jobs.

```bash
# In this repository folder:
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy torch transformers 'aither-kvcache[transfer]' cryptography

git clone https://github.com/Mik3XC/Redtail.git Redtail

# Model-free checks, then dependency/8 GB diagnostics:
python rtx_memorylink_v6.py self-test
python rtx_memorylink_v6.py doctor
```

### 1. Create an isolated calibration corpus and capture model pairs

The short lab calibration used **eight training segments and four validation segments, 64 tokens each**, from an experimental local corpus. For a first reproduction you can use a source code file as a convenient text corpus, but **do not use the same text as the held-out test prompt**. This deliberately small dataset is insufficient to validate semantic fidelity.

```bash
mkdir -p rtx-v3/corpus
cp rtx_memorylink_v6.py rtx-v3/corpus/technical-source.txt

python -m aither_kvcache.kvtransfer.capture \
  --source Qwen/Qwen3-0.6B \
  --target Qwen/Qwen3-1.7B \
  --out rtx-v3/calibration \
  --corpus rtx-v3/corpus \
  --seq-len 64 --train-seqs 8 --val-seqs 4 \
  --batch-size 1 --device mps --dtype float16
```

### 2. Fit a *low-memory, experimental* mapper

```bash
python rtx_memorylink_v6.py fit-lite \
  --capture rtx-v3/calibration \
  --out rtx-v3/mapper
```

`fit-lite` is a resource-bounded, per-layer experimental alternative to Aitherium's full-size mapper fit. The observed mapper had held-out **K R²=0.7368** and **V R²=0.7029**, which do **not** constitute downstream model-quality acceptance. Keep `--research` on all tests using this mapper.

### 3. Create a new held-out prompt

```bash
mkdir -p rtx-v3
cat > rtx-v3/heldout.txt <<'EOF'
PROJECT NIGHTHARBOR. A research station collects atmospheric readings, equipment
measurements, and messages across different nodes. After a network interruption,
its technician must identify affected systems and describe the recovery procedure.
This prompt is deliberately distinct from the calibration source code.
EOF
```

### 4. Run the **live** Qwen → XMT4 BLOB → Qwen experiment

```bash
python rtx_memorylink_v6.py live-handoff \
  --prompt-file rtx-v3/heldout.txt \
  --pack rtx-v3/mapper \
  --redtail Redtail/redtail.py \
  --research \
  --rs42 --spf 3 --drop-shards 2 3 \
  --source-generate 4 --target-generate 12 \
  --max-tokens 128 --keep-blob \
  --out rtx-v6

cat rtx-v6/RESULTS-v6.json
```

The source model creates real KV while generating; the original Redtail XMT4 code sends the XBL1 BLOB, verifies recovered bytes, then Aitherium translates KV for the receiving model. The receiver generates actual new tokens from the injected cache and compares against its native full-prefill and wrong-document baselines.

**Do not equate successful generation with correct transferred memory.** In the recorded v6 trial, the mapped continuation **differed** from the native continuation, and the end-to-end receiver handoff was **20.9% slower** under the report's timing definition.

### Additional commands

```bash
# Synthetic 20,000-token block manifest; no LLM inference:
python rtx_memorylink_v6.py demo --tokens 20000

# Actual standalone source KV capture (HF, not Ollama):
python rtx_memorylink_v6.py capture \
  --model Qwen/Qwen3-0.6B --text rtx-v3/heldout.txt \
  --out rtx-v3/source --max-tokens 128 --block 64

# Lossless field/bit-level analysis, not the live transport codec:
python rtx_memorylink_v6.py field-scan \
  --manifest rtx-v3/source/manifest.json --out rtx-v4/field-scan.json

# Warm latency comparison (reuses a prior captured manifest and mapper):
python rtx_memorylink_v6.py kv-bench \
  --manifest rtx-v3/source/manifest.json --pack rtx-v3/mapper \
  --research --repeats 5 --out rtx-v4/warm-results.json

# Direct original XMT4 BLOB experiment using a captured manifest:
python rtx_memorylink_v6.py xmt-test \
  --manifest rtx-v3/source/manifest.json --pack rtx-v3/mapper \
  --redtail Redtail/redtail.py --research \
  --rs42 --spf 3 --drop-shards 2 3 --inject --keep-blob --out rtx-v5
```

The `ollama-test` command is separately available for **text-level** communication; Ollama's ordinary API is not used for the true KV experiment.

## Research questions and known limitations

1. **Fidelity first:** a correct XMT4 BLOB round-trip proves exact transport, not that a learned model-to-model mapping preserves the target's attention behavior. Validate across many held-out contexts and next-token positions, with unrelated-context and scrambled-cache controls. Aitherium's normal acceptance policy requires a substantially larger evaluation than this 128-token one-case demo.
2. **Latency accounting:** include manifest lookup, serialization, transport, unpacking, digest checks, mapping, target-cache assembly and decoding. For comparisons to full prefill, align warmup, input and generation lengths, and checkpoint-loading assumptions. The v6 receiver took ~3.56 s versus ~2.94 s native target continuation on one trial.
3. **Cache residency:** v6 skips transferring known *disk blocks* on subsequent requests but does not keep GPU KV resident between independent process runs. Test a receiver-side warm translated cache to avoid translating/stitching each request.
4. **Bandwidth vs recovery:** XMT4 `HUNTSPF3` and RS4+2 increased total encoded payload traffic. Their value is controlled loss recovery and verified transport, not numerical compression.
5. **Deployment/security:** no peer-identity authentication is provided by XMT4's ephemeral ECDH alone; use a trusted network or authenticated outer channel for remote use. Treat raw KV and token manifests as sensitive.

## Upstream acknowledgement and scope

- [AitherKVCache / KVTransfer](https://aitherium.github.io/aitherkvcache/) supplies KV geometry, RoPE-aware capture/translation, mapper pack validation, and target cache conversion. The experimental low-memory `fit-lite` is from RTX MemoryLink, **not** upstream's full accepted mapper fit.
- [Redtail XMT4](https://github.com/Mik3XC/Redtail) supplies the original TCP, X25519/AES-GCM, XBL1 BLOB, GF(256), HUNTSPF and RS4+2 algorithms invoked by this prototype.
- RTX MemoryLink integrates manifest-first reuse, verified persisted cache blocks, timing/quality comparisons and sequential live handoff. **No polynomial canonizer is used.**

These are independent lab results, not a claim of upstream endorsement or a production-ready inter-model KV interface. See each upstream project for its own license and conditions. No license for this new integration is asserted here.
