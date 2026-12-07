# RTX MemoryLink

> **Release status — v0.9.0 transport freeze:** RTX MemoryLink v0.9.0 is a research transport/storage freeze. Byte-exact recovery and local deduplication have been validated under the documented benchmarks. Cross-model semantic fidelity, distributed zero-byte transfer, and production security have not been established.

RTX MemoryLink explores content-addressed transfer of language-model KV cache files. Version 9 freezes a lossless, manifest-first storage and transport experiment: a compiled GF(256) content-defined chunker finds reusable byte ranges, SHA-256 and byte comparison decide reuse, and the original Redtail XMT4 carries missing chunks in an XBL1 BLOB. It does not validate that a cache translated between different models preserves meaning.

## Components

- **RTX MemoryLink:** chunk manifests, parameter-aware cache, exact content-addressed store, transfer orchestration and verification.
- **[Redtail XMT4](https://github.com/Mik3XC/Redtail):** original authenticated TCP record transport, XBL1 BLOB, HUNTSPF3 and systematic RS4+2. Clone it separately at `Redtail/redtail.py`; this release does not vendor or change it.
- **[DarkRock](https://github.com/Mik3XC/DarkRock):** related GF(256), polynomial and storage research.
- **[AitherKVCache](https://github.com/Aitherium/aitherkvcache):** experimental cross-model KV translation used in v3–v6. The v6 mapper was not accepted for semantic fidelity.
- **[LatentPort](https://github.com/LatentPort/latentport):** related upstream research; no LatentPort code is bundled here.

Consult each upstream repository for its license. No license for the RTX MemoryLink integration is asserted by this repository.

## Requirements and setup

The v9 scanner needs Python 3.10+ and a C compiler (`cc`). Native XMT4 also needs Redtail's Python dependencies, including `cryptography`. On a Mac with about 8 GB memory, keep model weights unloaded for transport tests.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install cryptography
git clone https://github.com/Mik3XC/Redtail.git Redtail
.venv/bin/python -m py_compile rtx_memorylink_v9_bench.py
.venv/bin/python rtx_memorylink_v9_bench.py self-test
```

For a bounded native XMT4 smoke test, supply your own locally captured `.npz` source directory. The repository intentionally contains no KV tensor payloads:

```bash
.venv/bin/python rtx_memorylink_v9_bench.py benchmark \
  --source /path/to/local/captured-kv \
  --redtail Redtail/redtail.py \
  --algorithms cdc-c --modes full --no-perturbations \
  --rounds 1 --max-mib 32 --out /path/to/private/results
```

For a model-free, transport-free synthetic check:

```bash
.venv/bin/python rtx_memorylink_v9_bench.py benchmark \
  --synthetic-mib 2 --algorithms cdc-c --modes full \
  --rounds 1 --skip-xmt --out /path/to/private/offline-results
```

The v9 benchmark has `fixed` and `gear-c` comparators. `gear-c` is FastCDC-style, not reference-bitwise FastCDC. The frozen result uses `cdc-c`, with field polynomial `0x11d`, eight evaluation points 1–8, an eight-byte rolling window, and 16/32/64 KiB minimum/target/maximum chunk sizes. No canonizer, lossy quantization or numerical rounding is enabled.

## Evidence and boundaries

[RESULTS.md](RESULTS.md) separates transport/storage correctness from model quality. The three-round v9 Mac matrix passed **54/54 byte-exact checks** over six workloads and three modes. Its full protected mode had a 919.2 ms median cold transfer and a 78.9 ms median identical repeat; the repeat skipped XMT4 after a local cache hit. These are measured local results, not remote-network guarantees. Sanitized trial JSON is in [docs/evidence](docs/evidence); source and evidence hashes are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Read [architecture](docs/ARCHITECTURE.md), [benchmark methodology](docs/BENCHMARKS.md), [limitations](docs/LIMITATIONS.md), and the [changelog](CHANGELOG.md) before extending the experiment. The v6 program in `rtx_memorylink_v6.py` remains historical research code; it is not part of the v9 transport freeze.
