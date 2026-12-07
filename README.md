# RTX MemoryLink

> **Release status — v0.9.0 transport freeze:** RTX MemoryLink v0.9.0 is a research transport/storage freeze. Byte-exact recovery and local deduplication have been validated under the documented benchmarks. Cross-model semantic fidelity, distributed zero-byte transfer, and production security have not been established.

RTX MemoryLink explores content-addressed transfer of language-model KV cache files. Version 9 freezes a lossless, manifest-first storage and transport experiment: a compiled GF(256) content-defined chunker finds reusable byte ranges, SHA-256 and byte comparison decide reuse, and the original Redtail XMT4 carries missing chunks in an XBL1 BLOB. It does not validate that a cache translated between different models preserves meaning.

**Verified functional baseline:** [`tools/live_memory_handoff.py`](tools/live_memory_handoff.py) provides direct restored-KV reuse for the same checkpoint and a verified-token replay fallback for different checkpoints. The latter recomputes target-native KV and preserved context in the documented live probes; it does not establish that cross-model KV mapping works or that inference is faster. See the [run guide](docs/LIVE-HANDOFF.md) and [smoke and latency results](docs/LIVE-HANDOFF-RESULTS.md). This lab lives on `mapper-research`; it does not alter the v9 transport freeze.

## Components

- **RTX MemoryLink:** chunk manifests, parameter-aware cache, exact content-addressed store, transfer orchestration and verification.
- **[Redtail XMT4](https://github.com/Mik3XC/Redtail):** original TCP transport with authenticated records, XBL1 BLOB, HUNTSPF3 and systematic RS4+2. Its record authentication does not establish the remote peer's identity. Clone it separately at `Redtail/redtail.py`; this release does not vendor or change it.
- **[DarkRock / RedTail-X](https://github.com/Mik3XC/DarkRock):** separate local storage and erasure-recovery research, including GF(256), polynomial experiments and a 4+2 storage layout.
- **[AitherKVCache](https://github.com/Aitherium/aitherkvcache):** experimental cross-model KV translation used in v3–v6. The v6 mapper was not accepted for semantic fidelity.
- **[LatentPort](https://github.com/LatentPort/latentport):** independent research into transferring and transforming model state; no LatentPort code is bundled or called here.

Consult each upstream repository for its license. No license for the RTX MemoryLink integration is asserted by this repository.

## Reader's key: what moves, and what each layer does

```text
Captured KV tensor files (opaque bytes in v9)
  → RTX chunker: choose byte-range boundaries
  → SHA-256 manifest + local store: identify and verify reusable chunks
  → missing chunks + manifest: pack into one uncompressed XBL1 BLOB
  → original Redtail XMT4: transport BLOB with optional HUNTSPF3 and RS4+2
  → unpack, verify every object, reconstruct files, compare every source byte
  → separate research question: can a target model use translated KV correctly?
```

The arrows show *data flow*, not a chain of compression algorithms. V9 tests the path through byte-exact reconstruction. V6 separately tested model-to-model KV translation and found that executable cache injection did not pass factual-recall validation.

### Key to the v9 benchmark settings

| Setting or label | Meaning in this repository |
|---|---|
| `cdc-c` | Frozen compiled-C, content-defined chunker using an eight-lane GF(256) rolling calculation. It chooses boundaries; SHA-256 and byte equality decide reuse. |
| `fixed` | Comparison method that cuts at fixed 64 KiB boundaries. |
| `gear-c` | Experimental compiled GearCDC-style comparator; its boundaries are not claimed to match reference FastCDC. |
| `plain` / `rs42` / `full` | XMT4 without the optional field/erasure layers / with RS4+2 / with HUNTSPF3 plus RS4+2. All native modes use the original Redtail CLI. |
| `--blob` | Redtail switch that packs the manifest and missing chunk files into one XBL1 container and one XMT4 session. |
| `--drop-shards 2 3` | Deliberately omits two data shards at the application layer to test RS recovery; it does not simulate packet loss. |
| `--skip-xmt` | Runs a local storage/reconstruction check without XMT4. Its result is not a transport result. |
| `cold` / `repeat` | Empty receiver store / same source with a populated local receiver store. A zero-missing-chunk repeat skips XMT4. |

## Glossary

| Term | Meaning here |
|---|---|
| **AitherKVCache / KVTransfer** | [AitherKVCache](https://github.com/Aitherium/aitherkvcache) is a separate KV-cache research library. Its KVTransfer component fits a mapping from one model's K/V geometry to another's. RTX v3–v6 used an experimental mapper; the v6 audit did not accept its output as faithful model memory. V9 transports bytes without invoking this mapper. |
| **BLOB** | A binary large object: bytes treated as one object for transfer. In Redtail, `--blob` means bundling multiple input files into a single *uncompressed* XBL1 file before XMT4 sends it. A BLOB is a container, not a compression or deduplication method. |
| **Byte-exact** | Restored files have the same bytes in the same order as their sources. V9 checks SHA-256 and then compares full byte sequences; this says nothing about whether a translated cache gives correct model answers. |
| **Canonizer** | A proposed transformation that maps different byte representations to a common form before comparison. No canonizer runs in the frozen v9 path; identical bytes are the condition for reuse. |
| **Chunk** | A contiguous range of a source file. V9 records each chunk's offset, length and SHA-256 in a manifest. Its `cdc-c` chunks have a 16 KiB minimum, 32 KiB target and 64 KiB maximum, except a possible shorter final chunk. A chunk is a byte range, not necessarily a token or one KV tensor. |
| **Content-addressed store (CAS)** | Local receiver storage indexed by a chunk's content digest rather than its original filename or position. The digest proposes a match; V9 verifies the stored bytes before reusing it. |
| **Content-defined chunking (CDC)** | A rolling function chooses boundaries from nearby content instead of fixed offsets. An insertion can shift positions while many later chunks realign and retain their hashes. V9's GF(256) calculation chooses boundaries but is not the final integrity check. |
| **DarkRock** | [Separate local storage research](https://github.com/Mik3XC/DarkRock) involving compression selection, erasure recovery and polynomial/CAD experiments. Its tested storage path is on one physical volume. RTX MemoryLink does not run the DarkRock storage engine. |
| **Erasure / shard** | An erasure is a *known missing* coded piece; a shard is one such piece of an encoded stripe. The benchmark intentionally omits shards 2 and 3 to exercise reconstruction. This is distinct from unknown byte corruption or real network packet loss. |
| **GF(256)** | The finite field with 256 elements, represented here by bytes. Addition is bitwise XOR; multiplication is polynomial multiplication reduced modulo `0x11d`, or `x⁸ + x⁴ + x³ + x² + 1`. The same field appears in the rolling boundary calculation and Redtail's field/erasure coding, for different purposes. Field arithmetic alone does not compress or prove equality of byte strings. |
| **HUNTSPF3 / SPF3** | Redtail's historical name for a three-arm field-validation mode. For original payload arm `C0`, it sends deterministic GF(256) arms `C1 = 2·C0` and `C2 = 4·C0`, where multiplication is *field* multiplication, and checks their relations. The arms add redundancy and traffic; they do not find content, compress it, or authenticate a remote peer. |
| **KV cache / KV tensors** | In transformer attention, each processed token contributes *key* (K) and *value* (V) arrays for each layer and attention head. The cache stores these tensors so generation can use earlier context without recomputing the whole prefix. A tensor has shape, dtype and model-specific meaning; matching its bytes in transit does not make it compatible with another model. V9 treats captured `.npz` tensor files as opaque bytes. |
| **LatentPort** | An [independent model-state transfer project](https://github.com/LatentPort/latentport) with its own transformations and validation. It is context for the research area, not a component of the v9 executable or its benchmark. |
| **Manifest** | A JSON description of source files and their ordered chunks, including lengths and SHA-256 digests. The sender and receiver use it to decide which verified chunks already exist and how to rebuild each file. A manifest is metadata; it is not the KV data. |
| **Manifest cache** | A local shortcut keyed by the source SHA-256 and chunker parameters. On a repeat, V9 can reuse recorded boundaries, but it rehashes the actual source chunks. A parameter change invalidates the lookup. |
| **NPZ (`.npz`)** | A NumPy archive format used for captured tensor files. V9 reads its file bytes without decoding the arrays; benchmark edits deliberately create opaque byte variants that need not be valid NumPy archives. |
| **Payload reuse** | Source bytes represented by already verified receiver chunks, divided by total source bytes. It excludes manifest metadata, XBL1 framing, field/parity traffic and actual network overhead. |
| **RedTail-X** | The name used by [DarkRock](https://github.com/Mik3XC/DarkRock) for its local 4+2 storage/erasure work, including variable final-share sizing. It is related research, not another name for the `Redtail/redtail.py` XMT4 transport executable. |
| **Rolling window / evaluation lanes** | V9 slides an eight-byte window across the source and updates eight GF(256) states at evaluation points 1–8. Boundary tests on these states select chunk endpoints. This is a deterministic boundary rule, not a substitute for SHA-256 or byte comparison. |
| **RS4+2 / RS42** | Systematic Reed–Solomon erasure coding: four original data shards plus two parity shards per stripe, with arithmetic in GF(256). Any four of the six coded shards can reconstruct the four originals in Redtail's tested scheme. V9's full mode combines RS42 with HUNTSPF3. It adds recovery redundancy, not compression. |
| **SHA-256** | A 256-bit cryptographic digest of bytes, used to name chunks and check source, transported and restored data. V9 also compares bytes directly before accepting reuse and after restoration. A hash match alone is not a semantic model-quality test. |
| **XBL1** | Redtail's versioned, uncompressed multi-file BLOB format, identified by the `XBL1` magic bytes. It stores a file count, safe basenames, lengths and file contents. Redtail unpacks it after XMT4 delivery; RTX then verifies the manifest and chunk bytes. |
| **XMT4** | Redtail's project-specific *Matter Transport version 4*: a TCP file-transfer protocol with encrypted, authenticated records, session framing and optional field/erasure layers. RTX calls the original Redtail CLI. Its local benchmark demonstrates record delivery and restoration, not authenticated remote peer identity or production security. |

The [Redtail protocol report](https://github.com/Mik3XC/Redtail/blob/main/XMT4_LAB_REPORT.md) documents XMT4, XBL1, SPF and RS42 in more detail. [Architecture](docs/ARCHITECTURE.md) traces the specific RTX v9 pipeline.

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

A subsequent one-document live Qwen-to-Qwen audit again passed XMT4 BLOB restoration, two-shard recovery and target-cache injection, but the translated cache failed a factual-recall probe that the native target passed. The fact was inside the captured 124-token prefix. [The mapper baseline](docs/MAPPER-BASELINE.md) records the negative quality result and the next acceptance gate. The mapper remains research-only.

The [`mapper-research` branch](https://github.com/Mik3XC/RTX-Memory-Link/tree/mapper-research) contains a [mapper input preflight](tools/mapper_preflight.py), [operational commands](docs/MAPPER-EXPERIMENT.md) and the [full lab design](docs/FULL-LAB-DESIGN.md). It does not change the frozen transport code.

Read [architecture](docs/ARCHITECTURE.md), [benchmark methodology](docs/BENCHMARKS.md), [limitations](docs/LIMITATIONS.md), and the [changelog](CHANGELOG.md) before extending the experiment. The v6 program in `rtx_memorylink_v6.py` remains historical research code; it is not part of the v9 transport freeze.
