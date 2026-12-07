# RESULTS — RTX MemoryLink v1–v9

**Experimental record:** 6–7 December 2026. **Host:** Apple Silicon MacBook Pro; approximate 8 GB memory budget; MPS; Qwen3-0.6B (source) → Qwen3-1.7B (target). **Evidence:** user-supplied local terminal output and JSON from the test runs. Numbers are *one-run observations*, except where v4 explicitly used five repetitions. V1–v6 include one-run observations except the noted v4 repeats. V7–v8 have one-round benchmark evidence; v9 has three rounds. This is not an independent reproduction.

## Executive conclusion

**Engineering success:** real source KV tensors were captured, verified through the *original* Redtail XMT4 BLOB + HUNTSPF3 + RS4+2 transport, translated using Aitherium's experimental mapping, and injected into a live Qwen3 1.7B continuation. Two intentionally omitted RS shards were recovered without a reported hash mismatch.

**Scientific/operational limitation:** the receiver's live continuation did **not** match its native continuation in v6; the unaccepted mapper showed substantial KL divergence, and the defined receiver hot-path was **1.209×** native cost (**20.9% slower**), not a win. The transferred cache was closer to native than an unrelated-document control in v6, a useful but insufficient contextual signal. **The project did not prove accurate inter-model memory replacement or end-to-end inference speedup.**

### At a glance

| Trial | Positive result | Negative or unproven result |
|---|---|---|
| v1 simulated 20K | 79/79 repeat block hits; 0 repeat source-payload bytes | Synthetic KV, no models, no attention fidelity |
| v2 Ollama text | Receiver recovered codeword; 49 → 0 B second fetch; source repeat eval 19.29× faster | Text only; Ollama KV-hit count unavailable; no cross-model KV speedup demonstrated |
| v3 real KV | Real Qwen→Qwen tensor injection; 1/1 next-token top-1 match | KL 0.67983; scrambled control 0.67687 (slightly better); cold-start timings incomparable |
| v4 exact fields | 141/896 fields used reversible XOR delta; exact tests passed | Only 0.124% incremental payload saving vs raw-or-zlib control; processing cost 353 ms |
| v4 warm benchmark | Injected forward only 82.04 ms vs full prefill 291.37 ms; 5/5 top-1 matches | Complete handoff 1,448.95 ms: 4.97× *slower* than prefill |
| v5 native XMT4 | Original transport, XBL1, SPF3, RS4+2, two-shard omission, SHA-256 round-trip, real injection all executed | 4,895 ms transport/unpack/verify/translate; one-case mapper quality still unaccepted |
| v6 live XMT4 | One invocation, both real models sequential; real KV transfer; injected target generation; improved over wrong-document KL | First token mismatch; full continuation mismatch; receiver 3,556.48 vs 2,941.71 ms native (+20.9%) |

## Transport/storage freeze: v7–v9

V9 established 54/54 byte-exact checks in the documented three-round, three-mode local benchmark. It did **not** establish cross-model memory fidelity. V6's later held-out audit found the translated cache failed factual recall even while the native target passed. The two research outcomes must be read independently.

| Trial | Verified storage/transport result | Negative finding or boundary |
|---|---|---|
| v7 fixed SHA vs Poly8 | Original XMT4/XBL1 full-mode cold 828.1 ms with fixed SHA; 899.6 ms with Poly8, both exact | Poly8 did not improve deduplication and grew the control manifest from 23,637 to 71,126 B |
| v8 Python GF(256) CDC | 99.71% payload reuse after an eight-byte insertion or deletion, exact restoration | Roughly 15-second end-to-end processing per 13.86 MB workload due to Python rolling scan |
| v9 compiled GF(256) CDC | 54/54 exact; 99.71% reuse after one-bit and eight-byte shifts; 99.27% after multiple insertions | Localhost only; no model weights loaded; no universal cold-latency advantage over v7 fixed SHA established |

### V6 held-out fidelity audit (after the earlier live injection)

One document, eight teacher-forced positions and one factual-recall task were assessed in the local audit. Mean KL against native was **2.56696** for translated cache, **2.56575** for scrambled cache, and **4.91045** for wrong-document cache. Translated top-1 matched **1/8** positions, the same as scrambled. The native model passed its factual-recall task; translated cache passed **0/1**. The mapper was unaccepted, and this small audit is not a general quality estimate. It directly defeats any claim of validated cross-model semantic memory transfer.

### V9 native XMT4 full-mode matrix

Source: `docs/evidence/v9-full-comparison-metrics.sanitized.json`. Three rounds per workload, Apple Silicon Mac, actual previously captured Qwen KV files used as opaque bytes, no model weights loaded. Medians are local observations.

| Workload | New payload bytes | Reused payload | Median end-to-end |
|---|---:|---:|---:|
| Cold | 13,865,517 | 0% | 919.2 ms |
| Identical repeat | 0 | 100% | 78.9 ms |
| One-bit flip | 40,410 | 99.71% | 290.1 ms |
| Eight-byte insertion | 40,418 | 99.71% | 287.5 ms |
| Eight-byte deletion | 40,402 | 99.71% | 286.8 ms |
| Multiple insertions | 101,869 | 99.27% | 300.1 ms |

The full-mode cold compiled scan median was **39.1 ms** and XMT4 send-process median **518.5 ms**. Identical repeat was a **local cache hit that skipped XMT4**; it was not a remote zero-byte network transfer. Full mode used XBL1 + HUNTSPF3 + RS4+2 with data shards 2 and 3 omitted. All 54/54 checks across full, plain and RS42 modes passed. The v9 source includes SHA-256 plus exact byte comparisons and no canonizer or lossy conversion. See [benchmark methodology](docs/BENCHMARKS.md) for timing boundaries, provenance and sanitized trial JSON.

### Later live injection: independent rail document, one trial

A later v6 audit run used a different authored document from the earlier one-document audit. The source model captured 124 prompt tokens plus four newly generated tokens; XMT4 transported 13,866,198 source KV bytes in an XBL1 BLOB with HUNTSPF3 and RS4+2, and recovered deliberately omitted shards 2 and 3. The target model generated from the translated cache. All 56 checked CPU-to-GPU cache fields matched byte-for-byte. The recall fact was verified inside the captured prefix, so truncation does not explain this trial's recall failure.

| Measure | Translated | Scrambled | Wrong-document |
|---|---:|---:|---:|
| Mean KL vs native, eight positions | 3.1890 | 3.1911 | 6.3024 |
| Native top-1 matches | 3/8 | 3/8 | 2/8 |

The native target recalled the one tested fact; the translated target did not (**0/1**). Three warm one-token repeats had medians of 311.4 ms for full prefill, 85.3 ms for native cached reuse, and 87.3 ms for translated cached reuse. Warm timings exclude capture, model loading, transfer, translation and initial cache creation. The mapper remains unaccepted; this is not evidence of reliable semantic memory or end-to-end acceleration. See [mapper baseline](docs/MAPPER-BASELINE.md).

## v1 — manifest-first synthetic zero-transfer demonstration

- Simulated **20,000 tokens**, divided into **79 blocks** (up to 256 tokens/block).
- First lookup: **79 transferred**. Second lookup: **79 reused**, **0 payload bytes fetched**.
- Interpretation: the manifest-first, SHA-verified persisted-block lookup can avoid repeat source payload reads. **No real model ran and no KV tensor inference was tested**.

## v2 — local Ollama text-level handoff (not raw KV)

| Measurement | Initial | Repeat | Reported ratio |
|---|---:|---:|---:|
| Source prompt evaluation (136 tokens) | 269.613 ms | 13.977 ms | **19.29× faster**, 94.82% shorter |
| Source request total | 1,427.476 ms | 365.219 ms | **3.91× faster**, 74.42% shorter |
| Text manifest payload fetched | 49 B | 0 B | **100% duplicate source payload avoided** on second lookup |

- `qwen3:0.6b` generated a note containing `COBALT-PEBBLE-731`, which `qwen3:1.7b` included in its answer (**1/1 codeword check**).
- Both models unloaded cleanly. Ollama did **not** expose `prompt_eval_cached_count`, so the prompt evaluation reduction cannot be attributed solely to internal cache reuse.
- **No raw K/V transport, no target cache injection.** The 20K KV claim belongs only to v1's synthetic fixture.

## v3 — first actual HF tensor injection

Calibration: **512 training tokens / 256 validation tokens**, Aitherium-compatible experimental low-memory per-layer mapper; held-out **K R² = 0.7368**, **V R² = 0.7029**. R² is tensor reconstruction fit, **not** end-to-end inference accuracy. `mapper_approved=false`.

- Context: **128 tokens**, **2 blocks**, **13,864,257 bytes** of source KV selected.
- Native target vs injected: next token `,` matched (**1/1**); logit cosine **0.902275**; KL **0.679828 nats**.
- Scrambled-cache control: next token also matched; logit cosine **0.902324**; KL **0.676868**, *slightly better than the candidate*. No-context KL **4.513879**.
- Cold-ish one-run baseline prefill **8,853.80 ms** vs reported handoff **2,418.30 ms**. **This does not establish 3.66× real speedup:** different warmup effects and excluded model/mapper loading make them non-equivalent.
- Conclusion: **injection works, but contextual fidelity is not established**.

## v4 — noncanonized field/bit exactness and warm timings

### Field scan (128 captured source tokens)

| Measurement | Value |
|---|---:|
| Fields scanned | **896** |
| Exact references | **0** |
| XOR-delta representation selected | **141** |
| CRC collisions checked | **0** |
| Raw bytes | **14,680,064 B** |
| Raw-or-zlib payload baseline | **13,731,672 B** |
| Chosen exact/delta payload | **13,714,602 B** |
| Additional saving vs baseline | **17,070 B = 0.1243%** (excluding metadata) |
| Field scan time | **353.3 ms** |

Important: the full v4 field analysis did not replace the v5/v6 transfer format. No canonizer was used. A polynomial-index candidate **requires exact byte confirmation**; field arms do not by themselves deduplicate data. After metadata, the marginal saving could be smaller or negative.

### Warm target benchmark (5 repeats, one 128-token context)

| Path | Median latency |
|---|---:|
| Normal target full prefill | **291.37 ms** |
| Injected target forward alone | **82.04 ms** (3.55× faster *component*) |
| RTX lookup + CPU stitch + GPU restoration + forward | **1,448.95 ms** |

Complete handoff is **4.97× slower** than full prefill (reported saving **−397.29%**). 5/5 next-token top-1 matches refer to the same tested context, not five independent held-out documents. Zero disk payload fetched on repeated lookup does not imply zero restoration work.

## v5 — original native Redtail XMT4 + XBL1 BLOB + RS4+2

- Qwen3 0.6B source: **128 tokens / two real KV blocks**, **13,864,257 B** selected payload.
- Original `Redtail/redtail.py`: authenticated TCP loopback, **XBL1 `--blob`**, `HUNTSPF3`, systematic `RS42`, deliberately omitted shards **2 and 3**, successful recovery, SHA-256 verification.
- Original transmitted BLOB contained **3 files** (manifest plus 2 KV `.npz` files).
- XBL1 package **13,866,068 B**: **1,811 B / 0.0131%** over source payload including the manifest. The package itself is not compression.
- XMT4 sender log: **13.2 MiB in 0.314 s**, **44.2 MB/s source rate** on localhost, **39.7 MiB** arm payload reported. This is not a remote network benchmark.
- **4,895.42 ms** transport + unpack + SHA verification + Aitherium mapping. Post-transport actual target KV injection executed; mapper remains unaccepted. Reference first token matched, but v3's quality-control caveat remains.

## v6 — live same-invocation Qwen → XMT4 BLOB → Qwen continuation

### What passed

- Source model **actually ran**: 124 prompt tokens + 4 newly generated tokens (` technician must determine the`) = 128 cached positions.
- Model One unloaded before Model Two; both used HF/PyTorch on **MPS** (not Ollama, not simultaneous residency).
- **13,864,160 B** of source KV selected in 2 blocks; original XMT4 transferred manifest + those blocks, including authenticated BLOB, SPF3, RS4+2 with **shards 2 and 3 omitted**; receiver verified and imported recovered files.
- Source payload + manifest in XBL1 was **13,865,971 B**; **1,811 B** above source payload, of which **187 B** was native XBL1 container framing and the rest (**1,624 B**) the manifest.
- The receiver loaded Qwen3 1.7B, built its own native reference, and **then generated a fresh 12-token continuation directly from mapped source KV**. This confirms *executable live KV injection*, not semantic equivalence.
- Wrong-document first-token KL **5.800772 nats** vs transferred KL **2.461698**: **57.56% lower divergence** for the transferred cache in this one context.

### What failed to meet the research objective

| Criterion | Native Qwen3 1.7B reference | RTX/Aitherium translated source KV | Result |
|---|---|---|---|
| First continuation token | token ID **5240** | token ID **1372** | **Mismatch** |
| 12-token continuation | ` cause of the outage and the affected systems. The technician has` | ` number of messages and the number of bytes sent and received.

` | **Mismatch** |
| First-position KL vs native | 0 by definition | **2.461698 nats** | Not acceptance-quality |
| Reference/wrong-doc KL | — | Wrong-document **5.800772 nats** | Better than unrelated control, not enough |
| End-to-end receiver-side hot path* | **2,941.709 ms** | **3,556.484 ms** | **1.209× cost / 20.9% slower** |

*The reported receiver handoff excludes source inference and model/mapper checkpoint loads but includes XMT4 transport/unpack/verify/translate + cache restoration + injected continuation. The target native timing is a single reference generation with its own full prefill. These are one-run timings, not a warm randomized A/B benchmark.*

**v6 latency components:**

| Stage | Time |
|---|---:|
| Source checkpoint loading (excluded from receiver comparison) | **2,970.838 ms** |
| Source prefill (excluded) | **777.001 ms** |
| Source generation (excluded) | **429.600 ms** |
| XMT4 transport + unpack + verify + translation | **2,428.312 ms** |
| Aitherium translation, *included in row above* | **1,857.093 ms** |
| CPU target cache stitch | **55.500 ms** |
| GPU cache preparation | **70.755 ms** |
| Transferred target generation | **1,001.917 ms** |
| Native target continuation reference | **2,941.709 ms** |
| Complete receiver handoff (defined above) | **3,556.484 ms** |

The **translation dominated** the measured transport-and-mapping portion. XMT4 `--blob` also sends control/parity/field arms: it is explicitly **not** a size-reduction scheme. Reusing already-translated blocks on disk could avoid translating again on a second run, but v6's first live input had **0 preexisting translated blocks**. No benchmark has demonstrated a faster repeated GPU-ready handoff.

### Why v6 *worked* yet *failed*

The **transport problem was solved for this test**: the source-generated KV made it through original Redtail's authenticated local TCP BLOB, two-shard erasure recovery, checked file hashes, and Aitherium's geometry-aware translation into a cache the target model could consume. That is a real protocol/integration accomplishment.

The **model-memory fidelity problem was not solved**: a low-memory mapper trained on just 512 tokens and checked on 256 validation tokens approximated model-specific internal states. Those states are not universally interchangeable. The result retained some contextual signal relative to an unrelated-cache baseline, but the different first token and 12-token answer show the translation did **not** reproduce native target behavior. Mapping error propagates into generated continuations; a successful tensor injection cannot certify language-quality correctness.

The **performance problem was also not solved**: even though injected generation itself took less time than native generation, transporting, unpacking, verifying, translating and restoring the cache cost **more than the computation avoided** at this short 128-token length. A single cold/partly-warm timed run also cannot establish deployment throughput.

**Verdict:** v6 is **PASS** for real live cross-model cache delivery/injection, **NOT ACCEPTED** for inference fidelity, and **NO SPEEDUP** for the measured receiver hot path.

## Next validation for upstream review

1. **Mapper acceptance before optimization claims.** Evaluate substantially more than one context: 384+ held-out positions under Aitherium's acceptance process, multiple distinct texts, task-conditioned answer checks, wrong-document and scrambled-cache controls. Report top-1 agreement, KL, perplexity/task outcome and intervals.
2. **Warm repeat experiment:** keep a translated cache resident (when RAM allows), or use persistent verified translated blocks with a controlled restoration benchmark; distinguish cold-source transport, warm-disk reuse and warm-GPU reuse.
3. **Latency instrumentation:** measure serialization, hash verification, XMT4 framing, GF(256) arms, RS4+2 recovery, BLOB unpack, translation, CPU stitch, CPU→GPU cache conversion, and target decoding separately. Randomize/alternate native vs handoff order and report median and p95 over multiple prompts.
4. **Scale safely:** start at 128 tokens on 8 GB, scale only after fidelity passes and memory profiling. Test 1K/4K/20K contexts on suitable hardware; **20K was synthetic only** in v1.
5. **Security/data minimization:** avoid checking raw K/V, tokens or XBL1 data from private prompts into a public repository. XMT4 ECDH alone does not authenticate remote peer identity.

## Interpretation rules

- A 100% pass on one or five *execution checks* is **not** an accuracy guarantee.
- R² of mapped tensor rows is **not** prediction accuracy.
- Same top-1 token can occur even with a scrambled cache, as v3 showed.
- Zero *source payload* bytes fetched is **not** zero work, GPU zero-copy, or zero wire overhead.
- `HUNTSPF` GF(256) and RS4+2 encode redundancy; they are not compression and do not use a polynomial canonizer.
- There is **no demonstrated end-to-end faster-than-prefill result** so far.
