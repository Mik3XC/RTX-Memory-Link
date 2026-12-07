# RTX MemoryLink mapper fidelity lab

**Protocol status:** prospective research design, not an acceptance result. **Frozen comparator:** `v0.9.0-transport-freeze`; negative mapper comparator: `mapper-baseline-2026-12-07`. Work belongs on `mapper-research`. No transport, GF(256), XBL1, RS4+2, canonicalization or compression change is in scope.

## 1. Question and causal diagnostics

Can a better calibrated, multi-layer AitherKVCache mapping give Qwen3 1.7B useful context from Qwen3 0.6B KV, beyond a scrambled-cache control, while preserving native-passed factual recall?

| Possible failure | Isolating experiment | Stop rule |
|---|---|---|
| Cache bytes, install, token position or RoPE handling | Target-native KV round trip through frozen v9 XMT4, compared with in-memory target KV | Stop mapper fitting if the oracle fails |
| Too little calibration or too restrictive layer choice | Same capture, top-1/top-4/top-8 fits; compare K and V validation fit and a separate development set | Lock one candidate before acceptance |
| Tensor fit does not preserve behavior | Independent upstream acceptance plus scrambled, wrong-document, no-context and factual-recall controls | Keep pack unapproved if any required gate fails |

The current pack was trained on 512 tokens, validated on 256 and has `top_k=1`. Two one-document RTX audits injected live translated KV and failed native-passed recall. A successful transport receipt or plausible text is not semantic evidence.

## 2. Fixed configuration and provenance

| Item | Preregistered choice |
|---|---|
| Models | Qwen/Qwen3-0.6B source; Qwen/Qwen3-1.7B target, pinned checkpoint revisions |
| Tokenization | Source and target token IDs must agree for every positional-mapping document; record tokenizer digests |
| Capture | FP16, sequence length 128, initially 64 train and 24 validation **sequences** = 8,192 / 3,072 tokens |
| Candidates | Upstream fitter with `top_k` 1, 4 and 8; same capture and candidate-independent settings |
| Acceptance | At least 96 distinct documents, at least 2,000 characters and 160 tokens each; four cuts 32/64/96/128 = at least 384 positions |
| Recall | 32 preregistered, independent document questions; at least 24 must be answered by native target to assess transferred recall |
| Native oracle | 128-token target-native prefix; matched positions 32/64/96/128, one-token logits and greedy recall |
| RTX transfer | Frozen v9 `cdc-c`; original Redtail XMT4, uncompressed XBL1 BLOB, HUNTSPF3, RS4+2, omitted shards 2 and 3 |
| Randomness | Pin seeds for corpus assignment, candidate fit, control permutations, bootstrap and timing order |

Record Git commit, release tag, AitherKVCache and Transformers versions, checkpoint revisions, tokenizer digests, corpus manifest hashes, host RAM/GPU, dtype, seeds and exact commands before running. Keep raw text, tensors, BLOBs and mapper packs private. A pack manifest with an acceptance field is not by itself proof that all RTX research gates passed.

## 3. Corpus construction and leakage gate

Use four document-disjoint sets: **calibration train**, **calibration validation**, **candidate-selection development**, and **final acceptance**. For the stock upstream capture, stage at least 96 calibration documents so its first-quarter split creates pools of 24 validation and 72 training documents; separately stage at least 24 development and 96 acceptance documents. These are pool sizes, not claims about actual contributing windows. The acceptance set is opened only after one candidate and all analysis rules are locked. Source material should span technical, narrative, structured and retrieval-oriented writing; balance domains across splits, and keep documents from the same origin or template family in one split. Do not put paraphrases of the same record across splits.

Before capture, reject exact-file duplicates and normalized-text duplicates, review near duplicates by word-shingle overlap, and search for shared long passages. The input preflight screens 10-word shingles and rejects pairs sharing at least 20 shingles and at least 15% of the smaller shingle set; this is a heuristic, so manually review source families and passage reuse too. Record the method, threshold and rejected pairs without publishing text. Verify identical source/target token IDs for positional mapping. Each authored recall fact must occur inside the *actual* captured prefix after the same tokenizer and `max_tokens - source_generate` truncation used in live capture; record its token span privately. The existing four authored fixtures pass this prefix check but do not form an acceptance corpus.

**Important upstream implementation detail:** `capture.gather_corpus()` skips documents shorter than 2,000 characters, sorts files deterministically, and reserves its first quarter of collected documents for validation. It then takes consecutive 128-token windows until it has 64/24 sequences. Thus the CLI numbers do **not** guarantee 64/24 distinct documents actually contribute rows. The capture manifest's `n_train_docs`/`n_val_docs` describe split pools, not necessarily documents used for the selected windows. Instrument the capture or independently audit selected window-to-document IDs before claiming document diversity. If fewer than the preregistered distinct-document targets contribute, revise the sampler on the research branch and recapture; do not reinterpret the current sequence counts as document counts.

Upstream acceptance also calls `gather_corpus()` and skips text shorter than 2,000 characters. The current four authored fixtures are below that limit. `tools/mapper_preflight.py acceptance` mirrors this eligibility rule and screens substantial shingle overlap; human review still checks document origins, paraphrases and passages before execution.

## 4. Stage A — target-native oracle on the 8 GB Mac

Use only Qwen3 1.7B, loaded once. Take one held-out 128-token target prefix with a fact known to be within the prefix. Capture the target's own K/V tensors and token IDs. Preserve exact tensor shape, dtype, layer/head order and cache position metadata. Compare three paths at each preregistered cut `p`:

1. **Native full prefill:** target processes tokens `[0, p)` normally and supplies the reference logits after token `p-1`.
2. **Native in-memory cache:** retain target K/V for `[0, p-1)` and feed only token `p-1` at cache position `p-1`.
3. **Native round trip:** serialize that same target K/V, send it as opaque bytes through frozen v9 XMT4 BLOB with two omitted shards, restore it, install it into the target, then feed token `p-1` at the same position.

Require SHA-256 and full byte equality of sent/restored files, exact CPU-to-GPU equality for every FP16 K/V field, matching token IDs and positions, and no cache-shape mismatch. Compare round-trip logits primarily against the **in-memory cache path**, which uses the same cache API. Run that in-memory path ten times before the transported comparison. At each cut, require round-trip max absolute logit difference no greater than `min(0.05, max(0.001, 2 × maximum same-path repeat difference))` and KL no greater than `min(0.001, max(0.00001, 2 × maximum same-path repeat KL))`; if the repeat envelope itself exceeds either cap, mark the oracle inconclusive and diagnose numerical stability. Require top-1 agreement at all four cuts. Report these quantities against both cache and full-prefill references. Greedy factual recall must still pass when native full prefill passes. If any oracle requirement fails, diagnose serialization, RoPE, mask or position handling before training a new mapper. No cross-model quality conclusion is valid while this oracle fails.

The oracle must save private per-field digests, positions, logits and XMT4 receipt. Publish only a sanitized aggregate. It does not require loading the 0.6B model or running full Aitherium acceptance on this Mac.

Run the bounded Stage A probe from this checkout with the original private lab available locally. Set `PRIVATE` to that lab's directory and choose a **new** private output path for each run:

```sh
PRIVATE=/path/to/private/RTX-Memory-Link
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PRIVATE/.venv/bin/python" tools/native_kv_oracle.py \
  --prompt "$PRIVATE/fixtures/heldout/02_rail.txt" \
  --tasks "$PRIVATE/fixtures/heldout/tasks.json" \
  --redtail "$PRIVATE/Redtail/redtail.py" \
  --out "$PRIVATE/rtx-v6/native-oracle-rail-run1"
```

The runner loads only the target model, captures 128 tokens, performs ten in-memory repeats per cut, sends one target-native NPZ through frozen v9 XMT4 with two omitted shards, checks restored and installed fields, and probes greedy recall. It exits nonzero on a failed gate and refuses to overwrite an output directory. Its private output contains raw KV and question/answer text; do not commit it. A passing single-document oracle clears the cache-install diagnostic only; it is not mapper acceptance.

## 5. Stage B — calibration and candidate selection

Run upstream sequential capture on a machine with proven headroom. Fit top-1, top-4 and top-8 packs from the **same** captured rows. Preserve all three packs and their K/V validation R², layer choices, ridge settings, weight size and fit time. A top-k increase is a hypothesis about expressiveness, not a guaranteed improvement. If K and V behave differently, test diagnostic K-only/V-only substitutions on the separate development set using native target tensors as an oracle; these hybrid caches are analysis controls, not deployable configurations.

Select **one** primary candidate using calibration validation and the 24-document development set, then lock its pack digest and analysis plan. Never select the winner by looking at the 96-document final acceptance scores. If all three candidates are later reported on acceptance, label the nonprimary results exploratory and account for multiple comparisons; only the locked primary candidate can receive a confirmatory decision from that set.

The standard fitter forms float64 Gram matrices. This source has `28 × 8 × 128 = 28,672` features, so one square matrix is about **6.13 GiB**; train and validation matrices coexist within a role, before other arrays. Treat 64 GiB system RAM and a suitably provisioned CUDA GPU as a starting capacity plan, then measure a small dry run. Do not run the standard fit or simultaneous-model acceptance on the 8 GB Mac on the strength of a theoretical estimate.

## 6. Stage C — independent Aitherium acceptance

Run the [upstream KVTransfer evaluator](https://github.com/Aitherium/aitherkvcache#quick-start--kvtransfer-v24) on the locked candidate, initially **without `--record`**. Use 96 eligible independent documents, sequence length 160 and cuts 32/64/96/128. The four upstream arms are native target reference, translated cache, a different-document mapping control and no context. Verify the actual count and per-document provenance rather than assuming the command scored all 384 positions.

The installed [upstream pack policy](https://github.com/Aitherium/aitherkvcache/blob/main/aither_kvcache/kvtransfer/pack.py) requires **at least 384 positions**, **top-1 agreement ≥0.80** and **NLL delta ≤+0.25 nats/token**. Also report performance against the different-document and no-context controls. These are upstream gates; they do not substitute for RTX's scrambled-cache or recall checks. Only after reviewing a passing run should acceptance be recorded into a *copy* of the candidate pack. Keep the original frozen pack unchanged.

## 7. Stage D — RTX semantic controls

For each acceptance document, compare native reference, translated, deterministic time-scrambled translated KV, wrong-document target KV and no-context at the same four cuts. Use the same token prefix and final token for every arm. Save per-document results privately: top-1 agreement, reference-to-arm KL, gold-token NLL and exact cache provenance. Current RTX `live-audit` provides four comparison arms and per-position KL/top-1, but it does not yet provide a scrambled **recall** arm or the full document-level acceptance statistics; implement those on `mapper-research` before this stage.

Preselect 32 factual-recall probes on distinct documents with answers inside the captured prefix, spread across early/middle/late prefix locations. Use deterministic greedy decoding and identical question suffixes for native, translated, scrambled, wrong-document and no-context arms. Score translated recall only where native succeeds. If fewer than 24 native probes pass, report **insufficient eligible recall evidence** and add a new, preregistered batch; do not replace failed tasks selectively.

**RTX research gates, beyond upstream policy:**

- For document `i`, let `d_i` be mean KL(scrambled) minus mean KL(translated) over that document's four cuts. The 95% two-sided percentile bootstrap interval for the mean `d_i` must have a positive lower bound. Resample **documents**, not the 384 correlated cuts; use 10,000 replicates and a fixed seed.
- Among at least 24 native-passed recall probes, translated recall must be at least 80% (at least 20/24 if exactly 24 qualify). The paired translated-minus-scrambled recall difference must have a positive document-bootstrap 95% lower bound. Report the actual denominator and interval.
- Report wrong-document and no-context gaps, not just native agreement. A translated cache that resembles scrambled or unrelated memory remains research-only even if an upstream average clears its thresholds.

These thresholds are preregistered research decisions, not properties of AitherKVCache. A small single-document audit cannot satisfy them.

## 8. Stage E — frozen RTX integration and timing

Only after Stage A and the quality gates pass, take the locked accepted pack through the frozen v9 manifest/chunker/XMT4 path. Verify original source KV SHA-256, XBL1 exact recovery, two-shard reconstruction, translated-block provenance, installed target KV fields and native-passed recall. Keep original `.npz` bytes opaque to transport. No transport algorithm is adjusted to improve mapper scores.

For timing, report cold first transfer, local repeat, warm native cache and warm translated cache separately. Use paired, randomized run order where possible, multiple documents and repetitions, and median/p95 with sample counts. Account for source inference, hashing, manifest lookup, transport, unpack, translation, CPU/GPU restoration and target decoding. Measure process and device memory. The earlier 87.3 ms translated versus 85.3 ms native warm one-token result excludes most of that work and is not an end-to-end acceleration claim.

### Required private run artifacts

| Stage | Record to retain | Public summary allowed |
|---|---|---|
| A | Native-oracle token IDs, positions, field digests, XBL1 receipt, per-cut logits and repeat envelope | Pass/fail, max deltas, KL and version hashes |
| B | Corpus split manifest, contributing document IDs per captured window, capture manifest and three candidate packs | Counts by split/domain, K/V R², pack sizes and timings |
| C | Locked pack digest, full upstream acceptance JSON and per-document provenance | Aggregate thresholds, counts and control gaps |
| D | Per-document/position arms, 32 recall probes, seeds and bootstrap resamples | Document-cluster intervals, native-eligible recall counts and failures |
| E | Frozen v9 receipts, stage timings, memory traces and output byte hashes | Aggregated exactness and latency with timing boundaries |

Store raw records outside Git with access controls. Publish numerical summaries only after checking for prompt text, local paths, tensor bytes and credential leakage.

## 9. Decision table and stop conditions

| Observation | Decision |
|---|---|
| Native oracle loses bytes, positions, logits beyond repeat envelope or native-passed recall | Stop mapper training; repair cache installation/serialization on research branch, then rerun oracle |
| Oracle passes; top-1 weak | Compare preregistered top-4/top-8 development diagnostics |
| K/V R² rises but downstream dev or acceptance does not | Investigate mapping objective and layer alignment; do not promote |
| Locked candidate fails any upstream gate | Unaccepted; publish failure summary and retain controls |
| Upstream gates pass but scrambled/recalled-context gates fail | Research-only; investigate context signal |
| All quality gates pass but full workflow is slower | Faithful transfer candidate, no speedup claim |
| All quality and provenance gates pass | Candidate for broader replication; no production-security claim from localhost XMT4 |

Report all attempts, including failed candidates, with corpus and code versions. Do not move `v0.9.0-transport-freeze` or `mapper-baseline-2026-12-07`. Public Git may contain protocol, synthetic fixtures, code and sanitized aggregate statistics; private corpora, prompts, KV tensors, BLOBs, checkpoint weights and machine paths remain outside it.

## 10. Execution checklist

1. Freeze corpus manifests and near-duplicate review; pin model/package/code versions.
2. Implement and run target-native oracle on the 8 GB Mac; stop if it fails.
3. Confirm capture's **actual contributing document counts**, then capture stronger disjoint calibration on larger hardware.
4. Fit top-1/top-4/top-8, evaluate on development documents and lock one pack.
5. Run upstream acceptance on untouched independent documents without recording first.
6. Run RTX scrambled and recall controls with document-cluster uncertainty.
7. Record acceptance only for a reviewed passing candidate; integrate through frozen v9 and then measure full workflow.
