# Live handoff smoke results — 2026-12-07

The private 8 GB Apple Silicon Mac ran the new handoff CLI with locally cached Qwen checkpoints, PyTorch 2.15.0, Transformers 5.26.0, original Redtail XMT4 `full` mode, HUNTSPF3 and RS4+2 with shards 2 and 3 omitted. The frozen v9 source SHA-256 remained `d5035a31ff6e881b037a1d4f11f18f7b40c35ff41a076fc78246d39deb14578d`.

| Probe | Source → target | Delivered mode | XMT4 and both receiver arms byte exact | Native / delivered / no-context fact recall |
|---|---|---|---|---|
| Observatory | Qwen3 0.6B → 1.7B | Verified token replay; target recomputes KV | Yes | Pass / pass / miss |
| Rail | Qwen3 0.6B → 1.7B | Verified token replay; target recomputes KV | Yes | Pass / pass / miss |
| Robotics | Qwen3 0.6B → 1.7B | Verified token replay; target recomputes KV | Yes | Pass / pass / miss |
| Datacenter | Qwen3 0.6B → 1.7B | Verified token replay; target recomputes KV | Yes | Pass / pass / miss |
| Rail direct-KV control | Qwen3 1.7B → 1.7B | Restored source KV installed directly | Yes | Pass / pass / miss |

Each tabled fixture run captured 128 aligned token IDs and transported 56 FP16 K/V fields. The four cross-model fallback outputs matched their corresponding native greedy outputs. In the direct-KV control, the restored cache matched the native in-memory cache at cuts 32, 64, 96 and 128: top-1 agreed and max absolute logit difference and KL were zero at each cut. Raw questions, answers, token IDs, tensor files, BLOBs and machine paths remain in private output directories.

An ordinary-question run with a user-selected 20-token generation cap captured the full 214-token rail prompt and restored it exactly, but cut the answer off before the complete code. That unscored run reported delivery, which must not be read as factual success. The ordinary-question default was raised to 64 generated tokens. A subsequent **scored** full-prefix run captured all 214 tokens with zero truncation, recovered the complete fact in native and delivered arms, matched the native greedy output, and missed in the no-context arm. The command now reports its capture and generation caps explicitly.

The local cached checkpoint snapshot IDs were `c1899de289a04d12100db370d81485cdf75e47ca` for `Qwen/Qwen3-0.6B` and `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` for `Qwen/Qwen3-1.7B`. Later CLI runs also record tokenizer file digests and these revisions in their private receipts.

**Interpretation:** This is a working, bounded-prefix context handoff and a working same-checkpoint KV reuse path. The different-checkpoint arm does **not** install translated source KV; it spends target prefill compute to recover useful context. The four authored documents are smoke probes below the upstream 2,000-character acceptance floor. They do not satisfy the independent 96-document / 384-position mapper acceptance gate and do not establish inference acceleration or production remote-peer authentication.
