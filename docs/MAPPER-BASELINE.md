# Mapper research baseline

**Status (2026-12-07):** Transport/storage is frozen at `v0.9.0-transport-freeze`. The live Qwen3 0.6B → 1.7B path transports real KV, recovers two omitted XMT4 shards, translates the received state and injects it into a running target. Reliable contextual memory preservation failed the latest one-document audit. The AitherKVCache mapper is unaccepted.

| Research objective | Observed status |
|---|---|
| XMT4 BLOB integrity and two-shard recovery | Passed |
| Live Qwen-to-Qwen KV injection | Passed |
| Reliable contextual memory preservation | Failed this trial |
| Warm cache execution close to native cached reuse | Demonstrated for one-token repeats; 87.3 vs 85.3 ms median |
| End-to-end inference acceleration | Not established |
| AitherKVCache mapper acceptance | Pending improvement |

## Frozen negative result

The latest private local audit used one authored rail document. The source captured 124 prompt tokens plus four generated tokens from a 214-token prompt. The expected recall fact was confirmed within the 124-token prefix using the source Qwen tokenizer. All four existing authored recall fixtures place their expected fact inside the equivalent 124-token prefix; this check does not make four documents a representative acceptance corpus.

The original, unchanged Redtail XMT4 moved 13,866,198 source KV bytes in an XBL1 BLOB, with HUNTSPF3 and RS4+2; data shards 2 and 3 were deliberately omitted. The target generated from the translated cache, and 56/56 checked CPU-to-GPU cache fields matched. Across eight positions, translated mean KL was 3.1890 versus scrambled 3.1911 and wrong-document 6.3024; translated and scrambled each matched the native top token 3/8 times. Native factual recall passed, translated recall failed. The measured transport, unpack, verification and translation portion took 2,782.3 ms, including 1,794.6 ms translation. These local values are one trial, not a model-quality estimate.

The private audit JSON, raw KV and prompt text are intentionally excluded from Git. Only aggregate, non-sensitive observations are published here. No v9 transport algorithm or original Redtail source was changed for this result.

## Next mapper gate

1. Keep calibration, mapper selection and acceptance evaluation on disjoint corpora. Increase training diversity and sample count beyond the current **512 train / 256 validation tokens** and `top_k=1` mapper. The existing source-code-only calibration corpus is too narrow to establish generalization.
2. Before every recall audit, tokenize with the source model exactly as capture does (`add_special_tokens=False`; first `max_tokens - source_generate` tokens). Reject tasks whose expected fact is absent from the decoded captured prefix. Record the checked source digest and token span locally.
3. On hardware that can hold both checkpoints concurrently, run the full [AitherKVCache KVTransfer acceptance procedure](https://github.com/Aitherium/aitherkvcache#quick-start--kvtransfer-v24) on a larger independent corpus. The installed upstream evaluator requires at least **384 scored positions**, **80%** target top-1 agreement, and no more than **0.25 nats/token** NLL increase. Its arms are native reference, translated, wrong-document control and no-context. Run first without `--record`; record only a reviewed candidate pack and retain its independent corpus provenance.
4. Also run RTX's scrambled-cache and factual-recall controls. Promotion requires translated KV to consistently beat scrambled KV and pass recall tasks where native prefill succeeds. Upstream numeric acceptance alone does not replace these task checks.
5. Compare full end-to-end timing only after fidelity passes. The existing warm result measures one-token execution after cache creation and excludes transport and translation.

The upstream acceptance implementation loads source and target checkpoints together. This 8 GB Mac showed memory and swap pressure even in the sequential audit, so the full procedure has **not** been run here. The mapper remains research-only until an adequately provisioned acceptance run and task checks pass.
