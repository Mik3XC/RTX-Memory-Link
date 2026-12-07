# Live verified-memory handoff lab

`tools/live_memory_handoff.py` is a runnable research prototype for one Qwen memory prefix of 16–256 tokens. It captures source K/V tensors, sends the opaque NPZ and token-ID manifest through frozen v9 XMT4 `full` mode, replays the received XBL1 payload through both receiver paths, and runs target-model inference. The original v9 and Redtail sources are unchanged.

| Model relationship | Inference path | What it proves when the probe passes |
|---|---|---|
| Same checkpoint | Install the byte-exact restored K/V in a freshly loaded target model | Direct same-model KV reuse, checked against native-cache logits at available cuts through the captured length and native recall |
| Different checkpoints | Recompute the target's own KV from verified, aligned token IDs | A usable context handoff with target-native recall; transported source K/V is retained for provenance but **not** installed into the target |

The cross-model path is a fidelity fallback while the experimental 0.6B → 1.7B KV mapper remains unaccepted. It spends target prefill compute and makes **no inference acceleration claim**. The source and target tokenizers must yield identical IDs for the captured prefix; otherwise the command refuses to run. Scored labs default to a 128-token cap; ordinary questions default to 256. Output reports how many prompt tokens were truncated. In a scored lab, the expected fact must lie in the captured prefix, and the no-context target arm must miss it.

Run from any directory, with the public research checkout and private lab present locally. Each invocation needs a new private `--out` path:

```sh
LAB=/path/to/private/RTX-Memory-Link
PUB=/path/to/RTX-Memory-Link-research-checkout
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$LAB/.venv/bin/python" "$PUB/tools/live_memory_handoff.py" \
  --prompt "$LAB/fixtures/heldout/02_rail.txt" \
  --tasks "$LAB/fixtures/heldout/tasks.json" \
  --redtail "$LAB/Redtail/redtail.py" \
  --out "$LAB/rtx-v6/live-handoff-rail-run1"
```

For direct same-model KV reuse, add `--source-model Qwen/Qwen3-1.7B --target-model Qwen/Qwen3-1.7B`. That path loads the checkpoint twice, sequentially. Raw tensors, token IDs, answers, BLOBs and full receipts stay in the private output directory. The command prints only a concise status and exits nonzero if the live gate fails.

For an ordinary question, supply your own private text file with at least 16 tokens and replace `--tasks` with `--question`. The response appears as `answer` in the terminal JSON; the full greedy continuation remains in the private result. Ordinary questions default to 64 generated tokens. Setting a smaller `--recall-tokens` cap can cut off an answer mid-word. This mode verifies transport, receiver restoration, and parity with a native target run; it does not score factual correctness without an expected answer:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$LAB/.venv/bin/python" "$PUB/tools/live_memory_handoff.py" \
  --prompt "$LAB/my-memory.txt" \
  --question "What did the record say happened?" \
  --redtail "$LAB/Redtail/redtail.py" \
  --out "$LAB/rtx-v6/my-memory-handoff-run1"
```

If you know an exact answer in the captured prefix, add `--expect 'that answer'` to turn the ordinary question into a scored lab with a no-context control. The command then exits nonzero if native or delivered recall misses the answer.

For a **paired warm target-inference comparison**, add `--latency-repeats 3` to a scored command and use another new output directory. The runner performs one full native warm-up, alternates native and delivered order for three pairs, synchronizes the device around each call, and saves every sample in `latency_samples_ms`. Those calls include target prefill, the question and greedy decoding, but exclude source capture, XMT4, receiver replay and model load. `stage_ms` records those other operations separately; its entries are not a measured end-to-end product latency. The current CLI also runs a baseline receiver and native/no-context validation arms, so its whole process wall time includes research controls. Do not compare these 64-token generation samples with the older v6 **one-token** translated-cache timings.

The authored held-out fixtures are smoke probes. They are shorter than the upstream 2,000-character acceptance floor and cannot establish broad cross-model mapper fidelity. This prototype also has no peer-identity authentication beyond Redtail's existing record protection; do not infer a production remote-security guarantee from local loopback.
