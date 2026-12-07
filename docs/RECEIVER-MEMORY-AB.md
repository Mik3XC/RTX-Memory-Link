# Research-only receiver memory A/B

This experiment replays the **same unpacked XBL1 payload** retained by a successful target-native oracle run. Frozen v9 source and original Redtail remain unchanged. The baseline reproduces v9's receiver-side staged byte list and whole-file comparison; the bounded variant validates all objects before admission, then handles one object at a time and compares files in 64 KiB blocks. Both use v9's exact reconstruction and SHA-256 checks. The tool also flips one byte in a disposable received object and requires both arms to reject it.

From any working directory, set the paths to your private lab and public research checkout. `--out` must be new:

```sh
LAB=/path/to/private/RTX-Memory-Link
PUB=/path/to/RTX-Memory-Link-research-checkout
RUN="$LAB/rtx-v6/native-oracle-rail-next"
"$LAB/.venv/bin/python" "$PUB/tools/receiver_memory_ab.py" \
  --source "$RUN/source" \
  --trial "$RUN/trial" \
  --out "$LAB/rtx-v6/receiver-memory-ab-rail-run1" \
  --repeats 3
```

The output reports median process high-water RSS and receiver-only wall time from isolated processes, exact source-file restoration, and corrupted-object rejection. The output JSON is private. The original native oracle already established byte-exact source NPZ to target-cache installation and four-cut behavior. Because this A/B requires each arm to restore the identical NPZ, it tests a receiver memory change without retraining or changing KV semantics.

Do not interpret these measurements as end-to-end transport latency, GPU cache memory, or cross-model mapper quality. Three runs are a smoke comparison, not a stable latency estimate; repeat on larger KV payloads and a quiet machine before claiming a performance improvement.
