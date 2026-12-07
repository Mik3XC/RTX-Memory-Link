# Changelog

## v0.9.0 — transport/storage freeze (2026-12-07)

- Preserved the verified v9 `cdc-c` scanner and original Redtail XMT4 integration. The compiled C scanner reproduces the v8 Python GF(256) boundaries in self-tests.
- Added a SHA-256 keyed, chunker-parameter-aware manifest cache with per-chunk rehashing, corruption rejection and explicit repair.
- Retained SHA-256 plus byte-exact comparison for store admission and restored-file verification. No canonizer or lossy conversion is enabled.
- Measured 54/54 byte-exact results in a three-round, three-mode Mac benchmark using previously captured Qwen KV files. Full-mode insertion/deletion reuse was 99.71%; compiled scanning removed the roughly 15-second v8 Python bottleneck for the tested workload.
- Recorded the v7 Poly8 metadata penalty and the v6 cross-model recall failure. V9 has not proved lower cold latency than v7 fixed-block SHA-only, semantic transfer fidelity, remote zero-byte transfer, or production security.

Earlier v1–v6 observations and their limits remain in [RESULTS.md](RESULTS.md).
