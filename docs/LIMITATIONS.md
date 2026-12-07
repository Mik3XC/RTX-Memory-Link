# Limitations

**Cross-model semantic fidelity remains experimental.** V6 transferred real Qwen3 0.6B KV tensors to Qwen3 1.7B and generated from the mapped cache, but its held-out audit failed factual recall. Mean translated KL was 2.5670 versus scrambled-cache 2.5658; the mapper was unaccepted. A byte-perfect v9 transport cannot repair that mapping result.

The v9 native XMT4 tests ran on localhost, using previously captured files without loaded model weights. They do not certify remote throughput, peer authentication, network security or production deployment. XMT4's ephemeral ECDH does not itself authenticate a remote peer. Content hashes can reveal equality of private data across trust domains; this prototype assumes one local trust domain.

The identical-repeat result used a local cache and skipped XMT4. It does not establish distributed zero-byte transfer or zero wire/control overhead. Measured payload reuse omits control metadata, BLOB framing and network traffic. Internal XMT4 handshake, SPF3 and RS timings, and actual wire bytes were not separately measured.

The v7 Poly8 index increased metadata without improved reuse. V8 Python CDC improved shifted-boundary reuse but took roughly 15 seconds per 13.86 MB workload. V9 compiled scanning improved that cost, yet has not established a universal cold-latency advantage over v7 fixed-block SHA-only. Timings depend on host, cache state and workload.
