# Architecture

The frozen v9 path treats captured `.npz` files as opaque bytes. It never changes tensor values or interprets model semantics.

1. Compute each source file's SHA-256 and look up a manifest keyed by that digest and all chunker parameters. On a hit, rehash each listed chunk against source bytes. Reject malformed or corrupt metadata; `--repair-cache` is an explicit rescan path.
2. On a miss, the compiled C scanner runs rolling GF(256) with polynomial `0x11d`, an eight-byte window, evaluation points 1–8, and 16/32/64 KiB chunk bounds. Its boundary rules match the v8 Python reference. SHA-256 identifies each chunk.
3. Compare candidate receiver objects byte-for-byte before counting them as reused. Stage only missing objects and a control manifest. The manifest records source and chunk digests, offsets, sizes and disabled canonicalization.
4. Invoke the separate, unchanged `Redtail/redtail.py` CLI. In full mode XMT4 sends one XBL1 BLOB using HUNTSPF3 and RS4+2, with data shards 2 and 3 deliberately omitted for recovery testing.
5. Unpack XBL1, compare the recovered control manifest exactly, verify each imported object against its SHA-256 and staged bytes, reconstruct files by manifest order, then check complete file SHA-256 and source/restored byte equality.

An identical local repeat may have no missing objects. In that case XMT4 is skipped; this is a local cache result, not a remote zero-byte negotiation. No polynomial candidate index, canonizer, compression claim or lossy quantization authorizes reuse.
