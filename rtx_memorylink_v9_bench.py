#!/usr/bin/env python3
"""RTX MemoryLink v9 — compiled GF(256) CDC + cached manifests + XMT4 BLOB.

Research storage/transport benchmark, NOT a validated cross-model KV handoff.
Reuses the original Redtail/redtail.py via subprocess; it does not implement or
modify XMT4, HUNTSPF3, XBL1, or Reed–Solomon 4+2. No polynomial canonizer.

The compiled GF64 scan is required to match v8's pure-Python boundaries: eight
GF(256) evaluations at field points [1..8], 8-byte rolling window, early 16-bit
and late 14-bit raw low-bit masks, rolling state NOT reset at chunk boundaries.

Compiled GearCDC is a documented deterministic FastCDC-style *control*, not an
identical implementation of any published FastCDC reference implementation.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager

WINDOW = 8
MIN_CHUNK = 16 * 1024
TARGET_CHUNK = 32 * 1024
MAX_CHUNK = 64 * 1024
MODULUS = 0x11d
POINTS = tuple(range(1, 9))  # EXACT v8 points, NOT alpha^(lane+1)
EARLY = (1 << 16) - 1
LATE = (1 << 14) - 1
GEAR_SEED = 0xD6E8FEB86659FD93
FORMAT = 'rtx-v9-storage-transport-v1'

# This C program is compiled locally from reviewed source; the original Redtail
# transport implementation is still separate, unchanged and invoked as a tool.
C_SOURCE = r'''
#include <stdint.h>
#include <stddef.h>

#define W 8
static uint8_t mul_point[8][256];
static uint8_t mul_outgoing[8][256];
static uint64_t gear[256];
static int ready = 0;

static uint8_t gf_mul(uint8_t a, uint8_t b) {
    uint8_t out = 0;
    for (; b; b >>= 1) {
        if (b & 1) out ^= a;
        uint8_t hi = a & 0x80;
        a = (uint8_t)(a << 1);
        if (hi) a ^= 0x1d; /* irreducible 0x11d */
    }
    return out;
}
static uint8_t gf_pow(uint8_t a, unsigned int n) {
    uint8_t out = 1;
    for (; n; n >>= 1) {
        if (n & 1) out = gf_mul(out, a);
        a = gf_mul(a, a);
    }
    return out;
}
static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
static void prepare(void) {
    if (ready) return;
    for (int lane = 0; lane < 8; lane++) {
        uint8_t x = (uint8_t)(lane + 1); /* v8 uses 1..8 */
        uint8_t x_to_w = gf_pow(x, W);
        for (int b = 0; b < 256; b++) {
            mul_point[lane][b] = gf_mul(x, (uint8_t)b);
            mul_outgoing[lane][b] = gf_mul(x_to_w, (uint8_t)b);
        }
    }
    uint64_t seed = UINT64_C(0xD6E8FEB86659FD93);
    for (int b = 0; b < 256; b++) gear[b] = splitmix64(&seed);
    ready = 1;
}

/* Return number of chunk lengths, -1 on insufficient output capacity,
   -2 on invalid arguments. The rolling GF64 state never resets at cuts. */
int rtx_gf64_lengths(const uint8_t *data, size_t n,
                     size_t min_n, size_t target_n, size_t max_n,
                     size_t *lengths, size_t capacity) {
    if (!data || !lengths || min_n < W || min_n >= target_n || target_n >= max_n) return -2;
    prepare();
    uint8_t state[8] = {0};
    size_t chunk_start = 0, count = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t incoming = data[i];
        if (i < W) {
            for (int lane = 0; lane < 8; lane++)
                state[lane] = mul_point[lane][state[lane]] ^ incoming;
        } else {
            uint8_t outgoing = data[i-W];
            for (int lane = 0; lane < 8; lane++)
                state[lane] = mul_point[lane][state[lane]] ^
                              mul_outgoing[lane][outgoing] ^ incoming;
        }
        size_t len = (i + 1) - chunk_start;
        if (len < min_n) continue;
        uint64_t signal = 0;
        for (int lane = 0; lane < 8; lane++) signal = (signal << 8) | state[lane];
        uint64_t mask = (len < target_n) ? UINT64_C(65535) : UINT64_C(16383);
        if (len >= max_n || (signal & mask) == 0) {
            if (count >= capacity) return -1;
            lengths[count++] = len;
            chunk_start = i+1;
        }
    }
    if (chunk_start < n) {
        if (count >= capacity) return -1;
        lengths[count++] = n-chunk_start;
    }
    if (count > INT32_MAX) return -1;
    return (int)count;
}

/* Deterministic GearCDC with FastCDC-style two-mask normalization. The table
   is SplitMix64(seed=0xD6E8FEB86659FD93); NOT the published reference table. */
int rtx_gear_lengths(const uint8_t *data, size_t n,
                     size_t min_n, size_t target_n, size_t max_n,
                     size_t *lengths, size_t capacity) {
    if (!data || !lengths || min_n < W || min_n >= target_n || target_n >= max_n) return -2;
    prepare();
    size_t start = 0, count = 0;
    while (start < n) {
        size_t max_end = n - start < max_n ? n : start + max_n;
        uint64_t h = 0;
        size_t end = max_end;
        for (size_t i = start; i < max_end; i++) {
            h = (h << 1) + gear[data[i]];
            size_t len = i + 1 - start;
            if (len < min_n) continue;
            uint64_t mask = (len < target_n) ? UINT64_C(65535) : UINT64_C(16383);
            if ((h & mask) == 0) { end = i + 1; break; }
        }
        if (count >= capacity) return -1;
        lengths[count++] = end-start;
        start = end;
    }
    if (count > INT32_MAX) return -1;
    return (int)count;
}
'''


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('wb') as fd:
            fd.write(canonical_json(data) + b'\n')
            fd.flush()
            os.fsync(fd.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class StageTimer:
    def __init__(self):
        self.ms = defaultdict(float)
    @contextmanager
    def timing(self, name):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] += (time.perf_counter() - started) * 1000.0
    def data(self):
        return {k: round(v, 3) for k,v in sorted(self.ms.items())}


def rss_high_water() -> int:
    try:
        val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(val if sys.platform == 'darwin' else val * 1024)
    except (AttributeError, OSError):
        return 0


# Python v8 reference, copied faithfully as independent correctness oracle.
def gf_mul(a: int, b: int) -> int:
    out = 0
    while b:
        if b & 1: out ^= a
        a = ((a << 1) & 255) ^ (0x1d if a & 128 else 0)
        b >>= 1
    return out
GF_TABLE = tuple(bytes(gf_mul(a,b) for b in range(256)) for a in range(256))

def gf_power(x: int, n: int) -> int:
    acc = 1
    for _ in range(n): acc = GF_TABLE[x][acc]
    return acc

class RollingGF64:
    """Exact reference: eight field points [1,2,3,4,5,6,7,8]."""
    OUT = tuple(bytes(GF_TABLE[gf_power(x, WINDOW-1)][b] for b in range(256)) for x in POINTS)
    TIMES = tuple(GF_TABLE[x] for x in POINTS)
    def __init__(self):
        self.ring = bytearray(WINDOW)
        self.cursor = self.filled = 0
        self.state = [0] * 8
    def push(self, byte: int) -> int:
        old = self.ring[self.cursor]
        self.ring[self.cursor] = byte
        self.cursor = (self.cursor + 1) % WINDOW
        if self.filled < WINDOW:
            self.filled += 1
            for j in range(8): self.state[j] = self.TIMES[j][self.state[j]] ^ byte
        else:
            for j in range(8): self.state[j] = self.TIMES[j][self.state[j] ^ self.OUT[j][old]] ^ byte
        value = 0
        for v in self.state: value = (value << 8) | v
        return value

def v8_python_lengths(data: bytes):
    roller = RollingGF64()
    sizes = []
    start = 0
    for i,b in enumerate(data):
        signal = roller.push(b)
        length = (i+1)-start
        if length >= MAX_CHUNK or (length >= MIN_CHUNK and
                (signal & (EARLY if length < TARGET_CHUNK else LATE)) == 0):
            sizes.append(length)
            start = i+1
    if start < len(data): sizes.append(len(data)-start)
    return sizes


class NativeChunkers:
    def __init__(self, compiler='cc', cache_root=None):
        self.compiler = compiler
        self.cache_root = Path(cache_root or (Path.home()/'.cache'/'rtx_memorylink'/'v9'/'native'))
        self.lib = None
        self.compile_ms = 0.
        self.source_id = sha(C_SOURCE.encode())
        self.library_path = None
    def ensure(self):
        if self.lib is not None: return self.lib
        ext = '.dylib' if sys.platform == 'darwin' else '.so'
        arch = os.uname().machine if hasattr(os, 'uname') else 'unknown'
        key = self.source_id[:20] + '-' + sys.platform + '-' + arch
        self.cache_root.mkdir(parents=True, exist_ok=True)
        libpath = self.cache_root / ('rtx_' + key + ext)
        if not libpath.is_file():
            code = self.cache_root / ('rtx_' + key + '.c')
            code.write_text(C_SOURCE)
            tempout = self.cache_root / (libpath.name + '.' + uuid.uuid4().hex + '.tmp')
            t = time.perf_counter()
            cmd = [self.compiler, '-O3', '-fPIC', ('-dynamiclib' if sys.platform == 'darwin' else '-shared'), '-o', str(tempout), str(code)]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if proc.returncode:
                    raise RuntimeError('C compilation failed: '+proc.stderr[-3000:])
                os.replace(tempout, libpath)
            finally:
                tempout.unlink(missing_ok=True)
            self.compile_ms = (time.perf_counter()-t)*1000
        self.library_path = libpath
        self.lib = ctypes.CDLL(str(libpath))
        for name in ('rtx_gf64_lengths','rtx_gear_lengths'):
            fn = getattr(self.lib, name)
            fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                           ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                           ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
            fn.restype = ctypes.c_int
        return self.lib
    def lengths(self, payload: bytes, algo: str):
        if not payload: return []
        library = self.ensure()
        fn = library.rtx_gf64_lengths if algo == 'cdc-c' else library.rtx_gear_lengths
        outmax = len(payload)//MIN_CHUNK + 4
        out = (ctypes.c_size_t*outmax)()
        # Buffer copy stays <32 MiB due to the CLI input cap. It is included in
        # the measured scan time; C output is just chunk lengths.
        src = (ctypes.c_uint8*len(payload)).from_buffer_copy(payload)
        nc = fn(src,len(payload),MIN_CHUNK,TARGET_CHUNK,MAX_CHUNK,out,outmax)
        if nc < 0: raise RuntimeError(f'compiled chunker returned error {nc}')
        lengths = list(out[:nc])
        if sum(lengths) != len(payload) or any(n <= 0 or n > MAX_CHUNK for n in lengths):
            raise RuntimeError('compiled chunk boundaries do not reconstruct input')
        return lengths


def params_for(algo: str) -> dict:
    if algo not in ('fixed','cdc-py','cdc-c','gear-c'):
        raise ValueError(f'unknown algorithm {algo!r}')
    return {'version': 2, 'algorithm': algo,
            'window_bytes': WINDOW if algo.startswith('cdc') else 0,
            'evaluation_points': list(POINTS) if algo.startswith('cdc') else [],
            'field_polynomial': hex(MODULUS) if algo.startswith('cdc') else None,
            'min_chunk': MIN_CHUNK, 'target_chunk': TARGET_CHUNK,
            'max_chunk': MAX_CHUNK, 'early_mask': EARLY, 'late_mask': LATE,
            'gear_seed': hex(GEAR_SEED) if algo == 'gear-c' else None,
            'rolling_reference': 'rtx-v8-unchanged' if algo in ('cdc-py','cdc-c') else None}


class ManifestCache:
    """Exact source digest + chunker params; no plaintext stored in this cache.

    Cache receipts prevent accidental/tampered metadata use. A receipt is NOT
    an authenticated signature against an attacker able to rewrite both files.
    Corruption raises; caller must deliberately use --repair-cache to rescan.
    """
    def __init__(self, root: Path, repair=False):
        self.root = root
        self.repair = repair
        root.mkdir(parents=True,exist_ok=True)
    def path(self, original_hash: str, params: dict):
        return self.root / (original_hash+'__'+sha(canonical_json(params))+'.json')
    def load(self, original_hash: str, size: int, params: dict):
        path = self.path(original_hash, params)
        if not path.exists(): return None
        try:
            doc = json.loads(path.read_text('utf-8'))
            chunks = doc['chunks']
            if (doc.get('format') != 'rtx-manifest-cache-v9' or
                doc.get('source_sha256') != original_hash or
                doc.get('source_size') != size or
                doc.get('chunker_params_sha256') != sha(canonical_json(params)) or
                doc.get('manifest_sha256') != sha(canonical_json(chunks)) or
                not isinstance(chunks,list) or len(chunks) > size // MIN_CHUNK + 4 or
                sum(x['size'] for x in chunks) != size):
                raise ValueError('cached manifest header or checksum invalid')
            for x in chunks:
                if (not isinstance(x['size'],int) or not 0 < x['size'] <= MAX_CHUNK or
                    not isinstance(x['sha256'],str) or
                    not re.fullmatch('[a-f0-9]{64}',x['sha256'])):
                    raise ValueError('cached manifest contains invalid chunk')
            return chunks
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            if not self.repair:
                raise RuntimeError(f'Manifest cache corrupted: {path}: {e}. '
                                   'Use --repair-cache to explicitly discard and rescan.') from e
            path.unlink(missing_ok=True)
            return None
    def save(self, original_hash: str, size: int, params: dict, chunks: list[dict]):
        doc = {'format':'rtx-manifest-cache-v9', 'source_sha256':original_hash,
               'source_size':size, 'chunker_params_sha256':sha(canonical_json(params)),
               'manifest_sha256':sha(canonical_json(chunks)), 'chunks':chunks}
        atomic_json(self.path(original_hash,params),doc)


class ExactStore:
    """Byte-exact content-addressed store. SHA and actual bytes authorize reuse."""
    def __init__(self, root: Path):
        self.root = root
        self.objects = root/'objects'
        self.objects.mkdir(parents=True, exist_ok=True)
        self.index_path = root/'index.json'
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}

    def has_same(self, digest_hex: str, data: bytes) -> bool:
        loc = self.objects/(digest_hex+'.bin')
        if not loc.is_file(): return False
        existing = loc.read_bytes()
        if sha(existing) != digest_hex:
            raise ValueError(f'Corrupted local object: {digest_hex}')
        return existing == data

    def add(self, digest_hex: str, data: bytes):
        if sha(data) != digest_hex: raise ValueError('store admission hash mismatch')
        path = self.objects / (digest_hex+'.bin')
        if path.exists():
            if not self.has_same(digest_hex,data): raise ValueError('object digest collision')
        else:
            tmp = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
            try:
                tmp.write_bytes(data)
                os.replace(tmp,path)
            finally: tmp.unlink(missing_ok=True)
        self.index[digest_hex] = len(data)
    def save(self):
        atomic_json(self.index_path,self.index)
    def bytes_index(self):
        return self.index_path.stat().st_size if self.index_path.is_file() else 0


def inspect_source(path: Path, max_bytes: int) -> list[Path]:
    if not path.is_dir(): raise FileNotFoundError(path)
    files = sorted(p for p in path.rglob('*') if p.is_file() and not p.is_symlink()
                   and (p.suffix == '.npz' or p == path/'manifest.json'))
    if not files or not any(p.suffix == '.npz' for p in files):
        raise ValueError('source must contain captured *.npz blobs and optionally manifest.json')
    total = sum(p.stat().st_size for p in files)
    if total > max_bytes: raise ValueError(f'{total} source bytes exceed --max-mib budget')
    return files


def synthetic_source(root: Path, mib: int, entropy: str):
    folder = root/'source'
    (folder/'blobs').mkdir(parents=True)
    if entropy == 'random':
        data = random.Random(20261207).randbytes(mib*(1 << 20))
    elif entropy == 'low':
        data = (b'\0'*1024+b'RTX-REPEATED-CONTENT'*16) * ((mib*(1<<20)) // (1024+20*16) + 2)
        data = data[:mib*(1<<20)]
    else:
        raise ValueError('unsupported synthetic entropy')
    (folder/'blobs'/'mock.npz').write_bytes(data)
    (folder/'manifest.json').write_text(json.dumps({'warning':'Synthetic opaque bytes, NOT a valid NPZ or LLM cache'})+'\n')
    return folder


def make_variants(source: Path, temp: Path, max_bytes: int, perturb: bool):
    files = inspect_source(source, max_bytes)
    result = [('cold',source),('repeat',source)]
    if not perturb: return result
    target = next(p for p in files if p.suffix == '.npz')
    raw = target.read_bytes()
    if len(raw) < 16: raise ValueError('NPZ fixture too small for edits')
    at = min(1024,len(raw)//4)
    for name in ('flip-one-bit','insert-eight-bytes','delete-eight-bytes','multiple-insertions'):
        dest = temp/name
        for item in files:
            new = dest/item.relative_to(source)
            new.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(item,new)
        changed = dest/target.relative_to(source)
        if name == 'flip-one-bit':
            b = bytearray(raw);b[at] ^= 1;new = bytes(b)
        elif name == 'insert-eight-bytes':
            new = raw[:at]+b'RTXSHIFT'+raw[at:]
        elif name == 'delete-eight-bytes':
            new = raw[:at]+raw[at+8:]
        else:
            new = raw[:at]+b'RTXSHIFT'+raw[at:len(raw)//2]+b'8B-EDIT!'+raw[len(raw)//2:]
        changed.write_bytes(new)
        result.append((name,dest))
    return result


def lengths_for(payload: bytes, algo: str, native: NativeChunkers):
    if algo == 'fixed':
        return [min(MAX_CHUNK,len(payload)-i) for i in range(0,len(payload),MAX_CHUNK)]
    if algo == 'cdc-py':
        return v8_python_lengths(payload)
    return native.lengths(payload,algo)


def file_chunk_records(path: Path, algo: str, cache: ManifestCache,
                       native: NativeChunkers, stages: StageTimer):
    params = params_for(algo)
    with stages.timing('source_sha256_ms'):
        fh = file_sha(path)
    size = path.stat().st_size
    with stages.timing('manifest_cache_lookup_ms'):
        chunks = cache.load(fh,size,params)
    hit = chunks is not None
    # The full file is not duplicated across objects; size cap is 32 MiB.
    with stages.timing('source_read_ms'):
        raw = path.read_bytes()
    if len(raw) != size or sha(raw) != fh:
        raise RuntimeError('source changed between initial digest and data read')
    if not hit:
        with stages.timing('rolling_scan_ms'):
            lengths = lengths_for(raw,algo,native)
        chunks = []
        i = 0
        with stages.timing('chunk_sha256_ms'):
            for n in lengths:
                block = raw[i:i+n]
                chunks.append({'size':n,'sha256':sha(block)})
                i += n
        if i != size: raise ValueError('chunk lengths did not span source')
        with stages.timing('manifest_cache_write_ms'):
            cache.save(fh,size,params,chunks)
    else:
        # Check SHA of every listed chunk even on a cached-manifest hit.
        i = 0
        with stages.timing('chunk_sha256_ms'):
            for row in chunks:
                n = row['size']
                if sha(raw[i:i+n]) != row['sha256']:
                    raise ValueError('cached chunk hash differs from authoritative source')
                i += n
        if i != size: raise ValueError('cached chunk lengths do not cover full source')
    return chunks, raw, fh, hit


def build_manifest(source: Path, files: list[Path], algo: str,
                   cache: ManifestCache, store: ExactStore, native: NativeChunkers,
                   stage: Path, stages: StageTimer):
    stage.mkdir(parents=True,exist_ok=True)
    blobs = stage/'objects'
    blobs.mkdir(exist_ok=True)
    entries = []
    misses = {}
    reused = 0
    hits = 0
    chunks_n = 0
    sized = []
    verify_count = 0
    for source_file in files:
        chunks, raw, fhash, hit = file_chunk_records(source_file,algo,cache,native,stages)
        hits += int(hit)
        records = []
        pos = 0
        for chunk in chunks:
            n = chunk['size'];h = chunk['sha256'];block = raw[pos:pos+n]
            with stages.timing('existing_exact_comparison_ms'):
                exists = store.has_same(h,block)
            if exists or h in misses:
                if not exists and misses[h] != block:
                    raise ValueError('SHA collision between different source chunks')
                reused += n
            else:
                misses[h] = block
                with stages.timing('object_staging_ms'):
                    (blobs/(h+'.bin')).write_bytes(block)
            records.append({'offset':pos,'size':n,'sha256':h})
            pos += n;chunks_n += 1;sized.append(n);verify_count += 1
        if pos != len(raw): raise ValueError('manifest chunks do not account for file size')
        entries.append({'name':source_file.relative_to(source).as_posix(),
                        'size':len(raw),'sha256':fhash,'chunks':records})
    with stages.timing('manifest_build_ms'):
        manifest = {'format':FORMAT,'algo':algo,'params':params_for(algo),
                    'canonicalizer':False,'integrity':'SHA-256 and byte comparison',
                    'source_files':entries}
        path = stage/'bundle-manifest.json'
        path.write_bytes(canonical_json(manifest)+b'\n')
    return manifest, path, [blobs/(h+'.bin') for h in misses], {
        'raw_bytes':sum(f.stat().st_size for f in files),'new_bytes':sum(len(x) for x in misses.values()),
        'reused_reference_bytes':reused,'chunk_count':chunks_n,
        'median_chunk_bytes':statistics.median(sized) if sized else 0,
        'mean_chunk_bytes':round(statistics.mean(sized),1) if sized else 0,
        'max_chunk_bytes':max(sized,default=0),
        'cached_file_manifests':hits, 'file_count':len(files),
        'manifest_bytes':path.stat().st_size,'unique_new_chunks':len(misses),
        'source_chunk_hashes_checked':verify_count}


def run_command(cmd: list[str], timeout=240):
    start = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout, check=False)
    elapsed = (time.perf_counter()-start)*1000
    if proc.returncode:
        raise RuntimeError(f'Command failed ({proc.returncode}): {cmd!r}\n{proc.stdout[-5500:]}')
    return proc.stdout,elapsed


def reconstruct_exact(manifest: dict, receiver: ExactStore, output: Path, stages: StageTimer):
    output.mkdir(parents=True,exist_ok=True)
    whole = 0
    with stages.timing('receiver_reconstruct_ms'):
        for file_rec in manifest['source_files']:
            name = file_rec['name']
            if name.startswith('/') or '..' in Path(name).parts:
                raise ValueError('unsafe received manifest filename')
            dest = output/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('wb') as f:
                for entry in file_rec['chunks']:
                    source_obj = receiver.objects/(entry['sha256']+'.bin')
                    b = source_obj.read_bytes()
                    if len(b) != entry['size'] or sha(b) != entry['sha256']:
                        raise ValueError('reconstructed chunk hash mismatch')
                    f.write(b)
                    whole += len(b)
            if dest.stat().st_size != file_rec['size'] or file_sha(dest) != file_rec['sha256']:
                raise ValueError('restored file hash mismatch')
    return whole


def run_trial(src: Path, redtail: Path, trial: Path, algo: str, mode: str,
              kind: str, receiver: ExactStore, cache: ManifestCache,
              native: NativeChunkers, *, skip_xmt: bool, keep_artifacts: bool,
              max_bytes: int):
    trial.mkdir(parents=True,exist_ok=True)
    files = inspect_source(src,max_bytes)
    stamps = StageTimer()
    began = time.perf_counter()
    manifest, manifest_path, missing, info = build_manifest(
        src,files,algo,cache,receiver,native,trial/'sender',stamps)
    source_payload = info['new_bytes']
    transport_stdout = ''
    xbl1_size = 0
    xbl1_framing = 0
    restored_from = None
    native_used = False
    if missing and not skip_xmt:
        drop = trial/'drop'
        cmd = [sys.executable,str(redtail),'send',str(manifest_path),
               *[str(p) for p in missing],'--drop',str(drop),'--blob',
               '--mode','record','--cipher','aes256gcm','--streams','1']
        if mode in ('rs42','full'):
            cmd += ['--RS42','--drop-shards','2','3']
        if mode == 'full': cmd.append('--HUNTSPF3')
        with stamps.timing('xmt4_send_process_wall_ms'):
            transport_stdout,send_ms = run_command(cmd)
        match = sorted(drop.glob('*.xbl1'))
        if len(match) != 1: raise ValueError('expected precisely one XBL1 after native transport')
        blob = match[0]
        xbl1_size = blob.stat().st_size
        files_sent = [manifest_path] + missing
        xbl1_framing = 8 + sum(10 + len(p.name.encode('utf8')) for p in files_sent)
        if xbl1_size != sum(p.stat().st_size for p in files_sent) + xbl1_framing:
            raise ValueError('XBL1 container size differs from expected full record lengths')
        extracted = trial/'extracted'
        with stamps.timing('xmt4_unpack_process_wall_ms'):
            run_command([sys.executable,str(redtail),'unpack-blob',str(blob),'--out',str(extracted)])
        restored_from = extracted
        native_used = True
        if not keep_artifacts: blob.unlink()
    elif missing:
        restored_from = manifest_path.parent/'objects'
    # No missing chunks: neither dummy XMT4 success nor a remote zero-wire claim.
    with stamps.timing('receiver_import_verify_ms'):
        if native_used:
            if (restored_from / manifest_path.name).read_bytes() != manifest_path.read_bytes():
                raise ValueError('XMT4 BLOB reconstructed a nonidentical control manifest')
        staged = []
        for p in missing:
            candidate = restored_from/p.name
            data = candidate.read_bytes()
            if sha(data) != p.stem or len(data) != p.stat().st_size:
                raise ValueError('received object failed SHA-256 or size validation')
            if data != p.read_bytes():
                raise ValueError('received object failed exact byte comparison')
            staged.append((p.stem,data))
        # All BLOB files validated before any object becomes eligible for reuse.
        for h,data in staged: receiver.add(h,data)
        receiver.save()
    restored_root = trial/'restored'
    count = reconstruct_exact(manifest,receiver,restored_root,stamps)
    with stamps.timing('final_source_byte_compare_ms'):
        for original in files:
            reb = restored_root / original.relative_to(src)
            if reb.read_bytes() != original.read_bytes():
                raise ValueError('final byte-by-byte file comparison failed')
    total_ms = (time.perf_counter()-began)*1000
    timing = stamps.data()
    timing['total_end_to_end_ms'] = round(total_ms,3)
    # The Redtail CLI does not expose per-stage internal timings, so these
    # must remain explicitly unavailable instead of inventing numbers.
    for unknown in ('xmt4_handshake_ms','xmt4_payload_only_ms','rs42_encode_ms',
                    'rs42_decode_ms','huntspf3_only_ms','xbl1_pack_only_ms'):
        timing[unknown] = None
    ratio_saved = 100 * (1-source_payload/max(info['raw_bytes'],1))
    out = {'format':FORMAT,'algorithm':algo,'mode':mode,'variant':kind,
           'xmt4_native':native_used,'xmt4_skipped':not native_used,
           'no_canonizer':True,'source_bytes':info['raw_bytes'],
           'new_payload_bytes':source_payload,'payload_saved_percent':round(ratio_saved,4),
           'dedup_effective_ratio':round(info['raw_bytes']/max(source_payload,1),4)
                  if source_payload else None,
           'chunks_total':info['chunk_count'],'unique_chunks_sent':info['unique_new_chunks'],
           'chunk_size_mean':info['mean_chunk_bytes'],'chunk_size_median':info['median_chunk_bytes'],
           'chunk_size_max':info['max_chunk_bytes'],
           'cached_file_manifests':info['cached_file_manifests'],
           'file_count':info['file_count'],'control_manifest_bytes':info['manifest_bytes'],
           'index_json_bytes':receiver.bytes_index(),
           'xbl1_container_bytes':xbl1_size,'xbl1_framing_bytes':xbl1_framing,
           'sender_metadata_bytes':info['manifest_bytes']+xbl1_framing,
           'sender_metadata_pct':round(100*(info['manifest_bytes']+xbl1_framing)/max(info['raw_bytes'],1),4),
           'source_block_hashes_checked':info['source_chunk_hashes_checked'],
           'restored_bytes':count,'byte_exact_restore':True,
           'peak_process_rss_bytes':rss_high_water(),
           'derived_arm_traffic_factor':3 if mode=='full' else 1,
           'wire_bytes_measured':False,
           'redtail_output_tail':transport_stdout[-700:],
           'timings_ms':timing}
    (trial/'trial-metrics.json').write_bytes(canonical_json(out)+b'\n')
    if not keep_artifacts:
        for path in (trial/'sender',trial/'drop',trial/'extracted',restored_root):
            if path.is_dir(): shutil.rmtree(path)
    return out


def percentile95(xs):
    if not xs: return 0
    xs=sorted(xs)
    return xs[math.ceil(0.95*len(xs))-1]


def report(rows: list[dict], out: Path, native: NativeChunkers, *, skip_xmt: bool, source_label: str):
    settings = {'algorithm_parameters':{a:params_for(a) for a in sorted(set(r['algorithm'] for r in rows))},
                'source':source_label,'native_redtail':not skip_xmt,
                'test_mode':'loopback' if not skip_xmt else 'offline-no-xmt4',
                'compiled_c_sha256':native.source_id,'compiled_c_build_ms':round(native.compile_ms,3),
                'compiled_c_path':str(native.library_path) if native.library_path else None,
                'notes':['No Qwen models loaded; altered NPZ bytes are not valid inference states',
                         'Original Redtail XMT4 script is called unchanged via subprocess',
                         'XMT4 process timing cannot be split into session/SPF/RS internals without native instrumentation',
                         '0 new bytes means no XMT4 payload; metadata lookup and file verification still have costs',
                         'No remote-link wire byte measurement; SPF3+RS42 traffic factor is a model',
                         'Per-stage Python memory high-water excludes subprocesses']}
    summary = []
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r['mode'],r['algorithm'],r['variant'])].append(r)
    md = ['# RTX MemoryLink v9 — compiled CDC and manifest cache', '',
          '> Measured transport/storage results only. **Cross-model inference fidelity: NOT TESTED IN V9.**','',
          '## Protocol and constraints','',
          '- Original XMT4 XBL1 BLOB; full mode = HUNTSPF3 + RS4+2 with shards 2 and 3 omitted. Loopback only.',
          '- GF64 compiled mode duplicates v8 evaluation points 1..8 and raw 16/14-bit mask boundary rules.',
          '- Chunk target 32 KiB, min 16 KiB, max 64 KiB, GF(256) modulus 0x11d, window 8 bytes.',
          '- SHA-256 plus exact byte comparisons authorize reuse. No canonizer, quantization or lossy transformation.',
          '- `gear-c` is FastCDC-*style* with documented SplitMix64 gear seed; not reference-bitwise FastCDC.',
          '- Source SHA lookup avoids recomputing unchanged chunk boundaries; cached chunks are still SHA-verified.',
          '- No Qwen weights loaded. Altered NPZ files are opaque byte fixtures, not injectable tensors.', '',
          '## Results','',
          '| Mode | Algorithm | Workload | N | New bytes | Saved payload | Cache-hit files | Median total ms | p95 ms | Min–max ms | Exact |',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for (mode,algo,variant),data in sorted(grouped.items()):
        totals=[row['timings_ms']['total_end_to_end_ms'] for row in data]
        typical=statistics.median(totals)
        first=data[0]
        summary.append({'mode':mode,'algorithm':algo,'workload':variant,
                        'rounds':len(data),'median_total_ms':round(typical,3),
                        'p95_total_ms':round(percentile95(totals),3),
                        'min_total_ms':min(totals),'max_total_ms':max(totals),
                        'payload_saved_percent':first['payload_saved_percent'],
                        'byte_exact_restore':all(row['byte_exact_restore'] for row in data)})
        md.append(f"| {mode} | {algo} | {variant} | {len(data)} | {first['new_payload_bytes']:,} | "
                  f"{first['payload_saved_percent']:.2f}% | {first['cached_file_manifests']}/{first['file_count']} | "
                  f"{typical:.1f} | {percentile95(totals):.1f} | {min(totals):.1f}–{max(totals):.1f} | "
                  f"{'YES' if all(x['byte_exact_restore'] for x in data) else 'NO'} |")
    md += ['', '## Stage-level medians (milliseconds)','',
           '| Mode | Algorithm | Workload | Source SHA | Cache lookup | Scan | Chunk SHA | XMT4 process | XBL1 unpack | Store verify | Restore | Final bytes |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fields = ['source_sha256_ms','manifest_cache_lookup_ms','rolling_scan_ms','chunk_sha256_ms',
              'xmt4_send_process_wall_ms','xmt4_unpack_process_wall_ms',
              'receiver_import_verify_ms','receiver_reconstruct_ms','final_source_byte_compare_ms']
    for (mode,algo,variant),data in sorted(grouped.items()):
        values=[statistics.median([r['timings_ms'].get(k,0) or 0 for r in data]) for k in fields]
        md.append(f'| {mode} | {algo} | {variant} | '+' | '.join(f'{x:.1f}' for x in values)+' |')
    md += ['', '## Known measurement limits','',
           '- `xmt4_send_process_wall_ms` includes XMT4 startup, XBL1 packaging, handshake, SPF3, RS42, loopback send and receive; the internal subcomponents are **not available** through the unchanged CLI.',
           '- Compilation time is recorded separately and intentionally excluded from request timing (steady-state).',
           '- Per-stage timers include necessary data copies and filesystem operations; their sum may not equal total due to uninstrumented Python work.',
           '- Each synthetic edit affects one NPZ file; other NPZ files remain identical and contribute reuse.',
           '- Empty-payload repeat skips XMT4, which is a *local* manifest lookup path, not an actual remote zero-byte wire measurement.',
           '- Model compatibility and transfer-mapper fidelity require a separate live Qwen evaluation. v6 mapper remains unapproved.',
           '- The cache checksum detects accidental corruption but does not authenticate an attacker who replaces both metadata and receipt. Use trusted local storage.',
           '- This is not evidence of secure remote peer identity: XMT4 ephemeral ECDH does not authenticate a remote party.', '']
    record={'format':FORMAT,'configuration':settings,'all_byte_exact':all(r['byte_exact_restore'] for r in rows),
            'observations':rows,'aggregates':summary}
    (out/'metrics-v9.json').write_bytes(canonical_json(record)+b'\n')
    (out/'RESULTS-v9.md').write_text('\n'.join(md),encoding='utf-8')


def selftest():
    native = NativeChunkers()
    native.ensure()
    cases = {
        'empty':b'', 'one':b'Z', 'seven':b'abcdefg', 'eight':b'12345678',
        'nine':b'123456789', 'zero-64k':bytes(65536),
        'ff-130k':bytes([255])*130000,
        'alternating':(b'\xaa\x55'*85000),
        'period-17':b'abcdefghijklmnopq'*10000,
        'random-65535':random.Random(65535).randbytes(65535),
        'random-65536':random.Random(65536).randbytes(65536),
        'random-65537':random.Random(65537).randbytes(65537),
        'random-1m':random.Random(178).randbytes(1 << 20),
    }
    for name,data in cases.items():
        py = v8_python_lengths(data)
        cc = native.lengths(data,'cdc-c')
        assert cc == py, f'v8 / compiled-C chunk divergence: {name}: {py[:8]} vs {cc[:8]}'
        for algo in ('fixed','cdc-c','gear-c'):
            lengths=lengths_for(data,algo,native)
            assert sum(lengths)==len(data),f'bad reconstruction length {name}/{algo}'
            assert all(0 < n <= MAX_CHUNK for n in lengths)
    base = cases['random-1m']
    for name,mutated in {
        'bit-flip':base[:1024]+bytes([base[1024]^1])+base[1025:],
        'insert':base[:1024]+b'RTXSHIFT'+base[1024:],
        'delete':base[:1024]+base[1032:],
        'two-inserts':base[:1024]+b'RTXSHIFT'+base[1024:100000]+b'8B-EDIT!'+base[100000:]
    }.items():
        assert native.lengths(mutated,'cdc-c') == v8_python_lengths(mutated),name
    with tempfile.TemporaryDirectory(prefix='rtx-v9-unit-') as td:
        root=Path(td)
        cache=ManifestCache(root/'cache')
        d=b'deterministic byte fixture'*1000
        digest=sha(d)
        par=params_for('cdc-c')
        lengths=native.lengths(d,'cdc-c')
        chunks=[]; p=0
        for n in lengths:
            chunks.append({'size':n,'sha256':sha(d[p:p+n])});p+=n
        cache.save(digest,len(d),par,chunks)
        assert cache.load(digest,len(d),par)==chunks
        different=dict(par);different['target_chunk']=12345
        assert cache.load(digest,len(d),different) is None,'parameter change did not miss'
        cache_path=cache.path(digest,par)
        doc=json.loads(cache_path.read_text());doc['manifest_sha256']='0'*64
        atomic_json(cache_path,doc)
        try: cache.load(digest,len(d),par)
        except RuntimeError: pass
        else: raise AssertionError('corrupt manifest was silently accepted')
        repaired=ManifestCache(root/'cache',repair=True)
        assert repaired.load(digest,len(d),par) is None
        repaired.save(digest,len(d),par,chunks)
        assert repaired.load(digest,len(d),par)==chunks
        # Same-key concurrent writers create separate temp files and publish
        # complete JSON atomically; no partial receipt may be observed.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: repaired.save(digest,len(d),par,chunks), range(8)))
        assert repaired.load(digest,len(d),par)==chunks
        st=ExactStore(root/'cas');st.add(digest,d);st.save()
        assert st.has_same(digest,d)
        (st.objects/(digest+'.bin')).write_bytes(d+b'1')
        try: st.has_same(digest,d)
        except ValueError: pass
        else: raise AssertionError('corrupt stored object accepted')
        test_src=synthetic_source(root/'fixture',1,'random')
        test_vars=make_variants(test_src,root/'variants',2 << 20,True)
        base_store=ExactStore(root/'control')
        trial_cache=ManifestCache(root/'manifests')
        first=run_trial(test_vars[0][1],root/'no-redtail.py',root/'cold',
                        'cdc-c','full','cold',base_store,trial_cache,native,
                        skip_xmt=True,keep_artifacts=False,max_bytes=2 << 20)
        assert first['byte_exact_restore'] and first['new_payload_bytes'] > 0
        repeat=run_trial(test_vars[1][1],root/'no-redtail.py',root/'repeat',
                         'cdc-c','full','repeat',base_store,trial_cache,native,
                         skip_xmt=True,keep_artifacts=False,max_bytes=2 << 20)
        assert repeat['byte_exact_restore'] and repeat['new_payload_bytes']==0
        assert repeat['cached_file_manifests']==repeat['file_count']
        for name,source in test_vars[2:]:
            store_dir=root/('rx-'+name);shutil.copytree(root/'control',store_dir)
            res=run_trial(source,root/'no-redtail.py',root/('trial-'+name),
                          'cdc-c','full',name,ExactStore(store_dir),trial_cache,native,
                          skip_xmt=True,keep_artifacts=False,max_bytes=2 << 20)
            assert res['byte_exact_restore']
    print('V9 SELF-TEST PASS: C matches v8 Python boundaries for all fixtures and edits')
    print('  Manifest cache: repeat hit, parameter invalidation, tamper reject/explicit repair')
    print('  Exact SHA CAS and byte restoration, insertion/deletion and one-bit tamper rejection')
    print('  Compiled GearCDC control: exact restoration and bounded chunks')
    print('  Offline only: ORIGINAL XMT4 BLOB and live models were NOT executed in self-test.')
    print(f'  Compiled native library: {native.library_path}')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('self-test')
    b=sub.add_parser('benchmark')
    src=b.add_mutually_exclusive_group(required=True)
    src.add_argument('--source',type=Path,help='real Qwen live-source directory from v6')
    src.add_argument('--synthetic-mib',type=int,help='create a deterministic synthetic fixture of 1..32 MiB')
    b.add_argument('--synthetic-entropy',choices=['random','low'],default='random')
    b.add_argument('--redtail',type=Path,default=Path('Redtail/redtail.py'))
    b.add_argument('--out',type=Path,default=Path('rtx-v9/benchmark'))
    b.add_argument('--modes',default='full',help='comma separated: plain,rs42,full')
    b.add_argument('--algorithms',default='fixed,cdc-c,gear-c',
                   help='comma separated: fixed,cdc-py,cdc-c,gear-c')
    b.add_argument('--rounds',type=int,default=1)
    b.add_argument('--max-mib',type=int,default=32)
    b.add_argument('--skip-xmt',action='store_true',help='offline only; not a native XMT4 test')
    b.add_argument('--no-perturbations',action='store_true',help='cold and repeat only')
    b.add_argument('--keep-artifacts',action='store_true',help='retain reconstructed payloads (large disk use)')
    b.add_argument('--repair-cache',action='store_true',help='explicitly allow rescan of corrupted cache')
    b.add_argument('--compiler',default='cc')
    b.add_argument('--native-cache-dir',type=Path,help='optional compiled helper location')
    args=parser.parse_args(argv)
    if args.command=='self-test':
        selftest();return
    if args.rounds < 1 or args.rounds > 6:
        parser.error('--rounds must be 1..6')
    if args.max_mib < 1 or args.max_mib > 64:
        parser.error('--max-mib must be 1..64 (32 recommended for 8 GiB)')
    modes=list(dict.fromkeys(args.modes.split(',')))
    algorithms=list(dict.fromkeys(args.algorithms.split(',')))
    if not modes or any(x not in ('plain','rs42','full') for x in modes):
        parser.error('invalid mode')
    if not algorithms or any(x not in ('fixed','cdc-py','cdc-c','gear-c') for x in algorithms):
        parser.error('invalid algorithm')
    if args.synthetic_mib is not None and not 1 <= args.synthetic_mib <= args.max_mib:
        parser.error('--synthetic-mib must be between 1 and --max-mib')
    redtail=args.redtail.resolve()
    if not args.skip_xmt and not redtail.is_file():
        parser.error(f'original Redtail script does not exist: {redtail}')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    native=NativeChunkers(args.compiler,args.native_cache_dir)
    # Compile before timing so the cold first request is not penalized by a
    # one-time C build. Separate compile_ms is recorded in the report.
    if any(x in ('cdc-c','gear-c') for x in algorithms):
        native.ensure()
    print(f'RTX v9: algos={algorithms}, modes={modes}, XMT4={not args.skip_xmt}; '
          f'no canonizer; 8B GF64 / 16-32-64KiB chunks')
    rows=[]
    with tempfile.TemporaryDirectory(prefix='rtx-v9-fixtures-') as temp:
        if args.source:
            source=args.source.resolve()
        else:
            source=synthetic_source(Path(temp)/'synthetic',args.synthetic_mib,args.synthetic_entropy)
            print('Synthetic source is opaque bytes, NOT a valid NPZ or model cache')
        limit=args.max_mib*(1<<20)
        inspect_source(source,limit)
        variants=make_variants(source,Path(temp)/'mutations',limit+32,not args.no_perturbations)
        for rnd in range(args.rounds):
            # Rotating configuration order reduces systematic early/late bias.
            ordered = [(m,a) for m in modes for a in algorithms]
            step=rnd % max(len(ordered),1)
            ordered=ordered[step:]+ordered[:step]
            for mode,algo in ordered:
                work=out/f'round-{rnd+1}'/mode/algo
                base_store_path=work/'base-store'
                store=ExactStore(base_store_path)
                cache=ManifestCache(work/'manifests',args.repair_cache)
                for i,(variant,variant_source) in enumerate(variants):
                    # Every mutation compares to the same clean baseline, not
                    # to previous mutations (avoids inflated dedup savings).
                    if variant == 'cold': active_store=store
                    else:
                        variant_store=work/('isolated-'+variant)
                        shutil.copytree(base_store_path,variant_store)
                        active_store=ExactStore(variant_store)
                    print(f'[{rnd+1}/{args.rounds}] {mode}/{algo}/{variant}',flush=True)
                    row=run_trial(variant_source,redtail,work/'trials'/variant,
                                  algo,mode,variant,active_store,cache,native,
                                  skip_xmt=args.skip_xmt,keep_artifacts=args.keep_artifacts,
                                  max_bytes=limit+32)
                    row['round']=rnd+1
                    rows.append(row)
                    print(f"  new={row['new_payload_bytes']:,} B saved={row['payload_saved_percent']:.2f}% "
                          f"cache_hit_files={row['cached_file_manifests']}/{row['file_count']} "
                          f"exact=PASS elapsed={row['timings_ms']['total_end_to_end_ms']:.1f} ms",flush=True)
                    if variant != 'cold' and not args.keep_artifacts:
                        shutil.rmtree(variant_store,ignore_errors=True)
    report(rows,out,native,skip_xmt=args.skip_xmt,source_label=str(args.source or 'synthetic'))
    print('\nRESULTS:',out/'RESULTS-v9.md','\nJSON:',out/'metrics-v9.json')
    print('Storage/transport only; cross-model inference fidelity NOT TESTED.')


if __name__=='__main__':
    try: main()
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as e:
        print('ERROR:',e,file=sys.stderr)
        sys.exit(1)
