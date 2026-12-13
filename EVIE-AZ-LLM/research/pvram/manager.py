"""Reference byte-object tiering. Single process, ephemeral disk namespace.
No implicit serialization of executable objects. No persistence across restarts.
Logical budgets count stored payload bytes, not allocator or staging overhead.
"""
from __future__ import annotations
import hashlib
import os
import shutil
import tempfile
import threading
import uuid
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Literal

Tier = Literal['gpu', 'ram', 'disk', 'recompute']

class CapacityError(RuntimeError): pass
class IntegrityError(RuntimeError): pass

@dataclass
class Entry:
    key: str
    opaque_id: str
    tier: Tier
    size: int
    stored: int
    digest: str
    accessed: int
    reads: int = 0
    compressed: bool = False
    group: str = ''
    rebuild: Callable[[], bytes] | None = None
    value: object = None

class TieredMemory:
    def __init__(self, root: Path, *, ram_bytes: int, disk_bytes: int,
                 gpu_bytes: int = 0, device: str = 'cuda:0',
                 event_sink: Callable[[dict], None] | None = None):
        budgets = (ram_bytes, disk_bytes, gpu_bytes)
        if any(type(n) is not int or n < 0 for n in budgets):
            raise ValueError('budgets must be nonnegative integers')
        self.budgets = dict(ram=ram_bytes, disk=disk_bytes, gpu=gpu_bytes)
        self.device = device
        if gpu_bytes:
            import torch
            if not torch.cuda.is_available() or torch.device(device).type != 'cuda':
                raise RuntimeError('GPU tier requires available CUDA; set gpu_bytes=0 for CPU')
        root = Path(root); root.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix='pvram-', dir=root))
        self._entries: dict[str, Entry] = {}
        self._used = {t: 0 for t in self.budgets}
        self._peak = dict(self._used)
        self._clock = 0
        self._closed = False
        self._lock = threading.RLock()
        self._sink = event_sink
        self.counts = dict(reads=0, fast_hits=0, disk_reads=0, rebuilds=0,
                           moves=0, audit_failures=0, integrity_failures=0)

    def _check(self):
        if self._closed: raise RuntimeError('memory manager closed')

    def _event(self, event, entry=None, **extra):
        # No object key, digest, payload or source text in telemetry.
        if self._sink:
            msg = {'event': event, **extra}
            if entry is not None:
                msg.update(object_id=entry.opaque_id, tier=entry.tier,
                           logical_bytes=entry.size, stored_bytes=entry.stored)
            try: self._sink(msg)
            except Exception: self.counts['audit_failures'] += 1

    def _tick(self):
        self._clock += 1
        return self._clock

    @staticmethod
    def _hash(data): return hashlib.sha256(data).hexdigest()

    def _fits(self, tier, n, old=None):
        credit = old.stored if old and old.tier == tier else 0
        return self._used[tier] - credit + n <= self.budgets[tier]

    def _stage(self, key, data, tier, old=None, group='', rebuild=None):
        if tier not in (*self.budgets, 'recompute'):
            raise ValueError('unknown tier')
        if type(data) is not bytes: raise TypeError('payload must be immutable bytes')
        if tier == 'recompute' and not callable(rebuild):
            raise ValueError('recompute requires a trusted, registered callable')
        packed = data
        compressed = False
        if tier == 'disk':
            candidate = zlib.compress(data, 1)
            if len(candidate) < len(data): packed, compressed = candidate, True
        stored = 0 if tier == 'recompute' else len(packed)
        if tier != 'recompute' and not self._fits(tier, stored, old):
            raise CapacityError(f'{tier} logical payload budget exceeded')
        value = data
        if tier == 'gpu':
            import torch
            # Reference path stages through host RAM. Not zero-copy.
            value = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(self.device) if data else torch.empty(0, dtype=torch.uint8, device=self.device)
        elif tier == 'disk':
            # Write and sync the new file before publishing its entry.
            value = self.directory / (uuid.uuid4().hex + '.bin')
            try:
                with value.open('xb') as f:
                    f.write(packed); f.flush(); os.fsync(f.fileno())
            except BaseException:
                value.unlink(missing_ok=True); raise
        elif tier == 'recompute': value = None
        return Entry(key, old.opaque_id if old else uuid.uuid4().hex, tier,
                     len(data), stored, self._hash(data), self._tick(),
                     old.reads if old else 0, compressed, group, rebuild, value)

    def _publish(self, entry, old):
        # Delete old disk payload only after the replacement has been staged.
        if old and old.tier == 'disk':
            try: old.value.unlink()
            except BaseException:
                if entry.tier == 'disk': entry.value.unlink(missing_ok=True)
                raise
        if old and old.tier in self._used: self._used[old.tier] -= old.stored
        self._entries[entry.key] = entry
        if entry.tier in self._used:
            self._used[entry.tier] += entry.stored
            self._peak[entry.tier] = max(self._peak[entry.tier], self._used[entry.tier])

    def put(self, key: str, data: bytes, *, tier: Tier = 'ram', group: str = '',
            rebuild: Callable[[], bytes] | None = None):
        with self._lock:
            self._check()
            if not isinstance(key, str) or not key: raise ValueError('nonempty string key required')
            old = self._entries.get(key)
            entry = self._stage(key, data, tier, old, group, rebuild)
            self._publish(entry, old)
            self._event('pvram.put', entry)

    def _read(self, entry):
        try:
            if entry.tier == 'disk':
                # Reject oversized/corrupt payload and cap decompressed output.
                with entry.value.open('rb') as f: packed = f.read(entry.stored + 1)
                if len(packed) != entry.stored: raise IntegrityError('stored size mismatch')
                if entry.compressed:
                    d = zlib.decompressobj()
                    data = d.decompress(packed, entry.size + 1)
                    if not d.eof or d.unused_data or d.unconsumed_tail: raise IntegrityError('invalid compressed payload')
                else: data = packed
            elif entry.tier == 'recompute': data = entry.rebuild()
            elif entry.tier == 'gpu': data = entry.value.cpu().numpy().tobytes()
            else: data = entry.value
            if type(data) is not bytes or len(data) != entry.size or self._hash(data) != entry.digest:
                raise IntegrityError('reconstruction/payload mismatch')
            return data
        except Exception as exc:
            self.counts['integrity_failures'] += 1
            self._event('pvram.integrity_failure', entry)
            if isinstance(exc, IntegrityError): raise
            raise IntegrityError('read/reconstruction failed') from exc

    def get(self, key: str) -> bytes:
        with self._lock:
            self._check(); e = self._entries[key]
            data = self._read(e)
            self.counts['reads'] += 1
            if e.tier in ('ram', 'gpu'): self.counts['fast_hits'] += 1
            if e.tier == 'disk': self.counts['disk_reads'] += 1
            if e.tier == 'recompute': self.counts['rebuilds'] += 1
            e.accessed = self._tick(); e.reads += 1
            self._event('pvram.read', e)
            return data

    def move(self, key: str, tier: Tier):
        with self._lock:
            self._check(); old = self._entries[key]
            if old.tier == tier: return
            data = self._read(old)
            entry = self._stage(key, data, tier, old, old.group, old.rebuild)
            entry.accessed = old.accessed  # migration is not a workload access
            self._publish(entry, old)
            self.counts['moves'] += 1
            self._event('pvram.move', entry, source_tier=old.tier)

    def promote(self, key: str, *, target: Tier = 'ram', victim_order=()) -> bool:
        """Admit to fast tier, demote eligible victims to disk. No data drops.
        Caller can supply advisory victim ranking. Unknown/invalid victims ignored.
        If disk cannot hold a victim, leave it where it is; return False if no fit.
        Partial demotions are possible, but no object is silently discarded.
        """
        if target not in ('ram', 'gpu'): raise ValueError('fast tier required')
        with self._lock:
            self._check(); e = self._entries[key]
            if e.tier == target: return True
            if e.size > self.budgets[target]: return False
            lru = sorted((a for a in self._entries.values() if a.tier == target and a.key != key), key=lambda a:(a.accessed,a.key))
            order = list(dict.fromkeys([*victim_order, *(a.key for a in lru)]))
            for victim in order:
                if self._fits(target, e.size): break
                v = self._entries.get(victim)
                if not v or v.tier != target or victim == key: continue
                try: self.move(victim, 'disk')
                except CapacityError: continue
            if not self._fits(target, e.size): return False
            self.move(key, target); return True

    def remove(self, key):
        """Explicit owner deletion only; never called by eviction policy."""
        with self._lock:
            self._check(); e = self._entries[key]
            if e.tier == 'disk': e.value.unlink()
            if e.tier in self._used: self._used[e.tier] -= e.stored
            del self._entries[key]; self._event('pvram.remove', e)

    def snapshot(self):
        with self._lock:
            self._check()
            return [replace(e, value=None, rebuild=None, digest='') for e in self._entries.values()]

    def stats(self):
        with self._lock:
            return {'used_payload_bytes': dict(self._used), 'peak_payload_bytes': dict(self._peak),
                    'logical_bytes': sum(e.size for e in self._entries.values()), **self.counts}

    def close(self):
        with self._lock:
            if not self._closed:
                shutil.rmtree(self.directory)
                self._entries.clear(); self._closed = True
                self._used = {t:0 for t in self._used}

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


def blackbox_sink(recorder, session='pvram-research'):
    """Use the existing BlackBox Recorder.record contract. Local receipts only.
    The reference manager counts sink failures; strict transactional audit is pending.
    """
    def emit(event): recorder.record('note', event, session=session)
    return emit
