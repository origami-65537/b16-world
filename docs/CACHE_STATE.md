# KV cache state machine and invariants

The cache implementation is split across four objects:

- `KVCache` (`engine/b16/kv_cache.py`) — owns authoritative master storage
  and transaction coordination, and delegates debug/state validation to the
  owning objects below;
- `CacheWriteState` (`engine/b16/kv_write.py`) — owns physical staging/ring
  positions and the master-write policy;
- `PreqCacheState` (`engine/b16/kv_preq.py`) — owns the derived quantized
  attention cache, age-cache layout state, and derived-cache refresh;
- `LoSAState` / `OnlineLoSAMaskState` (`engine/b16/losa_state.py`,
  `engine/b16/losa_online.py`) — own sparse cache layout, physical-slot masks,
  and online measurement state.

The cache is still not one simple state machine. It is the product of four
interacting state machines:

1. **physical storage position** — where the current chunk is written in the
   sink+local ring;
2. **derived attention-cache validity** — whether the prequantized Sage cache
   represents the current master plus current chunk;
3. **authoritative-master write policy** — whether noisy per-step K/V must be
   written to the compact master or will be overwritten later;
4. **LoSA mask phase** — which physical ring slot the sparse indices describe.

Most past corruption came from coupling these implicitly. The object split
makes ownership clearer, but the invariants below are still the real contract.

## State fields

### Physical storage and write transactions

`KVCache` stores canonical K/V in either a bf16 master (`k`/`v`) or a compact
int8 master (`k8`/`v8` plus `ks`/`vs`). `KVCache.write` is the transaction
object with these important fields:

| field | meaning |
|---|---|
| `KVCache.written` | number of committed frames; cache is steady when it reaches `cache_frames` |
| `sink_tokens` / `local_tokens` | immutable sink prefix and rolling local window sizes |
| `write.staged` | whether the current chunk can be written in-place instead of collected and appended |
| `write.stage_w` | physical token offset of the current chunk slot |
| `write.stage_tokens` / `write.last_stage_tokens` | current/most recent staged chunk size |
| `write.ring` | fixed-position ring mode; enabled only once the linear cache is full |
| `write.ring_pos` | next oldest local slot to overwrite |
| `write.skip_master` | whether the current denoise step may omit noisy master writes |

For cf18, chunk size is four frames and the local window is three chunks.
Once full, `write.stage_w` cycles through three physical local slots. These
token offsets are frame-aligned but not 64-token aligned because
`frame_tokens=1508`. Therefore overwrite boundaries cut through 64-token
quantization blocks.

### Derived Sage/FlashInfer attention cache

`KVCache.preq` owns the derived representation (`pk8`, `pks`, `pv8`, `pvs`,
`pvsc`). It is never authoritative. In ring mode `prepare_sage()` builds the
full derived cache only once; later chunks reuse it while `attend_preq()`
rewrites boundary plus current rows for every denoise step, and refiner repair
refreshes the affected boundary. The non-ring bf16 fallback instead quantizes
the stable master prefix for the current chunk.

| field | meaning |
|---|---|
| `preq.ready` | derived cache is valid for the current chunk |
| `preq.ring_init` | full ring derived cache has been initialized once |
| `preq.age_indices` | cached per-physical-slot source indices for the reduced timesparse layout |
| `pk8`/`pv8` layout | normal Sage layout, age-cache reduced layout, or FlashInfer-primary layout |

In normal Sage layout K is `[B,S,H,D]` and V is `[B,D,H,Spad]`. When LoSA is
enabled, K is `[B,H,S,D]` and V is `[B,H,D,Spad]` with the FlashInfer
16-token permutation baked in. LoSA reads `pk8`/`pv8` directly, so no
conversion copy exists. `attend_preq()` returns these tensors in a typed
`CachePreqAttentionInputs` payload whose `layout` field is either
`sage-nhd-k-dhp-v` or `flashinfer-bhsd-k-hds-v`; kernel dispatch must use
that field rather than inferring layout from tensor dimensions.

The timesparse age-cache layout is currently tied to the validated demo
geometry: cf18, four-frame chunks, `FRAME_TOKENS=1508`, six sink frames, and
twelve local frames. Its reduced cache constants are `age_hist_tokens=6064`,
`age_cur_off=12096`, and `age_cap=18128`.

### Authoritative-master writes

`write.skip_master` controls whether `attend_preq()` writes noisy intermediate
K/V into the master. It is not a performance-only flag; it encodes a lifetime
contract:

- on a chunk that **will be refined**, every noisy master write is dead
  because the refiner overwrites the same slot before the next chunk reads it;
- on a chunk whose refiner is **skipped**, only the final noisy denoise step
  must write the master, because that final noisy K/V is the authoritative
  input for later chunks;
- intermediate writes on a skipped-refiner chunk are dead stores.

The pipeline implements this through `ChunkPlan.ring_skip_master(last)`:

```python
skip = skip_master_allowed and ((will_refine or clean_pass) or not last)
```

`Pipeline` communicates the decision through
`cache.set_master_write_skip()` and `cache.require_master_writes()` rather than
mutating write-transaction fields directly. Breaking this contract either
reads stale master rows (too much skipping) or adds dead writes (too little
skipping).

### LoSA mask phase

`KVCache.losa` owns live sparse inputs (`idx`/`cnt`), optional oracle mask
bank state, and online measurement state. LoSA masks index **physical storage
blocks**, not chronological ages. A frozen mask for one ring slot becomes
wrong when that slot is overwritten by a newer chunk, so oracle/online LoSA
stores one mask per physical ring slot and selects by the slot computed from
`write.stage_w`.

Online refresh state lives in `losa.online`:

| field | meaning |
|---|---|
| `online.ready` | slots with measured masks |
| `online.next_refresh_slot` | round-robin refresh target |
| `online.pending_slot` / `online.pending_chunk` | currently armed measurement |
| `online.mass_flag` | CUDA tensor flag read inside graph-captured kernels |

The mass flag is a tensor intentionally: CUDA graphs can replay the same
kernels for refresh and non-refresh chunks without capture-time Python
branches. `reset()` clears logical readiness while keeping static backing
storage allocated for future graph captures.

## Chunk lifecycle

### 1. Chunk start

`Pipeline.step()` builds a `ChunkPlan`; `_prepare_cache_for_chunk()` then calls
`cache.configure_chunk(ntok, losa_active=..., skip_master_allowed=...)`.
`configure_chunk()` owns the transaction boundary and delegates slot selection
to `write.begin()`.

`write.begin()` chooses the write position:

- **linear fill** — cache not full yet; append at `written * frame_tokens`;
- **legacy slide** — full but ring mode disabled or chunk does not divide the
  local window; slide the window and write at the end;
- **ring overwrite** — full, `B16_RING_CACHE=1`, and the local window divides
  into fixed chunk slots; overwrite `write.ring_pos`.

`prepare_sage()` runs next when enabled. It returns false until the cache is
steady and per-layer V scales exist. Those V scales are measured by the
entry-point calibration pass whenever the preq path is enabled; they are not
owned by, or conditional on, quantized-GEMM static calibration. On ring+preq
the first successful call quantizes the full master once and marks
`preq.ring_init`; later chunks reuse that derived cache, relying on per-step
boundary/current writes and post-repair refresh before marking `preq.ready`.
With LoSA it also allocates/selects mask state; the primary cache already has
the FlashInfer layout, so there is no conversion pass.

### 2. Each denoise step

Before every DiT call the pipeline recomputes `write.skip_master` from the
chunk plan and whether this is the final step.

`preq.attend()` then does two conceptually separate things:

1. optionally writes current noisy K/V into the authoritative master;
2. always updates the derived prequantized cache boundary/current rows.

The boundary range is `(floor64(stage_w), ceil64(stage_w+n))`, not merely the
new rows. This is required because quantization blocks are 64 tokens wide and
a frame-aligned ring slot can begin inside a block.

When online LoSA mass capture is armed, the first denoise step measures exact
block masses inside the attention custom op. After step 0,
`finish_losa_mass()` selects/installs the new mask for that physical slot and
clears the pending state.

### 3. Chunk commit

There are three commit modes:

- **clean pass** (`i == 0`): a clean
  t=0 DiT pass writes authoritative clean K/V, then `commit()` publishes the
  slot;
- **refined chunk**: noisy denoise K/V may never enter the master; `commit()`
  publishes the slot, then the refiner writes repaired canonical K/V into the
  same physical slot and `refresh_sage_ring()` requantizes the affected
  boundary range;
- **skipped-refiner chunk**: the final noisy step has already written the
  master; `commit()` publishes it and no repair happens.

`write.commit()` only changes publication/position (`written`, `ring_pos`,
`stage_tokens`). It does not make the derived Sage cache valid by itself. The
derived cache is valid only because the per-step writes and, for refined
chunks, the post-refine refresh keep it synchronized.

## Transition table

| event | storage position | derived preq cache | authoritative master | LoSA state |
|---|---|---|---|---|
| `configure_chunk(ntok)` | chooses append/slide/ring slot; does not publish it | unchanged/stale until prepared | append/ring leave existing rows in place; legacy slide moves retained history inside the master before the new write | `losa.active` set for this chunk |
| `prepare_sage()` | unchanged | first ring initialization quantizes the full master; later ring chunks reuse it and only boundary/current/repaired ranges are refreshed; `preq.ready=True` | unchanged | mask slot selected; FI layout aliases or duplicated cache converts; mass may be armed |
| denoise step | unchanged | boundary+current rows rewritten for the step | written only when `write.skip_master=False` | step 0 may capture exact block masses |
| after step 0 | unchanged | unchanged | unchanged | pending mass is selected/installed for its physical slot |
| `commit()` | publishes slot; advances `written`/`write.ring_pos` | remains synchronized only because prior step/repair refresh wrote it | clean or final noisy rows already present when required | physical-slot masks stay installed |
| refiner repair | position unchanged | boundary rows refreshed after repair | repaired canonical K/V overwrite the staged slot | unchanged |
| next ring overwrite | oldest physical slot becomes current | old contents invalid until rewritten | overwritten according to master-write policy | mask for that physical slot must be refreshed/reused slot-aware, never age-aware |

## Invariants

These invariants should hold for the validated ring+preq path. Ring cursor
alignment is now guarded when `begin()`/`commit()` mutate the transaction, so
corrupt positions fail at the transition boundary instead of only in a later
audit. `KVCache.validate_state()` delegates the structural subset to the
owning objects; regression tests cover the transactional behavior.

1. **Publication ordering** — `write.stage_w` and `write.ring_pos` may
   advance only through the write transaction (`begin()`/`commit()`);
   attention writes must never themselves publish a chunk.
2. **Ring slot alignment** — in ring mode `write.stage_w` is in the local
   region and `(stage_w - sink_tokens)` is a whole number of chunks. It is not
   required to be 64-token aligned.
3. **Mixed quantization blocks** — derived-cache refresh must cover
   `floor64(stage_w)` through `ceil64(stage_w+n)` so blocks containing both
   old history and new current tokens are requantized atomically.
4. **Master-write lifetime** — `write.skip_master=True` is valid only when a
   later writer overwrites the same slot before any consumer treats the master
   as authoritative: either the refiner/clean pass, or the final noisy step on
   a skipped-refiner chunk.
5. **Refine synchronization** — after refiner repair, the derived cache must
   be refreshed before the next chunk consumes it.
6. **LoSA mask physicality** — sparse indices are valid only for the physical
   ring slot whose contents they were measured on. Chronological age-based
   reuse without slot awareness is invalid.
7. **FI-primary single source** — with LoSA enabled, dense and sparse
   attention must read the same physical bytes. Any reintroduced conversion
   copy is a bug risk, not just overhead.
8. **CUDA-graph static mutation** — cache mutation that must be replayed in
   CUDA graphs stays inside custom ops or static-address tensors; control that
   varies by chunk (such as LoSA mass capture) must use runtime tensor flags
   rather than Python branches inside the captured region.
9. **Layout compatibility** — LoSA currently requires `B16_AGE_CACHE=0`;
   the reduced timesparse layout and FI-primary layout are different cache
   designs and must not be mixed silently.
10. **Refiner master authority** — capture K/V used by the refiner are
    canonical pre-RoPE values; repaired K is rotated once at write time. Do
    not apply RoPE twice when changing repair or quantization paths.

## Why this matters

The failed conversion-elimination attempts looked correct in local unit tests
because they preserved bytes for one write. They failed only after the ring
overwrote an old slot: the physical-position state machine, quantization block
boundaries, and mask phase were not modeled together. Future cache work should
start from these invariants rather than patching individual copies.
