# Stonehenge input preset

`stonehenge_preset.pt.xz` is the shared Stonehenge input used by the
interactive demo and the standard benchmarks. It contains only compact inputs:

- `cond`: float32 `[20, 140, 58, 104]` initial-condition latents
- `ctx`: bf16 `[512, 4096]` prompt embedding
- `poses`: float32 `[561, 4, 4]` camera trajectory
- `intrinsics`: float32 `[561, 4]` camera intrinsics
- `frames`: `560`, the RGB-frame count used by the original benchmark capture

The large per-chunk Pluecker ray tensors are not stored. Benchmark harnesses
reconstruct them at load time with `b16.conditioning.Trajectory`. Vendor
comparison frames are not part of the standard fixture.

Committed artifact SHA-256:

```text
4aab90efdd995612d48cf6686749180ebd3b59fd85feac55c9405efec9e1b2c9
```

The prompt/image conditioning was derived from upstream LingBot-World v2
`examples/01`; the camera arrays are the upstream `poses.npy` and
`intrinsics.npy` at commit `1895d300d8ac936401689b26389f51cbd36530eb`.

## License/provenance

This is a derived data artifact based on the upstream LingBot-World v2 example
and model pipeline. Conservative license treatment: it is **not** Apache-2.0
project code; it is distributed under the upstream LingBot-World v2
CC BY-NC-SA 4.0 terms (non-commercial use only, attribution required,
share-alike on derivatives). See `../engine/b16/licenses/LICENSE_LINGBOT` and
https://github.com/Robbyant/lingbot-world-v2.
