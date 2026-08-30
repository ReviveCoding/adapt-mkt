# GPU preflight

- Qualification: **PASS**
- Device/backend: `cuda:0` / `gpu`
- JAX: `0.11.1`
- Meridian: `1.7.1`
- Python: `3.12.14`
- Synchronized 4096×4096 float32 matrix result: `4096.0` in `2.198` seconds
- Device memory observed after compute: `NVIDIA GeForce RTX 4090 Laptop GPU, 610.62, 16376, 4108, 2`
- Actual Meridian JAX sampling: `Meridian.sample_prior(n_draws=2, seed=73001)` in `13.228` seconds
- Official sample dimensions: 40 geographies × 156 periods × 5 paid channels

This passes the device-resident computation and minimal actual-Meridian sampling portions of GPU qualification. Memory-aware batch and chain benchmarking remains a separate pre-freeze gate.
