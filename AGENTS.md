# Reproducibility rules

Read README.md, CHANGES.md and REPRODUCIBILITY.md before changing build or runtime settings.
Build, preparation and benchmark CLIs default to dry-run. Never start GPU work while inspecting results.
Preserve failed attempts, input token hashes, precision settings and cache budgets. Never silently retry,
reset a GPU, change power limits or relax a threshold. Normal timing and profiler timing remain separate.
GPU interval sums can overlap; use interval unions and explicit overlap to explain wall time.
No model weights, shared binaries, private paths, credentials, private Git remotes or personal email addresses
belong in public artifacts. Preserve copyright names and license notices. A compiled HIP target does not
prove it runs on an AMD GPU, and fixed-sample parity is not generic model-quality certification.
