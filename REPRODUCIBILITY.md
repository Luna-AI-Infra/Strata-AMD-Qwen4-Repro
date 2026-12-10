# Reproducibility status

## Verified

- Accurate engine base exported from Git ac85058 objects, not current dirty checkout or an older mislabeled support archive.
- Fixed input token fixtures, baseline settings, model hashes, normal per-request counts, long-context results and overlap-aware timeline summaries retained.
- Original host executed normal MI50/RX580 measurements; separate latest RX MTP2 trace matched7/7 normal output token lists.
- Local packaging syntax, dry-run and privacy checks are recorded in VALIDATION.json. These are not GPU replay tests.

## Pending before a stable release claim

- Clean Linux/HIP configure and full compilation PASSED on2026-12-10 for both targets; see BUILD-VALIDATION.json. This does not imply runtime GPU acceptance.
- Deployed readonly-staging source now matches v1 SHA; compiled binary identity across toolchain rebuilds is not guaranteed.
- Restore exact original module/compiler build strings; unknown entries in environment.json stay unknown.
- Run one guarded short acceptance attempt on each card, confirm geometry, nonzero/expected expert slots, finite outputs, conversion hashes, then repeat the full7-request history. Do not relax an error threshold or silently change precision to pass.
- Portable short and five long-case plans are included. Their GPU replay, full semantic quality and concurrency qualification remain pending.

The original machine became reachable during packaging, but its GPUs have been replaced by2080Ti cards. Clean HIP compilation can be checked; AMD performance replay still needs an MI50/RX580 host. Publication status is separate from GPU validation.

## Clean build evidence

Both complete engines and four interposers per target compiled successfully. Expected gfx906/gfx803 code objects were detected. The current validation host has2080Ti cards, so no AMD model runtime was executed. Compilation warnings are counted in BUILD-VALIDATION.json. Fresh source archives require an MI50/RX580 host for the remaining guarded runtime checks.
