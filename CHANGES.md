# Frozen changes and precision boundaries

Base: Strata ac85058cad203cbd5aa2ea726fe2156a162eb0ef; MIT attribution in LICENSE. `SOURCE.json` records original overlay hashes. No private Git history is shipped.

|Component|Switch/default in preset|Role and evidence|Rollback|
|---|---|---|---|
|MI50 native MMVQ|STRATA_GFX906_MMVQ_ROWS=auto|row dispatch optimization; fixed prompt normal validation retained|unset|
|MI50 GR up|STRATA_GFX906_GR_UP_TILE=8|tile optimization, frozen overlay|unset|
|RX GR down|STRATA_AMD_GR_DOWN_ROWCTA=1|one-row CTA; multi-row candidates slower|0|
|RX dense Q6|STRATA_GFX803_Q6_SUB32=1|exact signed recenter; local full float bytes equal; paired +2.6/3.25%|0|
|RX expert Q6|STRATA_AMD_Q6_EXPERT_SUB32=1|same exact recenter, actual GGUF experts checked; paired +1.99/2.02%|0|
|RX router|STRATA_HIP_ROUTER_FAST present|top8 IDs/weights bitwise checked; presence-based flag|unset, not0|
|RX typed GEMM|STRATA_AMD_REG_GEMM=1|FP32 accumulation, input dtype retained; portable shared-library interposer|unset and remove preload|
|RX prefill store|operators/kernels.cu|gfx803 compatibility override; not the ordinary upstream kernel|restore base source|
|HIP API aliases|hip62-extra-compat.hpp|compile compatibility, no arithmetic change|remove forced include on supported build|
|HIP sysfs meminfo|STRATA_HIP_SYSFS_MEMINFO=1|fallback only on native invalid-value, conservative VRAM budget|unset|
|Readonly staging|hip_readonly_staging.cpp|byte copy via pinned staging; v2/v3 preserved separately, deployed source readback matches v1 SHA recorded in SOURCE.json|remove preload|
|MTP adapter|reuse-main-embedding-head|omit unused duplicate tensors, native Q4/Q6 experts retained, dense explicitly requantized Q8; max relative RMSE0.0088941|prepare without reuse flag; costs more VRAM|

KVint8 and projection compat-BF16 conversion are precision choices, not lossless arithmetic claims. MTP window, draft acceptance and generated output may differ from noMTP. Presets use full draft head; rejected head subsets and slower PF2 are not defaults. Kernel parity on selected shapes / identical fixed output is not generic end-to-end quality proof.

Historical performance gains above come from separate paired experiments and must not be summed. Exported full-file overlays reconstruct the named variants but do not establish a bit-identical portable binary. Separate card builds do not stack MI50 and RX580 overlays on one source tree.
