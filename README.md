# Strata AMD Qwen4 reproducibility kit

Frozen source, custom HIP operators, fixed token inputs and measured results for Qwen4-35B-A3B Q4_K_M on MI50 and RX580.

**Status: clean HIP builds passed for gfx906 and gfx803 (2026-12-10); AMD GPU replay of the portable entry points is pending.** Both engines and all four interposers per target compiled, with matching code-object architectures. Historical performance is not a new GPU replay of this package. See BUILD-VALIDATION.json. See [reproducibility status](REPRODUCIBILITY.md).

|Card|Input tokens|Prefill tok/s|MTP effective decode tok/s|Target-expert hits|MTP acceptance|
|---|---:|---:|---:|---:|---:|
|MI50 / MTP3|507|296.457|78.412|95.50%|65.45%|
|MI50 / MTP3|4047|717.655|83.214|98.85%|68.32%|
|RX5802048SP / MTP2|507|99.560|26.195|81.96%|83.17%|
|RX5802048SP / MTP2|4047|105.436|26.130|86.07%|82.30%|

Speeds are medians of three128-token requests; hit/acceptance fractions aggregate counts. First adaptation request retained. Cards have different expert-cache capacities; not an equal-cache silicon comparison.

MI50 long-context decode:10K54.54,32K55.95,128K49.64,512K37.03,1M30.81tok/s. All use common1M capacity /5568 expert slots, one512-token output per length. Short-context configuration used6425 slots. Do not interpret the difference as a matched regression. The1M answer miscounted11744 input records as7745; running1M is not a quality guarantee.

[中文说明](README.zh-CN.md) · [report](results/REPORT.zh-CN.md) · [interactive timeline](results/timeline.html) · [environment](environment.json) · [changes](CHANGES.md)

## Prerequisites

Linux x86-64, `/dev/kfd` and AMD sysfs telemetry access, HIP/ROCm6.2.4 development environment, GCC11 headers, CMake>=3.28, Python>=3.10. Original machine had256GB RAM. No64GB guarantee. Plan at least40GiB additional workspace for unpacked model data and sufficient RAM if using tmpfs; disk/host-cache behavior can affect performance.

RX580 needs an isolated gfx803-capable BLAS stack. The included download helpers rebuild the recorded dependency layout without installing system drivers:

```sh
python tools/prepare_rx580_libs.py
python tools/prepare_matched_rocm_libs.py
```

They fetch public dependency artifacts with SHA checks. Keep vendor license notices in downloaded packages; binary libraries and model weights are not redistributed here. The container layer and official packages have separate provenance in `dependencies/`.

## Build and prepare

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python tools/verify.py
# Every command below prints a plan until --execute is added.
python tools/build.py --card rx580
python tools/build.py --card rx580 --execute
python tools/prepare.py --model /models/Qwen4-35B-A3B-Q4_K_M.gguf --mtp /models/mtp-Qwen4-35B-A3B-Q4_K_M.gguf --output /data/qwen4-runtime --execute
```

For MI50 use `--card mi50`. Build output is isolated under `build/<card>`; no deployed executable is replaced. Model checksums, frozen revision and download locations are in [models.json](models.json). For each listed file use `https://huggingface.co/<repo>/resolve/<revision>/<name>` with fields from that file. The vision projector is recorded but not needed for these text-throughput cases.

## Normal benchmark and separate trace

```sh
python tools/bench.py --card rx580 --gpu 0 --model /models/Qwen4-35B-A3B-Q4_K_M.gguf --runtime /data/qwen4-runtime --blas-dir "$PWD/dependencies/cache/matched-libs" --case rx-normal-a1 --execute
python tools/bench.py --card rx580 --gpu 0 --model /models/Qwen4-35B-A3B-Q4_K_M.gguf --runtime /data/qwen4-runtime --blas-dir "$PWD/dependencies/cache/matched-libs" --case rx-trace-a1 --trace --execute
```

Use `--blas-dir /opt/rocm/lib` on MI50. `--gpu` is the physical HIP/ROCR visible-device selector; verify enumeration before replay. Results go to new `runs/<case>` directories; existing attempts are never overwritten. Other active KFD clients block execution. No automatic GPU retry, reset, power change, service stop, or network server startup. Monitoring failure, nonfinite values, kernel faults or sustained power>110%cap for10seconds stop the run. Temperature is monitored, without a script temperature ceiling; driver protection remains active.

Protocol: math73->32 warmup, fixed507/4047 inputs, each3x128 output, greedy, context/resident8192, KVint8, prefix/suffix/lookup disabled, MI MTP3/RX MTP2. Prefill denominator is actual prompt tokens read; decode denominator is native decode_ms. GEN->DONE includes prefill. Profile results are separate and cannot replace normal throughput.

## MI50 long-context replay

Use a separate process and new case for each length. Fixed input files are included; do not retokenize them with a newer tokenizer. The following stops on the first error and never retries:

```sh
for n in 10000 32768 131072 524288 1000000; do
  python tools/bench.py --card mi50 --gpu 0 --model /models/Qwen4-35B-A3B-Q4_K_M.gguf --runtime /data/qwen4-runtime --input-length "$n" --case "mi-long-$n-a1" --execute || break
done
```

Each process uses math32 warmup, one512-token output, max-context1001024, resident8192, draft-window32768, expert budget5200(expected5568slots). The wrapper permits up to6hours; the1M historical prefill alone took42minutes25seconds. These portable long-case commands are packaging additions, not yet a new AMD GPU performance measurement.

## License and privacy

MIT; upstream copyright and third-party notices are retained. The export uses a fresh Git history, not the original private branches or bundles. No personal emails, private remotes, SSH details, private reference media or original host paths are included in the authored release materials. Public upstream/vendor credits are necessary attribution, not private repositories. A manifest and privacy audit document the exported files.

## Frozen model downloads

|File|Download|
|---|---|
|Qwen4-35B-A3B-Q4_K_M.gguf|[fixed revision](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/139730111990ae9f6dee8c4660d15a3b7a127c95/Qwen4-35B-A3B-Q4_K_M.gguf)|
|mmproj-Qwen4-35B-A3B-BF16.gguf|[fixed revision](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/139730111990ae9f6dee8c4660d15a3b7a127c95/mmproj-Qwen4-35B-A3B-BF16.gguf)|
|mtp-Qwen4-35B-A3B-Q4_K_M.gguf|[fixed revision](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/139730111990ae9f6dee8c4660d15a3b7a127c95/mtp-Qwen4-35B-A3B-Q4_K_M.gguf)|

Match the recorded power caps (MI50190W / RX580120W) before strict comparison; scripts record but never change power caps. Large HIP translation units can take several minutes to compile.
