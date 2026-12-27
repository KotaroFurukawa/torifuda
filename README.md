# Torifuda（取り札）

Torifuda — An unofficial local classifier for Cloudflare Clef-2, built with Strata’s Qwen4 kernels.

English · [日本語](README.ja.md)

**[Changes since v0.4.0](CHANGELOG.md)**  Submit up to eight inputs together over local HTTP or check available space before converting to Q4. Rebuild both libraries from this source. Native API 4, the weight formats and the model revision are unchanged.

Single-input Q4 inference uses four threads to stage expert weights at all input lengths. BF16 keeps four threads up to 768 tokens and six for longer inputs. Other work can use additional threads. Torifuda leaves the OpenMP waiting policy unchanged.

To reduce CPU use with GNU OpenMP, try prefixing the launch command of a dedicated process with `GOMP_SPINCOUNT=5000`. On an RTX 3060 and Xeon Silver 4108 with warm standard Q4 weights, total CPU time fell by about 28% in one comparison of 600 single HTTP calls with text and images (3,223.08 to 2,322.80 CPU seconds, total response time 797.504 to 797.452 s, p95 2.358 to 2.364 s). Measure again for other CPUs, BF16 or batches. The setting affects other OpenMP work in the process and can increase latency for individual inputs. Remove the prefix and restart to revert.

**v0.5.0 Pre-release** Supply text or structured data, one or more questions and optionally one still image. Depending on the question, Torifuda returns a choice with probabilities, an expected score or the probability of true. The name comes from the cards players pick in karuta. Try the return request below, then change the photo without changing the question.

For inputs you already have, try [CLI or Python batches](#classify-several-inputs-together). On the RTX 3060 12 GiB, start with standard Q4 and four inputs. Use a single decision when the first reply matters most. Single HTTP requests take one input with one or more questions. Use [explicit HTTP batches](HTTP.md#explicit-http-batches) for 1–8 inputs.

Torifuda accepts compute capability 8.9 experimentally. On one RTX 4090 with an existing `86-real` build and standalone Q4, development revision `3546455` ran `large-base` sequentially and shared transfers with 76 short slots in `large-recent`, including after a long input. All 80 decisions and 190 unrounded probabilities matched single decisions with the standard cache on that card. Fresh builds, conversion and BF16 on the 4090 remain untested, as do other 8.9 devices. These tests do not establish 4090 performance or identical answers across GPUs.

## Before downloading weights

| Requirement | Tested configuration and limits |
|---|---|
| System | Linux x86-64 with AVX2 and FMA. Tested on a Xeon Silver 4108 with AVX-512. About 93 GiB of RAM on the test machine. Minimum RAM is unknown. |
| GPU | One visible GPU with compute capability 8.6 or 8.9 (experimental). Tested on an RTX 3060 12 GiB with NVIDIA 580.196.07 (Linux 6.8, including HTTP batches). The 620.70.06 result covers earlier v0.4.0 tests without HTTP batching. Startup requires at least 11 GiB free. See the RTX 4090 limits above. Other models are untested. Leave the GPU idle. |
| Tools | Git, uv 0.11.26, Python 3.12.3, CMake ≥3.24 (tested 3.28.3), Ninja 1.11.1, GCC/G++ 13.3 with OpenMP and C++20, GNU ld, readelf, CUDA Toolkit 12.6.3 (nvcc 12.6.85), PyTorch 2.7.1+cu126 and shared CUDA Runtime 12.6.77. |
| Storage | 113,870,203,964 bytes for the BF16 release, including the 40.96 GB memory-mapped n-gram table (PLE). Also allow for Git, the Strata working tree (~193 MiB), build (~41 MiB per run), virtual environment (~5.1 GiB), uv cache (~5.1 GiB) and temporary files. Cache links may share space. |
| Scope | 1–64 `choice` (2–128 options), `score` (2–64 levels) or `noul` questions via CLI, Python or [local HTTP](HTTP.md). Optional local Q4. CLI, Python and [HTTP batches](HTTP.md#explicit-http-batches) support [multiple inputs](#classify-several-inputs-together). No Q8 weights, video, multiple images per input or text generation. |

The classifier uses local files and CPU memory. Keep the selected model directory available throughout inference. The CLI never fetches a model. Large reads at startup and between requests can be slow. Accuracy, sustained operation and performance across machines have not been established. Have a person review important decisions.

### Check the host without weights

Check the tools and GPU first. Then get the source and run `doctor`, the build and `doctor --runtime-only` below. None of these steps needs the model.

```bash
cmake --version
uv python find 3.12
nvidia-smi --query-gpu=index,name,compute_cap,memory.free --format=csv
```

Ubuntu 22.04 ships CMake 3.22.x. Put CMake 3.24 or later first on `PATH`. If Python 3.12 is missing, use `uv python install 3.12` and leave the system Python in place. The v0.5.0 test host ran Ubuntu 24.04 with Linux 6.8.0-163-generic and glibc 2.39. We have not run the full procedure on Ubuntu 22.04.

## Upgrade from v0.4.0, v0.3.0 or v0.2.0

Keep your weights and local edits. The model revision and pack format are unchanged.
You can reuse either the original BF16 directory or the standalone Q4 pack without converting it again.

1. Stop the old process and check that it released the GPU. Prepare [the source](#get-the-source)
   for 0.5.0 in a new directory. Follow [the build steps](#build-torifuda) for your source layout,
   including `uv sync --locked`, `doctor`, `build` and `doctor --runtime-only`.
2. Set `CLEF2_SRC` or `CLEF2_Q4` to the existing directory. Review `joint_schema_model.py`.
   If you trust it, run just the verification line for each format you use.

```bash
uv run --frozen --offline torifuda verify --source "$CLEF2_SRC" --format bf16 --trust-model-code
uv run --frozen --offline torifuda verify --source "$CLEF2_Q4" --format q4 --trust-model-code
```

3. Check for 50 verified files for BF16 or 59 for Q4 and `"trust_model_code": true`.
   Restart with your usual `decide`, Python or [HTTP](HTTP.md) command.
   BF16, automatic CPU selection and the standard cache are still the defaults. Request Q4 explicitly.
4. Allow the `gpu` and `expert_cache` fields in the one-time `ready` message on stderr.
   Keep draining both output streams. For the effective cache after a call, read
   `model.cache_status` in Python before closing the classifier.

## Upgrade from v0.1.0

You can keep single questions and the same BF16 source. New options include structured input,
joint questions, `score`, `noul`, an explicitly started [HTTP server on 127.0.0.1](HTTP.md)
and Q4 weights. CPU selection defaults to automatic. Check thresholds on real combinations
of questions because even their order can change an answer.

1. Stop the old process. Keep your weights and local changes. Get 0.5.0 in a separate directory as shown below.
2. Run `uv sync --locked` and `doctor`, then rebuild the native libraries for your source layout.
   The original `build/native.json` and shared libraries are incompatible.
3. Check `doctor --runtime-only` and repeat the `verify` step below on the same trusted files.
   Start a new process with the return example. Q4 still requires 11 GiB free at startup.
4. Review [input errors](#process-one-request-at-a-time). A local image over 10 MiB now gives
   `image_too_large` in place of `invalid_image_file`. Certain malformed `--file` inputs fail
   before model setup. Handle exit before `ready`.

## Earlier development tests

On the RTX 3060, candidate `f90fb6d` ran one warm standard Q4 HTTP server for 14,407 seconds with default OpenMP waiting. Across 847 cycles, all 16,093 text and image decisions matched the reference responses, including probabilities. Each cycle also included a token count. Median latency for a short request was 0.49 s alone and 7.62 s behind an eight-input batch containing a 4,096-token input. Median process RSS and PSS in the last ten minutes were 332 and 698 KiB higher than in the first ten minutes. The workload was fixed. This test does not establish a worst case or long-term memory bound.

On the RTX 3060 above, development build `49528fa` served a fixed HTTP sequence for eight
hours in BF16 and two hours in Q4. Median idle anonymous memory in Q4 increased by about
0.99 MiB between the first and last ten cycles. The long-term limit is unknown.
In a separate comparison with joint questions on 88 appliance cases, BF16 (`ad0fc28`)
differed from the pinned Cloudflare reference on 5 of 1,590 answers and from Q4 (`2eff211`)
on 7. Client compatibility does not guarantee identical predictions.

See [local monitoring and token counting](HTTP.md#local-operations) for HTTP examples.

See the [HTTP guide](HTTP.md#direct-connection-tests) for direct BF16 and standalone Q4 tests with systemone-client 0.1.0 and typesafe-sdk 0.7.6 (sync and async) and jev-systemone 0.1.1. Use TypeSafe with JSON for images. See [Lifecycle](HTTP.md#lifecycle) to stop and restart on the same port.

## Get the source

Choose one route. If you already have Torifuda 0.5.0 and the pinned Strata source, enter the Torifuda directory and go straight to [Build Torifuda](#build-torifuda).

### From `torifuda.tar`

Start in an empty directory with only the distributor’s `torifuda.tar`. In Bash, set `TORIFUDA_SHA256` and `TORIFUDA_COMMIT` to the distributor’s SHA-256 and full commit ID for that exact archive. Automatically generated source archives lack `STRATA_REVISION`.

```bash
(
  set -euo pipefail
  printf '%s  torifuda.tar\n' "${TORIFUDA_SHA256:?}" | sha256sum -c -
  test "$(git get-tar-commit-id < torifuda.tar)" = "${TORIFUDA_COMMIT:?}"
  test ! -e torifuda-0.5.0 && test ! -L torifuda-0.5.0 || exit 1
  mkdir Strata
  tar -xkf torifuda.tar
  pin=$(cat torifuda-0.5.0/STRATA_REVISION)
  test "$pin" = 7db50583baa0cb355bcb156cd51651260c771546 || { echo 'Wrong Strata pin' >&2; exit 1; }
  git clone --no-checkout https://github.com/Niko1221/Strata.git Strata
  git -C Strata checkout --detach "$pin"
  test "$(git -C Strata rev-parse HEAD)" = "$pin" || { echo 'Wrong Strata commit' >&2; exit 1; }
  test "$(git -C Strata rev-parse 'HEAD^{tree}')" = 48adcb9b3df1beb459c23b6779a2b9e830115020 || {
    echo 'Wrong Strata tree' >&2
    exit 1
  }
  echo 'Torifuda + Strata OK'
)
```

After `Torifuda + Strata OK`, run `cd ./torifuda-0.5.0` to enter **`torifuda-0.5.0/`** and continue to [Build Torifuda](#build-torifuda).

### From Git

Set `TORIFUDA_REPO` to the URL or path of your Torifuda Git repository. Set `TORIFUDA_COMMIT` to the full commit ID for the selected revision. Run in a new Bash shell in an empty directory. Use a trusted checkout. A plain ZIP lacks the Git reference needed for this build.

```bash
(
  set -euo pipefail
  mkdir torifuda
  git clone --no-checkout "${TORIFUDA_REPO:?}" torifuda
  cd ./torifuda
  git checkout --detach "${TORIFUDA_COMMIT:?}"
  test "$(git rev-parse HEAD)" = "$TORIFUDA_COMMIT"
  pin=$(git rev-parse HEAD:third_party/strata)
  test "$pin" = 7db50583baa0cb355bcb156cd51651260c771546 || { echo 'Wrong Strata pin' >&2; exit 1; }
  git submodule update --init --recursive
  test "$(git -C third_party/strata rev-parse HEAD)" = "$pin" || { echo 'Wrong Strata commit' >&2; exit 1; }
  test "$(git -C third_party/strata rev-parse 'HEAD^{tree}')" = 48adcb9b3df1beb459c23b6779a2b9e830115020 || {
    echo 'Wrong Strata tree' >&2
    exit 1
  }
  echo 'Torifuda + Strata OK'
)
```

After `Torifuda + Strata OK`, run `cd ./torifuda`. For either route, stop before building if a check fails. Preserve local changes, check the source and revision and retry in a new empty directory.

For an existing clone without submodules, or after changing versions, preserve local changes and run `git submodule update --init --recursive` in the clean clone. Avoid `--remote`.

## Build Torifuda

The official [Strata checkout](https://github.com/Niko1221/Strata/tree/7db50583baa0cb355bcb156cd51651260c771546) must match the Git entry `7db50583baa0cb355bcb156cd51651260c771546` (tree `48adcb9b3df1beb459c23b6779a2b9e830115020`). Before and after compilation the build checks Strata's tracked bytes, staged changes and extra files including ignored ones. It also fingerprints the files under Torifuda's `native/`, including CMake definitions and any local edits. Keep that directory for source files only. The recorded Torifuda HEAD identifies the base revision. The file hashes describe the actual inputs.

Select NVIDIA's Linux x86-64 Toolkit 12.6.3. The compiler and key headers must match the official redistribution byte for byte. For a custom location use the following settings. Skip them if the correct nvcc is on `PATH` and no other CUDA selection is set.

```bash
export CUDAToolkit_ROOT=/path/to/cuda-12.6
export CUDACXX="$CUDAToolkit_ROOT/bin/nvcc"
```

**Upgrading from a previous version** requires the sync and rebuild below in a clean shell, then a fresh inference process. Leave old build records and shared libraries in the original directory. Both linking and execution use the `libcudart.so.12` supplied by the locked Torch dependency. Keep Toolkit libraries off `LD_LIBRARY_PATH` and remove overrides that preload another Runtime. The CUDA ceiling shown by the driver is separate from the selected Toolkit version.

Run from the Torifuda root. The initial sync needs dependency access. Check the JSON from `doctor` for `build_errors` (tools) and `runtime_errors` (CPU, Torch, GPU and Runtime). Check free space on the model volume separately. Install unpacked dependencies. Adding a compressed wheel directly to the Python search path can leave the file open after a version lookup.

```bash
uv sync --locked --python 3.12
uv run --frozen --offline torifuda doctor
```

Proceed when `errors` is an empty array. Read the `doctor` JSON on stdout. Startup messages and CLI diagnostics go to stderr.

| In `runtime_errors` | Next step |
|---|---|
| Zero visible GPUs | Check the NVIDIA driver, GPU access and `CUDA_VISIBLE_DEVICES`. |
| Multiple GPUs | If device 0 is the intended GPU, run `export CUDA_VISIBLE_DEVICES=0` and check again in a fresh process. |
| Unsupported compute capability | Select a GPU with compute capability 8.6 or 8.9. |
| Insufficient VRAM | Wait for your other GPU work to finish. Retry with at least 11 GiB free. |

For a **Git clone with its submodule**, run `uv run --frozen --offline torifuda build`.

For **`torifuda.tar`**, use the sibling Strata checkout below. You can substitute the absolute path to another clean Git checkout of the same revision, even if a submodule is uninitialized. Git and Strata sources are only needed to build.

```bash
uv run --frozen --offline torifuda build --strata-source "$PWD/../Strata"
```

The build target stays `86-real`. Compare `gpu.build_target` with `gpu.name` and `gpu.capability` in the doctor report, the CLI or server startup message on stderr, or the Python classifier’s `gpu` dictionary.

Leave the [Strata prefill switches](src/torifuda/system.py) unset for both build and inference. Even an empty `STRATA_Q4_NO_CHUNK` changes dispatch. Even an empty `STRATA_GDN_CHUNK_PROF` can mix timing lines into JSON Lines output for 64–127 token requests. Torifuda rejects these settings by name before loading the libraries, including `STRATA_SM89_PERF`, `STRATA_Q4_PF_GDN_TC` and `STRATA_QSA_WARD_LSA`. It checks the native process environment without removing variables. Strata sets `STRATA_ROPE_TABLE=1` and supplies `STRATA_ATTN_DAILY` if absent. An existing conflicting RoPE setting is rejected before Strata can overwrite it. Both defaults allow reuse in the same process.

If a setting is rejected, unset it before starting a fresh process. Some native decisions persist after the first call. Keep the environment stable while using Torifuda, including in other threads.

### Rebuilding and running offline

Each build uses a new directory under `build/`. Only a successful build replaces `build/native.json`. At load time Torifuda checks both library hashes, their embedded build IDs and API versions, and the required functions. It checks local native sources when present, and the Strata pin in a source archive or a checkout with Git available. Changes to documentation alone do not require a rebuild. For an old record, changed input or mismatched binary, rerun the build command and start a fresh process.

The build checks CMake's selection, the headers in Ninja's dependency log, the actual linked file and ELF dependencies. Startup checks identity, mappings, the Runtime API version and symbol resolution. If multiple copies are detected, correct the environment and start a new process. After building, `.venv/bin/torifuda doctor --runtime-only` also checks the native libraries without requiring Git or the Toolkit.

An isolated runtime can carry the matching Python package, `build/native.json` and both `.so` files under the recorded `build/<directory>/`, without Git, `native/` or Strata sources. Use trusted files. The checks detect inconsistent copies and stale builds. They do not authenticate a distribution.

### CPU selection

`build`, `doctor`, `decide`, `batch` and `serve` accept `--cpu-isa auto|avx2|avx512`. Python accepts `classifier(Path(source), cpu_isa="avx2")`. The default `auto` checks Linux CPU and OS flags across cores before loading native code. It uses AVX-512 when supported and built, otherwise AVX2. The minimum flags are `pni ssse3 sse4_1 sse4_2 popcnt xsave avx avx2 fma`. AVX-512 additionally requires `avx512f avx512bw avx512cd avx512dq avx512vl`. Unsupported explicit selections fail at startup.

A default build on a compatible AVX-512 machine includes both implementations. `build --cpu-isa avx512` explicitly requests this pair. `build --cpu-isa avx2` builds just the AVX2 path. Use the same Strata source option as above. `doctor` reports the hardware choice. `doctor --runtime-only` reports the selected `cpu` and `built` paths. Check `cpu_isa` and `format` in the ready message on stderr or on the Python classifier. HTTP clients cannot override them.

```bash
uv run --frozen --offline torifuda doctor --runtime-only --cpu-isa avx2
uv run --frozen --offline python tests/isa_smoke.py --cpu-isa avx2
uv run --frozen --offline torifuda decide --cpu-isa avx2 --source "$CLEF2_SRC" --file example.json
```

The first two commands check AVX2 startup, transfers and projections. Run the last example after BF16 verification. For Q4, use `--format q4 --source "$CLEF2_Q4"`. Both CPU paths stage rows. Both also handle a share of eligible BF16 projections up to 768 input tokens, using the GPU reduction order. Q4 projections run on the GPU. The converter uses PyTorch and CUDA independently of the native build. CPU selection applies to Torifuda’s own native code. Third-party libraries manage their own instruction dispatch. Forced AVX2 on a machine with AVX-512 leaves hardware without AVX-512 untested.

### Create a source archive from Git

Run this in a synced Torifuda clone with a new output path. The helper packages the committed HEAD under `torifuda-<version>/` using the version in that commit’s `pyproject.toml`. It writes the Strata gitlink as a full commit ID followed by LF in `STRATA_REVISION`. A Git checkout takes its pin from HEAD even if a revision file is present.

```bash
(
  set -euo pipefail
  uv run --frozen --offline python -m torifuda.archive ../torifuda.tar
  git rev-parse HEAD:third_party/strata | cmp - <(tar -xOf ../torifuda.tar torifuda-0.5.0/STRATA_REVISION)
)
```

## Prepare the original BF16 release

Choose an absolute path for the [Cloudflare/clef-2 snapshot](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df). Read its terms and review [joint_schema_model.py](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/joint_schema_model.py). Torifuda runs this Python file with your account's permissions for encoding and the decision head. A matching digest verifies identity. You must decide whether you trust that code.

```bash
CLEF2_SRC=/path/to/clef-2
```

If you have all 50 original files from that revision, reuse them. The directory and files must be real directories and regular files. For a cache with symlinks, materialize the pinned snapshot into a new directory with `cp -RL /path/to/snapshot "$CLEF2_SRC"` and budget another full copy. Keep the model directory outside the checkout. Only files in [pins.json](src/torifuda/pins.json) are required, including `.gitattributes` and the tokenizer. The base Qwen4 checkpoint lacks the decision head.

For a new download with curl, use a **nonexistent** destination with an existing parent. This optional recipe reads the fixed file list. The hardware checks used an existing verified copy. The full download recipe has not been exercised end to end.

```bash
(
  set -euo pipefail
  rev=0fe0dd34811ce7402715d7f37ea48ae3147394df
  mkdir "$CLEF2_SRC"
  uv run --frozen --offline python -c 'import json
for name, pin in json.load(open("src/torifuda/pins.json"))["files"].items():
    print(name, pin["size"], pin["sha256"])' |
  while read -r name size sha; do
    target="$CLEF2_SRC/$name"
    [[ ! -L "$target" && ! -L "$target.part" ]] || exit 1
    if [[ -f "$target" && $(stat -c %s "$target") == "$size" ]] &&
       printf '%s  %s\n' "$sha" "$target" | sha256sum --check --status; then
      continue
    fi
    curl -q -fL --retry 3 "https://huggingface.co/Cloudflare/clef-2/resolve/$rev/$name" -o "$CLEF2_SRC/$name.part"
    test "$(stat -c %s "$target.part")" = "$size"
    printf '%s  %s\n' "$sha" "$target.part" | sha256sum --check --status
    mv -T "$target.part" "$target"
  done
)
```

If interrupted, wait for the previous download to stop. Use only your own dedicated download directory. Rerun the block with the same destination, omitting just the `mkdir` line. It keeps files that match both the pinned size and SHA-256, and downloads missing or mismatched files again. It overwrites each unfinished `.part` from the beginning and moves it into place only after verification. Avoid shared directories or locations with unrelated data. Always finish with the full verification below.

After review, run the following to verify every file's size and SHA-256 and record consent. This command does not execute the model.

```bash
uv run --frozen --offline torifuda verify --source "$CLEF2_SRC" --trust-model-code
```

Expected result includes `"verified": 50` and `"trust_model_code": true`. Omitting `--trust-model-code` verifies the files and records no consent, replacing any earlier consent. If consent is missing, review `joint_schema_model.py` and run the command above only if you trust it. Giving the flag to `decide`, `batch`, `serve` or `pack-q4` at first use also runs full verification. A stale verification record requires a fresh `verify` with the correct `--format` even if you pass the trust flag. Keep the source and the verification cache (`$XDG_CACHE_HOME/torifuda` or `~/.cache/torifuda`) on trusted local storage, with the cache outside the source. Never edit the files during use.

Each startup compares revision, resolved path, device, inode, size and timestamps, then hashes the exact Python bytes it executes. Changes require a new verification. To rehash all weights, rerun `verify`. Leave the same cache location in use for inference.

### Optional local Q4

The default is BF16. Q4 saves space and reduces transfers. Quantization can change probabilities, rankings and answers. Check it with your own labelled examples before use. Run the build and the BF16 verification above, including the code review and consent step. Use the same locked CUDA environment, the GPU on its own, and a **new** directory outside the source and the Git tree. Its parent must exist. Allow another 65,847,590,097 bytes plus filesystem overhead and free space for normal operation. A Q4-only installation still needs substantial CPU memory and the same GPU.

Pass the existing output parent directory to `doctor --q4-parent`.
Read `q4_bytes`, `q4_parent_free` and `q4_shortfall` in bytes. If space is short,
check `storage_errors` and choose another volume. Even with no storage errors, zero shortfall only covers the logical size of 59 files (65,847,590,097 bytes). Leave extra space for allocation blocks, directories, metadata, verification records and concurrent writes. Neither this check nor the initial check in `pack-q4` reserves space or guarantees write access or completion. An empty path is invalid. Use `.` for the current directory.
Omit the option when using an existing verified Q4.

One conversion with v0.4.0 took about 407 seconds on an RTX 3060 host with about 93 GiB of RAM and NVMe output.
The largest observed allocation across temporary and final output files was 61.33 GiB.
The virtual environment and uv cache together took about 5.03 GiB (5,406,203,904 bytes) on the same file system, counting each hard-linked file once. Separate copies may need more space.
Startup and performance on 32 and 64 GiB hosts are untested. Q4 alone occupies about 61.33 GiB on disk.
It need not all reside in RAM, but competing workloads and page cache eviction can slow it down.
Check `memory_kib.MemAvailable`, swap activity and storage stalls with representative text and photos.

```bash
export CLEF2_Q4=/path/to/new-clef2-q4
uv run --frozen --offline torifuda doctor --q4-parent "$(dirname "$CLEF2_Q4")"
uv run --frozen --offline python tests/q4_smoke.py
uv run --frozen --offline torifuda pack-q4 --source "$CLEF2_SRC" --output "$CLEF2_Q4"
uv run --frozen --offline torifuda verify --format q4 --source "$CLEF2_Q4" --trust-model-code
uv run --frozen --offline python tests/q4_smoke.py --source "$CLEF2_Q4"
uv run --frozen --offline torifuda decide --format q4 --source "$CLEF2_Q4" --file joint.json
uv run --frozen --offline torifuda serve --format q4 --source "$CLEF2_Q4" --port 8000
```

The last command runs until you stop it. The Python option is `classifier(Path(source), format="q4")`. Model selection is local to the process. HTTP clients use the [same schema](HTTP.md). Omit `--format` or use `--format bf16` for the original. To run the full GPU tests use `uv run --frozen --offline python tests/model_smoke.py "$CLEF2_Q4" --format q4 -v`.

Conversion reads the verified BF16 files directly. It copies the original Python module for use under the same consent. Keep these files private. The tool streams data into a sibling temporary directory, checks all 59 file hashes against a pinned manifest and publishes the directory without replacing an existing path. A crash may leave an incomplete `.torifuda-*` directory. Never use it as a model. Use a fresh destination on retry. If publication succeeded but a receipt is missing, or after moving the directory, repeat the Q4 verification above. With a valid receipt you can run from that directory alone. No original path, network access or Q8 step is required.

The `torifuda-q4-v1` manifest records the model, revision, layout, sizes and SHA-256 hashes. Only the 40 layers of 256 routed experts change precision. Each group of 32 weights uses signed codes from −8 through 7, with two least-squares updates and a final FP16 scale. Each expert stores gate/up then down, adjacent codes offset by 8 in low then high nibbles, then all scales. Each row takes 1,769,472 bytes. The GPU reconstructs up to eight rows at a time in BF16, including for short inputs. CPU staging still runs. The 40.96 GB PLE table stays BF16. The pack includes the other prefill and vision tensors, vocabulary, configs, joint head, module and model license. It omits unused MTP tensors.

### Expert cache at startup

`decide`, `batch` and `serve` accept `--expert-cache standard|large-base|large-recent`. Python accepts
`classifier(Path(source), format="q4", expert_cache="standard")`. Restart to change it.
BF16 allows only `standard` (20 base slots and 5 optional slots per layer).

| Q4 choice | Base | Optional, up to 768 tokens |
|---|---:|---:|
| `standard` (default) | 68 | 16 |
| `large-base` | 128 | 16 |
| `large-recent` | 68 | 76 |

**Use `standard` for routine work.** You can explicitly select `large-base` for testing.
The 128 slots are a per-layer capacity. The first valid input fixes up to 128 rows in each layer
in expert selection order. If it selects 90 rows, the other 38 slots stay empty. Later requests
neither fill those gaps nor replace base rows during that classifier's lifetime.
Up to 16 separate slots update on short inputs and are released at 769 tokens or more.
Even in a batch this profile processes one request at a time without sharing transfers.

The doctor field `min_free_vram` gives the common 11 GiB minimum in bytes.
Both experiments add 4,050 MiB across 40 layers when fully allocated. Use `standard` on a 12 GiB GPU.
`large-base` requires 15,314 MiB free at startup and 12,736 MiB before allocating the base, including
4,096 MiB for staging, images and long inputs. Startup fails if space is insufficient, including
if less than 4,096 MiB remains just after allocation.

`large-recent` checks for a 5,130 MiB block plus 1,024 MiB free. It can fall back to 16 or zero
optional slots. With 16, Torifuda keeps those slots across short inputs, even if space returns.
With zero, it retries on the next short input. Long inputs release the optional cache. For example,
a short, short, long, short sequence can use 16 → 16 → 0 → 76 slots.
Free memory can change during execution. These checks cannot guarantee inference will fit.

On successful startup, `decide`, `batch` and `serve` write one `ready` line to stderr. Its `gpu` and
`expert_cache` fields describe the initial state. Even with a large profile, subsequent cache
changes no longer produce stderr lines. To check the effective capacity after a decision or a
batch, read `model.cache_status` on the open Python classifier. Keep draining stdout and stderr
concurrently until exit so results and error messages can be delivered.

`requested` identifies the profile, `base` and `recent` count allocated slots, and `short_limit`
is the requested optional capacity.
`optional_ooms` counts failed allocations of the optional short cache or shared buffer since startup.

- `reason` describes the last group actually processed, including a single input. It starts at `not_started`.
  A full short cache normally gives `null`. A long single input gives `long_input`. Codes starting with
  `large_` or `standard_` explain a reduced or missing short cache.
- For Q4, `sharing` lists one outcome per group considered for shared transfers in the last completed
  call, in order. Read it before the next call. Single inputs, one-item tails and invalid entries add
  nothing. The key is absent if no group qualified, even when every entry was invalid. In that case
  the last actual decision still determines `reason`. A rejected call that raises an input exception
  leaves the snapshot unchanged.
- `["shared", "shared_space", "shared"]` means only the middle group ran sequentially. A successful
  standard group has `reason="shared"` and zero short slots. Sharing with `large-recent` keeps 76
  slots and `reason=null`. A group that switches to sequential execution keeps its original reason
  even if capacity changes during recovery. A subsequent independent short input with full capacity
  clears the reason. Both profiles can report `shared_space` before allocation or `shared_oom` on
  allocation. Both report `shared_headroom` if too little space remains after allocation. If 76 slots were
  unavailable, `sharing` records the short-cache reason instead.

### Python startup

Keep `uv sync --locked` for normal use. If you frequently start new processes, you can instead use `uv sync --locked --compile-bytecode`. This added about 111 MiB of bytecode at install time. Keeping one classifier open avoids repeated startup.

These estimates come from an earlier development build, before we changed how the decision head is loaded. We have no break-even estimate for this revision. We tested four pairs of fresh, writable Python 3.12.3 environments on the machine above, alternating the order with cached dependencies and `--warm`. Including sync and doctor, precompilation added an estimated 1.07 s to the first text answer (median paired difference). We timed build and full verification once and used the same cost for both sides. On restart the first text answer arrived sooner in all four pairs. The median paired saving was only 9.9 ms, implying about 108 additional starts to recover the cost. The small sample and timing variation make that estimate uncertain.

Torifuda executes the verified model source bytes directly. It ignores `.pyc` files in the model directory. Do not distribute generated caches.

## Classify text and a still image

Torifuda applies EXIF orientation and limits each image to 384 image tokens. Other clients may use a different orientation or resolution and return a different answer. Test any probability threshold on representative inputs.

[example.json](example.json) asks whether a Japanese customer wants to return shoes, check delivery or place another order.

```json
{"model":"Cloudflare/clef-2","id":"sample-01","state":"届いた靴のサイズが合わず、返品を希望します。","questions":{"intent":{"type":"choice","instructions":"問い合わせの目的を選んでください。","criteria":{"return":"返品","delivery":"配送状況の確認","new":"新規注文"}}}}
```

```bash
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --file example.json
```

The tested configuration returned the following line. The winning label is `return`. Compare unrounded `raw` values when applying a threshold.

```json
{"id": "sample-01", "model": "Cloudflare/clef-2", "answers": {"intent": {"type": "choice", "choice": "return", "confidence": 0.9962, "probabilities": {"return": 0.9962, "delivery": 0.0019, "new": 0.0019}}}, "usage": {"input_tokens": 158, "image_tokens": 0, "output_tokens": 0}, "raw": {"intent": {"delivery": 0.0018993173725903034, "new": 0.0019114612368866801, "return": 0.9961891770362854}}}
```

Keep [color.json](color.json) unchanged and switch only the example file. The question asks for the main color.

```json
{"model":"Cloudflare/clef-2","state":"","questions":{"color":{"type":"choice","instructions":"画像の主な色を選んでください。","criteria":{"red":"赤","blue":"青"}}}}
```

```bash
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --file color.json --image examples/red.png
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --file color.json --image examples/blue.png
```

The 256×256 red and blue squares gave `red` (0.9980415105819702) and `blue` (0.9972712397575378). Both used 193 tokens including 64 image tokens. File and data URL inputs agreed. These are functional checks on simple examples.

## Ask several questions about the same input

```bash
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --file joint.json
```

See [joint.json](joint.json). Use the same object in JSON Lines, Python or HTTP. Torifuda encodes
an optional image once and processes all fields jointly in input order. Look up `intent` and
`reason` by ID in `answers`. IDs, neighboring questions and their order affect the context, so
separate calls can disagree. Each `choice` can have 2–128 options. You can mix in [score and noul questions](HTTP.md#answer-types). Up to 64 questions must
fit **together** within 4,096 tokens. These are application limits. The head splits scores by
the actual option counts. Invalid or oversized requests fail as a whole.

`joint.json` is one input with two questions and one response. Two different photos are two inputs. Send one line per photo, make two single HTTP calls or put two entries in an HTTP batch. An array in `state` is one structured input.

### Read the probabilities

For the BF16 return example, the CLI gave `0.9961891770362854` in `raw.intent.return` and `0.9962` in `answers.intent.probabilities.return`. Both `model.decide()` and HTTP also round the answers to four decimals. For unrounded values use CLI `raw` or Python `classify` or `classify_many`. Remove the CLI tracking `id` before calling Python.

```bash
uv run --frozen --offline python - "$CLEF2_SRC" <<'PY'
import json, sys
from pathlib import Path
from torifuda.runtime import classifier

request = json.loads(Path("example.json").read_bytes())
request.pop("id")
with classifier(Path(sys.argv[1])) as model:
    reply = model.decide(request)
    print(json.dumps(reply, ensure_ascii=False))
PY
```

## Process one request at a time

```bash
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --warm
```

Omit `--file` to keep the model loaded. `--warm` optionally prefetches expert pages. Write one UTF-8 JSON object plus LF to standard input, flush and read one JSON line from standard output. Match `id` if present. Read standard error separately for startup diagnostics (`ready` and library paths). Close standard input to finish. Treat a missing response as failure.

- The CLI defaults `model` to `Cloudflare/clef-2`. `state` is required. Use a string (possibly empty), a JSON object or an array. The pinned encoder renders structured values with sorted keys, compact separators and Unicode preserved. The optional tracking `id` is a printable string of 1–128 characters and stays outside the model. Question names, instructions, option IDs and descriptions must be nonblank strings. Omitted instructions default to the question ID. Duplicate keys, unknown fields, arrays of requests, nonfinite numbers and reserved tokens in model inputs are rejected. Count nested objects and arrays within `state` only. At most 1,000 levels are allowed, including the outermost object or array.
- For `--file`, pass `--image` or include `images` in JSON. Never combine them. For JSON Lines, omit `images`, use `[]` or send one string in the array starting with `data:image/png;base64,` or `data:image/jpeg;base64,` followed by the Base64 payload. JSON cannot request local paths or network URLs.
- The limits are 16 MiB of JSON before LF, 10 MiB per decoded image file, 24 million pixels and 200:1 aspect ratio in either direction. Only still PNG/JPEG files matching their declared format are supported. Images are EXIF-oriented, converted to RGB and resized with bicubic interpolation to a 32-pixel grid. Up to 384 image tokens count toward the 4,096-token total including question and options. Overlong requests are rejected without truncation.
- For `choice`, the encoder sorts IDs as strings (for example, `"10"` before `"2"`). The largest unrounded probability wins, with input order breaking exact ties. `score` uses the supplied level order starting at 0. `noul` uses `true`, then `false`. Where present, `confidence` and `probabilities` in `answers` are rounded to four decimal places. `raw` contains all unrounded probabilities. `usage.input_tokens` includes `image_tokens` and `output_tokens` is zero.
- Invalid rows return a fixed error code and a one-based line number, plus a validated `id` when available. The reader drains oversized rows and continues. For example, a repeated key on the second line produces this response.

```json
{"error":"duplicate_key","line":2}
```

| Exit | Meaning |
|---|---|
| 0 | All requests succeeded. |
| 1 | Setup, verification, inference or shutdown failed. Processing stops. |
| 2 | At least one invalid request, or a command-line usage error. |

Since 0.1.0 the CLI opens and reads `--file` and any `--image` once before loading the model.
An unreadable request file stops the process (1). An unreadable image gives `invalid_image_file`,
conflicting image sources give `invalid_images`, and files **over** 10 MiB now give
`image_too_large` for both paths and data URLs (2). Decode warnings, including some palette
PNG transparency tables, give `invalid_image`. JSON Lines continues after input errors such
as `invalid_json`, `invalid_choices` or `too_many_tokens`.

For `decide --file`, after the environment check, the CLI checks JSON syntax and `id`,
then image source conflicts and the local image file. It now also checks the request
structure, question count, image list, questions and options, then the data URL prefix,
Base64 syntax and size before CPU selection or model loading. These errors return one
JSON line and exit 2 without `ready`, even if CPU or model setup would also fail.
For example, two images take precedence over bad options, while bad options take
precedence over a malformed URL in a one-item list. The model still validates the
request, checks reserved tokens and token limits, and decodes and verifies images
(including dimensions). A truncated file with a valid signature can fail after
`ready`. `decide` with JSON Lines loads the model first and processes one line at a time.

Inspect `toolchain` in a new `build/native.json` for CMake's compiler and linker selections,
versions, hashes and Ninja's expanded compile and link commands. Keep the record local as
flags and paths can contain private information. On a host with strict memory accounting,
check `CommitLimit` and `Committed_AS` in `/proc/meminfo` if private mappings fail.

Import `classifier` from `torifuda.runtime` and use `with classifier(Path(source)) as model:`. Open one classifier per process and close it after use. Supply `model`, `state`, `questions` and optional `images` in Python. Leave out the CLI tracking `id`.

Each successful response contains `model`, `answers` and `usage`. Probabilities and scores in `answers` are rounded to four decimal places. Only the CLI echoes a valid tracking `id` and adds a one-based `line` to input errors. Errors have no `raw`.

| Interface | Success | Input error |
|---|---|---|
| Python `decide` | Response dictionary without `raw` | Raises `torifuda.protocol.Invalid` |
| Python `classify` | Pair `(response, raw)` with unrounded probabilities in the second dictionary | Raises `torifuda.protocol.Invalid` |
| Python `decide_many` | One `decide` dictionary per valid entry | `{"error": code}` at that position |
| Python `classify_many` | One dictionary per valid entry with an extra `raw` field | `{"error": code}` at that position |
| CLI `decide` and `batch` | One JSON line with `raw` and optional `id` | `error`, `line` and validated `id` when available |
| [Single HTTP](HTTP.md) | One response without `raw` or a separate image token count | Invalid input such as `{}` returns 400 with `{"error":"invalid_request"}` |
| [HTTP batch](HTTP.md#explicit-http-batches) | 1–8 ordered results | Check each item even on 200. A 504 gives no results. |

Keep PyTorch defaults at float32 on CPU. Open the classifier and call it outside CPU and CUDA autocast. Torifuda checks these settings at startup and before each decision. Exit any outer autocast or device context and restore the defaults before retrying. Do not change process-wide defaults during a call.

For repeated text and image decisions, keep one classifier open. Open it, make all decisions and close it on the same long-lived thread. If requests arrive on different threads, queue them for one dedicated worker or use a single CLI process with JSON Lines. Always serialize calls. Use a dedicated GPU and avoid starting unrelated CUDA work during a decision.

After a clean exit, reopening reuses the compute and transfer streams with fresh weights and decision caches. Reopening for every request can grow host memory usage. Rotating among live threads can retain additional CUDA workspaces even after those threads exit. This can leave too little room for the extra short-input cache and increase transfer traffic. Creating and joining a new thread for each request can also grow host memory usage. Monitor process memory and free VRAM. To reclaim process resources between batches, close the classifier normally and exit the process.

When returning from a long input to at most 768 tokens, Torifuda may restore the optional short-input cache. The BF16 cache needs 1,200 MiB. Even when free plus unused reserved memory reaches 2,048 MiB, a GPU with at least 1,200 but less than 1,712 MiB free first releases unused PyTorch cache blocks. If free memory still falls short of 1,712 MiB, Torifuda skips the extra slots for that request. This targets 512 MiB of headroom immediately after allocation. Free memory during inference varies with the input and allocator state.

Some native errors can terminate the entire process. Even the ordinary attention top-k path in the pinned Strata code can call `std::exit(1)` on a CUDA error. Python may never regain control, so exception handlers, `with` cleanup and HTTP 500 responses are not guaranteed. If the caller must stay available, run decisions in a child process and monitor both its exit status and the response to each request. Treat a missing response as a failure.

When an exception reaches Python, leave the `with` block. Python preserves the first exception and records failed cleanup steps in `__notes__`. The CLI reports these steps on stderr. A shutdown failure alone gives exit code 1. After interrupted initialization you can reopen in the same process if work has drained and release was confirmed. Torifuda refuses to reopen if synchronization or cleanup is uncertain. On a restart request or CUDA fault, exit the old process, check with `nvidia-smi` that its PID is gone and memory is free, then run `doctor --runtime-only` in a fresh process before starting again.

If inference stops after submitting a copy, the classifier holds the transfer buffers through
shutdown synchronization. Clearing exception frames does not make that classifier reusable.
If synchronization fails, buffers for outstanding transfers may remain allocated until the process exits.

## Classify several inputs together

Use CLI `batch` with a required `--batch-size` of 1–8 or Python `decide_many` and `classify_many` for 1–8 independent inputs. The example uses four. Torifuda computes each input independently, even when Q4 shares transfers. Questions within one input stay together. The same build, verified weights, consent to run model code and dedicated GPU requirements apply. This example uses a verified Q4 directory and writes `inputs.jsonl` in the working directory.

```bash
uv run --frozen --offline python - <<'PY' > inputs.jsonl
import json
from pathlib import Path
from torifuda.protocol import image_url

for name in ("example", "joint", "color"):
    item = json.loads(Path(name + ".json").read_bytes())
    item["id"] = name
    if name == "color":
        item["images"] = [image_url(Path("examples/red.png"))]
    print(json.dumps(item))
PY
uv run --frozen --offline torifuda batch --source "$CLEF2_Q4" --format q4 --batch-size 4 < inputs.jsonl
```

`batch` waits for `--batch-size` lines or EOF. This example reaches EOF with three inputs and four questions, so it returns three lines in input order. For an immediate reply after each line, use `decide`. A program driving the CLI should drain stdout and stderr concurrently and close stdin after the final line.

- Send one JSON object per line. Each line has the same limits, optional `id`, inline `images` and successful `raw` output as `decide`. Match responses by position even if IDs repeat. Single HTTP decisions take one input per request. An array in `state` is one input.
- An invalid line counts toward the group size. Its response contains `error`, a one-based `line` and the `id` when available and valid. Processing continues.

**Check the received stream.** Parse only complete, LF-terminated JSON lines. Match each position to the input, including errors and the final partial group. Check the count and exit status together. Expect 0 for all successes or 2 for a completed stream with input errors. A missing, extra or truncated line, an inconsistent status or an abnormal exit requires investigation.

On interruption, stderr may report the first line for which the sender could not confirm both the write and flush. A partial line or even a complete line may already have arrived. A native exit can leave no diagnostic. Python normally exits with status 1 on a fatal error. The line number cannot confirm delivery or tell you where to resume. Torifuda does not automatically rerun inference.

### Handle partial errors in Python

```bash
uv run --frozen --offline python - "$CLEF2_Q4" <<'PY'
import json
import sys
from pathlib import Path
from torifuda.runtime import classifier

item = json.loads(Path("joint.json").read_bytes())
other = {**item, "state": "I'd like to buy shoes."}
with classifier(Path(sys.argv[1]), format="q4") as model:
    first, bad, last = model.decide_many([item, {}, other])
    assert bad == {"error": "invalid_request"}
    print(first["answers"], last["answers"])
PY
```

Pass `decide_many` or `classify_many` a list of 1–8 request dictionaries. The methods validate and process the same shallow snapshot. **Leave the list, dictionaries and all nested values unchanged until the call returns.** A non-list, an empty list or more than eight entries raises `ValueError` before inference. Both methods return a list in input order. You can continue after an input error. If inference raises an exception, stop using the classifier and exit its context. As with single decisions, make calls from the same thread.

An input above 4,096 tokens including its image gets `too_many_tokens`. If only the sum exceeds the limit, the runtime splits the group in order. A single input or a one-item tail uses the usual single path.

With the standard Q4 cache, groups with at least two valid inputs after splitting try to share expert weight transfers within each layer. The 68 base slots stay in place. Torifuda releases the 16 optional short-input slots and uses 432 MiB for one layer. The next short single input restores those slots if space allows. BF16 and Q4 `large-base` run sequentially. Groups that cannot reserve the shared buffer also run sequentially. Torifuda never retries a GPU failure during inference.

Both standard and `large-recent` check free VRAM before and just after allocating the shared buffer.
If less than 1,024 MiB plus 128 KiB per token in the group remains, Torifuda releases the buffer
before inference and runs the group sequentially. Free space can change during inference.

### Combine the short cache and shared transfers on a large GPU (experimental)

With Q4 and `large-recent`, Torifuda groups valid inputs in order if each has at most 768 tokens including its image. When space permits, groups of two or more within 4,096 tokens keep 68 base and 76 short slots. Each missing expert transfers once per layer and group, including on the first call. No extra warm-up is required. An input of 769–4,096 tokens runs alone after the preceding group. The next short input tries to allocate the short cache again.

Use the `inputs.jsonl` above or try four inputs in Python. Successful `classify_many` entries include unrounded probabilities in `raw`. Use `decide_many` for answers and usage alone.

```bash
uv run --frozen --offline torifuda batch --source "$CLEF2_Q4" --format q4 \
  --expert-cache large-recent --batch-size 4 < inputs.jsonl
```

```bash
uv run --frozen --offline python - "$CLEF2_Q4" <<'PYTHON'
import json
import sys
from pathlib import Path
from torifuda.runtime import classifier

item = json.loads(Path("joint.json").read_bytes())
texts = ["Buy shoes", "Return a shirt", "Change my address", "Cancel the order"]
requests = [{**item, "state": text} for text in texts]
with classifier(Path(sys.argv[1]), format="q4", expert_cache="large-recent") as model:
    for reply in model.classify_many(requests):
        print(reply)
    print(model.cache_status, file=sys.stderr)
PYTHON
```

Allow 5,130 MiB for the short cache, 432 MiB for shared transfers and headroom of 1,024 MiB plus 128 KiB per token in the group. With 16 or zero short slots, requests run sequentially. Even with 76 slots, insufficient free space (`shared_space`), low headroom after allocation (`shared_headroom`) or an allocation failure (`shared_oom`) causes the group to run sequentially. Torifuda keeps the short cache and checks sharing again on the next group.

On the tested 4090 with sufficient free memory, try `large-recent` with four images already in hand. On a 12 GiB card use the standard cache.

### Choose a group size

For [HTTP](HTTP.md#choose-a-size-and-timeout), start with one or two for long inputs, BF16 or a shared server. The 120 seconds include waiting and the entire batch. Eight accepted inputs may time out and delay subsequent calls. Disable automatic retries.

Every input waits for its group. Use single decisions for an immediate reply. When images are already available, try four at a time and compare with eight if throughput matters more than the first reply. Input lengths and the first image can affect performance.

## Test and troubleshoot

Run the CPU tests after syncing dependencies. They require no weights or GPU.
The [HTTP tests](HTTP.md#lifecycle) start child processes on temporary 127.0.0.1 ports
and include a ten-second upload timeout.

```bash
uv run --frozen --offline python -m unittest discover -s tests -v
```

The first command below needs a build and the target GPU. The second also needs verified weights and consent. It checks text, both images, question assembly with a shared tokenizer and processor, cache transitions and context limits.

```bash
uv run --frozen --offline python tests/native_smoke.py
uv run --frozen --offline python tests/model_smoke.py "$CLEF2_SRC" -v
```

`tests/isa_smoke.py` checks BF16 staging through all 256 expert rows and compares
CPU and GPU projections. Run it for each supported `--cpu-isa`. The model test
checks the requested CPU path before importing PyTorch. It compares short, long
and repeated decisions with the optional cache disabled and with a simulated
allocation failure. The normal test also works when no extra slots are available.
On a dedicated setup with sufficient VRAM, add `--require-extra` to require the
return of 5 BF16 or 16 Q4 slots on a short request after 4,096 tokens.

### Optional GPU regression test for batches

Run from the source root after building and verifying the weights with consent. Use the lines
for the formats you have. Set `CLEF2_Q4` to the standalone Q4 directory and `CLEF2_SRC` to the BF16 source.

```bash
uv run --frozen --offline python tests/batch_smoke.py "$CLEF2_Q4" --format q4 --require-sharing
uv run --frozen --offline python tests/batch_smoke.py "$CLEF2_Q4" --format q4 --expert-cache large-recent
uv run --frozen --offline python tests/batch_smoke.py "$CLEF2_SRC" --format bf16
```

The test compares `classify_many` and `decide_many` with single requests on the same GPU,
precision and cache profile. It covers groups of two and eight, a partial group with an invalid
input, text, the bundled red image, a synthetic blue image and a return from 769 to 768 tokens.
Each row reports successful inputs (`valid`), individual `errors`, `questions` and the count
of unrounded candidate probabilities compared bit for bit (`fp32`). For `decide_many` the
test observes these probabilities internally.

`path=shared` requires all 40 layers and actual transfers into the same pool.
`fallback` indicates sequential recovery and `serial` covers single requests and BF16.
The `decline` case simulates insufficient space. The next case, `retry`, restores normal admission.
Look for `skipped` when the control is unavailable and `unshared` for unforced fallbacks and their reasons.
With `--require-sharing`, any unforced fallback in a Q4 group fails the test.
The large-cache example omits that flag because a 12 GiB card can drop to 16 slots.

For the experimental 128-slot check only, use a GPU with enough free space. This compares
standard Q4 singles with singles on a fresh 128-slot classifier, then checks that each valid
input goes through all 40 layers individually with both batch APIs. Expect `serial`.
The test rejects `--require-sharing` for this profile.

```bash
uv run --frozen --offline python tests/batch_smoke.py "$CLEF2_Q4" --format q4 --expert-cache large-base
```

### Further checks

For the GPU failure tests without weights, follow the build instructions in [native_lifecycle.cpp](tests/native_lifecycle.cpp) and run `"$BUILD/lifecycle"`. Set `BUILD` to the absolute path under `build/` selected by `directory` in `build/native.json`. The test executable simulates CUDA failures and checks rollback and reinitialization. Set `CUDART` to the absolute file path in `cuda.library` in `build/native.json`.

If startup fails, check `doctor`, the pinned revision and free VRAM. Keep the selected build directory, the virtual environment, the CUDA libraries and the verified source available. Reverify a moved or changed source.

## Support

Once the issue tracker is open, report reproducible problems with the tested configuration in **Torifuda's own GitHub Issues**. Include the Torifuda revision, GPU model, software versions and a minimal example using synthetic data. Remove private inputs, weights and local paths. Support is best effort. We cannot promise response times or individual setup help.

Keep suspected vulnerabilities out of public issues. Use **Security → Report a vulnerability** on the Torifuda repository when available. If private reporting is unavailable, wait for a private channel before sharing details.

## License and development

Copyright © 2026 KotaroFurukawa. Torifuda's original code, documentation and examples use the [MIT License](LICENSE). The Qwen4 tokenization pattern uses [Apache-2.0](LICENSES/clef-2-LICENSE.txt). See [third-party notices](THIRD_PARTY_NOTICES.md) for the sources and changes.

Torifuda is an independent project. The maintainer handles Torifuda reports and checks whether a problem also occurs upstream before contacting other projects. AI coding agents assisted with implementation and testing. For the initial release, validation included regression tests, text and image comparisons and a continuous one-hour run on an RTX 3060. A separate AI agent reviewed the initial release code and evidence. That review excludes subsequent changes.
