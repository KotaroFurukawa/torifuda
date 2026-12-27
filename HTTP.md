# Local SystemOne API

**Torifuda v0.5.0 Pre-release** listens only on 127.0.0.1. It defaults to BF16 and automatic CPU selection.
For a verified Q4 pack replace `--source "$CLEF2_SRC"` below with `--format q4 --source "$CLEF2_Q4"`.
To choose a CPU path add `--cpu-isa avx2` or `--cpu-isa avx512` at startup. For Q4, choose an [expert cache](README.md#expert-cache-at-startup) at startup with `--expert-cache`. Restart to change these settings. HTTP requests cannot override them.

After the [build and verification](README.md), start one process on a dedicated GPU.

v0.4.0, v0.3.0 and v0.2.0 users can [reuse verified weights](README.md#upgrade-from-v040-v030-or-v020) after rebuilding and repeating verification. The decision response format is unchanged. A single decision takes one input with up to 64 questions. See [explicit HTTP batches](#explicit-http-batches) for multiple inputs.

```bash
uv run --frozen --offline torifuda serve --source "$CLEF2_SRC" --port 8000
```

Wait for `ready` on stderr. From another terminal in the same directory, try the question without an image.

```bash
curl --noproxy '*' -sS -H 'Content-Type: application/json' \
  --data-binary @color.json http://127.0.0.1:8000/v1/systemone
```

Then attach a red square. Only the client reads the file.

```bash
uv run --frozen --offline python - <<'PY' | curl --noproxy '*' -sS \
  -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8000/v1/systemone
import base64, json
from pathlib import Path
record = json.loads(Path("color.json").read_bytes())
record["images"] = ["data:image/png;base64," + base64.b64encode(Path("examples/red.png").read_bytes()).decode()]
print(json.dumps(record))
PY
```

Example BF16 response for red

```json
{"model":"Cloudflare/clef-2","answers":{"color":{"type":"choice","choice":"red","confidence":0.998,"probabilities":{"red":0.998,"blue":0.002}}},"usage":{"input_tokens":193,"output_tokens":0}}
```

## Compatibility

Use `POST /v1/systemone`, UTF-8 JSON with Content-Length. The service implements a subset
of [Cloudflare](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/joint_schema_model.py) with data URLs from [OpenJev](https://jev-skills.github.io/openjev-multimodal/api). It does not implement their full services.

| Field | Accepted or returned |
|---|---|
| model | Defaults to `Cloudflare/clef-2`. HTTP also echoes `jev-latest` and `openjev-latest` as aliases of this same fixed local model. No downloading or switching. |
| state, questions | String, object or array and 1–64 named questions. Each choice has 2–128 string criteria. Try [joint.json](joint.json). The full request including the image must fit in 4,096 tokens. |
| images | Omit, send an empty array or send one PNG/JPEG data URL in an array. No paths, remote URLs or video. |
| answers | Keyed by question ID. For `choice`, the ID with the highest unrounded probability wins. Confidence is that probability, with both confidence and distribution rounded to four decimals. No entropy calculation. |
| usage | Total input including image tokens counted once, zero output tokens. CLI and Python also break out image tokens. Token counts also include an image breakdown. Decisions omit timings and raw probabilities. |

An invalid request such as `{}` returns HTTP 400 and `{"error":"invalid_request"}`. CLI tracking
`id` and `raw` are rejected. A wrong route gives 404, wrong media type 415, oversized body 413.
The limit is 16 MiB. Use a non-browser client with a loopback Host and no Origin.
There is no authentication, TLS or access log. Use only on a trusted host and never forward the port.

## Local operations

Available since v0.4.0. The server also releases the upload timer reference after each request. All share the decision endpoint's 127.0.0.1, Host and Origin restrictions. The server starts listening after loading and any warm-up. Wait for `ready` on stderr.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/health
curl --noproxy '*' -fsS -H 'Content-Type: application/json' \
  --data-binary @color.json http://127.0.0.1:8000/v1/systemone/count_tokens
```

| GET without a body | Response |
|---|---|
| `/health` | 200 and `{"status":"ok"}` when serving, even during inference or with a full queue. This does not guarantee a free slot or test GPU health. |
| `/v1/models` | One fixed model ID with `decisions` and `vision` capabilities. The model and `/props` report `modalities.vision=true`. Model architecture lists text and image inputs and text output. No chat generation or model switching. |
| `/props` | Package version (null if unavailable), precision, CPU ISA, startup cache configuration, input and connection limits, and timeouts. |
| `/metrics` | Prometheus text format. No request bodies, file paths or per-user data. |

A wrong method on a known route returns 405 with `Allow` (`GET` above, `POST` for single decisions, batches and token counts). Unknown routes return 404.

GET requests skip the decision queue but share the connection limit. At that limit or during shutdown, expect a possible 503 or disconnect. Metrics cover one process. `torifuda_running` and `torifuda_waiting` report active and queued jobs. `torifuda_completed_total` and `torifuda_failed_total` count successes and failures of started single decisions, batches and token checks. `torifuda_duration_seconds_sum` and `torifuda_duration_seconds_count` give total execution seconds and sample count. They exclude queue time, rejections before execution and response delivery. Work already started counts when it finishes, even after a disconnect or 504.

`POST /v1/systemone/count_tokens` takes the same JSON, queue, timeout, encoding and image preprocessing as a decision. It skips inference and returns `model` and `usage`. The total `input_tokens` includes `image_tokens`. Single decisions and token counts accept up to 4,096 tokens including images. Longer inputs get 400 `too_many_tokens`. Counting neither reserves a slot nor caches input for the next decision.

Each input accepts `files` as an alias for `images`. Sending both, even as empty arrays, gives `invalid_images`. Single decisions and counts return 400. A batch marks only the affected item. Supply at most one PNG or JPEG data URL. Audio and multipart are unsupported. A `state` deeper than 1,000 nested objects or arrays gives `invalid_request` (400 for a single decision or count, an item error for a batch). If parsing the JSON itself fails, the whole request gets 400.

## Explicit HTTP batches

Torifuda v0.5.0 adds this extension. Use the single-input route with the published v0.4.0 or existing SDKs. Check that `GET /props` reports `max_batch_size` of 8. With the server running, try this from the project root in another terminal. It classifies text and an image independently and returns them in order.

```bash
uv run --frozen --offline python - <<'PY'
import base64, http.client, json
from pathlib import Path

text = json.loads(Path("example.json").read_bytes())
text.pop("id", None)
photo = json.loads(Path("color.json").read_bytes())
photo["images"] = ["data:image/png;base64," + base64.b64encode(Path("examples/red.png").read_bytes()).decode()]
body = json.dumps({"requests": [text, photo]}).encode()
conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=135)
try:
    conn.request("POST", "/v1/systemone/batch", body, {"Content-Type": "application/json"})
    reply = conn.getresponse()
    data = reply.read()
    if reply.status != 200:
        raise RuntimeError(reply.status)
    results = json.loads(data)["results"]
    if len(results) != 2:
        raise RuntimeError("Incomplete batch response")
    for i, item in enumerate(results):
        print(i, item.get("error") or item["answers"])
finally:
    conn.close()
PY
```

- Send only `{"requests":[…]}` to `POST /v1/systemone/batch`. Supply 1–8 single-decision objects, each with 1–64 questions, at most one image and up to 4,096 tokens including the image. Inputs have separate contexts.

### Check the response before retrying

| HTTP | Result and next step |
|---|---|
| 200 | Check the length and every position of `{"results":[…]}`. Each holds a single result or an error such as `{"error":"too_many_tokens"}` for a 4,097-token input. Even all items can fail. Fix and resubmit only failed inputs. |
| 400 | Fix the whole request. Malformed JSON gives `invalid_json`, duplicate keys at any depth give `duplicate_key`, a non-object root gives `invalid_request`, and an object with extra keys, a missing or invalid array or a count outside 1–8 gives `invalid_batch`. For `batch_images_too_large`, split the images across requests. |
| 413 | Reduce the body. The 16 MiB limit includes JSON and Base64 and applies before checking image totals. |
| 503 | Check readiness and available queue space before sending more work. |
| 504 | `decision_timeout` returns no results, even for finished items. See below before resubmitting. |
| 500 | A fatal processing error stops the server. Check the process and GPU before restarting. |

The same Host, Origin, encoding and transfer rules apply. An image over an individual limit fails its item. Among inputs passing structural and image header checks, the totals must fit in 10 MiB after Base64 decoding and 24 million original pixels. Count even images that later fail full decoding or whose text later fails token checks. Either excess rejects the entire request before inference. For example, two otherwise valid images just over 5 MiB each can exceed the total inside a 16 MiB body.

### Choose a size and timeout

**Eight inputs of 4,096 tokens each is an admission limit. Completion within 120 seconds is not guaranteed.** All routes share eight connections. Upload within ten seconds. One batch uses one of four waiting slots shared with single decisions and counts. The 120 seconds start at queue admission after upload and include FIFO waiting and the whole job. Separate calls never merge. Even a short request behind a batch must wait for the entire batch.

Start with one or two inputs for long text, BF16, cold weights or a shared server. Try four for ready short inputs. Compare eight only when the extra wait is acceptable. In one warm standard Q4 test on an RTX 3060 (ten trials per size with mixed text and images), median response time for a short decision went from about 0.49 s alone to 1.64, 2.77 and 4.63 s behind batches of two, four and eight. These are workload examples. Worst-case times are unknown.

Expiry cancels queued work. Disconnecting alone leaves it eligible to run. Once started, the whole batch runs through a timeout, disconnect or shutdown. A client can time out first. Allow for upload and response delivery (the example uses 135 s), disable automatic retries and treat missing results as unknown. If duplicate work is acceptable, check the server load and retry in smaller groups.

Standard Q4 groups valid inputs in order up to 4,096 tokens per group and shares expert transfers when possible. With `large-recent`, sharing also requires each input to fit in 768 tokens and all 76 short slots. BF16, `large-base` and groups without enough space run serially. Inference failures never trigger a serial retry.

In `/metrics`, a completed result list counts as one successful job. The counters `torifuda_batch_items_completed_total` and `torifuda_batch_items_failed_total` count successful and invalid items. Whole-request failures add no item counts. Duration mixes single decisions, batches and counts with one sample per started job on completion. Compare averages only for similar workloads.

## Answer types

All interfaces accept the same three question types. Mix them in `questions`.
Use nonblank string instructions or omit them to use the question ID.

- `{"type":"choice","criteria":{"a":"Refund","b":"Other"}}` returns a selected ID and the distribution above.
- `{"type":"noul","instructions":"Does the buyer want a refund?"}` returns the probability of true as `noul`. Optionally supply one or both of `true`, `false` in a criteria object. The pinned model provides defaults.
- `{"type":"score","criteria":["Low","Normal","High"]}` returns the expected zero-based index as `score`, the highest probability as `confidence`, a numbered `legend` and per-index probabilities. Provide 2–64 ordered strings.

These use the unrounded distribution for computation. The final numbers are rounded to four decimals.
For unrounded probabilities, use CLI `raw`, Python `classify` (the second item of the pair)
or `classify_many` (`raw` on successful entries). Python `decide` and `decide_many` omit them.
HTTP responses never include CLI tracking `id` or error `line` fields.
Structured instructions and null option descriptions are unsupported.

## Using existing clients

Use a separate client environment with no proxy, real API keys or model overrides. Set the server root URL without `/v1/systemone`.

With [systemone-client 0.1.0](https://pypi.org/project/systemone-client/0.1.0/), change only the base URL and omit the model.

```python
from systemone import Choice, Client

with Client(base_url="http://127.0.0.1:8000") as client:
    reply = client.system_one(
        state="Please refund the duplicate charge.",
        questions={"team": Choice(instructions="Which team?", criteria={"z": "Support", "a": "Billing"})},
    )
    print(reply.choices["team"].choice, reply.usage.input_tokens)
```

For an image with [typesafe-sdk 0.7.6](https://pypi.org/project/typesafe-sdk/0.7.6/), pass `images` in JSON instead of using `assets`. The SDK also sends the dummy key in a request header. This example sets a client timeout longer than the server's response deadline and disables compression and retries.

```python
import base64
from pathlib import Path
from typesafe_sdk import Choice, RetryPolicy, TypeSafeClient

url = "data:image/png;base64," + base64.b64encode(Path("examples/red.png").read_bytes()).decode()
with TypeSafeClient(
    base_url="http://127.0.0.1:8000", api_key="unused-local-test",
    compression=False, retry=RetryPolicy(max_retries=0), timeout=135.0,
) as client:
    reply = client.system_one(
        state="",
        questions={"color": Choice(instructions="画像の主な色を選んでください。", criteria={"red": "赤", "blue": "青"})},
        extra_body={"images": [url]},
    )
    print(reply.choices["color"].choice, reply.choices["color"].confidence)
```

Here is the same text with `AsyncClient`. For the image example, use `AsyncTypeSafeClient` with `async with` and `await client.system_one(...)` inside an `async def`.

```python
import asyncio
from systemone import AsyncClient, Choice

async def main():
    async with AsyncClient(base_url="http://127.0.0.1:8000", timeout=135.0) as client:
        reply = await client.system_one(
            state="Please refund the duplicate charge.",
            questions={"team": Choice(instructions="Which team?", criteria={"z": "Support", "a": "Billing"})},
        )
        print(reply.choices["team"].choice, reply.usage.input_tokens)

asyncio.run(main())
```

Use [jev-systemone 0.1.1](https://www.npmjs.com/package/jev-systemone/v/0.1.1) in a Node ES module (`.mjs`). Its timeout is in milliseconds.

```javascript
import { JevClient } from "jev-systemone";

const client = new JevClient({
  baseURL: "http://127.0.0.1:8000", apiKey: "unused-local-test",
  timeout: 135000, retry: { maxRetries: 0 }
});
const reply = await client.systemOne({
  state: "Please refund the duplicate charge.",
  questions: { team: {
    type: "choice", instructions: "Which team?", criteria: { z: "Support", a: "Billing" }
  } }
});
console.log(reply.answers.team.choice, reply.usage.input_tokens);
```

### Direct connection tests

We connected each client directly to BF16 and standalone Q4 on an RTX 3060 with development build `b8a1b42`, Python 3.12 and Node 24.24.0. We started with just the server URL and any required dummy key. All clients handled string, object and array `state`, mixed `choice`, `noul` and `score` questions and non-ASCII question IDs. Other versions and hosted services are untested.

| SDK | Defaults that worked | Settings and limits |
|---|---|---|
| systemone-client 0.1.0 sync and async | Omit the model for text and joint questions. 30 seconds per HTTP operation | No `images` argument. Rejects an 11-level score before sending. No automatic retry |
| typesafe-sdk 0.7.6 sync and async | `jev-latest`, short text and an 11-level score. Decodes level IDs as integers. 10 seconds per HTTP operation | Send PNG and JPEG via `images` in `extra_body`. Set `compression=False` for text and images. Uncompressed `assets` use multipart and get 415 |
| jev-systemone 0.1.1 | `jev-latest`, text and joint questions. 10 seconds per `fetch` | Rejects an 11-level score before sending. `systemOne` drops `images` and can return 200 for text alone. Do not use this call for images |

When zstd is available, TypeSafe defaults to compressing bodies of 1,024 bytes or more. This gives 400 for long text and images. Structured instructions and null choice descriptions also give 400. TypeSafe and JavaScript retry eligible failures up to twice. TypeSafe also checks a 30-second elapsed time limit when deciding to retry. In mock tests a timeout caused a decision to run twice. Disable retries as shown above to avoid duplicates.

`joint.json` asks two questions about one input. With an SDK, send separate inputs in separate calls. An array in `state` still gives one response. For the BF16 return example, the CLI gave `0.9961891770362854` in `raw.intent.return`. Both `model.decide()` and HTTP gave `0.9962` in `answers.intent.probabilities.return`. Remove the CLI `id` before posting.

### Go clients

With Go 1.27.5 and a mock classifier on loopback, both SDKs sent structured `state`, mixed choice, score and noul questions, and one image. We checked decoded keys and probabilities. Use `http://127.0.0.1:8000` and keep external URLs and real API keys out of the client environment.

- [go-llama.cpp/systemone](https://pkg.go.dev/github.com/zchee/go-llama.cpp/systemone) (`8ce4d215ea63`) used `Evaluate` with `llama.WithNoRetry()`. Setting both `Files` and `Images` failed before sending. Two images or an unsupported model returned HTTP 400.
- [sysone](https://pkg.go.dev/github.com/tsai-danny/sysone) (`8443d7c32e21`) handled `WithJSONState`, images via `WithImages(...).WithTextState(...)`, and `Health`, `Models` and `Props`. Use GET directly for fields the SDK omits.

## Lifecycle

- If startup fails, check stderr and the exit code. Exit before `ready` means startup failed or was interrupted. Check `ss -ltn 'sport = :8000'` and look for another process loading on that port. A loading server does not yet appear as a listener. If the port is occupied, choose a free one or use `--port 0` and update the client URL.
- For missing consent, read the model code and follow the [verification steps](README.md#prepare-the-original-bf16-release) only if you trust it. For a GPU error, run `uv run --frozen --offline torifuda doctor --runtime-only` and check visibility, capability 8.6 or 8.9 (experimental RTX 4090), and at least 11 GiB free.
- Stop with Ctrl+C or send SIGTERM to the server. Once the old process has exited and released the GPU, rerun the command at the top with the same port and wait for a new `ready`.

Torifuda reserves the loopback port before loading Torch and starts listening after model
setup and any `--warm` prefetch. Wait for the JSON `ready` line on stderr. With `--port 0`,
use the port in that line. One thread loads the model, runs one request at a time and closes it.

The server sends `ready` once. Its `gpu` and `expert_cache` fields describe startup. The server
no longer writes cache changes to stderr, even with a large profile. Decision responses omit cache
state. To inspect it after a decision, run the classifier in Python and read `model.cache_status`
inside its context. Keep reading the server's stderr until exit to collect any errors.

| Stage | Limit and behavior |
|---|---|
| Connections | Eight at once, one request per connection. An extra connection may get a 503 with an empty body or disconnect. |
| Upload | Ten seconds in total from the start of request handling, including headers, plus a ten-second idle timeout. A body timeout gives 408 `upload_timeout` when a reply is possible. An early EOF gives 400 `incomplete_body`. A timeout before the body can simply close the connection. |
| Queue | Four complete bodies can wait in order of admission. A full queue gives 503 with `{"error":"unavailable"}`. Handle a disconnect even when expecting JSON. |
| Response | The 120-second budget starts at queue admission and includes the decision. Expiry gives 504 `decision_timeout` and releases any queued body and slot. |

The owner checks for a stop and checks the monotonic deadline under the queue lock just after
dequeue. Passing this check starts the decision, including input validation. A running decision
finishes once even after timeout, disconnect or shutdown. Disconnecting alone does not cancel
queued work. Retrying can run the same decision again.

Stop with Ctrl+C or SIGTERM. During startup the server checks for a stop after imports,
after classifier setup and between prefetch tensors. Verification, model loading or a tensor
read already in progress can delay exit. A stop observed during startup suppresses `ready`.
Shutdown rejects queued work with 503, drains the active decision and waits for handlers to
close. A fatal decision failure gives 500 when possible and stops the process. A native
CUDA error can terminate the server before Python can clean up or send a response.
Monitor the server process and treat a missing response as failure. Check the GPU before restarting.
