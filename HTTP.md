# Local SystemOne API

After the [build and verification](README.md), start one process on a dedicated GPU.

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
| state, questions | String, object or array and 1–64 named questions. Each choice has 2–128 string criteria. Try [joint.json](joint.json). Same limits as the CLI. |
| images | Omit, send an empty array or send one PNG/JPEG data URL in an array. No paths, remote URLs or video. |
| answers | Keyed by question ID. Choice is the maximum unrounded probability. Confidence is that probability, with both confidence and distribution rounded to four decimals. No entropy calculation. |
| usage | Total input including image tokens counted once, zero output tokens. CLI and Python also break out image tokens. No timings or raw probabilities over HTTP. |

An invalid request such as `{}` returns HTTP 400 and `{"error":"invalid_request"}`. CLI tracking
`id` and `raw` are rejected. A wrong route gives 404, wrong media type 415, oversized body 413.
The limit is 16 MiB. Use a non-browser client with a loopback Host and no Origin.
There is no authentication, TLS or access log. Use only on a trusted host and never forward the port.

## Answer types

All interfaces accept the same three question types. Mix them in `questions`.
Use nonblank string instructions or omit them to use the question ID.

- `{"type":"choice","criteria":{"a":"Refund","b":"Other"}}` returns a selected ID and the distribution above.
- `{"type":"noul","instructions":"Does the buyer want a refund?"}` returns the probability of true as `noul`. Optionally supply one or both of `true`, `false` in a criteria object. The pinned model provides defaults.
- `{"type":"score","criteria":["Low","Normal","High"]}` returns the expected zero-based index as `score`, the highest probability as `confidence`, a numbered `legend` and per-index probabilities. Provide 2–64 ordered strings.

These use the unrounded distribution for computation. The final numbers are rounded to four decimals.
Use the CLI for raw probabilities. We omit unverified features such as structured instructions and null option descriptions.

## Lifecycle

Torifuda reserves the loopback port before loading Torch and starts listening after model
setup and any `--warm` prefetch. Wait for the JSON `ready` line on stderr. With `--port 0`,
use the port in that line. One thread loads the model, runs one decision at a time and closes it.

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
