# Torifuda v0.4.0 Pre-release

[日本語](CHANGELOG.ja.md) · [Upgrade guide](README.md#upgrade-from-v030-or-v020) · [HTTP examples](HTTP.md#local-operations)

## Changes since v0.3.0

- **Upgrade**. Stop the old process. Native API 4 replaces API 3. Sync dependencies, rebuild both libraries and verify your existing weights before restarting. The model revision, Strata pin and weight formats are unchanged. No reconversion is needed.
- **Local HTTP**. Use GET on `/health`, `/v1/models`, `/props` and `/metrics` for readiness, capabilities, limits and counters. POST the decision JSON to `/v1/systemone/count_tokens` to check the input without inference. Both POST routes allow 4,096 tokens including the image. A count uses the same queue and reserves no future slot.
- **Clients**. Use either `files` or `images` for one PNG or JPEG data URL. Supplying both returns 400. Two Go SDKs can query the server or submit images as described in the HTTP guide. Model metadata advertises vision. A 405 response includes `Allow`. The server releases the upload timer reference after each request.
- **Inference**. The mixer consumes the BF16 projection directly, saving a separate FP32 copy. For single Q4 decisions above 768 tokens, expert weight preparation uses four threads instead of six. BF16 keeps four up to 768 tokens and six above that.

The server listens on 127.0.0.1 only. Send one uncompressed input per request. Use CLI or Python for batches. There is no chat generation. At the eight-connection limit an extra connection may receive 503 or close. Disable automatic retries. After a timeout or disconnect, work may still finish.
