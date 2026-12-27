# Torifuda v0.5.0 Pre-release

[日本語](CHANGELOG.ja.md) · [Upgrade guide](README.md#upgrade-from-v040-v030-or-v020) · [HTTP examples](HTTP.md#explicit-http-batches)

## Changes since v0.4.0

- Send 1–8 ready inputs to `POST /v1/systemone/batch` on 127.0.0.1. Existing SDKs still use one input per call. Separate requests never merge. Check `max_batch_size` in `/props` and inspect every result even on 200. Correct and resubmit only invalid items.
- The 120 seconds include queue time and the whole job. A batch delays later calls. A 504 returns no results, including finished items. Started work continues after timeout or disconnect. Disable automatic retries.
- `/metrics` counts a batch as one job. `torifuda_batch_items_completed_total` and `torifuda_batch_items_failed_total` count items in completed lists.
- Use `doctor --q4-parent` with an existing directory to compare free bytes with the logical file total. Allow for filesystem overhead even with zero shortfall. The check reserves no space.
- Check `state` nesting consistently before and after inference. An extremely deep input could previously stop the classifier. The limit is 1,000 nested objects and arrays.
- Rebuild both API 4 libraries and verify existing weights. No reconversion is needed. OpenMP defaults are unchanged. See the README before trying the optional GNU setting `GOMP_SPINCOUNT=5000`.

## v0.4.0 changes since v0.3.0

- **Upgrade**. Stop the old process. Native API 4 replaces API 3. Sync dependencies, rebuild both libraries and verify your existing weights before restarting. The model revision, Strata pin and weight formats are unchanged. No reconversion is needed.
- **Local HTTP**. Use GET on `/health`, `/v1/models`, `/props` and `/metrics` for readiness, capabilities, limits and counters. POST the decision JSON to `/v1/systemone/count_tokens` to check the input without inference. Both POST routes allow 4,096 tokens including the image. A count uses the same queue and reserves no future slot.
- **Clients**. Use either `files` or `images` for one PNG or JPEG data URL. Supplying both returns 400. Two Go SDKs can query the server or submit images as described in the HTTP guide. Model metadata advertises vision. A 405 response includes `Allow`. The server releases the upload timer reference after each request.
- **Inference**. The mixer consumes the BF16 projection directly, saving a separate FP32 copy. For single Q4 decisions above 768 tokens, expert weight preparation uses four threads instead of six. BF16 keeps four up to 768 tokens and six above that.
