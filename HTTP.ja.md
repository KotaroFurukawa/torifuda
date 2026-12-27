# ローカル SystemOne API

**Torifuda v0.5.0 Pre-release** は 127.0.0.1 だけで待ち受けます。既定は BF16 と CPU 自動選択です。
検証済み Q4 では下の起動例の `--source "$CLEF2_SRC"` を `--format q4 --source "$CLEF2_Q4"` に替えます。
CPU を指定するには起動時に `--cpu-isa avx2` または `--cpu-isa avx512` を加えます。Q4 の [Expert キャッシュ](README.ja.md#起動時の-expert-キャッシュ選択)は起動時の `--expert-cache` で選びます。変更には再起動が必要です。HTTP の要求ごとには指定できません。

[構築と検証](README.ja.md)を済ませ、専用 GPU で 1 プロセスだけ起動します。

v0.4.0・v0.3.0 または v0.2.0 からは[移行手順](README.ja.md#v040v030-または-v020-からの移行)に従って再構築・再検証し、同じ重みを使えます。判定の応答形式は変わりません。単独判定は 1 入力、最大 64 問です。複数入力は[明示バッチ](#明示的な-http-バッチ)を参照してください。

```bash
uv run --frozen --offline torifuda serve --source "$CLEF2_SRC" --port 8000
```

標準エラーに `ready` が出たら、同じディレクトリで別の端末を開き、画像なしで送信します。

```bash
curl --noproxy '*' -sS -H 'Content-Type: application/json' \
  --data-binary @color.json http://127.0.0.1:8000/v1/systemone
```

次に赤い画像を付けます。画像ファイルを読むのはクライアントだけです。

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

赤を送ったときの BF16 応答例

```json
{"model":"Cloudflare/clef-2","answers":{"color":{"type":"choice","choice":"red","confidence":0.998,"probabilities":{"red":0.998,"blue":0.002}}},"usage":{"input_tokens":193,"output_tokens":0}}
```

## 運用 API

v0.4.0 で以下の機能を追加しました。要求ごとにアップロード用タイマーへの参照も解放します。すべて 127.0.0.1 限定で、通常の判定と同じ Host・Origin 制限があります。モデルの準備と予熱が終わるまで待ち受けません。起動時は標準エラーの `ready` を確認してください。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/health
curl --noproxy '*' -fsS -H 'Content-Type: application/json' \
  --data-binary @color.json http://127.0.0.1:8000/v1/systemone/count_tokens
```

| 本文なしの GET | 取得できる内容 |
|---|---|
| `/health` | 受付可能なときに 200 と `{"status":"ok"}`。実行中や待ち行列が満杯でも応答できます。空き枠や GPU の健全性は保証しません。 |
| `/v1/models` | 固定モデル 1 件の ID と `decisions`・`vision`。一覧と `/props` は `modalities.vision=true` を返します。一覧の `architecture` は文章・画像入力、文章出力です。チャット生成や切り替えはありません。 |
| `/props` | パッケージ版（取得できないときは null）、精度、CPU 命令セット、起動時のキャッシュ設定、入力・接続・期限の上限。 |
| `/metrics` | Prometheus テキスト形式。本文、パス、利用者別の情報を記録しません。 |

既知の経路でメソッドが違う場合は 405 と `Allow`（上記は `GET`、単独判定・バッチ・トークン確認は `POST`）を返します。未知の経路は 404 です。

GET は判定の順番を待ちません。接続枠は共通です。停止中や接続上限では 503 または切断になり得ます。集計の単位は 1 プロセスです。`torifuda_running` と `torifuda_waiting` は実行中と待機中の件数。`torifuda_completed_total` と `torifuda_failed_total` は処理を開始した単独判定・バッチ・トークン確認の成功と失敗、`torifuda_duration_seconds_sum` と `torifuda_duration_seconds_count` は処理時間の合計秒と件数です。待ち時間、開始前の拒否、応答の送信成否は含みません。開始後に切断や 504 があっても、完了時に処理結果を数えます。

`POST /v1/systemone/count_tokens` は判定と同じ JSON、待ち行列、期限、符号化、画像処理を使い、推論を省きます。`model` と `usage` を返し、`input_tokens` は総数、`image_tokens` は内数です。単独判定と計数は画像込みで 4,096 トークンまで受け付け、超過時は 400 `too_many_tokens`。次の判定枠の予約や入力の再利用はありません。

各入力で `images` の別名に `files` を使えます。両方の指定は空配列でも `invalid_images` です。単独判定と計数では 400、バッチではその入力のエラーになります。PNG または JPEG のデータ URL を最大 1 件に限ります。音声と multipart は対象外です。`state` のオブジェクトと配列が合わせて 1,000 階層を超えると `invalid_request` になります。単独判定と計数は 400、バッチは入力ごとのエラーです。JSON 自体を解析できない場合は要求全体が 400 です。

## 互換範囲

`POST /v1/systemone` に Content-Length 付きの UTF-8 JSON を送ります。
[Cloudflare](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/joint_schema_model.py) の一部と [OpenJev](https://jev-skills.github.io/openjev-multimodal/api) の画像データ URL に対応します。

| 項目 | 受け付ける内容と応答 |
|---|---|
| model | 既定は `Cloudflare/clef-2`。HTTP では `jev-latest` と `openjev-latest` も別名として受け取り、その名を返します。同じ固定モデルを使い、取得や切替は行いません。 |
| state, questions | 文字列・オブジェクト・配列のいずれかと、名前付き設問 1〜64 問。choice は文字列候補 2〜128 個です。[joint.json](joint.json) を送れます。画像を含む合計は 4,096 トークン以内です。 |
| images | 省略、空配列、PNG/JPEG データ URL 1 個の配列。パス、外部 URL、動画は開きません。 |
| answers | 設問 ID ごとに返します。`choice` では丸め前確率が最大の選択肢を返します。confidence はその確率で、各候補の確率とともに小数 4 桁に丸めます。エントロピーは使いません。 |
| usage | 画像分を 1 回数えた総入力と出力 0。画像の内数は CLI、Python と HTTP のトークン確認で取得できます。HTTP には時間や丸め前の値を含めません。 |

例として `{}` なら HTTP 400 と `{"error":"invalid_request"}` を返します。CLI の追跡用 `id` や
`raw` の指定も拒否します。経路違いは 404、形式違いは 415、本文の 16 MiB 超過は 413 です。
ブラウザ以外からループバックの Host で Origin を付けずに送ってください。
認証・TLS・アクセスログはありません。信頼できるホストだけで使い、ポート転送はしないでください。

## 明示的な HTTP バッチ

v0.5.0 で追加した Torifuda 独自拡張です。公開 v0.4.0 と既存 SDK では単独の経路を使います。起動後に `GET /props` の `max_batch_size` が 8 であることを確認してください。別の端末からプロジェクト直下で次の例を実行すると、文章と画像を別々に判定し、同じ順序で返します。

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

- `POST /v1/systemone/batch` は `{"requests":[…]}` だけを受け付けます。配列は 1〜8 件で、各要素は単独判定と同じ JSON です。設問 1〜64、画像 0〜1 枚、画像込みで各 4,096 トークンまで。複数の入力を一つの文脈に連結しません。

### 応答の確認と再送

| HTTP | 結果と対処 |
|---|---|
| 200 | `{"results":[…]}` の件数と各位置を確認します。単独判定と同じ結果か、4,097 トークンの入力に対する `{"error":"too_many_tokens"}` などのエラーです。全件がエラーの場合もあります。失敗分だけ直して再送します。 |
| 400 | 要求全体を直します。不正な JSON は `invalid_json`、どの階層でもキー重複は `duplicate_key`、最上位がオブジェクト以外なら `invalid_request`、オブジェクトに余分なキーがある、配列がない、型が違う、件数が 1〜8 件を外れる場合は `invalid_batch` です。`batch_images_too_large` なら画像を複数の要求に分けます。 |
| 413 | 本文を小さくします。JSON と Base64 を含めて 16 MiB までで、画像の合計より先に検査します。 |
| 503 | 追加で送る前に起動状態と待ち枠の空きを確認します。 |
| 504 | `decision_timeout` では完了済みの項目も含め結果が返りません。再送前に下記を確認してください。 |
| 500 | 処理中の致命的なエラーでサーバーが停止します。プロセスと GPU を確認してから再起動します。 |

Host、Origin、符号化、転送の制限は単独と同じです。個別上限を超えた画像はその入力のエラーです。入力形式と画像ヘッダーの検査を通った画像は Base64 復号後の合計で 10 MiB、元画像の合計で 2,400 万画素までです。後で画像の完全な復号や文章のトークン検査に失敗する入力も合計に含めます。どちらかを超えると推論前に要求全体を拒否します。例えば 5 MiB を少し超える有効な画像 2 枚は本文が 16 MiB 以内でも合計の上限を超えます。

### 件数と待ち時間の選び方

**各 4,096 トークンで 8 件までという受付上限は、120 秒以内の完了を保証しません。** 接続は全経路で計 8 本、送信は 10 秒までです。単独判定・バッチ・計数に共通の待ち 4 枠のうち 1 枠を使います。120 秒には本文受信後のキュー登録からの順番待ちと処理全体を含めます。別々の要求は自動でまとめません。後続が短文でも先行バッチ全体の終了を待ちます。

長文、BF16、重みが温まっていない場合や複数人で使う場合は 1〜2 件から始めます。短い入力が揃えば 4 件、待ち時間に余裕があれば 8 件とも比較します。RTX 3060 で標準 Q4 を予熱し、文章と画像を混ぜた例（各幅 10 回）では、短文判定の応答時間の中央値は単独で約 0.49 秒、2・4・8 件の後続では順に 1.64・2.77・4.63 秒でした。この負荷での例で、最悪時の時間は未確認です。

期限切れで未開始なら取り消します。切断だけでは待機中の要求も取り消せません。開始後は期限切れ、切断、停止要求でもバッチ全体の処理が続きます。クライアントが先にタイムアウトすることもあります。送受信の余裕を取り（上の例は 135 秒）、自動再送を無効にし、結果が届かなければ成否不明として扱います。重複実行を許容できる場合だけ、負荷を確認し小分けにして再送します。

標準 Q4 は有効な入力を順に合計 4,096 トークン以内の組に分け、可能なら Expert の転送を共有します。`large-recent` の共有にはさらに各入力 768 トークン以内、短入力用 76 枠の確保が必要です。BF16、`large-base` と共有領域不足時は逐次処理します。推論中の障害で逐次再試行はしません。

`/metrics` では配列を作れたバッチを成功 1 要求と数えます。入力の成功数とエラー数は `torifuda_batch_items_completed_total` と `torifuda_batch_items_failed_total` です。要求全体の失敗では項目数を加算しません。処理時間は単独判定・バッチ・計数をまとめ、開始した要求の完了ごとに 1 件です。平均を比べるときは負荷の内訳を揃えます。

## 回答の種類

CLI、Python、HTTP で共通です。`questions` に混在させられます。指示は空白以外を含む文字列で、省略すると設問 ID を使います。

- `{"type":"choice","criteria":{"a":"返品","b":"その他"}}` では選択した ID と上記の確率を返します。
- `{"type":"noul","instructions":"返品を希望しているか"}` では真の確率を `noul` に返します。任意の `criteria` オブジェクトで `true`、`false` の一方または両方の説明を指定できます。省略分には固定モデルの既定値を使います。
- `{"type":"score","criteria":["低","中","高"]}` では 0 始まりの段階の期待値を `score`、最大確率を `confidence`、番号と説明の対応を `legend`、各段階の確率を `probabilities` に返します。順に並べた文字列を 2〜64 個指定します。

計算には丸め前の値を使い、最後に小数 4 桁に丸めます。丸め前の確率は CLI の `raw`、Python の `classify` が返す組の 2 番目、または `classify_many` の成功要素の `raw` で確認できます。Python の `decide` と `decide_many` は丸め前の値を返しません。HTTP の応答に CLI の追跡用 `id` やエラー行番号 `line` は付きません。
構造化された指示文や null の候補説明は対象外です。

## 既存のクライアントで使う

クライアントはサーバーとは別の環境で実行します。プロキシを通さず、実際の API キーやモデル名の環境変数を引き継がないでください。接続先には `/v1/systemone` を付けません。

[systemone-client 0.1.0](https://pypi.org/project/systemone-client/0.1.0/) では接続先だけを変えて、モデルを省略できます。

```python
from systemone import Choice, Client

with Client(base_url="http://127.0.0.1:8000") as client:
    reply = client.system_one(
        state="Please refund the duplicate charge.",
        questions={"team": Choice(instructions="Which team?", criteria={"z": "Support", "a": "Billing"})},
    )
    print(reply.choices["team"].choice, reply.usage.input_tokens)
```

[typesafe-sdk 0.7.6](https://pypi.org/project/typesafe-sdk/0.7.6/) で画像を送る場合は、`assets` の代わりに JSON の `images` を指定します。SDK はダミーのキーを要求ヘッダーにも送ります。ここでは待ち時間をサーバーの応答期限より長くし、再送と圧縮を無効にしています。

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

同期例と同じ文章を `AsyncClient` から送る例です。画像例は `AsyncTypeSafeClient` を使い、`async def` の中で `async with` と `await client.system_one(...)` に替えます。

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

[jev-systemone 0.1.1](https://www.npmjs.com/package/jev-systemone/v/0.1.1) は Node の ES モジュール（`.mjs`）から呼べます。待ち時間の単位はミリ秒です。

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

### 直接接続を確認した範囲

開発版 `b8a1b42` で RTX 3060 の BF16 と独立 Q4 にそれぞれ直接接続しました。Python 3.12、Node 24.24.0 を使用し、接続先と必要なダミーキーだけを指定する条件から試しました。全クライアントで文字列・オブジェクト・配列の `state`、`choice`・`noul`・`score` の混在、非 ASCII の設問 ID が通りました。他の版や外部サービスは未確認です。

| SDK | 既定のまま使える範囲 | 追加設定と制限 |
|---|---|---|
| systemone-client 0.1.0 同期・非同期 | モデル省略で文章と複数問。待ち時間は HTTP 操作ごとに 30 秒 | `images` 引数はなく、11 段階 score は送信前に拒否。自動再送なし |
| typesafe-sdk 0.7.6 同期・非同期 | `jev-latest`、短文、11 段階 score。段階 ID は復号時に整数。HTTP 操作ごとに 10 秒 | PNG・JPEG は `extra_body` の `images` で送信。文章・画像とも `compression=False` を指定。非圧縮の `assets` は multipart で 415 |
| jev-systemone 0.1.1 | `jev-latest`、文章と複数問。`fetch` ごとに 10 秒 | 11 段階 score は送信前に拒否。`systemOne` に `images` を渡しても送信されず、文章だけで 200 になるため画像には使えません |

TypeSafe は zstd が使えると既定で 1,024 バイト以上の本文を圧縮し、長文や画像が 400 になります。構造化した指示や null の候補説明も 400 です。TypeSafe と JavaScript は対象エラーで最大 2 回再送します。TypeSafe は再送判断に 30 秒の経過時間も使います。模擬試験では時間切れ後に同じ判定が 2 回走りました。重複を避けるには上の例のように再送を無効にしてください。

`joint.json` は 1 入力に対する 2 問です。SDK からは別々の入力を 1 件ずつ送ります。配列型の `state` でも応答は 1 件です。返品例の BF16 では CLI の `raw.intent.return` が `0.9961891770362854`、`model.decide()` と HTTP の `answers.intent.probabilities.return` が `0.9962` です。HTTP に送る前に CLI 用の `id` を外してください。

### Go 接続確認

Go 1.27.5 とローカルの模擬分類器で、両 SDK の構造化した `state`、choice・score・noul の混在、候補キー、確率、画像 1 枚の送信と復号を確認しました。接続先は `http://127.0.0.1:8000` とし、環境変数から外部 URL や実際の API キーを引き継がないでください。

- [go-llama.cpp/systemone](https://pkg.go.dev/github.com/zchee/go-llama.cpp/systemone)（`8ce4d215ea63`）は `Evaluate` に `llama.WithNoRetry()` を指定。`Files` と `Images` の同時指定は送信前に失敗します。画像 2 枚と未対応のモデルはサーバーで 400 になりました。
- [sysone](https://pkg.go.dev/github.com/tsai-danny/sysone)（`8443d7c32e21`）は `WithJSONState` と、画像付きの `WithImages(...).WithTextState(...)` を確認。`Health`、`Models`、`Props` も呼び出せます。SDK が復号しない独自項目は GET で直接確認してください。

## 運転と停止

- 起動に失敗したら、標準エラーと終了コードを確認します。`ready` より前の終了は起動失敗または起動中止です。`ss -ltn 'sport = :8000'` で待受を確認し、同じポートで読込中のプロセスがないかも確認します。読込中はまだ待受に出ません。競合時は別の空きポートか `--port 0` を使い、クライアントの URL も合わせます。
- 同意のエラーならモデルコードを読み、信頼できる場合だけ [検証手順](README.ja.md#bf16-原本の用意)を実行します。GPU のエラーなら `uv run --frozen --offline torifuda doctor --runtime-only` で可視枚数、計算能力 8.6 または 8.9（RTX 4090 試験対応）、空き 11 GiB 以上を確認してください。
- 停止には Ctrl+C または対象プロセスへの SIGTERM を使います。旧プロセスの終了と GPU の解放を確認したら、冒頭の起動コマンドを同じ番号で再実行し、新しい `ready` を待ちます。

Torch を読み込む前にループバックのポートを確保し、モデルの準備と任意の `--warm` による先読みを
終えてから待ち受けます。標準エラーの JSON に `ready` が出るまで待ってください。`--port 0` では
その行にあるポートを使います。同じスレッドで 1 個のモデルを開き、1 要求ずつ処理し、閉じます。

`ready` は 1 回だけ出力し、`gpu` と `expert_cache` は起動時点の状態を示します。
増設指定時もキャッシュ変更の追加通知は廃止しました。判定の応答にはキャッシュ状態を含めません。
判定後の状態を調べるには Python で分類器を実行し、開いている間に `model.cache_status` を
参照してください。エラーを受け取れるように、終了までサーバーの標準エラーを読み取ってください。

| 段階 | 上限と動作 |
|---|---|
| 接続 | 同時に 8 本まで、各接続は 1 要求です。上限を超えた接続は本文なしの 503 または切断になります。 |
| 送信 | 要求の処理を始めてからヘッダーを含む全体で 10 秒、無通信も 10 秒です。本文の時間切れは返信できれば 408 `upload_timeout`、期限前の途中終端は 400 `incomplete_body` です。本文より前の時間切れでは応答せず切断する場合があります。 |
| 待ち行列 | 受信を終えた本文を受付順に 4 件まで保持します。満杯なら 503 と `{"error":"unavailable"}` を返します。JSON を期待する場合も切断に備えてください。 |
| 応答 | 待ち行列に入った時点から判定を含めて 120 秒です。期限切れは 504 `decision_timeout` となり、待機中なら本文と枠を解放します。 |

所有スレッドが取り出した直後に、待ち行列のロックを保持したまま停止状態と単調時計の期限を確認します。
この確認を通った時点で、入力検査を含む判定が始まります。開始した判定は時間切れ、切断、停止が
あっても 1 回完了させます。切断だけでは待機分も取り消されず、再送すると同じ判定が再び走ることがあります。

Ctrl+C または SIGTERM で停止します。起動中はライブラリ読込み後、モデル準備後、先読みするテンソルの
合間に停止を確認します。処理中の検証、モデル読込み、テンソルの読出しが終わるまで待つことがあります。
起動中に停止を確認したら `ready` は出しません。停止時は待機分を 503 で拒否し、実行中の判定と
接続処理の終了を待ちます。致命的な判定失敗時は可能なら 500 を返して終了します。
ネイティブ側の CUDA エラーでは、Python が後始末や返信をする前にサーバーが終了する場合があります。
プロセスを監視し、応答がなければ失敗として扱います。GPU を確認してから再起動してください。
