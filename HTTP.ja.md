# ローカル SystemOne API

**Torifuda v0.3.0（Pre-release）** は 127.0.0.1 だけで待ち受けます。既定は BF16 と CPU 自動選択です。
検証済み Q4 では下の起動例の `--source "$CLEF2_SRC"` を `--format q4 --source "$CLEF2_Q4"` に替えます。
CPU を指定するには起動時に `--cpu-isa avx2` または `--cpu-isa avx512` を加えます。Q4 の [Expert キャッシュ](README.ja.md#起動時の-expert-キャッシュ選択)は起動時の `--expert-cache` で選びます。変更には再起動が必要です。HTTP の要求ごとには指定できません。

[構築と検証](README.ja.md)を済ませ、専用 GPU で 1 プロセスだけ起動します。

v0.2.0 からは[移行手順](README.ja.md#v020-からの移行)に従って再構築・再検証し、同じ重みを使えます。HTTP の応答形式は変わりません。1 要求につき 1 入力、最大 64 問です。複数入力には CLI または Python を使います。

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

## 互換範囲

`POST /v1/systemone` に Content-Length 付きの UTF-8 JSON を送ります。
[Cloudflare](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/joint_schema_model.py) の一部と [OpenJev](https://jev-skills.github.io/openjev-multimodal/api) の画像データ URL に対応します。

| 項目 | 受け付ける内容と応答 |
|---|---|
| model | 既定は `Cloudflare/clef-2`。HTTP では `jev-latest` と `openjev-latest` も別名として受け取り、その名を返します。同じ固定モデルを使い、取得や切替は行いません。 |
| state, questions | 文字列・オブジェクト・配列のいずれかと、名前付き設問 1〜64 問。choice は文字列候補 2〜128 個です。[joint.json](joint.json) を送れます。画像を含む合計は 4,096 トークン以内です。 |
| images | 省略、空配列、PNG/JPEG データ URL 1 個の配列。パス、外部 URL、動画は開きません。 |
| answers | 設問 ID ごとに返します。`choice` では丸め前確率が最大の選択肢を返します。confidence はその確率で、各候補の確率とともに小数 4 桁に丸めます。エントロピーは使いません。 |
| usage | 画像分を 1 回数えた総入力と出力 0。画像の内数は CLI と Python で取得できます。HTTP には時間や丸め前の値を含めません。 |

例として `{}` なら HTTP 400 と `{"error":"invalid_request"}` を返します。CLI の追跡用 `id` や
`raw` の指定も拒否します。経路違いは 404、形式違いは 415、本文の 16 MiB 超過は 413 です。
ブラウザ以外からループバックの Host で Origin を付けずに送ってください。
認証・TLS・アクセスログはありません。信頼できるホストだけで使い、ポート転送はしないでください。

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
| typesafe-sdk 0.7.6 同期・非同期 | `jev-latest`、短文、11 段階 score。段階 ID は復号時に整数。HTTP 操作ごとに 10 秒 | PNG・JPEG は `extra_body` で送信。`compression=False` を推奨。非圧縮の `assets` は multipart で 415 |
| jev-systemone 0.1.1 | `jev-latest`、文章と複数問。`fetch` ごとに 10 秒 | 11 段階 score は送信前に拒否。`systemOne` に `images` を渡しても送信されず、文章だけで 200 になるため画像には使えません |

TypeSafe は zstd が使えると既定で 1,024 バイト以上の本文を圧縮し、長文や画像が 400 になります。構造化した指示や null の候補説明も 400 です。TypeSafe と JavaScript は対象エラーで最大 2 回再送します。TypeSafe は再送判断に 30 秒の経過時間も使います。模擬試験では時間切れ後に同じ判定が 2 回走りました。重複を避けるには上の例のように再送を無効にしてください。

`joint.json` は 1 入力に対する 2 問です。別々の入力は 1 件ずつ送ります。配列型の `state` でも応答は 1 件です。返品例の BF16 では CLI の `raw.intent.return` が `0.9961891770362854`、`model.decide()` と HTTP の `answers.intent.probabilities.return` が `0.9962` です。HTTP に送る前に CLI 用の `id` を外してください。

## 運転と停止

- 起動に失敗したら、標準エラーと終了コードを確認します。`ready` より前の終了は起動失敗または起動中止です。`ss -ltn 'sport = :8000'` で待受を確認し、同じポートで読込中のプロセスがないかも確認します。読込中はまだ待受に出ません。競合時は別の空きポートか `--port 0` を使い、クライアントの URL も合わせます。
- 同意のエラーならモデルコードを読み、信頼できる場合だけ [検証手順](README.ja.md#bf16-原本の用意)を実行します。GPU のエラーなら `uv run --frozen --offline torifuda doctor --runtime-only` で可視枚数、計算能力 8.6 または 8.9（RTX 4090 試験対応）、空き 11 GiB 以上を確認してください。
- 停止には Ctrl+C または対象プロセスへの SIGTERM を使います。旧プロセスの終了と GPU の解放を確認したら、冒頭の起動コマンドを同じ番号で再実行し、新しい `ready` を待ちます。

Torch を読み込む前にループバックのポートを確保し、モデルの準備と任意の `--warm` による先読みを
終えてから待ち受けます。標準エラーの JSON に `ready` が出るまで待ってください。`--port 0` では
その行にあるポートを使います。同じスレッドで 1 個のモデルを開き、1 件ずつ判定し、閉じます。

`ready` は 1 回だけ出力し、`gpu` と `expert_cache` は起動時点の状態を示します。
増設指定時もキャッシュ変更の追加通知は廃止しました。HTTP の応答に状態は含まれません。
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
