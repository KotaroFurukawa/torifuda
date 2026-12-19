# ローカル SystemOne API

[構築と検証](README.ja.md)を済ませ、専用 GPU で 1 プロセスだけ起動します。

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
| state, questions | 文字列・オブジェクト・配列のいずれかと、名前付き設問 1〜64 問。choice は文字列候補 2〜128 個です。[joint.json](joint.json) を送れます。上限は CLI と共通です。 |
| images | 省略、空配列、PNG/JPEG データ URL 1 個の配列。パス、外部 URL、動画は開きません。 |
| answers | 設問 ID ごとに丸め前確率が最大の選択肢を返します。confidence はその確率で、各候補の確率とともに小数 4 桁に丸めます。エントロピーは使いません。 |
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

計算には丸め前の値を使い、最後に小数 4 桁に丸めます。丸め前の確率は CLI で確認できます。
構造化された指示文や null の候補説明など、未確認の形式は対象外です。

## 運転と停止

Torch を読み込む前にループバックのポートを確保し、モデルの準備と任意の `--warm` による先読みを
終えてから待ち受けます。標準エラーの JSON に `ready` が出るまで待ってください。`--port 0` では
その行にあるポートを使います。同じスレッドで 1 個のモデルを開き、1 件ずつ判定し、閉じます。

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
