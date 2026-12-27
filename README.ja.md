# Torifuda（取り札）

Torifuda — An unofficial local classifier for Cloudflare Clef-2, built with Strata’s Qwen4 kernels.

[English](README.md) · 日本語

**[v0.4.0 からの変更点](CHANGELOG.ja.md)**　ローカル HTTP で最大 8 件をまとめて判定し、Q4 変換前に空き容量を調べられます。このソースから両ライブラリを再構築してください。ネイティブ API 4、重み形式、モデルの固定版は同じです。

単独判定の Q4 では、長文でも Expert の重み準備に 4 スレッドを使います。BF16 は従来どおり、768 token 以下で 4、それを超えると 6 です。これは重み準備の設定で、プロセス全体のスレッド数の上限ではありません。OpenMP の待機設定は変更しません。

CPU の使用量を抑えたい場合、GNU OpenMP を使う専用プロセスで、起動コマンドの先頭に `GOMP_SPINCOUNT=5000` を付けて比較できます。RTX 3060 と Xeon Silver 4108 で標準 Q4 の重みが温まった状態では、文章・画像を単独 HTTP で 600 件判定した 1 比較で合計 CPU 時間が約 28% 減りました（3,223.08 → 2,322.80 秒、合計応答時間 797.504 → 797.452 秒、p95 は 2.358 → 2.364 秒）。他の CPU、BF16、バッチでは別途測定してください。他の OpenMP 処理にも影響し、入力によって待ち時間が増えます。元に戻すには指定を外して再起動します。

**v0.5.0 Pre-release** 文章または構造化データと設問を渡すと、選択肢と確率、段階の期待値、真の確率を設問の種類に応じて返します。静止画を 1 枚添えられます。名前の由来は、読み上げられた内容に合う札を取るかるたです。まず返品の例を試し、次に同じ設問で画像だけを替えてみてください。

すでに揃った入力には [CLI・Python の複数入力](#複数の入力をまとめて判定する)を使えます。RTX 3060 12 GiB では標準 Q4 で 4 件から試し、最初の応答を急ぐ場合は単独で判定します。単独 HTTP は 1 入力に複数の設問を指定できます。[HTTP バッチ](HTTP.ja.md#明示的な-http-バッチ)でも 1〜8 入力を扱えます。

計算能力 8.9 は試験対応です。RTX 4090 1 枚で既存の `86-real` ビルドと独立 Q4 を使い、開発版 `3546455` で `large-base` の逐次処理と `large-recent` の短文 76 枠での転送共有、長文後の共有復帰を確認しました。増設時の延べ 80 判定・丸め前の 190 確率が同じ GPU の標準単独と一致しました。4090 での新規ビルド・変換・BF16 と他の 8.9 機は未確認です。4090 の性能や異なる GPU 間の判定一致は保証しません。

## 原本を入手する前に

| 項目 | 確認した構成と制約 |
|---|---|
| ホスト | AVX2・FMA 対応の Linux x86-64。試験機は AVX-512 搭載の Xeon Silver 4108。試験機の RAM は約 93 GiB。最低容量は未確定です。 |
| GPU | 計算能力 8.6 または 8.9（試験対応）の可視 GPU を 1 枚。RTX 3060 12 GiB と NVIDIA 580.196.07（Linux 6.8）で HTTP バッチまで確認しました。620.70.06 は以前の v0.4.0 の試験で HTTP バッチは含みません。起動時は余裕を見て 11 GiB 以上の空きが必要です。4090 の試験範囲は上記のとおりです。その他の機種は未確認です。他の GPU 利用は止めておきます。 |
| ツール | Git、uv 0.11.26、Python 3.12.3、CMake 3.24 以上（試験は 3.28.3）、Ninja 1.11.1、OpenMP と C++20 対応の GCC/G++ 13.3、GNU ld、readelf、CUDA Toolkit 12.6.3（nvcc 12.6.85）、PyTorch 2.7.1+cu126、動的 CUDA Runtime 12.6.77。 |
| 保存領域 | BF16 原本に 113,870,203,964 バイト。メモリマップする約 40.96 GB の n-gram 表（PLE）を含みます。別に Git、Strata 作業ツリー（約 193 MiB）、ビルド（1 回約 41 MiB）、仮想環境（約 5.1 GiB）、uv キャッシュ（約 5.1 GiB）、一時ファイルの空きが必要です。リンクにより一部は共有されます。 |
| 対応範囲 | CLI・Python・[ローカル HTTP](HTTP.ja.md) で 1 件に `choice`（2〜128 択）・`score`（2〜64 段階）・`noul` を計 1〜64 問。ローカル変換した Q4 を選べます。CLI・Python と [HTTP バッチ](HTTP.ja.md#明示的な-http-バッチ)は[複数入力](#複数の入力をまとめて判定する)にも対応します。Q8 重み、動画、1 入力に複数画像、文章生成は対象外です。 |

ローカルファイルと CPU メモリを使います。判定中は選んだモデルをその場所に置いてください。CLI はモデルを自動取得しません。起動時や判定ごとに大きな読込みがあり、時間がかかる場合があります。一般的な精度、長時間の安定性、他機種の性能は未確認です。重要な判断には人の確認を入れてください。

### 重みを使わずに確認する

まずツールと GPU を確認し、次に下の手順でソースを取得して `doctor`、ビルド、`doctor --runtime-only` まで進めてください。ここまではモデルを使いません。

```bash
cmake --version
uv python find 3.12
nvidia-smi --query-gpu=index,name,compute_cap,memory.free --format=csv
```

Ubuntu 22.04 の標準 CMake は 3.22 系です。3.24 以上の `cmake` を `PATH` で優先し、Python 3.12 がなければ `uv python install 3.12` で別に用意してください。OS の Python を変更する必要はありません。v0.5.0 の試験環境は Ubuntu 24.04 系、Linux 6.8.0-163-generic、glibc 2.39 でした。Ubuntu 22.04 で一連の手順を実測していません。

## v0.4.0・v0.3.0 または v0.2.0 からの移行

重みと手元の変更を保管してください。モデルの固定版と変換形式は同じです。
既存の BF16 原本も独立 Q4 も再変換せず使えます。Q4 だけでも起動できます。

1. 旧プロセスを停止し、GPU の解放を確認します。別の場所に 0.5.0 の[ソースを準備](#ソースの準備)し、
   [構築手順](#torifuda-を構築する)に従って `uv sync --locked`、`doctor`、取得方法に合う
   `build`、`doctor --runtime-only` を実行します。
2. 既存のディレクトリを `CLEF2_SRC` または `CLEF2_Q4` に指定します。`joint_schema_model.py` を
   読んで信頼できる場合だけ、使う形式に対応する行を実行します。

```bash
uv run --frozen --offline torifuda verify --source "$CLEF2_SRC" --format bf16 --trust-model-code
uv run --frozen --offline torifuda verify --source "$CLEF2_Q4" --format q4 --trust-model-code
```

3. 検証済みファイルが BF16 なら 50 個、Q4 なら 59 個で、`"trust_model_code": true` であることを
   確認し、従来の `decide`、Python または [HTTP](HTTP.ja.md) の手順で起動し直します。
   既定は BF16、CPU 自動選択、標準キャッシュのままです。Q4 は明示して使います。
4. 標準エラーに 1 回出る `ready` には `gpu` と `expert_cache` が含まれます。追加項目を受け取れる
   ようにし、標準出力と標準エラーを並行して読み続けてください。判定後の実効状態は Python で
   分類器を閉じる前に `model.cache_status` で確認できます。

## v0.1.0 からの移行

従来の単問と BF16 原本を引き続き使えます。複数問と構造化した入力、`score` と `noul`、
明示起動する [127.0.0.1 限定の HTTP サーバー](HTTP.ja.md)、選択式 Q4 を追加しました。
CPU は自動選択が既定です。複数問は設問順でも結果が変わり得るため、実際の組合せで閾値を確認してください。

1. 旧プロセスを停止します。原本と手元の変更を保管し、下の手順で別の場所に 0.5.0 を用意します。
2. `uv sync --locked` と `doctor` を実行し、取得方法に合わせてネイティブライブラリを再構築します。
   初版の `build/native.json` と共有ライブラリは引き継げません。
3. `doctor --runtime-only` を確認し、信頼する同じ原本に対して下記の `verify` を再実行します。
   新しいプロセスで返品の例から始めてください。Q4 に切り替える場合も起動時に 11 GiB の空きが必要です。
4. [入力エラーの扱い](#連続して-1-件ずつ処理する)を確認します。例えば 10 MiB 超の画像ファイルは
   `invalid_image_file` から `image_too_large` に変わりました。`--file` の形式不備では
   モデル準備より先に失敗する場合があります。`ready` が来る前の終了も処理してください。

## 過去の開発版での確認範囲

RTX 3060 で候補 `f90fb6d` の標準 Q4 を予熱し、OpenMP の待機設定は既定のまま、同じ HTTP サーバーで 14,407 秒連続運転しました。847 周で文章と画像の 16,093 入力の判定が確率を含めて参照値と一致しました。毎周 1 回のトークン確認も行いました。短文の応答時間の中央値は単独で 0.49 秒、4,096 トークンの入力を含む 8 件の後続で 7.62 秒でした。最初と最後の各 10 分の中央値を比べると、プロセスの RSS は 332 KiB、PSS は 698 KiB 増えました。固定した負荷での結果で、最悪時の時間や長期のメモリ上限はわかりません。

上記の RTX 3060 で開発版 `49528fa` を使い、固定入力の HTTP 連続運転を BF16 で 8 時間、
Q4 で 2 時間行いました。Q4 の匿名メモリ使用量は最初と最後の各 10 周の中央値で約 0.99 MiB 増え、
長期の上限は未確認です。別の開発版で家電 88 件を一括判定したとき、1,590 問中、
BF16（`ad0fc28`）と固定した Cloudflare の参照コードでは 5 問、BF16 と Q4（`2eff211`）では
7 問の回答が異なりました。クライアントで通信できても判定値の一致は保証できません。

HTTP での[運用 API とトークン数確認](HTTP.ja.md#運用-api)の例も参照してください。

[HTTP ガイド](HTTP.ja.md#直接接続を確認した範囲)には、BF16 と独立 Q4 に直接接続した systemone-client 0.1.0 と typesafe-sdk 0.7.6 の同期・非同期、jev-systemone 0.1.1 の例があります。画像は TypeSafe の JSON 送信で確認しました。停止して同じポートを使うには[運転と停止](HTTP.ja.md#運転と停止)を参照してください。

## ソースの準備

次のどちらかを選びます。Torifuda 0.5.0 と固定した Strata を取得済みなら、Torifuda のディレクトリに移動して[構築手順](#torifuda-を構築する)へ進んでください。

### `torifuda.tar` を使う場合

空の作業先に配布元の `torifuda.tar` だけを置き、同じ版の SHA-256 を `TORIFUDA_SHA256`、完全なコミット ID を `TORIFUDA_COMMIT` に設定して Bash で実行します。Git ホストの自動生成アーカイブには `STRATA_REVISION` がありません。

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

`Torifuda + Strata OK` が出たら `cd ./torifuda-0.5.0` で **`torifuda-0.5.0/`** に移動し、[構築](#torifuda-を構築する)へ進みます。

### Git から取得する場合

`TORIFUDA_REPO` に Torifuda の Git リポジトリの URL またはパスを、`TORIFUDA_COMMIT` に使用する版の完全なコミット ID を設定します。空の作業先で新しい Bash から実行します。信頼できる取得元を使ってください。通常の ZIP では必要な Git の参照が欠けます。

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

`Torifuda + Strata OK` が出たら `cd ./torifuda` で移動します。どちらの取得方法でも、照合に失敗したらビルドを止めてください。必要な変更は保存し、取得元と版を確認して新しい空の作業先でやり直します。

通常の clone 後や版の切替後は、手元の変更を退避し、作業ツリーがきれいな状態で `git submodule update --init --recursive` を実行します。`--remote` は付けません。

## Torifuda を構築する

[公式 Strata](https://github.com/Niko1221/Strata/tree/7db50583baa0cb355bcb156cd51651260c771546) は Git に記録した `7db50583baa0cb355bcb156cd51651260c771546`（tree `48adcb9b3df1beb459c23b6779a2b9e830115020`）を使用します。構築前後に Strata の追跡ファイルの内容、ステージ済みの変更、無視対象を含む追加ファイルを検査します。Torifuda の `native/` 内も CMake 定義とローカルの変更を含めて全ファイルを照合します。ソース以外はこのディレクトリに置かないでください。記録上の Torifuda HEAD は基準版を示し、ファイル別のハッシュが実際の入力を示します。

Linux x86-64 用の NVIDIA Toolkit 12.6.3 を選びます。nvcc と主要ヘッダーは公式再配布版と同じバイト列が必要です。標準外の場所なら次のように指定します。既に正しい nvcc が `PATH` にあり、他の CUDA 指定がない場合は省略できます。

```bash
export CUDAToolkit_ROOT=/path/to/cuda-12.6
export CUDACXX="$CUDAToolkit_ROOT/bin/nvcc"
```

以前の版をお使いの場合も、新しいシェルから以下の同期と再構築を行い、判定プロセスを起動し直してください。以前のビルド記録と共有ライブラリは元の場所に残します。構築と実行は Torch の依存パッケージが提供する `libcudart.so.12` を共有します。Toolkit の lib ディレクトリを `LD_LIBRARY_PATH` に追加せず、別の Runtime を先にロードする指定を外してください。ドライバーが表示する CUDA 対応上限は選択した Toolkit の版とは別です。

Torifuda 直下で実行します。初回の同期には依存先への接続が必要です。`doctor` の JSON で `build_errors`（構築ツール）と `runtime_errors`（CPU・Torch・GPU と Runtime）を確認します。原本の保存先の空きは別に確認してください。依存パッケージは展開して使います。圧縮 wheel を直接 Python の検索パスに置くと、バージョンの参照後にファイルが開いたままになる場合があります。

```bash
uv sync --locked --python 3.12
uv run --frozen --offline torifuda doctor
```

`errors` が空の配列なら構築に進めます。`doctor` の JSON は標準出力、診断や起動通知は標準エラーに出ます。

| `runtime_errors` の内容 | 次の操作 |
|---|---|
| 可視 GPU が 0 枚 | NVIDIA ドライバー、GPU へのアクセス権、`CUDA_VISIBLE_DEVICES` を確認します。 |
| 複数枚 | 対象の番号が 0 なら `export CUDA_VISIBLE_DEVICES=0` を設定してから新しいプロセスで再確認します。 |
| 未対応の計算能力 | 計算能力 8.6 または 8.9 の GPU を選びます。 |
| 空き VRAM 不足 | 自分の GPU 作業の終了を待ち、11 GiB 以上の空きを確保して再試行します。 |

**Git の submodule を使う場合**は `uv run --frozen --offline torifuda build` を実行します。

**`torifuda.tar` の場合**は次のコマンドで隣の Strata を指定します。同じ固定版のきれいな Git 作業ツリーがあれば、その絶対パスに置き換えられます。submodule が未初期化でも使えます。判定時は Git も Strata ソースも不要です。

```bash
uv run --frozen --offline torifuda build --strata-source "$PWD/../Strata"
```

ビルド対象は引き続き `86-real` です。`doctor` の結果や CLI・サーバーの標準エラーの起動通知で `gpu.build_target` と実機の `gpu.name`・`gpu.capability` を区別できます。Python では classifier の `gpu` 辞書で確認できます。

構築・判定時は [Strata の prefill 経路を選ぶ変数](src/torifuda/system.py)を未設定にしてください。`STRATA_Q4_NO_CHUNK` は空文字でも経路が変わります。`STRATA_GDN_CHUNK_PROF` も空文字で有効になり、64〜127 トークンでは JSON Lines に計測結果が混入し得ます。`STRATA_SM89_PERF`、`STRATA_Q4_PF_GDN_TC`、`STRATA_QSA_WARD_LSA` なども含め、ライブラリを読む前に変数名だけを示して停止します。ネイティブ側から見える環境を調べ、変数の削除は行いません。Strata 自身は `STRATA_ROPE_TABLE=1` を設定し、`STRATA_ATTN_DAILY` がなければ補います。既存の RoPE 設定が異なる場合は上書き前に停止します。上流の既定値のまま同じプロセスで再生成できます。

拒否された場合は、該当する変数を解除してから新しいプロセスで実行してください。初回の判断を保持する処理があります。利用中は別スレッドからも環境を変更しないでください。

### 再構築とオフライン実行

毎回 `build/` 内の新しいディレクトリで構築し、成功時だけ `build/native.json` を置き換えます。読込み時には共有ライブラリ 2 本のハッシュ、埋め込まれたビルド ID と API 版、必須関数を確認します。手元にネイティブソースがあれば照合し、ソースアーカイブや Git を使えるチェックアウトでは Strata の固定版も照合します。文書変更だけなら再構築は不要です。古い記録、入力の変更、実行物の不一致がある場合はビルドコマンドを再実行し、新しいプロセスを起動してください。

構築時に CMake の選択、Ninja が記録したヘッダー、リンク時の実体と ELF 依存を検査します。起動時には識別情報・マップ・API 版と関数の解決先を確認します。異なる実体が混在した場合は環境を修正し、新しいプロセスでやり直してください。構築後は `.venv/bin/torifuda doctor --runtime-only` で Git や Toolkit を要さず共有ライブラリまで確認できます。

隔離実行用には、対応する Python パッケージ、`build/native.json` と、その記録が指す `build/<directory>/` の `.so` 2 本を配置できます。Git、`native/`、Strata ソースは不要です。信頼できるファイルを使用してください。照合では取り違えや再構築の漏れを検知します。配布元の真正性は保証できません。

### CPU 命令の選択

`build`、`doctor`、`decide`、`batch`、`serve` では `--cpu-isa auto|avx2|avx512`、Python では `classifier(Path(source), cpu_isa="avx2")` で選べます。既定の `auto` は、ネイティブコードのロード前に Linux で全コアに共通する CPU・OS のフラグを確認します。AVX-512 を利用可能でビルド済みならそれを選び、それ以外は AVX2 を使います。最低限必要なフラグは `pni ssse3 sse4_1 sse4_2 popcnt xsave avx avx2 fma` です。AVX-512 ではさらに `avx512f avx512bw avx512cd avx512dq avx512vl` が必要です。明示した経路が使えないと起動時に止まります。

対応する AVX-512 機での通常ビルドは両方の実装を含みます。`build --cpu-isa avx512` でも両方を指定できます。`build --cpu-isa avx2` は AVX2 のみ構築します。Strata の指定は上記に従います。`doctor` はハードウェアに基づく選択を、`doctor --runtime-only` は選択した `cpu` と構築済みの `built` を返します。実際の経路と重みは標準エラーの起動通知か Python の classifier の `cpu_isa` と `format` で確認できます。HTTP クライアントからは変更できません。

```bash
uv run --frozen --offline torifuda doctor --runtime-only --cpu-isa avx2
uv run --frozen --offline python tests/isa_smoke.py --cpu-isa avx2
uv run --frozen --offline torifuda decide --cpu-isa avx2 --source "$CLEF2_SRC" --file example.json
```

最初の 2 行で AVX2 の起動と転送・射影を確認できます。最後の例は BF16 を検証してから実行してください。Q4 の場合は `--format q4 --source "$CLEF2_Q4"` を使います。どちらの CPU 経路も転送準備と、入力が 768 トークン以下の BF16 で条件を満たす一部の射影を担当します。積和と加算は GPU の順序に揃えています。Q4 の射影は GPU が行います。変換は PyTorch と CUDA を使い、ネイティブビルドに依存しません。CPU の指定が効くのは Torifuda 自身のネイティブコードです。依存ライブラリは各自で命令を選びます。AVX-512 搭載機で AVX2 を強制する試験を行い、AVX-512 非搭載機の実機確認は残っています。

### Git からソースアーカイブを作る

依存を同期した Torifuda の clone で、新しい出力先を指定します。コミット済みの HEAD を、そのコミットの `pyproject.toml` に記載した版に応じて `torifuda-<version>/` にまとめます。`STRATA_REVISION` には Strata の gitlink から完全なコミット ID と末尾の LF を書き込みます。Git 作業ツリーでは版ファイルがあっても HEAD の gitlink が優先されます。

```bash
(
  set -euo pipefail
  uv run --frozen --offline python -m torifuda.archive ../torifuda.tar
  git rev-parse HEAD:third_party/strata | cmp - <(tar -xOf ../torifuda.tar torifuda-0.5.0/STRATA_REVISION)
)
```

## BF16 原本の用意

[Cloudflare/clef-2 の固定版](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df)の配置先を絶対パスで指定します。利用条件と [joint_schema_model.py](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/joint_schema_model.py) の中身を確認してください。Torifuda は符号化と判定ヘッドのためにこの Python ファイルを利用者の権限で実行します。ハッシュの一致が示すのは内容の同一性です。実行を信頼できるかは利用者が判断してください。

```bash
CLEF2_SRC=/path/to/clef-2
```

この版の全 50 ファイルが手元にあれば再利用できます。実ディレクトリと通常ファイルを使います。リンクを含むキャッシュなら、もう一式の容量を確保し、`cp -RL /path/to/snapshot "$CLEF2_SRC"` で新規ディレクトリに実体化してください。原本はリポジトリの外に置きます。必要なファイルは `.gitattributes` やトークナイザーを含む [pins.json](src/torifuda/pins.json) の一覧です。ベースの Qwen4 単体では判定ヘッドが不足します。

新しく curl で取得する場合は、親だけが存在する**未作成の保存先**を指定し、次の例で固定リストを順に取得します。実機試験では既存原本を照合して使いました。この例での全量再取得は未確認です。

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

途中で止まった場合は、前の取得処理が終了したことを確認し、自分で作ったこの取得専用ディレクトリに限って、同じ例から `mkdir` の行だけを省いて再実行します。サイズと SHA-256 が合う完成品は再利用し、欠落・不一致分をファイル単位で取り直します。`.part` は先頭から上書きし、照合後にだけ完成品へ移します。共有先や他のデータのある場所では実行しないでください。最後に必ず次の全件検証を行います。

コードを確認して同意できたら、全ファイルのサイズと SHA-256 を検証し、同意を記録します。このコマンド自体はモデルを実行しません。

```bash
uv run --frozen --offline torifuda verify --source "$CLEF2_SRC" --trust-model-code
```

成功時は `"verified": 50` と `"trust_model_code": true` が含まれます。`--trust-model-code` を外して検証すると、過去の同意も含めて未同意の状態になります。同意不足なら `joint_schema_model.py` を確認し、信頼できる場合にだけ上のコマンドを実行してください。検証記録がまだない場合は `decide`、`batch`、`serve`、`pack-q4` でもこのオプションを付けると全件検証します。記録が古い場合は、このオプションを付けても利用できません。対象に合う `--format` で `verify` をやり直してください。原本と検証記録（`$XDG_CACHE_HOME/torifuda` または `~/.cache/torifuda`）は信頼できるローカルストレージに置き、記録は原本の外に保存してください。使用中の原本は変更しないでください。

毎起動時に版、実パス、デバイス、inode、サイズと時刻を照合し、実行する Python のバイト列を再度ハッシュします。差があれば再検証が必要です。原本全体のハッシュを取り直すには `verify` を再実行します。判定時も同じキャッシュの保存先を使ってください。

### ローカル Q4 を使う場合

既定は BF16 です。Q4 にすると保存量と転送量が減ります。量子化で確率・順位・回答が変わる場合があります。使う前に、用途に合わせた正答付きの例で評価してください。上のビルドと BF16 原本の検証、コードの確認と同意を済ませ、同じ CUDA 環境で GPU を専用に使います。出力先は原本と Git 作業ツリーの外で親ディレクトリがある**未作成のパス**にします。追加で 65,847,590,097 バイトに加え、ファイルシステムの管理領域や通常動作用の空きが必要です。変換後も大容量の CPU メモリと同じ GPU が必要です。

`doctor --q4-parent` には変換先の既存の親ディレクトリを指定します。
`q4_bytes`、`q4_parent_free`、`q4_shortfall` はバイト単位です。容量不足なら
`storage_errors` を確認し、別の保存先を選びます。エラーがなく不足 0 でも、59 ファイルの論理サイズ合計（65,847,590,097 バイト）が下限です。割当ブロック、ディレクトリ、メタデータ、検証記録、他の書込みの分も余裕を取ります。この診断も `pack-q4` の開始時の確認も空きを予約せず、書込み権限や完了を保証しません。空文字は無効です。現在のディレクトリなら `.` を使います。
既存の検証済み Q4 を使う場合はこの引数を省きます。

RTX 3060 と約 93 GiB の RAM で NVMe に出力した例では、公開 v0.4.0 による変換 1 回は約 407 秒でした。
一時出力と完成品を合わせたファイルの割当量は観測上最大 61.33 GiB でした。
仮想環境と uv キャッシュを同じファイルシステムに置いた例では、両方合わせて約 5.03 GiB を使いました（ハードリンクの重複を除いた割当量 5,406,203,904 バイト）。別々にコピーすると増える場合があります。
32 GiB・64 GiB 機での性能と起動は未確認です。Q4 だけでも全重みは約 61.33 GiB あります。
全量を RAM に置く必要はありませんが、他の作業やページキャッシュの入れ替わりで遅くなる可能性があります。
実運用に近い文章と画像で、`memory_kib.MemAvailable`、スワップと読み込み待ちを確認してください。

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

最後のコマンドは停止するまで待ち受けます。Python では `classifier(Path(source), format="q4")` を使います。重みの選択は起動する側が行い、[HTTP の入力形式](HTTP.ja.md) は共通です。原本は `--format` を省くか `--format bf16` で選べます。実モデルの試験は `uv run --frozen --offline python tests/model_smoke.py "$CLEF2_Q4" --format q4 -v` で実行できます。

変換は検証済み BF16 原本から直接行い、同意したモデルの Python コードもそのまま複製します。成果物は手元で管理してください。出力先の隣に一時ディレクトリを作って分割処理し、固定したマニフェストで全 59 ファイルのハッシュを検査してから、既存パスを上書きせず確定します。異常終了で残った `.torifuda-*` は使わず、再試行は新しい出力先を指定します。確定後に検証記録だけが作れなかった場合や、出力を移動した場合は上の Q4 検証をやり直します。検証後は出力一式だけで判定できます。原本のパス・ネットワーク・Q8 は不要です。

`torifuda-q4-v1` のマニフェストにはモデル、原本の版、配置、サイズと SHA-256 を記録します。精度を変えるのは各層 256 個、全 40 層のルーティング対象の expert だけです。重み 32 個ごとに −8〜7 の符号付き整数を使い、最小二乗で 2 回補正してからスケールを FP16 にします。各 expert は gate/up、down の順で、隣り合う値に 8 を足して下位・上位 4 ビットに収め、末尾にスケールを並べます。1 個は 1,769,472 バイトです。短い入力でも GPU で最大 8 個ずつ BF16 に展開し、CPU は転送準備に使います。40.96 GB の PLE 表は BF16 を維持します。判定や画像処理に使う他のテンソル、語彙・設定・判定ヘッド、コード、モデルのライセンスを含み、未使用の MTP テンソルを省きます。

### 起動時の Expert キャッシュ選択

`decide`、`batch`、`serve` では `--expert-cache standard|large-base|large-recent`、Python では
`classifier(Path(source), format="q4", expert_cache="standard")` のように指定します。
変更には再起動が必要です。BF16 は `standard`（各層の基本 20 枠と短文用 5 枠）のみです。

| Q4 の指定 | 基本 | 768 トークン以下で追加 |
|---|---:|---:|
| `standard`（既定） | 68 | 16 |
| `large-base` | 128 | 16 |
| `large-recent` | 68 | 76 |

**通常は `standard` を使ってください。** `large-base` は明示指定で試験できます。
128 は各層の基本枠の容量です。最初の有効な入力で選んだ Expert を各層の選択順に先頭から
最大 128 行だけ保持します。たとえば 90 行なら残りの 38 枠は空いたままです。
同じ判定器では以後の入力で空きを埋めたり、基本行を入れ替えたりしません。
短文用の最大 16 枠は別に更新し、769 トークン以上で解放します。
複数入力でも 1 件ずつ判定し、転送を共有しません。

doctor の `min_free_vram` は共通の最低条件 11 GiB をバイト単位で示します。
両案とも全枠確保時に 40 層で 4,050 MiB 増えます。12 GiB 機では `standard` を使ってください。
`large-base` は起動時に 15,314 MiB、基本枠の確保前には転送・画像・長文用 4,096 MiB を含む
12,736 MiB の空きが必要です。確保直後にも 4,096 MiB が必要です。余裕が足りない場合は起動を拒否します。

`large-recent` は 5,130 MiB の連続領域と
余裕 1,024 MiB を見込みます。確保できない場合は短文用を 16 枠または 0 枠に減らします。
16 枠を確保したら空きが増えても短文が続く間は保持します。0 枠なら次の短文で再試行します。
長文では短文枠を解放するため、短・短・長・短の順で 16 → 16 → 0 → 76 枠になることがあります。
実行中の空きは変動し、判定完了は保証できません。

`decide`、`batch`、`serve` は起動に成功すると標準エラーに `ready` を 1 行出します。
`gpu` と `expert_cache` は起動時点の状態です。増設指定時も、判定中のキャッシュ変更を
標準エラーに追加で出す処理は廃止しました。判定や一括処理の後の実効枠は、Python で
分類器を開いている間に `model.cache_status` を参照してください。判定結果とエラーを
受け取れるように、プロセス終了まで標準出力と標準エラーを並行して読み取ってください。

`requested` は指定名、`base`・`recent` は確保した枠数、`short_limit` は短文用の上限です。
`optional_ooms` は起動以降、短文枠や共有領域のメモリ不足で割当に失敗した回数です。

- `reason` は単独を含め、最後に処理した組の状態です。初回前は `not_started`、短文枠を上限まで使えれば通常は `null`、単独の長文では `long_input` です。短文枠を減らした理由は `large_` または `standard_` で始まります。
- Q4 の `sharing` には、直近の呼出しで転送共有の候補になった組ごとの結果が順に入ります。次の呼出しの前に確認してください。単独、1 件の端数、不正な入力は数えません。全件不正などで候補がなければこの欄はなく、`reason` は最後に実際に処理した組を示します。入力不備で呼出し自体が例外になった場合は直前の状態が残ります。
- `["shared", "shared_space", "shared"]` は中央の組だけが逐次処理になった例です。共有成功時、標準は `reason="shared"` で短文枠は 0、`large-recent` は `reason=null` で 76 枠です。逐次に戻った組では途中で枠数が変わっても断念理由を保ちます。次の独立した単独短文で全枠を使えれば `null` に戻ります。共有領域の空き不足は `shared_space`、割当失敗は `shared_oom`、確保後の余裕不足は `shared_headroom` です。76 枠に届かなかった組の `sharing` には短文枠を減らした理由が入ります。

### Python の起動時間

通常は `uv sync --locked` を使います。プロセスを何度も起動し直す場合は、代わりに `uv sync --locked --compile-bytecode` を選べます。試験では導入時にバイトコードが約 111 MiB 増えました。連続して判定するなら、一つのモデルを保持すると起動を繰り返さずに済みます。

以下はヘッドの読込みを変更する前の開発版での参考値です。現行版の回収回数は未測定です。上記の試験機で依存キャッシュと `--warm` を使い、書込み可能な新規の Python 3.12.3 環境 4 組で順序を交互にして比較しました。同期と `doctor` を含めると、事前生成で文章の初回答までの見積もりが組内差の中央値で 1.07 秒長くなりました。ビルドと原本全体の検証は別に 1 回測り、共通費として加えています。再起動から文章の初回答までは 全 4 組で短縮しましたが、組内差の中央値は 9.9 ミリ秒です。費用の回収には追加で約 108 回の起動が必要という試算です。標本が少なく、時間のばらつきに左右されます。

原本の Python は検証したバイト列から直接実行し、原本側の `.pyc` は読みません。生成したキャッシュは配布しないでください。

## 文章と静止画を判定する

Torifuda は EXIF の向きを補正し、画像を最大 384 画像トークンに収めます。異なる向きや解像度で画像を扱うクライアントとは、回答も変わることがあります。確率で振り分ける場合は、実際に使う入力で確認してください。

[example.json](example.json) は、靴の問い合わせを返品、配送状況の確認、新規注文から選ぶ設問です。

```json
{"model":"Cloudflare/clef-2","id":"sample-01","state":"届いた靴のサイズが合わず、返品を希望します。","questions":{"intent":{"type":"choice","instructions":"問い合わせの目的を選んでください。","criteria":{"return":"返品","delivery":"配送状況の確認","new":"新規注文"}}}}
```

```bash
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --file example.json
```

試験機での出力です。選ばれた候補は `return` です。閾値と比べるときは `raw` の丸め前の値を使います。

```json
{"id": "sample-01", "model": "Cloudflare/clef-2", "answers": {"intent": {"type": "choice", "choice": "return", "confidence": 0.9962, "probabilities": {"return": 0.9962, "delivery": 0.0019, "new": 0.0019}}}, "usage": {"input_tokens": 158, "image_tokens": 0, "output_tokens": 0}, "raw": {"intent": {"delivery": 0.0018993173725903034, "new": 0.0019114612368866801, "return": 0.9961891770362854}}}
```

主な色を問う [color.json](color.json) はそのままに、画像ファイルだけを替えます。

```json
{"model":"Cloudflare/clef-2","state":"","questions":{"color":{"type":"choice","instructions":"画像の主な色を選んでください。","criteria":{"red":"赤","blue":"青"}}}}
```

```bash
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --file color.json --image examples/red.png
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --file color.json --image examples/blue.png
```

256×256 の赤と青の正方形で、順に `red`（0.9980415105819702）、`blue`（0.9972712397575378）となりました。いずれも画像 64 を含む計 193 トークンです。ファイルとデータ URL で結果が一致しました。これらの数値は簡単な例での動作確認です。

## 同じ入力について複数の設問に答える

```bash
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --file joint.json
```

[joint.json](joint.json) は JSON Lines、Python、HTTP でも共通です。画像を添えた場合も符号化は 1 回で、
全設問を記載順にまとめて判定します。`answers` の `intent` と `reason` を ID で参照してください。
設問 ID、他の設問、並び順も文脈に入るため、単問での回答と異なることがあります。
ヘッドは設問ごとに実際の候補数でスコアを分けます。`choice` は各 2〜128 択で、[score と noul](HTTP.ja.md#回答の種類) も含めて 1〜64 問、
**全体で** 4,096 トークンです。不正な設問や上限超過があれば入力全体を拒否します。

`joint.json` は 1 入力・2 問・1 応答です。別の画像が 2 枚なら 2 入力です。画像ごとに 1 行ずつ送るか、単独 HTTP を 2 回呼ぶか、HTTP バッチの配列に 2 件を入れます。`state` の配列は 1 件の構造化データです。

### 確率を読み取る

返品例の BF16 では、CLI の `raw.intent.return` は `0.9961891770362854`、`answers.intent.probabilities.return` は `0.9962` でした。`model.decide()` と HTTP も回答を小数 4 桁に丸めます。丸め前の値が必要なら CLI の `raw` か Python の `classify`・`classify_many` を使います。Python では CLI 用の `id` を外して渡します。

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

## 連続して 1 件ずつ処理する

```bash
uv run --frozen --offline torifuda decide --source "$CLEF2_SRC" --warm
```

`--file` を外すとモデルを保持します。`--warm` は任意で、エキスパートのページを先読みします。標準入力に UTF-8 の JSON オブジェクト 1 個と LF を書いて flush し、標準出力から JSON を 1 行読みます。`id` を付けた場合は照合してください。起動時の診断（`ready` とライブラリのパス）は標準エラーから別に読みます。終了時は標準入力を閉じます。応答がない場合は失敗として扱います。

- CLI での `model` の既定値は `Cloudflare/clef-2` です。`state` は必須で、空文字列を含む文字列、JSON オブジェクトまたは配列を使えます。構造化データは固定版の規則でキーを整列し、区切りに空白を入れず、Unicode を保って表記します。任意の追跡用 `id` は印字可能な 1〜128 文字で、モデルには渡しません。設問名、指示、候補 ID と説明には空白以外の文字が必要です。指示を省略すると設問 ID を使います。キーの重複、未知フィールド、リクエスト配列、非有限値、モデル入力中の予約トークンは拒否します。`state` 内でオブジェクトと配列を合わせて最外層から数え、入れ子は 1,000 階層までです。
- `--file` では `--image` と JSON 内の `images` のどちらか一方だけを使います。JSON Lines では `images` を省略するか、空配列 `[]`、または `data:image/png;base64,` か `data:image/jpeg;base64,` で始まる Base64 データ URL 1 個の配列を渡します。JSON 内のパスや外部 URL は開きません。
- JSON は LF を除いて 16 MiB、Base64 復号後の画像ファイルは 10 MiB、2,400 万画素、長辺と短辺の比は 200 倍までです。形式の合う静止 PNG/JPEG に限ります。EXIF の向きを補正し、RGB に変換し、32 画素単位の格子に合わせてバイキュービック補間で拡大縮小します。画像は最大 384 トークンで、設問・候補を含む合計は 4,096 トークンまでです。超過時は切り詰めず拒否します。
- `choice` は候補 ID を文字列の昇順（例では `"10"` が `"2"` より先）で符号化し、丸め前確率が最大の候補を選びます。完全同点なら入力の記載順を優先します。`score` は指定した段階順で 0 始まり、`noul` は `true`、`false` の順です。`answers` に含まれる `confidence` と `probabilities` は小数 4 桁に丸めます。`raw` は全候補の丸め前の値です。`usage.input_tokens` は `image_tokens` を含み、`output_tokens` は 0 です。
- 不正行には固定のエラーコード、1 始まりの行番号、取得できた場合は検証済みの `id` を返します。長すぎる行も末尾まで読み捨てて次へ進みます。2 行目でキーが重複したときの応答例です。

```json
{"error":"duplicate_key","line":2}
```

| 終了コード | 意味 |
|---|---|
| 0 | 全件成功。 |
| 1 | 環境、検証、推論、終了処理の致命的な失敗。後続の処理を停止。 |
| 2 | 1 件以上の入力不備、またはコマンド引数の誤り。 |

0.1.0 からの変更点として、モデル読込み前に `--file` と指定された `--image` を各 1 回読みます。
入力ファイルを開けない場合は終了 1 です。画像ファイルを読めない場合は `invalid_image_file`、
画像指定の競合は `invalid_images`、10 MiB **超** はファイルでもデータ URL と同じ
`image_too_large` に変更しました（終了 2）。一部の透過度テーブル付きパレット PNG など、
復号時に警告が出る画像は `invalid_image` です。JSON Lines ではこれらの入力エラーや
`invalid_json`、`invalid_choices`、`too_many_tokens` の後も次の行へ進みます。

`decide --file` では環境の検査後、JSON 構文と `id`、画像指定の競合、ローカル画像ファイルを確認します。
続いてリクエストの構造、設問数、画像配列、各設問と候補、データ URL の接頭辞と Base64 の書式・サイズも
CPU 選択とモデル読込みの前に検査するようになりました。ここで不備があれば、CPU やモデルの準備にも
問題があっても `ready` を出さずにエラーを JSON で 1 行返し、終了 2 になります。例えば画像が 2 件なら
候補の不備より先に拒否し、画像が 1 件なら URL の不備より先に候補を検査します。判定時にも入力を検証し、
予約トークンやトークン数の検査、画像の復号と寸法などの確認を行います。先頭の識別情報が正しくても
途中で切れた画像は `ready` の後に拒否されることがあります。`decide` の JSON Lines ではモデルを先に読み込み、1 行ずつ処理します。

新しい `build/native.json` の `toolchain` に CMake が選んだコンパイラとリンカーの版・ハッシュ、
Ninja が展開したコンパイル・リンクコマンドを記録します。パスやフラグを含むので手元に保管してください。
メモリ確保の制限が厳しい環境で私有マップに失敗したときは `/proc/meminfo` の
`CommitLimit` と `Committed_AS` を確認してください。

Python では `torifuda.runtime.classifier` を使い、`with classifier(Path(source)) as model:` の中で呼び出します。1 プロセスにつきモデルは一つとし、使い終わったら閉じます。入力には `model`、`state`、`questions` と任意の `images` を指定し、CLI 用の `id` は外します。

成功時の応答には `model`、`answers`、`usage` が入ります。`answers` の確率などは小数 4 桁に丸めます。追跡用の `id` を返すのは CLI だけで、入力エラー時のみ 1 始まりの `line` も付きます。エラーには `raw` は付きません。

| 入口 | 成功時 | 入力エラー時 |
|---|---|---|
| Python `decide` | `raw` を含まない応答辞書 | `torifuda.protocol.Invalid` 例外 |
| Python `classify` | `(応答辞書, raw)` の組。2 番目の辞書が丸め前の確率 | `torifuda.protocol.Invalid` 例外 |
| Python `decide_many` | 各要素が `decide` の応答辞書 | 該当位置に `{"error": コード}` |
| Python `classify_many` | 各要素が `raw` 欄を加えた応答辞書 | 該当位置に `{"error": コード}` |
| CLI `decide`・`batch` | `raw` と任意の `id` を含む JSON 1 行 | `error`、`line` と、取得・検証できた場合は `id` |
| [単独 HTTP](HTTP.ja.md) | 1 件分の応答。`raw` と画像トークンの内数は省略 | 例えば `{}` なら 400 と `{"error":"invalid_request"}` |
| [HTTP バッチ](HTTP.ja.md#明示的な-http-バッチ) | 1〜8 件を入力順に返す | 200 でも各項目を確認。504 では結果なし |

PyTorch の既定の浮動小数点型は float32、既定デバイスは CPU にしてください。生成時と判定ごとに両方の設定を確認します。CPU・CUDA の autocast や別デバイスのコンテキストを抜け、既定の設定に戻してから再試行してください。処理中はプロセス全体の設定を変えないでください。

文章や画像を繰り返し判定するときは、1 個の classifier を開いたままにし、生成から各判定、終了まで同じスレッドで行います。複数のスレッドから依頼を受ける場合は、専用ワーカー 1 本に順に渡すか、CLI の 1 プロセスに JSON Lines で入力します。呼び出しは必ず直列にしてください。GPU は専用で使い、判定の途中で別の CUDA 処理を開始しないでください。

正常終了後に開き直すと、計算用と転送用の CUDA ストリームは同じ組を使い、重みと判定用キャッシュは作り直します。毎回開き直すとホストメモリ使用量が増えることがあります。複数のスレッドを順に使うと、スレッド終了後も CUDA の作業領域が余分に残り、短文用の追加キャッシュを確保できずに転送量が増えることがあります。依頼ごとにスレッドを作って終了を待つ方法でも、ホストメモリ使用量が増える場合があります。プロセスのメモリ使用量と VRAM の空きを監視してください。処理の区切りで資源を回収するには、classifier を正常に閉じてプロセスを終了します。

長文から 768 トークン以下の入力に戻ると、任意の追加枠を再確保することがあります。BF16 の追加分は 1,200 MiB です。空きと未使用の予約の合計が 2,048 MiB 以上でも、GPU の空きが 1,200 MiB 以上 1,712 MiB 未満なら、PyTorch の未使用キャッシュを返して再確認します。1,712 MiB に届かなければその要求では追加枠を見送ります。確保直後に 512 MiB の余裕を残すための対策です。推論中の最低空きは入力やアロケータの状態で変わります。

ネイティブ処理のエラーでプロセス全体が終了することがあります。固定版の Strata では、通常の注意機構の top-k 処理でも CUDA エラー時に `std::exit(1)` を呼ぶ経路があります。Python に制御が戻らず、例外処理、`with` の後始末、HTTP 500 の応答を保証できません。呼び出し側の稼働を続ける必要がある場合は、判定を子プロセスに分け、終了状態と各要求への応答を監視してください。応答がなければ失敗として扱います。

Python に例外が届いたら `with` を抜けます。最初の例外を保ち、終了時に失敗した処理名を `__notes__` に記録します。CLI はその処理名を標準エラーに出します。終了だけが失敗した場合も終了コードは 1 です。初期化の途中で中断しても、未完了の作業がなく解放を確認できれば同じプロセスで再生成できます。同期・終了などの成否が不明なら再開を拒否します。再起動を求められた場合や CUDA 障害時には旧プロセスを終了し、`nvidia-smi` で旧 PID が消えたことと空きを確認し、新しいプロセスで `doctor --runtime-only` を通してから起動し直してください。

コピー投入後に推論が中断しても、判定器は終了時の同期まで転送用の領域を保持します。
例外のフレームを消しても、同じ判定器で再試行はできません。終了時の同期に失敗すると、
未完了の転送に使う領域がプロセス終了まで残ることがあります。

## 複数の入力をまとめて判定する

CLI の `batch` と Python の `decide_many`・`classify_many` には文章や画像を 1〜8 件ずつ渡せます。CLI の `--batch-size` は必須で、4 件は一例です。Q4 で転送を共有しても計算は入力ごとに行います。各入力の設問は一緒に判定し、入力間で文脈は共有しません。既存のビルド、重みの検証・コード実行への同意、専用 GPU の条件は共通です。以下は検証済みの Q4 を使い、作業ディレクトリに `inputs.jsonl` を作ります。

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

`batch` は `--batch-size` の行数が揃うか標準入力が閉じるまで待ちます。上の例は EOF で 3 件・4 問を処理し、入力順に 3 行を返します。1 行ずつ送ってすぐ応答を待つ用途には `decide` を使ってください。プログラムからは標準出力と標準エラーを並行して読み、最後の行の後で標準入力を閉じてください。

- 入力は 1 行に JSON オブジェクト 1 個です。各行の制限、任意の `id`、画像の `images`、成功時の `raw` は `decide` と同じです。順番で対応させるので同じ ID があっても区別できます。HTTP の単独判定も 1 要求 1 入力で、配列の `state` は一つの入力です。
- 不正な行も 1 件に数え、その位置に `error`、1 始まりの `line`、取得・検証できた場合は `id` を返します。後続の正常行も処理します。

**受信側で照合してください。** LF で終わる完全な JSON 行を読み取り、入力エラーや最後の端数も含めて入力順に対応させます。件数と終了状態の両方を確認します。全件成功なら終了 0、入力エラーを含めて最後まで処理したら 2 です。行の過不足や途切れ、終了状態との食い違い、異常終了があれば調査してください。

中断時の標準エラーには、送信側が書込みと flush の両方を確認できなかった最初の行番号が出ることがあります。その行は一部だけ、あるいは全部届いている場合があります。Python が致命的なエラーを処理できれば通常は終了 1 ですが、ネイティブ処理で直接終了すると診断が残らないこともあります。行番号だけで受信済みの範囲や再開位置は判断できません。推論の自動再実行はありません。

### Python で順序と部分エラーを扱う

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

`decide_many` と `classify_many` には入力辞書を 1〜8 件のリストにして渡します。件数の確認と処理には同じ浅いコピーを使います。**呼出しが終わるまで、リスト、辞書、入れ子の値は変更しないでください。** リスト以外、空、9 件以上は推論前に `ValueError` になります。どちらも入力順のリストを返します。入力エラー後は次の入力を判定できます。推論中に例外が出たらその classifier の利用をやめ、コンテキストを終了してください。単独判定と同様、呼び出しは同じスレッドにまとめてください。

各入力で画像込み 4,096 トークンを超えると `too_many_tokens` です。合計だけが超える場合は順序を保って分けます。単独と 1 件の端数は通常の単独経路を使います。

Q4 の標準設定では、分割後に有効な入力が 2 件以上あり、共有領域を確保できると、層ごとに Expert の重みをまとめて GPU に転送します。基本 68 枠を保ち、短文用の 16 枠をいったん解放して 1 層分（432 MiB）を使います。次の短い単独入力で空きがあれば 16 枠に戻ります。BF16 と Q4 の `large-base` は逐次処理です。共有領域を確保できない組も逐次処理に戻ります。計算開始後の GPU 障害は再試行しません。

標準と `large-recent` の両方で、共有領域の確保前と直後に空き VRAM を確認します。
確保後に 1,024 MiB ＋ 組の合計トークン数 × 128 KiB を下回ると、推論を始める前に
共有領域を返し、その組を逐次処理します。これは推論中の空き容量を保証するものではありません。

### 大容量 GPU で短文用キャッシュと転送共有を併用する（試験対応）

Q4 で `large-recent` を指定すると、画像込みで各 768 トークン以下の有効な入力を順にまとめます。2 件以上で合計 4,096 トークン以内の組は、空きが十分なら基本 68 枠と短文用 76 枠を保持し、同じ層の不足分を Expert ごとに 1 回だけ転送します。初回から使え、追加の予熱は不要です。769〜4,096 トークンの入力は先行する組の後に単独で処理し、次の短文で短文枠の再確保を試みます。

次は上で作った `inputs.jsonl` と、Python での 4 件の例です。`classify_many` は成功時に丸め前の確率 `raw` も返します。回答と使用量だけでよければ `decide_many` を使います。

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

短文用 5,130 MiB に加え、共有用 432 MiB と、1,024 MiB ＋ 合計トークン数 × 128 KiB の余裕を見込みます。短文用が 16 枠か 0 枠に縮退したときは逐次処理です。76 枠でも共有用の空き不足（`shared_space`）、確保後の余裕不足（`shared_headroom`）、割当失敗（`shared_oom`）では短文枠を残して逐次処理し、次の組で共有を再判定します。

検証した 4090 で空きが十分あり、画像が揃っている場合は `large-recent` と 4 件の併用から試します。12 GiB 機では標準設定を推奨します。

### 件数を選ぶ

[HTTP](HTTP.ja.md#件数と待ち時間の選び方) では長文、BF16、共用時は 1〜2 件から始めます。120 秒には順番待ちとバッチ全体の処理を含みます。8 件を受け付けても期限切れや後続の遅延があり得ます。自動再送は無効にします。

待ち時間には組全体の処理が含まれます。すぐに最初の結果が必要なら単独判定を使います。複数の画像が揃っている場合はまず 4 件を試し、待ち時間より処理量を重視する場合は 8 件と比較してください。入力の長さや先頭の画像で速度は変わります。

## 試験とトラブル対応

依存の同期後、重みや GPU を使わずに CPU 試験を実行できます。
[HTTP 試験](HTTP.ja.md#運転と停止)では 127.0.0.1 の一時ポートを使う子プロセスを起動し、
10 秒の送信期限も確認します。

```bash
uv run --frozen --offline python -m unittest discover -s tests -v
```

次の 1 行目はビルドと対象 GPU が必要です。2 行目は検証と同意を済ませた原本も使い、文章と 2 枚の画像、同じトークナイザーとプロセッサーでの設問の組立て、キャッシュ切替、入力長の境界を確認します。

```bash
uv run --frozen --offline python tests/native_smoke.py
uv run --frozen --offline python tests/model_smoke.py "$CLEF2_SRC" -v
```

`tests/isa_smoke.py` は BF16 で全 256 行の転送を検査し、CPU と GPU の射影を比較します。
対応する `--cpu-isa` ごとに実行してください。実モデル試験では指定された CPU 経路を PyTorch の
読込み前に確認します。追加キャッシュを無効にした場合と追加分の確保失敗を模擬した場合について、
短文・長文・再訪時の結果を通常時と照合します。通常時に追加枠がない環境でも試験できます。
VRAM に余裕のある専用機で `--require-extra` を付けると、4,096 トークンの後の短文で
BF16 の 5 枠または Q4 の 16 枠が復帰することも必須になります。

### 複数入力の GPU 回帰試験（任意）

ビルドと重みの検証・同意を済ませた環境で、製品ソースのルートから実行します。
`CLEF2_Q4` は独立 Q4、`CLEF2_SRC` は BF16 原本のディレクトリです。使う形式の行だけを選べます。

```bash
uv run --frozen --offline python tests/batch_smoke.py "$CLEF2_Q4" --format q4 --require-sharing
uv run --frozen --offline python tests/batch_smoke.py "$CLEF2_Q4" --format q4 --expert-cache large-recent
uv run --frozen --offline python tests/batch_smoke.py "$CLEF2_SRC" --format bf16
```

同じ GPU・精度・設定の単独判定と `classify_many`・`decide_many` を照合します。
幅 2・8、不正入力を含む端数、文章、同梱の赤画像と合成した青画像、769 から 768 トークンへの
復帰を試します。各行の `valid`・`errors`・`questions`・`fp32` は正常入力、個別エラー、
設問、全候補の丸め前 FP32 ビットを比較した数です。`decide_many` の確率は試験中だけ内部で観測します。

`path=shared` は同じ共有領域で 40 層の処理と実際の転送を確認した組です。
`fallback` は逐次復帰、`serial` は単独や BF16 です。`decline` は試験側で空き不足を模擬し、
次の `retry` で通常の判定に戻します。試せない場合は `skipped`、模擬以外の逐次復帰は末尾の
`unshared` に理由とともに出ます。Q4 に `--require-sharing` を付けると、模擬以外の共有候補が
1 組でも逐次復帰した場合は失敗します。12 GiB では増設時に 16 枠へ縮退し得るため、上の増設例では
この指定を省いています。

128 枠を試験する場合だけ、十分な空きがある機材で次を実行します。標準 Q4 の単独参照を取得し、
新しい判定器で基本 128 枠の単独結果と照合した後、両 API の全有効入力が 1 件ずつ 40 層を
通ったことを確認します。`serial` が正常で、`--require-sharing` は併用できません。

```bash
uv run --frozen --offline python tests/batch_smoke.py "$CLEF2_Q4" --format q4 --expert-cache large-base
```

### その他の確認

モデルなしの GPU 異常系試験は [native_lifecycle.cpp](tests/native_lifecycle.cpp) 冒頭の手順で構築し、`"$BUILD/lifecycle"` を実行します。`BUILD` は `build/native.json` の `directory` に対応する `build/` 以下の絶対パスです。専用の実行ファイル内で CUDA の失敗を模擬し、部分確保の解放と再初期化を確認します。 `CUDART` は `build/native.json` の `cuda.library` が指すファイルの絶対パスにします。

起動できないときは `doctor`、原本の版、GPU の空きを確認してください。選択されたビルド先、仮想環境、CUDA ライブラリ、検証済み原本は残します。原本を移動・変更した場合は再検証します。

## サポート

窓口の開設後、試験した構成で再現する不具合は **Torifuda 自身の GitHub Issues** にお寄せください。Torifuda の版、GPU 型番、ソフトウェアのバージョン、架空のデータを使った最小の再現例があると助かります。私的な入力、重み、ローカルパスは除いてください。可能な範囲で対応します。返信期限や個別の導入支援はお約束できません。

脆弱性の疑いがある場合は詳細を公開せず、Torifuda リポジトリの **Security → Report a vulnerability** からお知らせください。非公開窓口が開いていない場合は、開設まで詳細の共有をお待ちください。

## ライセンスと開発について

Copyright © 2026 KotaroFurukawa。Torifuda 独自のコード・文書・例は [MIT ライセンス](LICENSE)、Qwen4 のトークン分割規則は [Apache-2.0](LICENSES/clef-2-LICENSE.txt) です。出典と変更点は[第三者表示](THIRD_PARTY_NOTICES.md)に記載しています。

Torifuda は独立したプロジェクトです。報告は Torifuda 側で受け付け、上流でも再現するかを確認してから、必要に応じて保守担当者が連絡します。実装と試験には AI コーディングエージェントを利用しました。初版では回帰試験、文章・画像の判定比較、RTX 3060 での 1 時間連続運転を実施し、別の AI エージェントがコードと検証記録をレビューしました。公開後の変更はこのレビューの対象外です。
