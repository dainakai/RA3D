# 粒子の軌跡から液滴の合体を探す

RA3D は、2 粒子が近づき、合体後の 1 粒子が現れる時刻と位置を推定します。スコアは確認の順番を決めるための値です。実験で衝突を数えるときは、同じ現象の重複候補や、奥行きが異なる粒子の見かけの交差を取り除きます。

[検出の仕組み](models-ja.md)　[バージョン別の性能比較](comparison.md)　[配布ファイル一覧](release-0.2.0.md)

## ソースとモデルの準備

1. [v0.2.0 のソース](https://github.com/dainakai/RA3D/archive/refs/tags/v0.2.0.zip)を展開します。
2. [軌跡用の学習済みモデル](https://github.com/dainakai/RA3D/releases/download/v0.2.0/ra3d-models-0.2.0.zip)を取得し、[SHA-256 の一覧](https://github.com/dainakai/RA3D/releases/download/v0.2.0/SHA256SUMS-0.2.0.txt)と照合します。
3. モデルの ZIP をソースのルートで展開し、`models` と `src` が同じ階層にあることを確認します。

## 手元のデータから始める

| 入力 | 最初にすること |
| --- | --- |
| 連結済みの 3 次元軌跡と粒径が µm 単位である | 下の例で CSV を差し替えます。撮影画像、波長、画素寸法は不要です。 |
| 位置と粒径が画素やスライス番号で記録されている | [測定時の座標を変換](physical-tracks.md#start-from-a-link-directory-or-indexed-table)します。画素寸法は物体側の値を使います。 |
| 同期したホログラムがある | [撮影範囲の点検](optical-settings.md)をしてから、[HoloD3 で計測して Linker で連結](upstream.md)します。 |
| ソースコードだけがある | 下の例では軌跡の生成と座標変換まで試せます。公開済みの重みですぐに推論するには、別の[論文用デモ](../README.md#run-the-collision-model-on-a-cpu)を使います。 |

## 画像なしで合体 2 件と交差 1 件を試す

Python 3.12 を使い、RA3D のルートディレクトリで Bash を開いてください。すでに[通常のインストール](../README.md#install)を済ませた場合は、環境の作成を省略します。[Windows での準備](track-runtime.md#set-up-the-source-directory)も参照できます。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tracks.txt
export PYTHONPATH="$PWD/src"
```

次の例では、8 本の軌跡に含まれる 472 点を学習時と同じ長さの単位に変換します。再実行する場合は新しい出力先を指定してください。

```bash
python examples/make_triplet_demo.py --physical --delay 0 --output runs/start
python -m ra3d normalize-tracks --physical-tracks runs/start/tracks.csv \
  --field-width-um 10240 --event-origin-um 0 --fps 4000 \
  --depth-min-um 0 --depth-max-um 102300 --output runs/start/normalized
```

ここからは v6 の学習済みモデルを使います。`models/contact-delayed` に[親 2 粒子と子 1 粒子を調べるモデル](triplet-delays.md#fit-and-run)、`models/onset` に[合体時刻の補正モデル](triplet-onset.md)を置きます。上記の ZIP には両方の重みが含まれています。論文用の `ra3d download --tier models` には v6 は含まれません。

```bash
python -m ra3d infer-triplets --link-run runs/start/normalized --event-origin-um 0 \
  --model models/contact-delayed --onset-model models/onset \
  --blend-velocity --downrank-duplicates --output runs/start/ranked
python -m ra3d evaluate --predictions runs/start/ranked/predictions.parquet \
  --truth runs/start/truth.csv --protocol 3d --frame-tolerance 2 \
  --xy-tolerance-um 100 --z-tolerance-um 500 --review-budget 2 \
  --output runs/start/evaluation
```

開発用の 5 録画で学習した重みでは、`runs/start/ranked/predictions.csv` に 2 行の候補が出ます。推定時刻は `candidate_frame`、接触位置は `x_um`、`y_um`、`z_um` です。フレーム 36 と 92 の合体が正解に対応します。フレーム 64 で重なって見える粒子には深度差が 6,000 µm あり、ここには候補が出ません。正解がない録画では `evaluate` を省略し、[候補ごとの観測点](contact-evidence.md)を確認してください。

## 自分の装置に合わせる

1. 1 録画につき 1 個の CSV または Parquet を用意します。1 行が 1 観測です。`track_id` と `frame` の組は一意にし、欠測があっても元のフレーム番号を保ちます。`x_um`、`y_um`、`z_um` と直径 `diameter_um` はすべて µm で記録します。
2. 視野の幅を `--field-width-um`、長方形なら高さも `--field-height-um` で指定します。撮影速度を `--fps` に設定します。学習時の時間窓や 1 フレームあたりの移動量は自動で換算されません。4,000 fps から変える場合は、別途精度を確認します。
3. 深度の原点を 1 つに決めます。カメラから 105,100 µm の点を、74,900 µm の面を原点にして表すと 30,200 µm です。入力が 105,100 なら `--event-origin-um 74900`、すでに 30,200 なら `--event-origin-um 0` にします。変換時と推論時には同じ値を使います。
4. 再構成の最初の面が 64,900 µm、最後の面が 167,200 µm なら、この原点からの観測範囲は −10,000～92,300 µm です。軌跡の変換には `--depth-min-um -10000 --depth-max-um 92300` を使います。観測範囲が不明なら両方を省略できます。正規化した座標を元画像の添字に使わないでください。

波長や画素寸法を変えて撮影する場合は、画像からの計測をやり直します。[光学条件を変えた比較](optical-benchmark.md)では、同じ粒子運動でも、再構成範囲を狭くすると確認できる合体が減りました。[同じ 100 件の合体を 4 条件で測った例](optical-transfer.md)では、画素寸法、波長、撮影距離、再構成条件を一緒に変えると、併用モデルで上位 100 件のうち正解に対応した数が 93 件から 88 件になりました。装置ごとに、測れる範囲とその中での見逃しを分けて調べてください。

## 検出器を選ぶ

- **短時間で候補を確認する場合**は、上の親子モデルを使います。子の検出が数フレーム遅れた場合も調べ、推定速度で接触位置を補正します。近くにある重複候補の順位を下げます。元の軌跡の平滑化は不要です。
- **さらに候補を拾う場合**は、[軌跡モデルとの併用](combined.md)を試します。[物理単位の表から直接実行する方法](physical-tracks.md#score-a-table-in-one-command)なら、変換用の中間ファイルを省けます。
- **同じ運動を二つの条件で測った場合**は、[候補の時刻と位置を照合](event-agreement.md)できます。両方で見逃した合体は照合結果に現れません。精度の測定には独立した正解ラベルが必要です。

[事前に条件を決めた合成録画の評価](validation-results.md)では、新たに生成した録画の合体 2,000 件に対して各方式の上位 2,000 件を確認し、親子モデルで 1,930 件、併用で 1,944 件が正解に対応しました。時刻差 2 フレーム以内、XY 距離 100 µm 以内、深度差 500 µm 以内の 1 対 1 の対応です。実験の判定基準は、その装置で撮った正解付き録画と合体のない録画で確かめてください。

![併用モデルで 4 条件すべてに共通して見つかった合体は、上位 100 件で 83 件、しきい値固定で 73 件でした。](optical-contacts-ja.svg)

同じ計測結果を画素・スライス番号と µm の両方で扱う場合は、[物理量の表と計算順をそろえる方法](physical-tracks.md#match-an-independent-conversion-to-micrometres)を参照してください。画素・面番号で渡す側に `--via-micrometres` を指定すると、先に倍精度で µm に直してからモデル用に換算します。
