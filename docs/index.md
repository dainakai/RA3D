# 3次元の軌跡から液滴の合体を探す

RA3D は、2 個の液滴が合体したと考えられる時刻と位置を推定し、映像や軌跡で確認する順に候補を並べます。
位置と粒径が µm 単位で記録されていれば、画像を使わずに検出できます。

<!-- demo -->

[日本語で実行する](start-ja.md)　[アルゴリズムを読む](models-ja.md)　[性能を比較する](comparison.md)　[Download v0.2.0](https://github.com/dainakai/RA3D/releases/tag/v0.2.0)

## 手元のデータに合う方法

| 入力 | できること | 最初に読むページ |
| --- | --- | --- |
| 粒子 ID ごとの時刻、位置、粒径 | 合体前の親 2 粒子と合体後の子 1 粒子を探す | [物理単位での入力](physical-tracks.md) |
| 画素座標、深度の面番号、粒径 | 物体側の画素寸法、面間隔、基準面を指定して変換する | [深度原点の合わせ方](depth-alignment.md) |
| ホログラム | HoloD3 で粒子を測り、Linker でつなぎ、RA3D で合体を探す | [再構成範囲の点検](optical-settings.md) |
| 論文で使ったデータ | 発表時と同じ重みと判定基準で再現する | [論文の再現](reproduction.md) |

## What changed in RA3D 0.2.0?

RA3D can now detect mergers directly from linked 3D trajectories.
The [release guide](release-0.2.0.md) includes an image-free example, weight downloads and migration steps.
See [detector selection](choose-detector.md) for the trade-off between a fast triplet search and the combined ranking.

- **Methods.** Follow the [parent and child search](triplets.md), [trajectory model](trajectory-only.md) or [relation-attention cascade](algorithm.md) from observations to a ranked contact.
- **Evidence.** Compare [three software releases](releases.md), inspect the [five held recordings](validation-results.md) and test how [four optical setups](optical-transfer.md) affect what survives a fixed review budget.
- **Review.** [Inspect individual contacts](contact-evidence.md) and [check the proposed identities](identity-review.md) before interpreting counts as physical measurements.

The measurements here use synthetic scenes with known mergers.
An experimental collision rate requires separate validation on the instrument and a definition of the sampled volume and exposure.
