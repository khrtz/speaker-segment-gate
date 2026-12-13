# Speaker Segment Gate

[English](README.en.md) · [CI](https://github.com/khrtz/speaker-segment-gate/actions/workflows/ci.yml) · [Releases](https://github.com/khrtz/speaker-segment-gate/releases)

![発話全体の類似度は高いが短時間の窓が閾値を下回り、混じり声がある候補を除外する例](docs/overview.png)

参照話者の埋め込みを使い、発話全体と短いサブウィンドウの両方を検査する Python ライブラリです。全体の類似度が高くても、途中の窓が基準を満たさなければ除外できます。

## インストール

Python 3.10 以上。実行時の依存は NumPy です。

```sh
python -m pip install https://github.com/khrtz/speaker-segment-gate/releases/download/v0.1.0/speaker_segment_gate-0.1.0-py3-none-any.whl
```

## 使い方

```python
from speaker_segment_gate import screen_segments

result = screen_segments(
    reference_embeddings=[[1, 0], [1, 0.1]],
    segment_embeddings=[[1, 0], [1, 0.1]],
    window_embeddings=[[[1, 0], [1, 0.2]], [[1, 0], [0, -1]]],
    min_whole=0.6,
    min_window=0.4,
)

print([part.accepted for part in result.final])  # [True, False]
```

- 参照・発話・窓は、同じエンコーダーで得た有限な埋め込みを行単位で渡します。必要な埋め込みの取得や音声の分割は呼び出し側で行います。
- `initial` と `final` には全体スコア、最低スコアの窓、その窓のインデックスと採否が入ります。閾値と等しければ通過します。
- `adapt_fraction` は初回通過分から全体スコア順に参照更新へ使う割合です。元の参照に少なくとも半分の混合係数を残し、`durations` で更新用サンプルを重み付けできます。使用データで閾値を調整してください。

## デモとテスト

図は合成入力を使ったデモの実行結果です。 [デモのソース](examples/demo.py)

```sh
python -m pip install -e ".[test]"
python -m pytest
python examples/demo.py
```

[MIT License](LICENSE)
