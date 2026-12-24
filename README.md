# MechanicalDesigner

[AtelIer](https://github.com/Maguro-JP/AtelIer) で、機械的な物と乗り物をより正確に描くための拡張です。Python（numpy、scipy）で作り、試験は unittest で流します。

## できること

- 絵の中の車輪を見つけ、中心と大きさを測ります。斜めから見て楕円に見える車輪も、車体に上が隠れた車輪も見つけます
- 自転車・バイクの車輪の数を数えます。決め手が足りないときは「決められない」と答え、足りないとは言いません
- つぶれたタイヤ・欠けたタイヤを見つけ、直す所を AtelIer の仕上げの工程へ渡します
- 正面からの絵で、左右のタイヤの大きさがそろっているかを見ます

ライトや窓は車輪と数えません。暗い絵の車輪は、まわりとの差が小さくても、帯にむらが無ければ読みます。影や車体に縁の溶けた車の車輪、傾いた車輪、見下ろした車の小さな車輪は、まだ読めません。

これから、車体・歯車・関節・ロボットの部品を足していきます。

## 入れ方

AtelIer 0.1.513 以上の「ヘルプ」→「拡張（各 Designer）」で「MechanicalDesigner」を選びます。

## 構成

| 置き場 | 中身 |
|---|---|
| `mechanical_designer/atelier_parts/` | AtelIer が読む部品。口の版は `__init__.py` に書く |
| `tests/atelier_parts/` | 部品の試験。AtelIer と合わせて流す |
| `docs/decisions.md` | 決めたことと理由 |

## 試験

AtelIer のリポジトリをとなりに置いて流します。

```bash
PYTHONPATH=../AtelIer ATELIER_MACHINE_DIR=$PWD/mechanical_designer/atelier_parts python3 -m unittest discover -s tests/atelier_parts
```
