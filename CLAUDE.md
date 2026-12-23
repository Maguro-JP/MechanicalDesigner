# このリポジトリでの作業ルール

作業の前に `docs/decisions.md` を読む。応答と文書は日本語（です・ます調）で、アスタリスクの太字を使わない。

- 機械的な物と乗り物に特化した部品だけを作る。人物は CharacterDesigner、服は FashionDesigner、室内は InteriorDesigner、何でも描く道具は AtelIer。ここの物を AtelIer へ写さない
- 部品を変えたら、`mechanical_designer/atelier_parts/__init__.py` の REVISION を上げ、CHANGELOG と VERSION を直す。AtelIer の `atelier/assets/extensions.json` の版も上げる
- 測り方の数字は見本で前後を比べ、`docs/decisions.md` に残す。直したバグは試験に足す
- 記録物に機密・個人情報・モデル名の署名を書かない
