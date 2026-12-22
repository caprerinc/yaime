# Model Attribution & License Notice (CC BY-SA 4.0 Track)

## 1. Shipped v0.7.0 Model (`yaime-k2k-large-p2-s3-mwer-wiki-ccbysa-q4_k_m.gguf`)

現行リリース v0.7.0 の同梱・OTA 配信モデル（`yaime-k2k-large-p2-s3-mwer-wiki-ccbysa-q4_k_m.gguf`、SHA-256: `caab0aefa200fea97426548a0351058664d2e4e9513c570d71e3ba010ddb453f`）は、次の **3 つのデータセット** を用いて学習されています（GGUF メタデータ `yaime.train.datasets = FineWeb-2-ja,AozoraBunko,Wikipedia-ja-20231101`）。

- **Wikipedia 日本語版**（2023-11-01 時点のダンプ、`wikimedia/wikipedia` `20231101.ja`）
  © Wikipedia の執筆者。CC BY-SA 4.0
  https://ja.wikipedia.org/ / https://huggingface.co/datasets/wikimedia/wikipedia / https://creativecommons.org/licenses/by-sa/4.0/
  各記事の執筆者は、それぞれの記事の履歴ページで確認できます。
  本モデルは本文を整形・トークン化して統計的に学習したもので、本文そのものは含みません。無保証で提供されます。
  ※ Hugging Face のデータセットカード上は旧来の `cc-by-sa-3.0` / `gfdl` 表記が残っていますが、Wikipedia 本体は 2023 年 6 月に CC BY-SA 4.0 へ移行済みであり、2023-11-01 ダンプには CC BY-SA 4.0 を適用しています。
- **FineWeb-2**（`HuggingFaceFW/fineweb-2`、`jpn_Jpan`）
  Open Data Commons Attribution License (ODC-By) v1.0 の下で提供されるデータベースの情報を含みます。
  https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 / https://opendatacommons.org/licenses/by/1-0/
  元データは Common Crawl に基づきます。Wikimedia 系ドメインは学習前に除外しています。
- **青空文庫**（`globis-university/aozorabunko-clean`、CC BY 4.0、新字新仮名の作品のみ）
  https://huggingface.co/datasets/globis-university/aozorabunko-clean / https://creativecommons.org/licenses/by/4.0/
  元データは青空文庫（パブリックドメイン作品）です。

このモデルの重み（および埋め込みトークナイザ）は CC BY-SA 4.0 で提供します（全文は `LICENSE-CC-BY-SA-4.0.txt` を参照してください）。
YAIME のソースコードは Apache-2.0 で、本ライセンスの対象外です。

## 2. 学習パイプラインが対応する追加データセット（v0.7.0 出荷モデルには含まれません）

`training/neural_converter/` のデータローダは、将来の学習やカスタムビルド向けに次のデータセットにも対応しています（**現行 v0.7.0 の出荷重みには使用していません**）。

- **FineWeb2-HQ**（`epfml/FineWeb2-HQ`、`jpn_Jpan`）
  ODC-By v1.0 — https://huggingface.co/datasets/epfml/FineWeb2-HQ / https://opendatacommons.org/licenses/by/1-0/
- **FineWeb2-Edu Japanese**（`hotchpotch/fineweb-2-edu-japanese`）
  ODC-By v1.0 — https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese / https://opendatacommons.org/licenses/by/1-0/
- **e-Gov 法令検索コーパス**（`nlp-waseda/e_gov`、現代法令）
  出典：e-Gov 法令検索（デジタル庁、公共データ利用規約（第 1.0 版 / PDL1.0）互換）。`nlp-waseda/e_gov` は CC BY 4.0 で提供されます。
  https://huggingface.co/datasets/nlp-waseda/e_gov / https://creativecommons.org/licenses/by/4.0/
- **MDN Web Docs 日本語版**（`mdn/translated-content`、`files/ja`）
  © Mozilla Contributors。CC BY-SA 2.5（第 4 条 (b) に基づき CC BY-SA 4.0 へ移行）、コード例は CC0。
  https://github.com/mdn/translated-content / https://creativecommons.org/licenses/by-sa/4.0/

---

## English Summary

### 1. Shipped v0.7.0 Model (`yaime-k2k-large-p2-s3-mwer-wiki-ccbysa-q4_k_m.gguf`)

The shipped v0.7.0 neural Kana-to-Kanji model weights (`caab0aefa200fea97426548a0351058664d2e4e9513c570d71e3ba010ddb453f`) were trained from scratch on the following **3 datasets** (matching embedded GGUF metadata `yaime.train.datasets = FineWeb-2-ja,AozoraBunko,Wikipedia-ja-20231101`):

- **Japanese Wikipedia** (dump dated 2023-11-01, `wikimedia/wikipedia` `20231101.ja`)
  © Wikipedia contributors. Licensed under **CC BY-SA 4.0** (https://ja.wikipedia.org/ / https://huggingface.co/datasets/wikimedia/wikipedia / https://creativecommons.org/licenses/by-sa/4.0/).
  Individual authors are listed on each article's revision history page. Source text was cleaned, filtered, and tokenized for statistical training; verbatim article bodies are not redistributed. Provided **without warranty**.
  *(Note: the Hugging Face dataset card retains legacy `cc-by-sa-3.0`/`gfdl` tags; Wikipedia transitioned to CC BY-SA 4.0 in June 2023, prior to the 2023-11-01 dump.)*
- **FineWeb-2** (`HuggingFaceFW/fineweb-2`, `jpn_Jpan`)
  Contains information from a database made available under **ODC-By v1.0** (https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 / https://opendatacommons.org/licenses/by/1-0/).
  Built on Common Crawl data. Wikimedia/Wikipedia domains are excluded from FineWeb-2 prior to training.
- **Aozora Bunko** (`globis-university/aozorabunko-clean`, **CC BY 4.0**, filtered to modern orthography `新字新仮名` entries only)
  https://huggingface.co/datasets/globis-university/aozorabunko-clean / https://creativecommons.org/licenses/by/4.0/.
  Underlying works originate from Aozora Bunko (public domain).

These model weights (and embedded tokenizer) are licensed under **CC BY-SA 4.0** (see `LICENSE-CC-BY-SA-4.0.txt`). YAIME source code is licensed under **Apache-2.0** and is not covered by CC BY-SA 4.0. Wikipedia / Wikimedia do not endorse YAIME or these model weights.

### 2. Additional Datasets Supported by the Training Pipeline (Not Included in v0.7.0 Shipped Weights)

Loaders in `training/neural_converter/` also support the following datasets for future releases or custom builds; they were **not** used to train the shipped v0.7.0 weights:

- **FineWeb2-HQ** (`epfml/FineWeb2-HQ`, `jpn_Jpan`) — **ODC-By v1.0** (https://huggingface.co/datasets/epfml/FineWeb2-HQ)
- **FineWeb2-Edu Japanese** (`hotchpotch/fineweb-2-edu-japanese`) — **ODC-By v1.0** (https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese)
- **e-Gov Japanese Laws** (`nlp-waseda/e_gov`, modern statutes) — **CC BY 4.0**, Digital Agency of Japan PDL1.0 compatible (https://huggingface.co/datasets/nlp-waseda/e_gov)
- **MDN Web Docs Japanese** (`mdn/translated-content`, `files/ja`) — **CC BY-SA 2.5 → 4.0** (code samples **CC0**), © Mozilla Contributors (https://github.com/mdn/translated-content)
