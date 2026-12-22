# Model Attribution & License Notice (CC BY-SA 4.0 Track)

このモデルの重みは、次のデータを用いて学習されました。

- Wikipedia 日本語版（2023-11-01 時点のダンプ、`wikimedia/wikipedia` `20231101.ja`）
  © Wikipedia の執筆者。CC BY-SA 4.0
  https://ja.wikipedia.org/ / https://creativecommons.org/licenses/by-sa/4.0/
  各記事の執筆者は、それぞれの記事の履歴ページで確認できます。
  本モデルは本文を整形・トークン化して統計的に学習したもので、本文そのものは含みません。無保証で提供されます。
- FineWeb-2（`HuggingFaceFW/fineweb-2`、`jpn_Jpan`）
  Open Data Commons Attribution License (ODC-By) v1.0 の下で提供されるデータベースの情報を含みます。
  https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 / https://opendatacommons.org/licenses/by/1-0/
  元データは Common Crawl に基づきます。Wikimedia 系ドメインは学習前に除外しています。
- FineWeb2-HQ（`epfml/FineWeb2-HQ`、`jpn_Jpan`）
  Open Data Commons Attribution License (ODC-By) v1.0 の下で提供されるデータベースの情報を含みます。
  https://huggingface.co/datasets/epfml/FineWeb2-HQ / https://opendatacommons.org/licenses/by/1-0/
  元データは Common Crawl に基づきます。
- FineWeb2-Edu Japanese（`hotchpotch/fineweb-2-edu-japanese`）
  Open Data Commons Attribution License (ODC-By) v1.0 の下で提供されるデータベースの情報を含みます。
  https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese / https://opendatacommons.org/licenses/by/1-0/
  元データは Common Crawl に基づきます。
- e-Gov 法令検索コーパス（`nlp-waseda/e_gov`、現代法令）
  出典：e-Gov 法令検索（デジタル庁、公共データ利用規約（第 1.0 版 / PDL1.0）互換）。`nlp-waseda/e_gov` は CC BY 4.0 で提供されます。
  https://huggingface.co/datasets/nlp-waseda/e_gov / https://creativecommons.org/licenses/by/4.0/
  本文を整形・トークン化（加工）して統計的に学習しています。
- MDN Web Docs 日本語版（`mdn/translated-content`、`files/ja`）
  © Mozilla Contributors。CC BY-SA 2.5（第 4 条 (b) に基づき CC BY-SA 4.0 へ移行）で提供されます。コード例は CC0 です。
  https://github.com/mdn/translated-content / https://creativecommons.org/licenses/by-sa/4.0/
  マークダウンおよびコードブロックを除去・整形して統計的に学習しています。
- 青空文庫（`globis-university/aozorabunko-clean`、CC BY 4.0、新字新仮名の作品のみ）
  https://huggingface.co/datasets/globis-university/aozorabunko-clean / https://creativecommons.org/licenses/by/4.0/
  元データは青空文庫（パブリックドメイン作品）です。

このモデルの重みは CC BY-SA 4.0 で提供します（全文は `LICENSE-CC-BY-SA-4.0.txt` を参照してください）。
YAIME のソースコードは Apache-2.0 で、本ライセンスの対象外です。

---

## English Summary

These neural model weights were trained from scratch on:

- **Japanese Wikipedia** (dump dated 2023-11-01, `wikimedia/wikipedia` `20231101.ja`)
  © Wikipedia contributors. Licensed under **CC BY-SA 4.0** (https://ja.wikipedia.org/ / https://creativecommons.org/licenses/by-sa/4.0/).
  Individual authors are listed on each article's revision history page.
  Source text was cleaned, filtered, and tokenized for statistical training; verbatim article bodies are not redistributed. Provided **without warranty**.
- **FineWeb-2** (`HuggingFaceFW/fineweb-2`, `jpn_Jpan`)
  Contains information from a database made available under **ODC-By v1.0** (https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 / https://opendatacommons.org/licenses/by/1-0/).
  Built on Common Crawl data. Wikimedia/Wikipedia domains are excluded from FineWeb-2 prior to training.
- **FineWeb2-HQ** (`epfml/FineWeb2-HQ`, `jpn_Jpan`)
  Contains information from a database made available under **ODC-By v1.0** (https://huggingface.co/datasets/epfml/FineWeb2-HQ / https://opendatacommons.org/licenses/by/1-0/).
  Derived from Common Crawl data.
- **FineWeb2-Edu Japanese** (`hotchpotch/fineweb-2-edu-japanese`)
  Contains information from a database made available under **ODC-By v1.0** (https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese / https://opendatacommons.org/licenses/by/1-0/).
  Derived from Common Crawl data.
- **e-Gov Japanese Laws** (`nlp-waseda/e_gov`, modern statutes)
  Source: e-Gov Law Search (Digital Agency of Japan, Public Data License v1.0 / PDL1.0 compatible). Redistributed under **CC BY 4.0** (https://huggingface.co/datasets/nlp-waseda/e_gov / https://creativecommons.org/licenses/by/4.0/).
  Modified (cleaned, filtered, and tokenized) for statistical training.
- **MDN Web Docs Japanese** (`mdn/translated-content`, `files/ja`)
  © Mozilla Contributors. Licensed under **CC BY-SA 2.5** (adapted under **CC BY-SA 4.0** per Section 4(b): https://creativecommons.org/licenses/by-sa/4.0/); code samples are **CC0**.
  Source: https://github.com/mdn/translated-content. Markdown markup and code blocks were stripped prior to statistical training.
- **Aozora Bunko** (`globis-university/aozorabunko-clean`, **CC BY 4.0**, filtered to modern orthography `新字新仮名` entries only)
  https://huggingface.co/datasets/globis-university/aozorabunko-clean / https://creativecommons.org/licenses/by/4.0/
  Underlying works originate from Aozora Bunko (public domain).

These model weights (and any embedded tokenizer trained with Wikipedia data) are licensed under **CC BY-SA 4.0** (see `LICENSE-CC-BY-SA-4.0.txt`).
YAIME source code is licensed under **Apache-2.0** and is not covered by CC BY-SA 4.0.
Wikipedia / Wikimedia do not endorse YAIME or these model weights.
