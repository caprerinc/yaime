#!/usr/bin/env python3
"""Prepare clean-room Japanese Kana-to-Kanji training/validation JSONL corpora.

Streams permissive datasets:
  1. HuggingFaceFW/fineweb-2 (jpn_Jpan, ODC-By 1.0), excluding Wikipedia / Wikimedia URLs
  2. globis-university/aozorabunko-clean (CC-BY-4.0), keeping 新字新仮名 entries only

Uses SudachiPy SplitMode.C (Apache-2.0) for morphological segmentation and hiragana reading
extraction, splits examples into <=48 char left context (70% present, 30% empty) and
2..=36 char reading/surface spans, and drops any pair colliding with YAIME's evaluation
corpora (data/{eval_corpus,heldout_eval,agent_notation}.tsv).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import urlparse

BLOCKED_WIKIMEDIA_DOMAINS = (
    "wikipedia.org",
    "wikimedia.org",
    "wiktionary.org",
    "wikisource.org",
    "wikibooks.org",
    "wikiquote.org",
    "wikinews.org",
    "wikiversity.org",
    "wikivoyage.org",
    "wikidata.org",
    "mediawiki.org",
)

DEFAULT_EVAL_TSVS = (
    "data/eval_corpus.tsv",
    "data/heldout_eval.tsv",
    "data/agent_notation.tsv",
)

_ROMAJI_DIGRAPHS = {
    "kya": "きゃ", "kyu": "きゅ", "kyo": "きょ",
    "gya": "ぎゃ", "gyu": "ぎゅ", "gyo": "ぎょ",
    "sha": "しゃ", "shu": "しゅ", "she": "しぇ", "sho": "しょ",
    "sya": "しゃ", "syu": "しゅ", "syo": "しょ",
    "ja": "じゃ", "ju": "じゅ", "je": "じぇ", "jo": "じょ",
    "jya": "じゃ", "jyu": "じゅ", "jyo": "じょ",
    "zya": "じゃ", "zyu": "じゅ", "zyo": "じょ",
    "cha": "ちゃ", "chu": "ちゅ", "che": "ちぇ", "cho": "ちょ",
    "tya": "ちゃ", "tyu": "ちゅ", "tyo": "ちょ",
    "nya": "にゃ", "nyu": "にゅ", "nyo": "にょ",
    "hya": "ひゃ", "hyu": "ひゅ", "hyo": "ひょ",
    "bya": "びゃ", "byu": "びゅ", "byo": "びょ",
    "pya": "ぴゃ", "pyu": "ぴゅ", "pyo": "ぴょ",
    "mya": "みゃ", "myu": "みゅ", "myo": "みょ",
    "rya": "りゃ", "ryu": "りゅ", "ryo": "りょ",
    "fa": "ふぁ", "fi": "ふぃ", "fe": "ふぇ", "fo": "ふぉ",
    "thi": "てぃ", "dhi": "でぃ", "wi": "うぃ", "we": "うぇ", "who": "うぉ",
    "va": "ゔぁ", "vi": "ゔぃ", "ve": "ゔぇ", "vo": "ゔぉ",
    "shi": "し", "chi": "ち", "tsu": "つ", "fu": "ふ",
    "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
    "ga": "が", "gi": "ぎ", "gu": "ぐ", "ge": "げ", "go": "ご",
    "sa": "さ", "si": "し", "su": "す", "se": "せ", "so": "そ",
    "za": "ざ", "zi": "じ", "ji": "じ", "zu": "ず", "ze": "ぜ", "zo": "ぞ",
    "ta": "た", "ti": "ち", "tu": "つ", "te": "て", "to": "と",
    "da": "だ", "di": "ぢ", "du": "づ", "de": "で", "do": "ど",
    "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
    "ha": "は", "hi": "ひ", "hu": "ふ", "he": "へ", "ho": "ほ",
    "ba": "ば", "bi": "び", "bu": "ぶ", "be": "べ", "bo": "ぼ",
    "pa": "ぱ", "pi": "ぴ", "pu": "ぷ", "pe": "ぺ", "po": "ぽ",
    "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
    "ya": "や", "yu": "ゆ", "yo": "よ",
    "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
    "wa": "わ", "wo": "を",
}

_ROMAJI_VOWELS = {"a": "あ", "i": "い", "u": "う", "e": "え", "o": "お"}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?\n])")

_AOZORA_RUBY_PIPE_RE = re.compile(r"｜([^《》\n]{1,24})《([ぁ-ゖァ-ヺー]{1,32})》")
_AOZORA_RUBY_KANJI_RE = re.compile(r"([一-龥々ヶ〆〇]+?)《([ぁ-ゖァ-ヺー]{1,32})》")

# Clean-room lexical reading priors for true free-variation polyphonic Japanese words
# where SudachiPy's single `reading_form()` drops common readings. Context-dependent
# words (方/後/間/他/何/開け/入れ/表/主/風/体/色/先) are left to Sudachi (D7).
MULTI_READING_PRIORS: dict[str, tuple[tuple[str, float], ...]] = {
    "私": (("わたし", 0.88), ("わたくし", 0.12)),
    "日本": (("にほん", 0.82), ("にっぽん", 0.18)),
    "描く": (("えがく", 0.55), ("かく", 0.45)),
    "描い": (("えがい", 0.55), ("かい", 0.45)),
    "描か": (("えがか", 0.55), ("かか", 0.45)),
    "描き": (("えがき", 0.55), ("かき", 0.45)),
    "描け": (("えがけ", 0.55), ("かけ", 0.45)),
    "描こ": (("えがこ", 0.55), ("かこ", 0.45)),
    "今日": (("きょう", 0.90), ("こんにち", 0.10)),
    "昨日": (("きのう", 0.92), ("さくじつ", 0.08)),
    "明日": (("あした", 0.78), ("あす", 0.22)),
    "一日": (("いちにち", 0.72), ("ついたち", 0.28)),
    "二日": (("ふつか", 1.0),),
    "三日": (("みっか", 0.90), ("さんにち", 0.10)),
    "四日": (("よっか", 1.0),),
    "五日": (("いつか", 1.0),),
    "六日": (("むいか", 1.0),),
    "七日": (("なのか", 1.0),),
    "八日": (("ようか", 1.0),),
    "九日": (("ここのか", 1.0),),
    "十日": (("とおか", 1.0),),
    "二十日": (("はつか", 0.90), ("にじゅうにち", 0.10)),
    "二十歳": (("はたち", 0.85), ("にじゅっさい", 0.15)),
    "一つ": (("ひとつ", 1.0),),
    "二つ": (("ふたつ", 1.0),),
    "三つ": (("みっつ", 1.0),),
    "四つ": (("よっつ", 1.0),),
    "五つ": (("いつつ", 1.0),),
    "六つ": (("むっつ", 1.0),),
    "七つ": (("ななつ", 1.0),),
    "八つ": (("やっつ", 1.0),),
    "九つ": (("ここのつ", 1.0),),
    "行う": (("おこなう", 1.0),),
    "開く": (("ひらく", 0.60), ("あく", 0.40)),
    "開い": (("ひらい", 0.60), ("あい", 0.40)),
    "開か": (("ひらか", 0.60), ("あか", 0.40)),
    "開き": (("ひらき", 0.60), ("あき", 0.40)),
    "開こ": (("ひらこ", 0.60), ("あこ", 0.40)),
    "入る": (("はいる", 0.85), ("いる", 0.15)),
    "入っ": (("はいっ", 0.85), ("いっ", 0.15)),
    "入ら": (("はいら", 0.85), ("いら", 0.15)),
    "入り": (("はいり", 0.70), ("いり", 0.30)),
    "弾く": (("ひく", 0.70), ("はじく", 0.30)),
    "弾い": (("ひい", 0.70), ("はじい", 0.30)),
    "弾か": (("ひか", 0.70), ("はじか", 0.30)),
    "弾き": (("ひき", 0.70), ("はじき", 0.30)),
    "止める": (("とめる", 0.65), ("やめる", 0.35)),
    "止め": (("とめ", 0.65), ("やめ", 0.35)),
    "辛い": (("つらい", 0.70), ("からい", 0.30)),
    "辛く": (("つらく", 0.70), ("からく", 0.30)),
    "辛かっ": (("つらかっ", 0.70), ("からかっ", 0.30)),
    "辛さ": (("つらさ", 0.70), ("からさ", 0.30)),
    "行く": (("いく", 0.85), ("ゆく", 0.15)),
    "行か": (("いか", 0.85), ("ゆか", 0.15)),
    "行き": (("いき", 0.80), ("ゆき", 0.20)),
    "行け": (("いけ", 0.85), ("ゆけ", 0.15)),
    "行こ": (("いこ", 0.85), ("ゆこ", 0.15)),
    "抱く": (("だく", 0.65), ("いだく", 0.35)),
    "抱い": (("だい", 0.65), ("いだい", 0.35)),
    "抱か": (("だか", 0.65), ("いだか", 0.35)),
    "抱き": (("だき", 0.65), ("いだき", 0.35)),
    "避ける": (("さける", 0.75), ("よける", 0.25)),
    "避け": (("さけ", 0.75), ("よけ", 0.25)),
    "大人": (("おとな", 1.0),),
    "上手": (("じょうず", 0.75), ("うわて", 0.25)),
    "下手": (("へた", 0.85), ("したて", 0.15)),
    "人気": (("にんき", 0.90), ("ひとけ", 0.10)),
    "市場": (("しじょう", 0.65), ("いちば", 0.35)),
    "生物": (("せいぶつ", 0.75), ("なまもの", 0.25)),
    "大家": (("おおや", 0.75), ("たいか", 0.25)),
    "工夫": (("くふう", 0.92), ("こうふ", 0.08)),
    "十分": (("じゅうぶん", 0.85), ("じゅっぷん", 0.15)),
    "一時": (("いちじ", 0.75), ("いっとき", 0.25)),
    "一言": (("ひとこと", 0.75), ("いちごん", 0.25)),
    "一人": (("ひとり", 1.0),),
    "二人": (("ふたり", 1.0),),
    "今年": (("ことし", 0.95), ("こんねん", 0.05)),
    "来年": (("らいねん", 1.0),),
    "昨年": (("さくねん", 1.0),),
    "今朝": (("けさ", 1.0),),
    "今夜": (("こんや", 1.0),),
    "今回": (("こんかい", 1.0),),
    "本当": (("ほんとう", 1.0),),
    "一番": (("いちばん", 1.0),),
    "一緒": (("いっしょ", 1.0),),
    "一生": (("いっしょう", 1.0),),
    "一生懸命": (("いっしょうけんめい", 1.0),),
}

# Clean-room curated idiomatic multi-reading kango / compound table (v8).
# Strictly free-variation readings of the SAME word/meaning where SudachiPy's
# single `reading_form()` drops a widely typed reading. Context-dependent
# homographs (人気, 生物, 最中, 分別, 色紙, 上手, 下手, 開く, 辛い, 市場, 大家,
# 工夫, 十分, 一時, 一言, 方, 後, 間, 他, 何, 表, 主, 風, 体, 色, 先) are
# intentionally excluded.
IDIOMATIC_MULTI_READINGS: dict[str, tuple[str, ...]] = {
    "既存": ("きそん", "きぞん"),
    "早急": ("さっきゅう", "そうきゅう"),
    "重複": ("ちょうふく", "じゅうふく"),
    "世論": ("よろん", "せろん"),
    "依存": ("いぞん", "いそん"),
    "施策": ("しさく", "せさく"),
    "出生": ("しゅっしょう", "しゅっせい"),
    "貼付": ("ちょうふ", "てんぷ"),
    "漏洩": ("ろうえい", "ろうせつ"),
    "固執": ("こしつ", "こしゅう"),
    "発足": ("ほっそく", "はっそく"),
    "代替": ("だいたい", "だいがえ"),
    "相殺": ("そうさい", "そうさつ"),
    "情緒": ("じょうちょ", "じょうしょ"),
    "完遂": ("かんすい", "かんつい"),
    "払拭": ("ふっしょく", "はっしょく"),
    "一段落": ("いちだんらく", "ひとだんらく"),
    "雰囲気": ("ふんいき", "ふいんき"),
    "月極": ("つきぎめ", "げっきょく"),
    "凡例": ("はんれい", "ぼんれい"),
    "愛着": ("あいちゃく", "あいじゃく"),
    "施行": ("しこう", "せこう", "せぎょう"),
    "施工": ("せこう", "しこう"),
    "遺言": ("ゆいごん", "いごん"),
    "建立": ("こんりゅう", "こんりつ"),
    "消耗": ("しょうもう", "しょうこう"),
    "言質": ("げんち", "げんしつ"),
    "悪寒": ("おかん", "あっかん"),
    "口腔": ("こうくう", "こうこう"),
    "稟議": ("りんぎ", "ひんぎ"),
    "重用": ("ちょうよう", "じゅうよう"),
    "前処理": ("まえしょり", "ぜんしょり"),
    "前評判": ("まえひょうばん", "ぜんひょうばん"),
    "前画面": ("まえがめん", "ぜんがめん"),
    "日本国内": ("にほんこくない", "にっぽんこくない"),
    "日本政府": ("にほんせいふ", "にっぽんせいふ"),
    "日本経済": ("にほんけいざい", "にっぽんけいざい"),
    "日本酒": ("にほんしゅ", "にっぽんしゅ"),
    "日本製": ("にほんせい", "にっぽんせい"),
    "日本画": ("にほんが", "にっぽんが"),
    "日本語": ("にほんご", "にっぽんご"),
    "日本史": ("にほんし", "にっぽんし"),
    "日本地図": ("にほんちず", "にっぽんちず"),
    "日本企業": ("にほんきぎょう", "にっぽんきぎょう"),
    "日本銀行": ("にほんぎんこう", "にっぽんぎんこう"),
    "日本海": ("にほんかい", "にっぽんかい"),
    "日本列島": ("にほんれっとう", "にっぽんれっとう"),
    "日本時間": ("にほんじかん", "にっぽんじかん"),
    "日本発": ("にほんはつ", "にっぽんはつ"),
    "日本版": ("にほんばん", "にっぽんばん"),
    "日本産": ("にほんさん", "にっぽんさん"),
    "日本円": ("にほんえん", "にっぽんえん"),
    "日本側": ("にほんがわ", "にっぽんがわ"),
    "日本向け": ("にほんむけ", "にっぽんむけ"),
    "株式会社": ("かぶしきがいしゃ", "かぶしきかいしゃ"),
    "御世話": ("おせわ", "ごせわ"),
    "毎年": ("まいとし", "まいねん"),
    "一回": ("いっかい", "いちかい"),
    "一度": ("いちど", "ひとたび"),
    "一日中": ("いちにちじゅう", "いちにちちゅう"),
    "不均一": ("ふきんいつ", "ふきんいち"),
    "両面": ("りょうめん", "りゃんめん"),
    "文字": ("もじ", "もんじ"),
    "文書": ("ぶんしょ", "もんじょ", "もんしょ"),
    "文言": ("もんごん", "ぶんげん"),
    "秋田犬": ("あきたけん", "あきたいぬ"),
    "翌朝": ("よくあさ", "よくちょう"),
    "今日的": ("こんにちてき", "きょうてき"),
    "大津波": ("おおつなみ", "だいつなみ"),
    "大地震": ("だいじしん", "おおじしん"),
    "超大作": ("ちょうたいさく", "ちょうだいさく"),
    "総力戦": ("そうりょくせん", "そうりきせん"),
    "身体": ("からだ", "しんたい"),
    "経由": ("けいゆ", "けいゆう"),
    "経緯": ("けいい", "いきさつ"),
    "撹拌": ("かくはん", "こうはん"),
    "攪拌": ("かくはん", "こうはん"),
    "立場": ("たちば", "たてば"),
    "見出し": ("みだし", "みいだし"),
    "色味": ("いろみ", "いろあじ"),
    "最高値": ("さいたかね", "さいこうち"),
    "前半": ("ぜんはん", "ぜんぱん"),
    "前近代的": ("ぜんきんだいてき", "まえきんだいてき"),
    "同部屋": ("どうべや", "どうへや"),
    "出口": ("でぐち", "いでぐち"),
    "十進法": ("じっしんほう", "じゅっしんほう"),
    "十個": ("じっこ", "じゅっこ"),
    "十歳": ("じっさい", "じゅっさい"),
    "十分間": ("じゅっぷんかん", "じっぷんかん"),
    "百分率": ("ひゃくぶんりつ", "ひゃくふんりつ"),
    "出納": ("すいとう", "しゅつのう"),
    "貼付剤": ("ちょうふざい", "てんぷざい"),
    "代替案": ("だいたいあん", "だいがえあん"),
    "代替品": ("だいたいひん", "だいがえひん"),
    "代替手段": ("だいたいしゅだん", "だいがえしゅだん"),
    "重複排除": ("ちょうふくはいじょ", "じゅうふくはいじょ"),
    "世論調査": ("よろんちょうさ", "せろんちょうさ"),
    "出生率": ("しゅっしょうりつ", "しゅっせいりつ"),
    "依存症": ("いぞんしょう", "いそんしょう"),
    "依存関係": ("いぞんかんけい", "いそんかんけい"),
    "漏洩防止": ("ろうえいぼうし", "ろうせつぼうし"),
    "発足式": ("ほっそくしき", "はっそくしき"),
    "施策案": ("しさくあん", "せさくあん"),
    "定型文": ("ていけいぶん", "ていけいもん"),
    "続柄": ("つづきがら", "ぞくがら"),
    "月末": ("げつまつ", "つきずえ"),
    "初春": ("しょしゅん", "はつはる"),
    "年末": ("ねんまつ", "としずえ"),
    "早口": ("はやくち", "はやぐち"),
    "音読": ("おんどく", "おんよみ"),
    "訓読": ("くんどく", "くんよみ"),
    "無問題": ("もうまんたい", "むもんだい"),
    "肌寒": ("はださむ", "はだざむ"),
    "御社": ("おんしゃ", "ごしゃ"),
    "お邪魔": ("おじゃま", "ごじゃま"),
    "一昨年": ("おととし", "いっさくねん"),
    "一昨日": ("おととい", "いっさくじつ"),
    "一人前": ("いちにんまえ", "ひとりまえ"),
    "二人前": ("ににんまえ", "ふたりまえ"),
    "一泊": ("いっぱく", "いちはく"),
    "一発": ("いっぱつ", "いちはつ"),
}

# Remove entries that belong to MULTI_READING_PRIORS or represent distinct-word homographs.
_FORBIDDEN_IDIOMATIC = frozenset({
    "人気", "生物", "最中", "分別", "色紙", "上手", "下手", "開く", "辛い",
    "市場", "大家", "工夫", "十分", "一時", "一言", "方", "後", "間", "他",
    "何", "表", "主", "風", "体", "色", "先",
})
IDIOMATIC_MULTI_READINGS = {
    k: v for k, v in IDIOMATIC_MULTI_READINGS.items()
    if k not in _FORBIDDEN_IDIOMATIC and k not in MULTI_READING_PRIORS
}

# Curated high-confusion 異字同訓 and homophone surface groups (~120 groups).
# Used for出所-aware raw-web subsampling (30% keep), majority-consensus filtering,
# and contrastive minimal-pair extraction. NEVER used for rule-based rewriting.
DOUKUN_IJI_GROUPS: tuple[tuple[str, ...], ...] = (
    ("早い", "速い"), ("早く", "速く"), ("早さ", "速さ"),
    ("伸ばす", "延ばす"), ("伸びる", "延びる"),
    ("直る", "治る"), ("直す", "治す"),
    ("測る", "計る", "量る", "図る", "謀る", "諮る"),
    ("会う", "遭う", "合う"),
    ("押さえる", "抑える"),
    ("勧める", "進める", "薦める"),
    ("努める", "務める", "勤める"),
    ("変える", "替える", "代える", "換える"),
    ("変わる", "替わる", "代わる", "換わる"),
    ("見る", "観る", "診る", "視る"),
    ("聞く", "聴く", "訊く"),
    ("書く", "描く"),
    ("作る", "造る", "創る"),
    ("取る", "撮る", "採る", "獲る", "執る"),
    ("付く", "着く", "就く"),
    ("付ける", "着ける", "点ける"),
    ("立つ", "建つ"),
    ("立てる", "建てる"),
    ("指す", "差す", "刺す", "射す"),
    ("上げる", "挙げる", "揚げる"),
    ("上がる", "挙がる", "揚がる"),
    ("越える", "超える"),
    ("収める", "納める", "治める", "修める"),
    ("熱い", "暑い"),
    ("硬い", "堅い", "固い"),
    ("柔らかい", "軟らかい"),
    ("優しい", "易しい"),
    ("冷める", "覚める"),
    ("止める", "留める", "泊める"),
    ("止まる", "留まる", "泊まる"),
    ("溶ける", "解ける", "融ける"),
    ("移る", "写る", "映る"),
    ("移す", "写す", "映す"),
    ("載る", "乗る"),
    ("載せる", "乗せる"),
    ("昇る", "登る", "上る"),
    ("降りる", "下りる"),
    ("開ける", "空ける", "明ける"),
    ("閉める", "締める", "絞める"),
    ("返す", "帰す"),
    ("返る", "帰る"),
    ("追う", "負う"),
    ("表す", "現す", "著す"),
    ("現れる", "表れる"),
    ("探す", "捜す"),
    ("使う", "遣う"),
    ("切る", "斬る", "伐る"),
    ("引く", "弾く", "惹く"),
    ("押す", "推す"),
    ("打つ", "撃つ", "討つ"),
    ("沸く", "湧く"),
    ("乾く", "渇く"),
    ("泣く", "鳴く"),
    ("守る", "護る"),
    ("通る", "透る"),
    ("欠ける", "掛ける", "駆ける", "賭ける"),
    ("受ける", "請ける", "承ける"),
    ("送る", "贈る"),
    ("思う", "想う"),
    ("誉める", "褒める"),
    ("責める", "攻める"),
    ("許す", "赦す"),
    ("避ける", "除ける"),
    ("整える", "調える"),
    ("備える", "供える"),
    ("答える", "応える"),
    ("尋ねる", "訪ねる"),
    ("歌う", "謳う"),
    ("踊る", "躍る"),
    ("飛ぶ", "跳ぶ"),
    ("絶える", "耐える", "堪える"),
    ("残る", "遺る"),
    ("失う", "喪う"),
    ("覚える", "憶える"),
    ("慣れる", "馴れる"),
    ("起きる", "起こる", "興る"),
    ("生きる", "活きる"),
    ("生まれる", "産まれる"),
    ("痛む", "悼む", "傷む"),
    ("暖かい", "温かい"),
    ("寂しい", "淋しい"),
    ("良い", "善い", "好い"),
    ("荒い", "粗い"),
    ("清い", "浄い"),
    ("古い", "旧い"),
    ("長い", "永い"),
    ("高い", "貴い"),
    ("丸い", "円い"),
    ("基幹", "機関", "期間"),
    ("以上", "異常", "移譲"),
    ("移行", "以降", "意向"),
    ("構成", "厚生", "校正", "公正"),
    ("仕様", "使用", "試用"),
    ("制度", "精度"),
    ("資料", "試料", "飼料"),
    ("対象", "対照", "対称"),
    ("体制", "態勢", "体勢"),
    ("保証", "保障", "補償"),
    ("開放", "解放"),
    ("解答", "回答"),
    ("該当", "街頭"),
    ("意思", "意志"),
    ("異動", "移動"),
    ("既定", "規定"),
    ("承認", "証人"),
    ("決裁", "決済"),
    ("参照", "三唱"),
    ("導入", "投入"),
    ("要因", "要員"),
    ("制作", "製作"),
    ("干渉", "鑑賞", "感傷"),
    ("関心", "感心"),
    ("企画", "規格"),
    ("機械", "機会"),
    ("規模", "希望"),
    ("追求", "追及", "追究"),
    ("反映", "繁栄"),
    ("非難", "避難"),
    ("並行", "平行"),
    ("変遷", "編成", "編制"),
    ("方針", "放任"),
    ("連携", "連係"),
    ("検証", "懸賞", "顕彰"),
    ("改善", "改選"),
    ("過程", "課程"),
    ("規律", "起立"),
    ("協調", "強調"),
    ("均衡", "近郊"),
    ("効果", "硬貨", "降下"),
    ("視察", "刺殺"),
    ("実態", "実体"),
    ("収集", "収拾"),
    ("需要", "受容"),
    ("成果", "製菓", "青果"),
    ("整形", "成形"),
    ("対処", "退所"),
    ("適応", "適用"),
    ("発揮", "発起"),
    ("付属", "不足"),
    ("補完", "保管"),
    ("保守", "補修"),
    ("明記", "銘記"),
    ("要約", "予約"),
    ("要件", "用件"),
    ("復路", "袋"),
    ("記す", "印す"),
    ("示す", "指す"),
    ("確率", "確立"),
    ("感嘆", "簡単"),
    ("機嫌", "期限"),
    ("協力", "強力"),
    ("形態", "携帯"),
    ("公認", "後任"),
    ("再建", "債権"),
    ("作成", "作製"),
    ("辞退", "事態"),
    ("終了", "修了"),
    ("賞賛", "勝算"),
    ("照会", "紹介"),
    ("状態", "常態"),
    ("製法", "正法"),
    ("専用", "占有"),
    ("同意", "同義"),
    ("発行", "発効"),
    ("編集", "編修"),
    ("有効", "友好"),
)

DOUKUN_IJI_SURFACES: frozenset[str] = frozenset(
    w for grp in DOUKUN_IJI_GROUPS for w in grp
)

_JUKUJIKUN_NUMERAL_COMPOUNDS: frozenset[str] = frozenset({
    "一日", "二日", "三日", "四日", "五日", "六日", "七日", "八日", "九日", "十日",
    "十四日", "二十日", "二十四日", "二十歳",
    "一人", "二人", "一昨日", "一昨年", "一日中",
    "一言", "一時", "一番", "一緒", "一生", "一歩", "一回", "一度",
    "一つ", "二つ", "三つ", "四つ", "五つ", "六つ", "七つ", "八つ", "九つ",
})

_ARCHAIC_AOZORA_MARKERS: tuple[str, ...] = (
    "汝", "爾", "此れ", "其れ", "其の", "此の",
    "之を", "之は", "候ふ", "給ふ", "べからず", "なりけり",
)

_WIKI_TAIL_HEADINGS: frozenset[str] = frozenset({
    "関連項目",
    "脚注",
    "注釈",
    "出典",
    "参考文献",
    "外部リンク",
    "関連文献",
    "関連作品",
    "脚注・出典",
})


_WIKI_BAD_TITLE_SUFFIXES: tuple[str, ...] = (
    "(曖昧さ回避)",
    "（曖昧さ回避）",
    "の一覧",
    "一覧",
    "の年表",
    "の登場人物",
)


def clean_wikipedia_text(raw_text: str, title: str = "") -> str:
    """Clean a Japanese Wikipedia article body for IME K2K/LM training.

    Drops disambiguation/list/stub pages and truncates tail sections (references,
    external links, see-also, footnotes) while preserving newlines for D4.
    """
    t = title.strip()
    if any(t.endswith(suf) for suf in _WIKI_BAD_TITLE_SUFFIXES):
        return ""
    head = raw_text[:160]
    if "曖昧さ回避のためのページ" in head or "曖昧さ回避ページ" in head:
        return ""

    kept_lines: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        heading = stripped.strip("= \t\u3000")
        if heading in _WIKI_TAIL_HEADINGS:
            break
        kept_lines.append(line)

    while kept_lines and not kept_lines[-1].strip():
        kept_lines.pop()

    non_empty = [ln.strip() for ln in kept_lines if ln.strip()]
    if len(non_empty) >= 4:
        period_lines = sum(1 for ln in non_empty if ln.endswith(("。", "！", "？", "!", "?")))
        short_lines = sum(1 for ln in non_empty if len(ln) < 30)
        if (period_lines / float(len(non_empty))) < 0.30 or (short_lines / float(len(non_empty))) >= 0.70:
            return ""

    cleaned = "\n".join(kept_lines).strip()
    if len(cleaned) < 60:
        return ""
    return cleaned


_WIKI_TITLE_DISAMBIG_RE = re.compile(r"\s*[\(（][^()（）]*[\)）]\s*$")
_WIKI_READING_SEP_RE = re.compile(r"[、,;/（(]")
_WIKI_KANA_ONLY_RE = re.compile(r"^[ぁ-ゖァ-ヺー]+$")


def _find_matching_paren(text: str, open_idx: int, max_scan: int = 240) -> int:
    open_ch = text[open_idx]
    close_ch = "）" if open_ch == "（" else ")"
    depth = 0
    end = min(len(text), open_idx + max_scan)
    for i in range(open_idx, end):
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def prepare_wikipedia_k2k_doc(
    raw_text: str, title: str = ""
) -> tuple[str, dict[str, list[str]], tuple[str, str] | None]:
    """Prepare a Japanese Wikipedia article specifically for K2K extraction (P0-1 / P1-5).

    - Strips the entire lead parenthetical (within first 60 chars) so readings like
      `日本語（にほんご、にっぽんご）` never become pure-hiragana identity targets.
    - Prepends `base_title` when the stripped template leaves a subjectless opener (`は`/`とは`/`（`).
    - Extracts validated `(title -> reading)` into `ruby_map` (including space-split surname/given
      parts) and an optional `(reading, surface)` gold pair.
    """
    cleaned = clean_wikipedia_text(raw_text, title=title)
    if not cleaned:
        return "", {}, None

    base_title = _WIKI_TITLE_DISAMBIG_RE.sub("", title.strip()).strip()
    title_compact = base_title.replace(" ", "").replace("\u3000", "")
    leading = cleaned.lstrip()
    if base_title and leading.startswith(("は", "とは", "（", "(")):
        cleaned = f"{base_title}{leading}"

    ruby_map: dict[str, list[str]] = {}
    gold_pair: tuple[str, str] | None = None

    open_idx = -1
    limit = min(len(cleaned), 60)
    for i in range(limit):
        if cleaned[i] in ("（", "("):
            open_idx = i
            break

    if open_idx >= 0:
        close_idx = _find_matching_paren(cleaned, open_idx)
        if close_idx > open_idx:
            inner = cleaned[open_idx + 1 : close_idx]
            prefix = cleaned[:open_idx].strip()
            prefix_compact = prefix.replace(" ", "").replace("\u3000", "")
            raw_cand = _WIKI_READING_SEP_RE.split(inner, maxsplit=1)[0].strip()
            cand_compact = raw_cand.replace(" ", "").replace("\u3000", "")
            title_ascii_or_digit = any(
                ord(c) < 128 or ("０" <= c <= "９") for c in title_compact
            )
            n_kanji = sum(1 for c in title_compact if ("\u4e00" <= c <= "\u9fff") or c == "々")
            if (
                base_title
                and title_compact
                and not title_ascii_or_digit
                and n_kanji >= 1
                and prefix_compact.startswith(title_compact)
                and _WIKI_KANA_ONLY_RE.match(cand_compact)
                and 1 <= len(cand_compact) <= 24
            ):
                cand_hira = katakana_to_hiragana(cand_compact)
                if n_kanji <= len(cand_hira) <= n_kanji * 5 and is_valid_reading(cand_hira):
                    ruby_map.setdefault(title_compact, [])
                    if cand_hira not in ruby_map[title_compact]:
                        ruby_map[title_compact].append(cand_hira)
                    title_parts = [p for p in re.split(r"[\s\u3000]+", base_title) if p]
                    read_parts = [p for p in re.split(r"[\s\u3000]+", raw_cand) if p]
                    if len(title_parts) >= 2 and len(title_parts) == len(read_parts):
                        for tp, rp in zip(title_parts, read_parts):
                            rp_hira = katakana_to_hiragana(rp)
                            if (
                                tp
                                and _has_kanji_or_katakana(tp)
                                and _WIKI_KANA_ONLY_RE.match(rp)
                                and is_valid_reading(rp_hira)
                            ):
                                bucket = ruby_map.setdefault(tp, [])
                                if rp_hira not in bucket:
                                    bucket.append(rp_hira)
                    if _has_kanji_or_katakana(title_compact) and 2 <= len(title_compact) <= 36:
                        gold_pair = (cand_hira, title_compact)
            # Always strip the entire lead parenthetical from K2K body.
            cleaned = (cleaned[:open_idx] + cleaned[close_idx + 1 :]).strip()

    if len(cleaned) < 60:
        return "", {}, None
    return cleaned, ruby_map, gold_pair


def is_archaic_aozora_sentence(sent: str) -> bool:
    """Return True if an Aozora Bunko sentence contains archaic literary markers."""
    return any(marker in sent for marker in _ARCHAIC_AOZORA_MARKERS)


_TECH_BIZ_KEYWORDS = (
    "開発", "実装", "設計", "サーバー", "データベース", "プログラム", "コード", "エラー",
    "ビルド", "テスト", "デプロイ", "運用", "障害", "性能", "会議", "資料",
    "検討", "契約", "見積", "請求", "予算", "売上", "顧客", "取引", "報告",
    "リポジトリ", "レビュー", "ブランチ", "マージ", "コマンド", "引数", "関数",
    "認証", "権限", "お世話になって", "よろしくお願い", "お疲れ様", "ご確認",
    "日程", "議事録",
)

_TECH_BIZ_URL_HINTS = (
    "zenn.dev", "qiita.com", "github.com", "note.com", "speakerdeck.com",
    "tech.", "engineering.", "dev.", "docs.", "developer.",
)


def normalize_context_v6(text: str) -> str:
    """Parity normalization with Rust `yaime_reranker::tokenizer::normalize_context_text`:
    converts fullwidth ASCII (U+FF01..=U+FF5E) to halfwidth, U+3000 to ASCII space,
    collapses ASCII space runs, preserves Japanese punctuation, strips control tags.
    """
    out_chars: list[str] = []
    prev_space = False
    for ch in text:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            ch = chr(code - 0xFEE0)
        elif ch in ("\u3000", "\t", "\r", "\n"):
            ch = " "
        if ch == " ":
            if not prev_space:
                out_chars.append(" ")
                prev_space = True
        else:
            out_chars.append(ch)
            prev_space = False
    normalized = "".join(out_chars)
    for tag in ("<Y_CTX>", "<Y_READ>", "<Y_OUT>"):
        normalized = normalized.replace(tag, "")
    return normalized.strip()


def is_tech_or_business_doc(text: str, url: str | None = None) -> bool:
    """Density-based tech/business classifier (D8) preventing generic prose over-matching."""
    if url:
        low_url = url.lower()
        if any(hint in low_url for hint in _TECH_BIZ_URL_HINTS):
            return True
    hits = sum(1 for kw in _TECH_BIZ_KEYWORDS if kw in text)
    if hits < 3:
        return False
    per_1k = hits / max(len(text) / 1000.0, 0.5)
    return per_1k >= 3.0


def extract_aozora_ruby_spans(text: str) -> tuple[str, dict[str, list[str]]]:
    """Extracts human-annotated Aozora Bunko ruby `(surface -> [hiragana_readings])`
    BEFORE stripping `《...》` annotations, returning cleaned text + ruby map.
    """
    ruby_map: dict[str, list[str]] = {}

    def _record(surf: str, raw_ruby: str) -> str:
        s = surf.strip()
        hira = katakana_to_hiragana(raw_ruby.strip())
        if s and is_valid_reading(hira) and _has_kanji_or_katakana(s):
            readings = ruby_map.setdefault(s, [])
            if hira not in readings:
                readings.append(hira)
        return s

    out = _AOZORA_RUBY_PIPE_RE.sub(lambda m: _record(m.group(1), m.group(2)), text)
    out = _AOZORA_RUBY_KANJI_RE.sub(lambda m: _record(m.group(1), m.group(2)), out)
    return out, ruby_map


def sample_reading_with_priors(
    surf: str,
    default_hira: str,
    rng: random.Random | None,
    ruby_map: dict[str, list[str]] | None = None,
    allowed_dict_readings: dict[str, set[str]] | None = None,
    idiomatic_readings: bool = False,
    dict_tables: DictTables | None = None,
) -> str:
    """Samples a natural hiragana reading using Aozora/Wiki ruby -> MULTI_READING_PRIORS -> IDIOMATIC_MULTI_READINGS -> default."""
    if ruby_map and surf in ruby_map:
        cands = ruby_map[surf]
        if len(cands) == 1:
            return cands[0]
        return cands[0] if rng is None else rng.choice(cands)

    priors = MULTI_READING_PRIORS.get(surf)
    if priors:
        filtered = priors
        if allowed_dict_readings and surf in allowed_dict_readings:
            allowed = allowed_dict_readings[surf]
            kept = tuple((r, w) for r, w in priors if r in allowed)
            if kept:
                filtered = kept
        if rng is None:
            return max(filtered, key=lambda x: x[1])[0]
        total_w = sum(w for _, w in filtered)
        pick = rng.random() * total_w
        acc = 0.0
        for r, w in filtered:
            acc += w
            if pick <= acc:
                return r
        return filtered[-1][0]

    if idiomatic_readings and surf in IDIOMATIC_MULTI_READINGS:
        curated = IDIOMATIC_MULTI_READINGS[surf]
        base = default_hira if is_valid_reading(default_hira) else curated[0]
        alts = [r for r in curated if r != base and is_valid_reading(r)]
        if dict_tables is not None and surf in dict_tables.surface_to_readings:
            allowed = dict_tables.surface_to_readings[surf]
            kept_alts = [r for r in alts if r in allowed]
            if kept_alts:
                alts = kept_alts
        if alts:
            if rng is None:
                return base
            if rng.random() < 0.70:
                return base
            if len(alts) == 1:
                return alts[0]
            if dict_tables is not None:
                import math
                costs = [dict_tables.reading_surface_cost.get((r, surf), 8000) for r in alts]
                min_c = min(costs)
                weights = [math.exp(-max(0, c - min_c) / 1500.0) for c in costs]
                total_w = sum(weights)
                pick = rng.random() * total_w
                acc = 0.0
                for r, w in zip(alts, weights):
                    acc += w
                    if pick <= acc:
                        return r
                return alts[-1]
            return rng.choice(alts)
        return base

    return default_hira


@dataclass
class DictTables:
    """Dual dictionary index built strictly from permissive/Apache-2.0 dictionaries."""
    surface_to_readings: dict[str, set[str]]
    reading_to_surfaces: dict[str, set[str]]
    reading_surface_cost: dict[tuple[str, str], int]
    best_surface_by_reading: dict[str, str]
    _best_cost_by_reading: dict[str, int]


def _record_dict_entry(
    s2r: dict[str, set[str]],
    r2s: dict[str, set[str]],
    rs_cost: dict[tuple[str, str], int],
    best_s: dict[str, str],
    best_c: dict[str, int],
    raw_reading: str,
    surface: str,
    cost: int,
) -> None:
    reading = katakana_to_hiragana(raw_reading.strip())
    surf = surface.strip()
    if not surf or not is_valid_reading(reading):
        return
    s2r.setdefault(surf, set()).add(reading)
    r2s.setdefault(reading, set()).add(surf)
    key = (reading, surf)
    prev = rs_cost.get(key)
    if prev is None or cost < prev:
        rs_cost[key] = cost
    prev_bc = best_c.get(reading)
    if prev_bc is None or cost < prev_bc:
        best_c[reading] = cost
        best_s[reading] = surf


def load_dict_tables(
    dict_path: Path | None,
    overlay_json: Path | None = None,
) -> DictTables | None:
    """Loads surface/reading/cost tables from a 2-col TSV, 5-col Mozc TSV,
    directory containing `dictionary[0-9][0-9].txt` (never `.tmp`), and/or an
    Apache-2.0 `overlay_dict.json`.
    """
    s2r: dict[str, set[str]] = {}
    r2s: dict[str, set[str]] = {}
    rs_cost: dict[tuple[str, str], int] = {}
    best_s: dict[str, str] = {}
    best_c: dict[str, int] = {}

    files: list[Path] = []
    if dict_path is not None and dict_path.exists():
        if dict_path.is_dir():
            files = sorted(
                p for p in dict_path.iterdir()
                if p.is_file() and re.fullmatch(r"dictionary[0-9]{2}\.txt", p.name)
            )
        else:
            files = [dict_path]

    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.rstrip("\r\n")
                if not raw or raw.startswith("#"):
                    continue
                cols = raw.split("\t")
                if len(cols) >= 5:
                    try:
                        cost = int(cols[3])
                    except ValueError:
                        cost = 8000
                    _record_dict_entry(s2r, r2s, rs_cost, best_s, best_c, cols[0], cols[4], cost)
                elif len(cols) >= 2:
                    _record_dict_entry(s2r, r2s, rs_cost, best_s, best_c, cols[0], cols[1], 5000)

    if overlay_json is not None and overlay_json.is_file():
        data = json.loads(overlay_json.read_text(encoding="utf-8"))
        for entry in data.get("ja_entries", []):
            if not isinstance(entry, dict):
                continue
            r = str(entry.get("reading") or "")
            s = str(entry.get("surface") or "")
            try:
                cost = int(entry.get("cost", 2000))
            except (TypeError, ValueError):
                cost = 2000
            _record_dict_entry(s2r, r2s, rs_cost, best_s, best_c, r, s, cost)

    if not s2r:
        return None
    return DictTables(
        surface_to_readings=s2r,
        reading_to_surfaces=r2s,
        reading_surface_cost=rs_cost,
        best_surface_by_reading=best_s,
        _best_cost_by_reading=best_c,
    )


def load_allowed_dict_readings(dict_tsv_path: Path | None) -> dict[str, set[str]] | None:
    """Optionally loads `(surface -> {reading,...})` from a TSV/Mozc dict file or directory."""
    tables = load_dict_tables(dict_tsv_path)
    return tables.surface_to_readings if tables is not None else None


def surface_matches_reading_dp(
    reading: str,
    surface: str,
    reading_to_surfaces: dict[str, set[str]],
    max_reading_len: int = 48,
    max_seg_chars: int = 16,
) -> bool:
    """Python mirror of `engine.rs::surface_matches_reading_in_dict` DP check."""
    r = katakana_to_hiragana(reading)
    s = surface
    nr = len(r)
    ns = len(s)
    if nr == 0 or ns == 0 or nr > max_reading_len:
        return False
    if r == katakana_to_hiragana(s):
        return True
    s_chars = list(s)
    r_chars = list(r)
    # Build per-reading start candidate surface index bounded by max_seg_chars
    reachable: list[set[int]] = [set() for _ in range(nr + 1)]
    reachable[0].add(0)
    for i in range(nr):
        si_set = reachable[i]
        if not si_set:
            continue
        max_end = min(nr, i + max_seg_chars)
        # Dict lookup across reading substrings r[i:j]
        for j in range(i + 1, max_end + 1):
            sub_r = r[i:j]
            cands = reading_to_surfaces.get(sub_r)
            if not cands:
                continue
            for si in si_set:
                for cand in cands:
                    cl = len(cand)
                    if si + cl <= ns and s[si : si + cl] == cand:
                        reachable[j].add(si + cl)
        # Single-char hiragana/katakana identity fallback (including ー prolongation)
        rc = r_chars[i]
        for si in si_set:
            if si < ns:
                sc = s_chars[si]
                if katakana_to_hiragana(sc) == rc:
                    reachable[i + 1].add(si + 1)
                elif rc == "ー" and sc == "ー":
                    reachable[i + 1].add(si + 1)
    return ns in reachable[nr]


def _sentence_hash64(sent: str) -> int:
    digest = hashlib.blake2b(_norm_text(sent).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def is_blocked_url(url: str | None) -> bool:
    """Return True if URL belongs to Wikipedia/Wikimedia/ShareAlike wiki domains."""
    if not url:
        return False
    raw = url.strip().lower()
    if not raw:
        return False
    if "://" not in raw:
        raw = "https://" + raw
    host = (urlparse(raw).hostname or "").rstrip(".")
    if not host:
        return False
    return any(host == dom or host.endswith("." + dom) for dom in BLOCKED_WIKIMEDIA_DOMAINS)


def is_shinjishin_kana_aozora(row: dict) -> bool:
    """Keep only modern-orthography (新字新仮名), public-domain entries from aozorabunko-clean."""
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    ortho = row.get("文字遣い種別")
    if ortho is None:
        ortho = meta.get("文字遣い種別")
    if ortho is None:
        ortho = row.get("orthography")
    if ortho != "新字新仮名":
        return False
    for flag_key in ("著作権フラグ", "人物著作権フラグ"):
        val = row.get(flag_key)
        if val is None:
            val = meta.get(flag_key)
        if val is not None and str(val).strip() and str(val).strip() != "なし":
            return False
    return True


def katakana_to_hiragana(text: str) -> str:
    """Convert Katakana characters (ァ-ヶ) to Hiragana while preserving ー and others."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        elif ch == "ヵ":
            out.append("か")
        elif ch == "ヶ":
            out.append("け")
        else:
            out.append(ch)
    return "".join(out)


def romaji_to_hiragana(text: str) -> str:
    """Best-effort Hepburn/Kunrei romaji -> hiragana converter for eval leak detection."""
    s = text.strip().lower()
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ("-", "ー"):
            out.append("ー")
            i += 1
            continue
        if ch == ".":
            out.append("。")
            i += 1
            continue
        if ch == ",":
            out.append("、")
            i += 1
            continue
        if not ("a" <= ch <= "z"):
            out.append(ch)
            i += 1
            continue

        # Geminate sokuon (e.g. "tt", "kk", "tch")
        if i + 2 < n and s[i : i + 3] == "tch":
            out.append("っ")
            i += 1
            continue
        if i + 1 < n and ch == s[i + 1] and ch not in "aeioun":
            out.append("っ")
            i += 1
            continue

        if ch == "n":
            if i + 1 < n and s[i + 1] == "'":
                out.append("ん")
                i += 2
                continue
            if i + 1 == n or (s[i + 1] not in "aeiouy" and not ("a" <= s[i + 1] <= "z")) or (
                i + 1 < n and s[i + 1] not in "aeiouy"
            ):
                if i + 1 < n and s[i + 1] == "n":
                    out.append("ん")
                    i += 2
                    continue
                if i + 1 == n or s[i + 1] not in "aeiouy":
                    out.append("ん")
                    i += 1
                    continue

        matched = False
        for length in (3, 2):
            if i + length <= n and s[i : i + length] in _ROMAJI_DIGRAPHS:
                out.append(_ROMAJI_DIGRAPHS[s[i : i + length]])
                i += length
                matched = True
                break
        if matched:
            continue

        if ch in _ROMAJI_VOWELS:
            out.append(_ROMAJI_VOWELS[ch])
            i += 1
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)).strip()


MIN_LEAK_SURFACE_CHARS = 12
MIN_LEAK_READING_CHARS = 16


def load_eval_blocklist(tsv_paths: Iterable[Path]) -> tuple[set[str], set[str]]:
    """Load full-sentence blocked surfaces and readings from YAIME eval TSV files."""
    blocked_surfaces: set[str] = set()
    blocked_readings: set[str] = set()
    for path in tsv_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.rstrip("\r\n")
                if not raw or raw.startswith("#"):
                    continue
                cols = raw.split("\t")
                if len(cols) < 5:
                    continue
                inp = cols[1].strip()
                expected = cols[4].strip()
                exp_norm = _norm_text(expected)
                if len(exp_norm) < MIN_LEAK_SURFACE_CHARS:
                    continue
                if expected:
                    blocked_surfaces.add(expected)
                blocked_surfaces.add(exp_norm)
                if inp:
                    hira_norm = _norm_text(romaji_to_hiragana(inp))
                    if len(hira_norm) >= MIN_LEAK_READING_CHARS:
                        blocked_readings.add(hira_norm)
    blocked_surfaces.discard("")
    blocked_readings.discard("")
    return blocked_surfaces, blocked_readings


def load_exclude_hashes(paths: Iterable[Path]) -> tuple[set[str], set[str]]:
    """Load SHA-256 leak-exclusion hashes (`s:<hex>` for surface, `r:<hex>` for reading)."""
    s_hashes: set[str] = set()
    r_hashes: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("s:"):
                    h = line[2:].strip().lower()
                    if h:
                        s_hashes.add(h)
                elif line.startswith("r:"):
                    h = line[2:].strip().lower()
                    if h:
                        r_hashes.add(h)
    return s_hashes, r_hashes


def is_eval_leak(
    reading: str,
    surface: str,
    blocked_surfaces: set[str],
    blocked_readings: set[str],
    blocked_surface_hashes: set[str] | None = None,
    blocked_reading_hashes: set[str] | None = None,
) -> bool:
    """Return True if reading or surface EXACTLY matches a heldout/eval sentence (D1).

    Substring matching previously censored common polite clauses (e.g. 12-char
    'よろしくお願いいたします') inside natural sentences, inverting orthography priors.
    """
    s_norm = _norm_text(surface)
    if len(s_norm) >= MIN_LEAK_SURFACE_CHARS:
        if s_norm in blocked_surfaces:
            return True
        if blocked_surface_hashes:
            sh = hashlib.sha256(s_norm.encode("utf-8")).hexdigest()
            if sh in blocked_surface_hashes:
                return True
    r_norm = _norm_text(reading)
    if len(r_norm) >= MIN_LEAK_READING_CHARS:
        if r_norm in blocked_readings:
            return True
        if blocked_reading_hashes:
            rh = hashlib.sha256(r_norm.encode("utf-8")).hexdigest()
            if rh in blocked_reading_hashes:
                return True
    return False


def _is_hiragana_reading_char(ch: str) -> bool:
    code = ord(ch)
    return (0x3041 <= code <= 0x3096) or ch in ("ー", "ゝ", "ゞ")


def _has_kanji_or_katakana(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF) or (0x30A1 <= code <= 0x30F6):
            return True
    return False


def is_valid_reading(reading: str) -> bool:
    if not reading:
        return False
    return all(_is_hiragana_reading_char(c) for c in reading)


_BOILERPLATE_MARKERS = (
    "copyright",
    "©",
    "all rights reserved",
    "無断転載",
    "プライバシーポリシー",
    "お問い合わせ",
    "ログイン",
    "新規登録",
    "ホーム >",
    "前の記事",
    "次の記事",
    "http://",
    "https://",
    "www.",
    "amazon.co.jp",
    "rakuten.co.jp",
    "楽天市場",
    "アフィリエイト",
    "スポンサーリンク",
    "続きを読む",
    "シェアする",
    "ツイートする",
    "記事一覧",
    "関連記事",
    "おすすめ記事",
)


def is_boilerplate_sentence(sent: str) -> bool:
    s = sent.strip()
    if not s:
        return True
    lower = s.lower()
    if any(marker in lower for marker in _BOILERPLATE_MARKERS):
        return True
    if s.count("|") + s.count(">") >= 4:
        return True
    if len(s) >= 12:
        sym_digits = sum(
            1
            for c in s
            if not c.isspace() and ((ord(c) < 128 and not c.isalnum()) or c.isdigit())
        )
        if sym_digits * 4 > len(s):
            return True
    return False


def clean_text(text: str, preserve_japanese_punct: bool = False) -> str:
    if preserve_japanese_punct:
        text = normalize_context_v6(text)
    else:
        text = unicodedata.normalize("NFKC", text)
    # Remove Aozora Bunko ruby / editorial annotations like 《...》 or ［＃...］
    text = re.sub(r"《[^》\n]{1,32}》", "", text)
    text = re.sub(r"［＃[^］\n]{1,80}］", "", text)
    text = text.replace("｜", "")
    # Strip inline parenthetical kana ruby immediately following kanji.
    text = re.sub(r"([一-龥々ヶ]+)[\(（]([ぁ-ゖァ-ヺー]{1,12})[\)）]", r"\1", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return text.strip()


_CTX_PARTICLES = frozenset({"の", "を", "が", "に", "で", "は", "と", "へ", "も", "から", "まで"})

HIGH_CONFUSION_HOMOPHONE_READINGS = frozenset({
    "くも", "ひく", "ひい", "はかる", "はかっ", "はから", "かく", "かい", "みる", "み",
    "なく", "ない", "きる", "きっ", "とる", "とっ", "きく", "きい", "とく", "とい",
    "さめる", "さめ", "つく", "つい", "おさめる", "おさめ", "たつ", "たて", "あう", "あっ",
    "かえる", "かえっ", "なおる", "なおす", "わく", "わかす", "しめる", "おくる", "かたい",
    "あつい", "はやい", "きかい", "しじ", "いじょう", "かがく", "かみ", "あめ", "はな", "はし",
    "こうせい", "しよう", "いどう", "しりょう", "せいど", "いこう", "きしゃ", "にわ",
    "じゅうじ", "くじ", "りょうほう", "ふか", "ないじ", "ひょう", "こうざ", "きのう",
    "こうえん", "せいさん", "かぜ", "かげ", "うつる", "うつす", "のぼる", "おりる", "さがす",
    "あける", "おきる", "おき", "でる", "で", "けんさ", "せい", "かわく", "まもる", "わたる",
})


def is_child_or_kana_heavy_doc(text: str, min_kanji_ratio: float = 0.15) -> bool:
    """Rejects child-directed kana-only or wakachigaki documents."""
    if not text:
        return False
    kanji = sum(1 for c in text if ("\u4e00" <= c <= "\u9fff") or c == "々")
    hira = sum(1 for c in text if "\u3041" <= c <= "\u3096")
    if kanji + hira >= 40 and (kanji / float(kanji + hira)) < min_kanji_ratio:
        return True
    if len(re.findall(r"[\u3041-\u3096]{2,}[ \u3000][\u3041-\u3096]{2,}", text)) >= 4:
        return True
    return False


def _has_kanji(s: str) -> bool:
    return any(("\u4e00" <= c <= "\u9fff") or c == "々" for c in s)


def extract_spans_from_tokens(
    tokens: list[tuple[str, str]],
    rng: random.Random,
    ctx_ratio: float = 0.70,
    max_ctx_chars: int = 48,
    min_span_chars: int = 2,
    max_span_chars: int = 36,
    initial_ctx: str = "",
    short_span_ratio: float = 0.30,
    long_span_ratio: float = 0.0,
    contextual_word_ratio: float = 0.35,
    pure_hira_ratio: float = 0.08,
    homophone_boost: bool = True,
    trivial_pure_hira_ratio: float = 1.0,
    ambiguous_token_flags: list[bool] | None = None,
    length_unit: str = "surface",
    max_reading_chars: int = 48,
    unctx_short_word_ratio: float = 0.0,
    short_word_candidates: set[str] | None = None,
    emit_token_range: bool = False,
) -> list[dict]:
    """Build (ctx, reading, surface) examples from morpheme (surface, hira_reading) pairs."""
    results: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    n = len(tokens)
    if n == 0:
        return results
    use_reading_len = length_unit == "reading"

    def _add_ex(ctx: str, reading: str, surface: str, start_idx: int, end_idx: int) -> None:
        if len(reading) < min_span_chars or len(reading) > max_reading_chars:
            if use_reading_len or len(reading) > max_reading_chars:
                return
        key = (ctx, reading, surface)
        if key not in seen:
            seen.add(key)
            item: dict = {"ctx": ctx, "reading": reading, "surface": surface}
            if emit_token_range:
                item["_span"] = (start_idx, end_idx)
            results.append(item)

    i = 0
    while i < n:
        surf0, read0 = tokens[i]
        if not surf0 or not is_valid_reading(read0):
            i += 1
            continue

        cap_len = max_reading_chars if use_reading_len else max_span_chars
        u_len = rng.random()
        if u_len < short_span_ratio:
            target_len = rng.randint(min_span_chars, min(6, cap_len))
        elif long_span_ratio > 0.0 and u_len < short_span_ratio + long_span_ratio:
            target_len = rng.randint(min(12, cap_len), min(32 if not use_reading_len else 48, cap_len))
        else:
            target_len = rng.randint(min_span_chars, cap_len)
        span_surfs: list[str] = []
        span_reads: list[str] = []
        cur_units = 0
        cur_read_len = 0
        j = i
        while j < n:
            s_j, r_j = tokens[j]
            if not s_j or not is_valid_reading(r_j):
                break
            unit_j = len(r_j) if use_reading_len else len(s_j)
            if cur_units > 0 and cur_units + unit_j > target_len:
                break
            if cur_read_len > 0 and cur_read_len + len(r_j) > max_reading_chars:
                break
            if unit_j > cap_len and cur_units == 0:
                break
            if len(r_j) > max_reading_chars and cur_read_len == 0:
                break
            span_surfs.append(s_j)
            span_reads.append(r_j)
            cur_units += unit_j
            cur_read_len += len(r_j)
            j += 1
            if cur_units >= target_len:
                break

        if min_span_chars <= cur_units <= cap_len and min_span_chars <= cur_read_len <= max_reading_chars:
            surface = "".join(span_surfs)
            reading = "".join(span_reads)
            keep_kanji_kata = (
                not any(ch in surface for ch in ("(", ")", "（", "）", " "))
                and _has_kanji_or_katakana(surface)
                and is_valid_reading(reading)
            )
            is_pure_hira_span = surface == reading and is_valid_reading(surface)
            if is_pure_hira_span and pure_hira_ratio > 0.0:
                if ambiguous_token_flags is not None and trivial_pure_hira_ratio < 1.0:
                    span_is_ambig = any(ambiguous_token_flags[i:j])
                    if span_is_ambig:
                        keep_pure_hira = pure_hira_ratio >= 1.0 or rng.random() < pure_hira_ratio
                    else:
                        keep_pure_hira = len(surface) <= 16 and rng.random() < trivial_pure_hira_ratio
                else:
                    keep_pure_hira = (
                        (pure_hira_ratio >= 1.0 or (3 <= len(surface) <= 16))
                        and (pure_hira_ratio >= 1.0 or rng.random() < pure_hira_ratio)
                    )
            else:
                keep_pure_hira = False
            if keep_kanji_kata or keep_pure_hira:
                prefix_text = initial_ctx + "".join(t[0] for t in tokens[:i])
                if prefix_text and rng.random() < ctx_ratio:
                    ctx = prefix_text[-max_ctx_chars:]
                else:
                    ctx = ""
                _add_ex(ctx, reading, surface, i, j)
        i = max(j, i + 1)

    if contextual_word_ratio > 0.0:
        for k in range(1, n):
            if tokens[k - 1][0] not in _CTX_PARTICLES:
                continue
            s_k, r_k = tokens[k]
            if not s_k or not is_valid_reading(r_k):
                continue
            if not (_has_kanji_or_katakana(s_k) or (pure_hira_ratio >= 0.5 and s_k == r_k)):
                continue
            surface = s_k
            reading = r_k
            end_k = k + 1
            if k + 1 < n:
                s_next, r_next = tokens[k + 1]
                if (
                    1 <= len(s_next) <= 2
                    and is_valid_reading(s_next)
                    and is_valid_reading(r_next)
                    and len(s_k) + len(s_next) <= 6
                    and len(r_k) + len(r_next) <= max_reading_chars
                    and (len(s_k) < 2 or rng.random() < 0.5)
                ):
                    surface = s_k + s_next
                    reading = r_k + r_next
                    end_k = k + 2
            if (
                not (2 <= len(surface) <= 6)
                or any(ch in surface for ch in ("(", ")", "（", "）", " "))
                or not is_valid_reading(reading)
                or len(reading) > max_reading_chars
            ):
                continue
            prefix_text = initial_ctx + "".join(t[0] for t in tokens[:k])
            if len(prefix_text) < 2:
                continue
            if rng.random() < contextual_word_ratio:
                ctx = prefix_text[-max_ctx_chars:]
                _add_ex(ctx, reading, surface, k, end_k)

    if unctx_short_word_ratio > 0.0:
        for k in range(n):
            s_k, r_k = tokens[k]
            if not s_k or not is_valid_reading(r_k):
                continue
            if not (2 <= len(r_k) <= 6) or not (1 <= len(s_k) <= 6):
                continue
            if not _has_kanji_or_katakana(s_k):
                continue
            if any(ch in s_k for ch in ("(", ")", "（", "）", " ")):
                continue
            if short_word_candidates is not None and s_k not in short_word_candidates:
                continue
            if rng.random() < unctx_short_word_ratio:
                _add_ex("", r_k, s_k, k, k + 1)

    if homophone_boost:
        for k in range(n):
            s_k, r_k = tokens[k]
            if not s_k or not is_valid_reading(r_k):
                continue
            if not (_has_kanji_or_katakana(s_k) or (pure_hira_ratio >= 0.5 and s_k == r_k)):
                continue
            word_s, word_r = s_k, r_k
            end_w = k + 1
            matched = r_k in HIGH_CONFUSION_HOMOPHONE_READINGS
            if not matched and k + 1 < n:
                s_n, r_n = tokens[k + 1]
                if (
                    1 <= len(s_n) <= 2
                    and is_valid_reading(r_n)
                    and (r_k + r_n) in HIGH_CONFUSION_HOMOPHONE_READINGS
                ):
                    word_s = s_k + s_n
                    word_r = r_k + r_n
                    end_w = k + 2
                    matched = True
            if not matched:
                continue
            # (a) Contextual word span with left context
            prefix_text = initial_ctx + "".join(t[0] for t in tokens[:k])
            if (
                len(prefix_text) >= 2
                and 1 <= len(word_s) <= 8
                and len(word_r) <= max_reading_chars
                and not any(ch in word_s for ch in ("(", ")", "（", "）", " "))
            ):
                ctx = prefix_text[-max_ctx_chars:]
                _add_ex(ctx, word_r, word_s, k, end_w)
            # (b) Self-contained clause span (empty ctx) for sentence-internal disambiguation
            start = max(0, k - rng.randint(2, 4))
            end = min(n, k + rng.randint(1, 2))
            clause_toks = tokens[start:end]
            if all(t[0] and is_valid_reading(t[1]) for t in clause_toks):
                c_surf = "".join(t[0] for t in clause_toks)
                c_read = "".join(t[1] for t in clause_toks)
                if (
                    4 <= len(c_surf) <= 20
                    and len(c_read) <= max_reading_chars
                    and _has_kanji_or_katakana(c_surf)
                    and is_valid_reading(c_read)
                    and not any(ch in c_surf for ch in ("(", ")", "（", "）", " "))
                ):
                    _add_ex("", c_read, c_surf, start, end)
    return results


def split_raw_doc_lines(raw_doc: str, preserve_japanese_punct: bool = True) -> list[str]:
    """Splits raw document on newlines BEFORE context normalization (D4) so headings,
    bullet lists, chat lines, and technical snippets do not merge past the 400-char cap.
    """
    sents: list[str] = []
    for raw_line in raw_doc.splitlines():
        cleaned_line = clean_text(raw_line, preserve_japanese_punct=preserve_japanese_punct)
        if not cleaned_line:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(cleaned_line):
            sent = sent.strip()
            if sent:
                sents.append(sent)
    return sents


def _split_doc_bucket(doc_key: str, val_ratio: float) -> str:
    """Splits train/val by DOCUMENT hash (D2) rather than (reading, surface) hash so
    frequent words like とりあえず / わかりました are never exiled from training.
    """
    digest = hashlib.blake2b(doc_key.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little") / float(1 << 64)
    return "val" if val < val_ratio else "train"


def _is_single_kanji_proper_noun(m) -> bool:
    surf = m.surface()
    if len(surf) != 1 or not _has_kanji(surf):
        return False
    pos = m.part_of_speech()
    return len(pos) >= 2 and pos[0] == "名詞" and pos[1] == "固有名詞"


def _sudachi_tokenize_sentence_with_flags(
    tokenizer,
    split_mode,
    sentence: str,
    rng: random.Random | None = None,
    recipe: str = "v6",
    ruby_map: dict[str, list[str]] | None = None,
    allowed_dict_readings: dict[str, set[str]] | None = None,
    dict_tables: DictTables | None = None,
    idiomatic_readings: bool | None = None,
) -> tuple[list[tuple[str, str]], list[bool]]:
    is_modern = recipe in ("v6", "v8")
    use_idiomatic = (recipe == "v8") if idiomatic_readings is None else idiomatic_readings
    s2r = dict_tables.surface_to_readings if dict_tables is not None else allowed_dict_readings
    r2s = dict_tables.reading_to_surfaces if dict_tables is not None else None
    morphemes = list(tokenizer.tokenize(sentence, split_mode))
    out: list[tuple[str, str]] = []
    flags: list[bool] = []
    idx = 0
    n_morph = len(morphemes)
    single_kanji_pn = (
        [_is_single_kanji_proper_noun(m) for m in morphemes] if is_modern else [False] * n_morph
    )
    while idx < n_morph:
        if is_modern:
            merged_width = 0
            for width in (3, 2):
                if idx + width <= n_morph:
                    cand_surf = "".join(morphemes[idx + k].surface() for k in range(width))
                    if cand_surf in _JUKUJIKUN_NUMERAL_COMPOUNDS:
                        merged_width = width
                        break
            if merged_width > 0:
                span = morphemes[idx : idx + merged_width]
                merged_surf = "".join(m.surface() for m in span)
                merged_default_hira = "".join(katakana_to_hiragana(m.reading_form() or "") for m in span)
                hira = sample_reading_with_priors(
                    merged_surf,
                    merged_default_hira,
                    rng=rng,
                    ruby_map=ruby_map,
                    allowed_dict_readings=s2r,
                    idiomatic_readings=use_idiomatic,
                    dict_tables=dict_tables,
                )
                out.append((merged_surf, hira if is_valid_reading(hira) else ""))
                flags.append(False)
                idx += merged_width
                continue

        cur_idx = idx
        m = morphemes[cur_idx]
        idx += 1
        surf = m.surface()
        pos = m.part_of_speech()
        pos0 = pos[0] if pos else ""
        pos1 = pos[1] if len(pos) > 1 else ""
        if not surf or pos0 == "空白" or surf.isspace():
            out.append((" ", ""))
            flags.append(False)
            continue
        if pos0 == "補助記号":
            out.append((surf, ""))
            flags.append(False)
            continue
        if is_modern and any(("0" <= c <= "9") or ("０" <= c <= "９") for c in surf):
            out.append((surf, ""))
            flags.append(False)
            continue
        if is_modern and single_kanji_pn[cur_idx]:
            if (cur_idx > 0 and single_kanji_pn[cur_idx - 1]) or (
                cur_idx + 1 < n_morph and single_kanji_pn[cur_idx + 1]
            ):
                out.append((surf, ""))
                flags.append(False)
                continue
        raw_read = m.reading_form() or ""
        hira = katakana_to_hiragana(raw_read)
        if is_modern:
            hira = sample_reading_with_priors(
                surf,
                hira,
                rng=rng,
                ruby_map=ruby_map,
                allowed_dict_readings=s2r,
                idiomatic_readings=use_idiomatic,
                dict_tables=dict_tables,
            )
        else:
            if surf == "明日" and hira == "あす" and (rng is None or rng.random() < 0.75):
                hira = "あした"
        if not is_valid_reading(hira):
            out.append((surf, ""))
            flags.append(False)
            continue
        if (
            is_modern
            and pos0 == "名詞"
            and pos1 == "固有名詞"
            and s2r is not None
            and not (ruby_map and surf in ruby_map)
            and hira not in s2r.get(surf, ())
        ):
            out.append((surf, ""))
            flags.append(False)
            continue
        is_ambig = False
        if surf == hira:
            norm_f = ""
            dict_f = ""
            try:
                norm_f = m.normalized_form() or ""
            except AttributeError:
                pass
            try:
                dict_f = m.dictionary_form() or ""
            except AttributeError:
                pass
            if _has_kanji(norm_f) or _has_kanji(dict_f):
                is_ambig = True
            elif r2s is not None and any(_has_kanji(s) for s in r2s.get(hira, ())):
                is_ambig = True
        out.append((surf, hira))
        flags.append(is_ambig)
    return out, flags


def _sudachi_tokenize_sentence(
    tokenizer,
    split_mode,
    sentence: str,
    rng: random.Random | None = None,
    recipe: str = "v6",
    ruby_map: dict[str, list[str]] | None = None,
    allowed_dict_readings: dict[str, set[str]] | None = None,
) -> list[tuple[str, str]]:
    toks, _ = _sudachi_tokenize_sentence_with_flags(
        tokenizer,
        split_mode,
        sentence,
        rng=rng,
        recipe=recipe,
        ruby_map=ruby_map,
        allowed_dict_readings=allowed_dict_readings,
    )
    return toks


def _normalize_doc_url(url: str | None) -> str:
    if not url:
        return ""
    raw = str(url).strip().lower()
    if not raw:
        return ""
    return raw.rstrip("/")


def filter_web_doc_row(
    row: dict,
    *,
    min_score: float | None = None,
    blocked_urls: set[str] | None = None,
) -> tuple[str, str, str] | None:
    """Validate a web-corpus row against Wikimedia domain blocklist, URL exclusions, and score."""
    url = str(row.get("url") or "").strip()
    if is_blocked_url(url):
        return None
    norm_url = _normalize_doc_url(url)
    if blocked_urls and norm_url and norm_url in blocked_urls:
        return None
    if min_score is not None and min_score > 0.0:
        raw_score = row.get("score")
        if raw_score is None:
            raw_score = row.get("quality_score")
        try:
            score_val = float(raw_score if raw_score is not None else 0.0)
        except (TypeError, ValueError):
            return None
        if score_val < min_score:
            return None
    text = row.get("text")
    if not isinstance(text, str) or len(text) < 40:
        return None
    doc_id = str(row.get("id") or norm_url or "")
    return doc_id, norm_url, text


def load_exclude_jsonl_full(paths: list[Path]) -> tuple[set[str], set[str], set[str], set[str]]:
    """Load holdout surfaces, normalized URLs, doc IDs, and titles from JSONL files."""
    excluded_surfaces: set[str] = set()
    excluded_urls: set[str] = set()
    excluded_ids: set[str] = set()
    excluded_titles: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                surf = obj.get("surface")
                if isinstance(surf, str) and len(surf) >= 4:
                    excluded_surfaces.add(surf)
                u = _normalize_doc_url(obj.get("url"))
                if u:
                    excluded_urls.add(u)
                doc_id = obj.get("id")
                if doc_id is not None and str(doc_id).strip():
                    excluded_ids.add(str(doc_id).strip())
                title = obj.get("title")
                if isinstance(title, str) and title.strip():
                    excluded_titles.add(title.strip())
    return excluded_surfaces, excluded_urls, excluded_ids, excluded_titles


def load_exclude_jsonl(paths: list[Path]) -> tuple[set[str], set[str]]:
    """Load holdout surfaces and normalized URLs from JSONL files (2-tuple API preserved)."""
    surfs, urls, _, _ = load_exclude_jsonl_full(paths)
    return surfs, urls


class DocDeduper:
    """Cross-source document-level deduplicator using normalized URL and text-prefix hash."""

    def __init__(self, max_hashes: int = 0) -> None:
        self.max_hashes = max(0, max_hashes)
        self.seen_urls: set[str] = set()
        self.seen_prefixes: set[int] = set()

    def is_dup_and_record(self, norm_url: str, text: str) -> bool:
        prefix_norm = re.sub(r"\s+", "", text[:256])
        ph = _sentence_hash64(prefix_norm) if prefix_norm else 0
        if norm_url and norm_url in self.seen_urls:
            return True
        if ph and ph in self.seen_prefixes:
            return True
        if self.max_hashes == 0 or len(self.seen_urls) < self.max_hashes:
            if norm_url:
                self.seen_urls.add(norm_url)
        if self.max_hashes == 0 or len(self.seen_prefixes) < self.max_hashes:
            if ph:
                self.seen_prefixes.add(ph)
        return False


def iter_fineweb2_docs(
    max_docs: int,
    num_shards: int = 1,
    shard_index: int = 0,
    split: str = "train",
    with_meta: bool = False,
) -> Iterator[str] | Iterator[tuple[str, str]]:
    if max_docs <= 0:
        return
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-2", "jpn_Jpan", split=split, streaming=True)
    use_modulo = False
    if num_shards > 1:
        try:
            ds = ds.shard(num_shards=num_shards, index=shard_index)
        except (AttributeError, ValueError, TypeError):
            use_modulo = True
    count = 0
    for raw_idx, row in enumerate(ds):
        if use_modulo and (raw_idx % num_shards) != shard_index:
            continue
        url = row.get("url")
        if is_blocked_url(url):
            continue
        text = row.get("text")
        if not isinstance(text, str) or len(text) < 40:
            continue
        if with_meta:
            doc_id = str(row.get("id") or url or "")
            yield doc_id, text
        else:
            yield text
        count += 1
        if count >= max_docs:
            break


def iter_fineweb2_edu_docs(
    max_docs: int,
    *,
    config: str = "small_tokens_cleaned",
    split: str = "train",
    num_shards: int = 1,
    shard_index: int = 0,
    min_score: float = 0.0,
    skip_rows: int = 0,
    blocked_urls: set[str] | None = None,
    with_meta: bool = False,
) -> Iterator[str] | Iterator[tuple[str, str, str]]:
    """Stream ODC-By v1.0 `hotchpotch/fineweb-2-edu-japanese` with Wikimedia & score filters.

    `skip_rows` skips duplicate head rows (e.g. first 10,000 duplicate rows in
    `small_tokens_cleaned`) on shard 0 when `ds.shard` is used, or globally when modulo-sharding.
    """
    if max_docs <= 0:
        return
    from datasets import load_dataset

    ds = load_dataset("hotchpotch/fineweb-2-edu-japanese", config, split=split, streaming=True)
    use_modulo = False
    if num_shards > 1:
        try:
            ds = ds.shard(num_shards=num_shards, index=shard_index)
        except (AttributeError, ValueError, TypeError):
            use_modulo = True
    eff_skip = max(0, int(skip_rows)) if (use_modulo or shard_index == 0) else 0
    count = 0
    for raw_idx, row in enumerate(ds):
        if raw_idx < eff_skip:
            continue
        if use_modulo and (raw_idx % num_shards) != shard_index:
            continue
        filtered = filter_web_doc_row(row, min_score=min_score, blocked_urls=blocked_urls)
        if filtered is None:
            continue
        doc_id, norm_url, text = filtered
        if with_meta:
            yield doc_id, norm_url, text
        else:
            yield text
        count += 1
        if count >= max_docs:
            break


_ARCHAIC_LAW_MARKERS = ("ヲ", "ハ", "ニ", "ノ", "タル", "スルコト", "ニ依リ", "ニ付キ")


def is_archaic_law_text(text: str, metadata: dict | None = None) -> bool:
    """Reject Meiji/Taisho/early-Showa katakana-bungo statutes from `nlp-waseda/e_gov`."""
    if isinstance(metadata, dict):
        era = str(metadata.get("Era") or "")
        year = metadata.get("Year")
        if era in ("Meiji", "Taisho"):
            return True
        if era == "Showa":
            try:
                if int(year) < 21:
                    return True
            except (TypeError, ValueError):
                return True
    head = text[:600]
    if not head:
        return True
    kata_hits = sum(head.count(m) for m in ("ヲ", "ニ依", "ニ付", "タル者", "スルコト", "為ス"))
    if kata_hits >= 2:
        return True
    if head.count("ヲ") >= 1 and (head.count("ハ") >= 2 or head.count("ニ") >= 3):
        return True
    return False


def iter_egov_docs(
    max_docs: int,
    *,
    num_shards: int = 1,
    shard_index: int = 0,
    blocked_ids: set[str] | None = None,
    with_meta: bool = False,
) -> Iterator[str] | Iterator[tuple[str, str]]:
    """Stream modern Japanese laws from `nlp-waseda/e_gov` (`train` split ONLY, PDL1.0/CC BY 4.0)."""
    if max_docs <= 0:
        return
    from datasets import load_dataset

    ds = load_dataset("nlp-waseda/e_gov", split="train", streaming=True)
    count = 0
    for raw_idx, row in enumerate(ds):
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        doc_id = str(meta.get("LawNum") or row.get("id") or raw_idx).strip()
        if num_shards > 1:
            digest = hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest()
            if int.from_bytes(digest, "little") % num_shards != shard_index:
                continue
        if blocked_ids and doc_id in blocked_ids:
            continue
        text = row.get("text")
        if not isinstance(text, str) or len(text) < 60:
            continue
        if is_archaic_law_text(text, meta):
            continue
        if with_meta:
            yield doc_id, text
        else:
            yield text
        count += 1
        if count >= max_docs:
            break


_MDN_FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
_MDN_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_MDN_MACRO_RE = re.compile(r"\{\{[^{}]*\}\}")
_MDN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MDN_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MDN_HTML_TAG_RE = re.compile(r"<[^>]+>")


def clean_mdn_markdown(md_text: str) -> str:
    """Clean MDN JA Markdown into Japanese technical prose (strips YAML, macros, code, HTML)."""
    text = _MDN_FRONTMATTER_RE.sub("", md_text)
    text = _MDN_FENCE_RE.sub("\n", text)
    # Remove nested Kuma macros cleanly in up to 3 passes
    for _ in range(3):
        next_t = _MDN_MACRO_RE.sub("", text)
        if next_t == text:
            break
        text = next_t
    text = _MDN_LINK_RE.sub(r"\1", text)
    text = _MDN_INLINE_CODE_RE.sub(r"\1", text)
    text = _MDN_HTML_TAG_RE.sub(" ", text)
    kept: list[str] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("|") or set(ln) <= set("-=:|* "):
            continue
        ln = re.sub(r"^#{1,6}\s*", "", ln)
        ln = re.sub(r"^[-*+]\s+", "", ln)
        ln = re.sub(r"^>\s*", "", ln)
        ln = ln.replace("**", "").replace("__", "")
        if len(ln) >= 6:
            kept.append(ln)
    return "\n".join(kept).strip()


def iter_mdn_ja_docs(
    mdn_dir: Path | None,
    max_docs: int,
    *,
    num_shards: int = 1,
    shard_index: int = 0,
    blocked_ids: set[str] | None = None,
    with_meta: bool = False,
) -> Iterator[str] | Iterator[tuple[str, str]]:
    """Iterate cleaned MDN JA (`files/ja`) Markdown articles (CC BY-SA 2.5 -> 4.0)."""
    if max_docs <= 0 or mdn_dir is None or not mdn_dir.is_dir():
        return
    # Normalize relative id prefix to match v8_dev_5k_exclude.jsonl ("files/ja/.../index.md")
    base_prefix = "files/ja/"
    if mdn_dir.name == "ja" and mdn_dir.parent.name == "files":
        search_root = mdn_dir
    elif (mdn_dir / "files" / "ja").is_dir():
        search_root = mdn_dir / "files" / "ja"
    else:
        search_root = mdn_dir
    count = 0
    for md_path in sorted(search_root.rglob("index.md")):
        rel = md_path.relative_to(search_root).as_posix()
        if rel.startswith("conflicting/"):
            continue
        doc_id = f"{base_prefix}{rel}"
        if num_shards > 1:
            digest = hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest()
            if int.from_bytes(digest, "little") % num_shards != shard_index:
                continue
        if blocked_ids and doc_id in blocked_ids:
            continue
        try:
            raw = md_path.read_text(encoding="utf-8")
        except OSError:
            continue
        cleaned = clean_mdn_markdown(raw)
        if len(cleaned) < 60:
            continue
        if with_meta:
            yield doc_id, cleaned
        else:
            yield cleaned
        count += 1
        if count >= max_docs:
            break


def iter_fineweb2_hq_docs(
    max_docs: int,
    *,
    config: str = "jpn_Jpan",
    split: str = "train",
    num_shards: int = 1,
    shard_index: int = 0,
    blocked_urls: set[str] | None = None,
    with_meta: bool = False,
) -> Iterator[str] | Iterator[tuple[str, str, str]]:
    """Stream ODC-By v1.0 `epfml/FineWeb2-HQ` with Wikimedia domain & exclusion filters."""
    if max_docs <= 0:
        return
    from datasets import load_dataset

    ds = load_dataset("epfml/FineWeb2-HQ", config, split=split, streaming=True)
    use_modulo = False
    if num_shards > 1:
        try:
            ds = ds.shard(num_shards=num_shards, index=shard_index)
        except (AttributeError, ValueError, TypeError):
            use_modulo = True
    count = 0
    for raw_idx, row in enumerate(ds):
        if use_modulo and (raw_idx % num_shards) != shard_index:
            continue
        filtered = filter_web_doc_row(row, blocked_urls=blocked_urls)
        if filtered is None:
            continue
        doc_id, norm_url, text = filtered
        if with_meta:
            yield doc_id, norm_url, text
        else:
            yield text
        count += 1
        if count >= max_docs:
            break


def iter_aozora_docs(
    max_docs: int,
    num_shards: int = 1,
    shard_index: int = 0,
    with_meta: bool = False,
) -> Iterator[str] | Iterator[tuple[str, str]]:
    if max_docs <= 0:
        return
    from datasets import load_dataset

    ds = load_dataset("globis-university/aozorabunko-clean", split="train", streaming=True)
    count = 0
    for raw_idx, row in enumerate(ds):
        if num_shards > 1 and (raw_idx % num_shards) != shard_index:
            continue
        if not is_shinjishin_kana_aozora(row):
            continue
        text = row.get("text")
        if not isinstance(text, str) or len(text) < 40:
            continue
        if with_meta:
            meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
            doc_id = str(row.get("作品ID") or meta.get("作品ID") or row.get("id") or "")
            yield doc_id, text
        else:
            yield text
        count += 1
        if count >= max_docs:
            break


def iter_wikipedia_docs(
    max_docs: int,
    num_shards: int = 1,
    shard_index: int = 0,
    dataset: str = "wikimedia/wikipedia",
    config: str = "20231101.ja",
    id_hash_shard: bool = True,
    blocked_ids: set[str] | None = None,
    blocked_titles: set[str] | None = None,
    with_meta: bool = False,
) -> Iterator[str] | Iterator[tuple[str, str, str]]:
    if max_docs <= 0:
        return
    from datasets import load_dataset

    ds = load_dataset(dataset, config, split="train", streaming=True)
    use_modulo = False
    if num_shards > 1 and not id_hash_shard:
        try:
            ds = ds.shard(num_shards=num_shards, index=shard_index)
        except (AttributeError, ValueError, TypeError):
            use_modulo = True
    count = 0
    for raw_idx, row in enumerate(ds):
        doc_id = str(row.get("id") or row.get("title") or raw_idx).strip()
        if num_shards > 1:
            if id_hash_shard:
                digest = hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest()
                if int.from_bytes(digest, "little") % num_shards != shard_index:
                    continue
            elif use_modulo and (raw_idx % num_shards) != shard_index:
                continue
        title = str(row.get("title") or "").strip()
        if blocked_ids and doc_id in blocked_ids:
            continue
        if blocked_titles and title in blocked_titles:
            continue
        text = row.get("text")
        if not isinstance(text, str):
            continue
        if with_meta:
            yield doc_id, title, text
        else:
            cleaned = clean_wikipedia_text(text, title=title)
            if not cleaned:
                continue
            yield cleaned
        count += 1
        if count >= max_docs:
            break


def _has_doukun_iji_token(tokens: list[tuple[str, str]], start: int, end: int) -> bool:
    for s, _ in tokens[start:end]:
        if s in DOUKUN_IJI_SURFACES:
            return True
    return False


def _build_prev2_key(tokens: list[tuple[str, str]], pos: int) -> str:
    p1 = tokens[pos - 1][0] if pos >= 1 else "^"
    p2 = tokens[pos - 2][0] if pos >= 2 else "^"
    return f"{p2}{p1}\t{tokens[pos][1]}"


def load_majority_filter(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def build_trusted_majority_stats(
    sentences: Iterable[str],
    tokenizer,
    split_mode,
    *,
    min_count: int = 20,
    min_share: float = 0.90,
) -> dict[str, str]:
    """Build `(prev2_surface + reading) -> majority_surface` consensus map from trusted GREEN text."""
    counts: dict[str, dict[str, int]] = {}
    for sent in sentences:
        toks, _ = _sudachi_tokenize_sentence_with_flags(tokenizer, split_mode, sent, rng=None, recipe="v8")
        for idx, (s, r) in enumerate(toks):
            if not r or not is_valid_reading(r) or s not in DOUKUN_IJI_SURFACES:
                continue
            key = _build_prev2_key(toks, idx)
            bucket = counts.setdefault(key, {})
            bucket[s] = bucket.get(s, 0) + 1
    out: dict[str, str] = {}
    for key, bucket in counts.items():
        total = sum(bucket.values())
        if total < min_count:
            continue
        top_surf, top_cnt = max(bucket.items(), key=lambda kv: kv[1])
        if (top_cnt / float(total)) >= min_share:
            out[key] = top_surf
    return out


def prepare_corpus(args: argparse.Namespace) -> dict[str, int | str]:
    from sudachipy import Dictionary, SplitMode

    num_shards = getattr(args, "num_shards", 1)
    shard_index = getattr(args, "shard_index", 0)
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"Invalid shard config: num_shards={num_shards}, shard_index={shard_index}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

    eval_paths = [Path(p) for p in (args.eval_tsv or DEFAULT_EVAL_TSVS)]
    blocked_surfaces, blocked_readings = load_eval_blocklist(eval_paths)
    hash_exclude_paths = [Path(p) for p in (getattr(args, "exclude_hashes_file", None) or [])]
    blocked_surface_hashes, blocked_reading_hashes = load_exclude_hashes(hash_exclude_paths)

    recipe = getattr(args, "recipe", "v6")
    is_v8 = recipe == "v8"
    is_modern = recipe in ("v6", "v8")
    sudachi_dict = getattr(args, "sudachi_dict", None) or ("full" if is_v8 else "core")
    tokenizer = Dictionary(dict=sudachi_dict).create() if sudachi_dict != "core" else Dictionary().create()
    rng = random.Random(args.seed)
    pure_hira_ratio = 1.0 if (is_modern and args.pure_hira_ratio is None) else (0.08 if args.pure_hira_ratio is None else args.pure_hira_ratio)
    trivial_pure_hira_ratio = (
        0.2
        if (is_modern and getattr(args, "trivial_pure_hira_ratio", None) is None)
        else (1.0 if getattr(args, "trivial_pure_hira_ratio", None) is None else args.trivial_pure_hira_ratio)
    )
    homophone_boost = False if (is_modern and args.homophone_boost is None) else (True if args.homophone_boost is None else args.homophone_boost)
    tech_biz_boost = max(1, int(getattr(args, "tech_biz_boost", 1)))
    max_dedup = max(0, int(getattr(args, "max_dedup_hashes", 0)))
    fineweb_split = getattr(args, "fineweb_split", "train")
    max_fw_edu = max(0, int(getattr(args, "max_fineweb_edu_docs", 0)))
    fw_edu_config = getattr(args, "fineweb_edu_config", "small_tokens_cleaned")
    fw_edu_min_score = float(getattr(args, "fineweb_edu_min_score", 0.0))
    fw_edu_skip_rows_arg = getattr(args, "fineweb_edu_skip_rows", None)
    fw_edu_skip_rows = max(0, int((10000 if is_v8 else 0) if fw_edu_skip_rows_arg is None else fw_edu_skip_rows_arg))
    max_fw_hq = max(0, int(getattr(args, "max_fineweb_hq_docs", 0)))
    max_egov = max(0, int(getattr(args, "max_egov_docs", 0)))
    mdn_ja_dir_s = str(getattr(args, "mdn_ja_dir", "") or "")
    mdn_ja_dir = Path(mdn_ja_dir_s) if mdn_ja_dir_s else None
    max_mdn = max(0, int(getattr(args, "max_mdn_docs", 0)))
    long_span_arg = getattr(args, "long_span_ratio", None)
    long_span_ratio = max(0.0, min(1.0, float((0.20 if is_v8 else 0.0) if long_span_arg is None else long_span_arg)))
    exclude_paths = [Path(p) for p in (getattr(args, "exclude_jsonl", None) or [])]
    excluded_surfaces, excluded_urls, excluded_ids, excluded_titles = load_exclude_jsonl_full(exclude_paths)
    doc_deduper = DocDeduper(max_hashes=max_dedup)
    max_wiki = max(0, int(getattr(args, "max_wikipedia_docs", 0)))
    default_wiki_ex = 60 if is_v8 else 18
    raw_wiki_ex = getattr(args, "max_examples_per_wiki_doc", None)
    max_wiki_ex = default_wiki_ex if raw_wiki_ex is None else max(0, int(raw_wiki_ex))
    wiki_dataset = getattr(args, "wiki_dataset", "wikimedia/wikipedia")
    wiki_config = getattr(args, "wiki_config", "20231101.ja")
    seen_sent_hashes: set[int] = set()
    overlay_json_s = str(getattr(args, "overlay_json", "") or "")
    dict_tables = load_dict_tables(
        Path(args.dict_tsv) if getattr(args, "dict_tsv", "") else None,
        Path(overlay_json_s) if overlay_json_s else None,
    )
    allowed_dict_readings = dict_tables.surface_to_readings if dict_tables is not None else None
    rw_arg = getattr(args, "raw_web_homophone_keep_ratio", None)
    raw_web_homophone_keep = float((0.30 if is_v8 else 1.0) if rw_arg is None else rw_arg)
    majority_filter = load_majority_filter(
        Path(args.majority_filter_json) if getattr(args, "majority_filter_json", "") else None
    )
    contrastive_only = bool(getattr(args, "contrastive_only", False))
    ur_arg = getattr(args, "unreachable_keep_ratio", None)
    unreachable_keep = float((0.20 if is_v8 else 1.0) if ur_arg is None else ur_arg)
    usw_arg = getattr(args, "unctx_short_word_ratio", None)
    unctx_short_word_ratio = float((0.03 if is_v8 else 0.0) if usw_arg is None else usw_arg)
    hd_arg = getattr(args, "hist_doc_ratio", None)
    hc_arg = getattr(args, "hist_corr_ratio", None)
    hn_arg = getattr(args, "hist_neg_ratio", None)
    hist_doc_ratio = float((0.15 if is_v8 else 0.0) if hd_arg is None else hd_arg)
    hist_corr_ratio = float((0.05 if is_v8 else 0.0) if hc_arg is None else hc_arg)
    hist_neg_ratio = float((0.10 if is_v8 else 0.0) if hn_arg is None else hn_arg)
    raw_hist_ratio = getattr(args, "hist_ratio", None)
    if raw_hist_ratio is not None:
        hr = max(0.0, min(1.0, float(raw_hist_ratio)))
        base_sum = hist_doc_ratio + hist_corr_ratio + hist_neg_ratio
        if base_sum > 0.0:
            scale = hr / base_sum
            hist_doc_ratio *= scale
            hist_corr_ratio *= scale
            hist_neg_ratio *= scale
        else:
            hist_doc_ratio = hr * 0.50
            hist_corr_ratio = hr * (1.0 / 6.0)
            hist_neg_ratio = hr * (1.0 / 3.0)
    hist_enabled = (hist_doc_ratio + hist_corr_ratio + hist_neg_ratio) > 0.0
    length_unit = "reading" if is_v8 else "surface"

    stats: dict[str, int | str] = {
        "recipe": recipe,
        "sudachi_dict": sudachi_dict,
        "fineweb_split": fineweb_split,
        "long_span_ratio": str(long_span_ratio),
        "length_unit": length_unit,
        "docs_processed": 0,
        "docs_fineweb_hq": 0,
        "docs_fineweb_edu": 0,
        "docs_egov": 0,
        "docs_mdn": 0,
        "docs_tech_biz": 0,
        "docs_wikipedia": 0,
        "wiki_gold_pairs": 0,
        "examples_written_train": 0,
        "examples_written_val": 0,
        "examples_from_wikipedia": 0,
        "examples_with_ctx": 0,
        "examples_empty_ctx": 0,
        "examples_with_hist_doc": 0,
        "examples_with_hist_corr": 0,
        "examples_with_hist_neg": 0,
        "eval_leaks_dropped": 0,
        "excluded_hits_dropped": 0,
        "duplicate_docs_skipped": 0,
        "boilerplate_skipped": 0,
        "archaic_aozora_skipped": 0,
        "child_kana_docs_skipped": 0,
        "duplicate_sentences_skipped": 0,
        "homophone_raw_web_dropped": 0,
        "majority_filter_dropped": 0,
        "dp_unreachable_dropped": 0,
        "max_reading_chars_seen": 0,
        "aozora_ruby_entries": 0,
        "license_tag": "CC-BY-SA-4.0" if (max_wiki > 0 or max_mdn > 0) else "ODC-By-1.0+CC-BY-4.0",
    }

    def doc_stream() -> Iterator[tuple[str, str, str, str, str]]:
        for doc_id, norm_url, doc in iter_fineweb2_hq_docs(
            max_fw_hq,
            num_shards=num_shards,
            shard_index=shard_index,
            blocked_urls=excluded_urls or None,
            with_meta=True,
        ):
            yield "fineweb2_hq", doc_id, "", norm_url, doc
        for doc_id, norm_url, doc in iter_fineweb2_edu_docs(
            max_fw_edu,
            config=fw_edu_config,
            num_shards=num_shards,
            shard_index=shard_index,
            min_score=fw_edu_min_score,
            skip_rows=fw_edu_skip_rows,
            blocked_urls=excluded_urls or None,
            with_meta=True,
        ):
            yield "fineweb2_edu", doc_id, "", norm_url, doc
        for doc_id, doc in iter_fineweb2_docs(
            args.max_fineweb_docs,
            num_shards=num_shards,
            shard_index=shard_index,
            split=fineweb_split,
            with_meta=True,
        ):
            yield "fineweb2", doc_id, "", "", doc
        for doc_id, doc in iter_egov_docs(
            max_egov,
            num_shards=num_shards,
            shard_index=shard_index,
            blocked_ids=excluded_ids or None,
            with_meta=True,
        ):
            yield "e_gov", doc_id, "", "", doc
        for doc_id, doc in iter_mdn_ja_docs(
            mdn_ja_dir,
            max_mdn,
            num_shards=num_shards,
            shard_index=shard_index,
            blocked_ids=excluded_ids or None,
            with_meta=True,
        ):
            yield "mdn_ja", doc_id, "", "", doc
        for doc_id, doc in iter_aozora_docs(
            args.max_aozora_docs,
            num_shards=num_shards,
            shard_index=shard_index,
            with_meta=True,
        ):
            yield "aozora", doc_id, "", "", doc
        for doc_id, title, doc in iter_wikipedia_docs(
            max_wiki,
            num_shards=num_shards,
            shard_index=shard_index,
            dataset=wiki_dataset,
            config=wiki_config,
            id_hash_shard=True,
            blocked_ids=excluded_ids or None,
            blocked_titles=excluded_titles or None,
            with_meta=True,
        ):
            yield "wikipedia", doc_id, title, "", doc

    neg_frag_pool: list[tuple[str, str]] = []
    neg_corr_pool: list[tuple[str, str, str]] = []
    max_neg_frags = 2048
    max_neg_corrs = 512

    with (
        train_path.open("w", encoding="utf-8") as f_train,
        val_path.open("w", encoding="utf-8") as f_val,
    ):
        for source, doc_id, doc_title, norm_url, raw_doc in doc_stream():
            if doc_id and doc_id in excluded_ids:
                stats["excluded_hits_dropped"] += 1
                continue
            if source != "wikipedia" and doc_deduper.is_dup_and_record(norm_url, raw_doc):
                stats["duplicate_docs_skipped"] += 1
                continue
            stats["docs_processed"] += 1
            if source == "fineweb2_hq":
                stats["docs_fineweb_hq"] += 1
            elif source == "fineweb2_edu":
                stats["docs_fineweb_edu"] += 1
            elif source == "e_gov":
                stats["docs_egov"] += 1
            elif source == "mdn_ja":
                stats["docs_mdn"] += 1
            ruby_map: dict[str, list[str]] | None = None
            gold_pair: tuple[str, str] | None = None
            doc_text = raw_doc
            if source == "wikipedia":
                doc_text, ruby_map, gold_pair = prepare_wikipedia_k2k_doc(raw_doc, title=doc_title)
                if not doc_text:
                    continue
                stats["docs_wikipedia"] += 1
            elif is_modern and source == "aozora":
                doc_text, ruby_map = extract_aozora_ruby_spans(raw_doc)
                stats["aozora_ruby_entries"] += len(ruby_map)
            sents = (
                split_raw_doc_lines(doc_text, preserve_japanese_punct=True)
                if is_modern
                else _SENTENCE_SPLIT_RE.split(clean_text(doc_text, preserve_japanese_punct=False))
            )
            if not sents:
                continue
            doc_joined = "\n".join(sents)
            if is_modern and is_child_or_kana_heavy_doc(doc_joined):
                stats["child_kana_docs_skipped"] += 1
                continue
            stable_id = doc_id or str(_sentence_hash64(doc_joined[:256]))
            doc_key = f"{source}\t{stable_id}"
            bucket = _split_doc_bucket(doc_key, args.val_ratio)
            repeat = 1
            if (
                is_modern
                and source in ("fineweb2", "fineweb2_hq", "fineweb2_edu", "mdn_ja")
                and tech_biz_boost > 1
                and is_tech_or_business_doc(doc_joined)
            ):
                stats["docs_tech_biz"] += 1
                repeat = tech_biz_boost

            doc_frags: list[tuple[int, str]] = []
            doc_misses: list[tuple[int, str, str]] = []

            def _attach_history(ex: dict, s_pos: int) -> None:
                if not hist_enabled:
                    return
                u = rng.random()
                if u < hist_doc_ratio:
                    cands = [fg for sp_i, fg in doc_frags if sp_i < s_pos - 1]
                    if cands:
                        k_pick = min(len(cands), rng.randint(1, 4))
                        ex["hist"] = cands[-k_pick:]
                        stats["examples_with_hist_doc"] += 1
                elif u < hist_doc_ratio + hist_corr_ratio:
                    misses = [m for sp_i, r, s in doc_misses if sp_i < s_pos for m in ((r, s),)]
                    if misses:
                        rel = [m for m in misses if m[1] in ex["surface"] or m[0] in ex["reading"]]
                        picked = (rel if rel else misses)[-3:]
                        ex["hist_corr"] = [[r, s] for r, s in picked]
                        prior_f = [fg for sp_i, fg in doc_frags if sp_i < s_pos - 1]
                        if prior_f:
                            ex["hist"] = prior_f[-rng.randint(1, 2) :]
                        stats["examples_with_hist_corr"] += 1
                elif u < hist_doc_ratio + hist_corr_ratio + hist_neg_ratio:
                    other_f = [fg for dk, fg in neg_frag_pool if dk != doc_key]
                    other_c = [(r, s) for dk, r, s in neg_corr_pool if dk != doc_key and r not in ex["reading"]]
                    if other_f:
                        k_pick = min(len(other_f), rng.randint(1, 3))
                        ex["hist"] = rng.sample(other_f, k_pick)
                    if other_c and rng.random() < 0.30:
                        r, s = rng.choice(other_c)
                        ex["hist_corr"] = [[r, s]]
                    if "hist" in ex or "hist_corr" in ex:
                        stats["examples_with_hist_neg"] += 1

            def _write_example(ex: dict, is_wiki_gold: bool = False) -> bool:
                ex.pop("_span", None)
                rlen = len(ex["reading"])
                if rlen > int(stats["max_reading_chars_seen"]):
                    stats["max_reading_chars_seen"] = rlen
                if rlen > 48:
                    return False
                if excluded_surfaces and ex["surface"] in excluded_surfaces:
                    stats["excluded_hits_dropped"] += 1
                    return False
                if is_eval_leak(
                    ex["reading"],
                    ex["surface"],
                    blocked_surfaces,
                    blocked_readings,
                    blocked_surface_hashes=blocked_surface_hashes,
                    blocked_reading_hashes=blocked_reading_hashes,
                ):
                    stats["eval_leaks_dropped"] += 1
                    return False
                line = json.dumps(ex, ensure_ascii=False) + "\n"
                if bucket == "val":
                    f_val.write(line)
                    stats["examples_written_val"] += 1
                else:
                    f_train.write(line)
                    stats["examples_written_train"] += 1
                if source == "wikipedia":
                    stats["examples_from_wikipedia"] += 1
                    if is_wiki_gold:
                        stats["wiki_gold_pairs"] += 1
                if ex["ctx"]:
                    stats["examples_with_ctx"] += 1
                else:
                    stats["examples_empty_ctx"] += 1
                return True

            wiki_written_this_doc = 0
            if source == "wikipedia" and gold_pair is not None and not contrastive_only:
                gold_r, gold_s = gold_pair
                if len(gold_r) <= 48 and _write_example({"ctx": "", "reading": gold_r, "surface": gold_s}, is_wiki_gold=True):
                    wiki_written_this_doc += 1
                total_written = stats["examples_written_train"] + stats["examples_written_val"]
                if args.max_examples > 0 and total_written >= args.max_examples:
                    return stats

            sent_indices = list(range(len(sents)))
            prev_tails: list[str] = []
            if source == "wikipedia" and max_wiki_ex > 0 and len(sents) > 2:
                # Precompute sentence-boundary tails for random-order body sampling.
                cur_tail = ""
                for s_raw in sents:
                    s_clean = s_raw.strip()
                    prev_tails.append(cur_tail)
                    if len(s_clean) < 4 or len(s_clean) > 400 or is_boilerplate_sentence(s_clean):
                        cur_tail = ""
                    else:
                        cur_tail = (cur_tail + s_clean)[-48:]
                tail_indices = sent_indices[2:]
                rng.shuffle(tail_indices)
                sent_indices = sent_indices[:2] + tail_indices

            short_word_cands: set[str] | dict[str, set[str]] | None = None
            if unctx_short_word_ratio > 0.0:
                if ruby_map and allowed_dict_readings is not None:
                    short_word_cands = set(ruby_map.keys())
                elif ruby_map:
                    short_word_cands = set(ruby_map.keys())
                elif allowed_dict_readings is not None:
                    short_word_cands = allowed_dict_readings
                else:
                    short_word_cands = None

            prev_doc_tail = ""
            for s_pos in sent_indices:
                if source == "wikipedia" and max_wiki_ex > 0 and wiki_written_this_doc >= max_wiki_ex:
                    break
                sent = sents[s_pos].strip()
                eff_tail = prev_tails[s_pos] if prev_tails else prev_doc_tail
                if len(sent) < 4 or len(sent) > 400:
                    if is_modern:
                        prev_doc_tail = ""
                    continue
                if is_boilerplate_sentence(sent):
                    stats["boilerplate_skipped"] += 1
                    if is_modern:
                        prev_doc_tail = ""
                    continue
                if is_modern and source == "aozora" and is_archaic_aozora_sentence(sent):
                    stats["archaic_aozora_skipped"] += 1
                    prev_doc_tail = ""
                    continue
                if is_modern:
                    sh = _sentence_hash64(sent)
                    if sh in seen_sent_hashes:
                        stats["duplicate_sentences_skipped"] += 1
                        prev_doc_tail = ""
                        continue
                    if max_dedup == 0 or len(seen_sent_hashes) < max_dedup:
                        seen_sent_hashes.add(sh)
                toks, ambig_flags = _sudachi_tokenize_sentence_with_flags(
                    tokenizer,
                    SplitMode.C,
                    sent,
                    rng=rng,
                    recipe=recipe,
                    ruby_map=ruby_map,
                    allowed_dict_readings=allowed_dict_readings,
                    dict_tables=dict_tables,
                )
                for _ in range(repeat):
                    examples = extract_spans_from_tokens(
                        toks,
                        rng=rng,
                        ctx_ratio=args.ctx_ratio,
                        max_ctx_chars=48,
                        min_span_chars=2,
                        max_span_chars=36,
                        initial_ctx=eff_tail,
                        long_span_ratio=long_span_ratio,
                        pure_hira_ratio=pure_hira_ratio,
                        homophone_boost=homophone_boost,
                        trivial_pure_hira_ratio=trivial_pure_hira_ratio,
                        ambiguous_token_flags=ambig_flags,
                        length_unit=length_unit,
                        max_reading_chars=48,
                        unctx_short_word_ratio=unctx_short_word_ratio,
                        short_word_candidates=short_word_cands,
                        emit_token_range=True,
                    )
                    for ex in examples:
                        span_bounds = ex.get("_span")
                        s_i, e_i = span_bounds if span_bounds else (0, len(toks))
                        has_homophone = _has_doukun_iji_token(toks, s_i, e_i)
                        if contrastive_only and not has_homophone:
                            continue
                        if source == "fineweb2" and has_homophone:
                            if majority_filter:
                                maj_drop = False
                                for ti in range(s_i, e_i):
                                    t_s, t_r = toks[ti]
                                    if t_s in DOUKUN_IJI_SURFACES:
                                        m_key = _build_prev2_key(toks, ti)
                                        expected_s = majority_filter.get(m_key)
                                        if expected_s is not None and expected_s != t_s:
                                            maj_drop = True
                                            break
                                if maj_drop:
                                    stats["majority_filter_dropped"] += 1
                                    continue
                            if raw_web_homophone_keep < 1.0 and rng.random() >= raw_web_homophone_keep:
                                stats["homophone_raw_web_dropped"] += 1
                                continue
                        if (
                            is_v8
                            and dict_tables is not None
                            and unreachable_keep < 1.0
                            and _has_kanji(ex["surface"])
                            and not surface_matches_reading_dp(
                                ex["reading"], ex["surface"], dict_tables.reading_to_surfaces
                            )
                            and rng.random() >= unreachable_keep
                        ):
                            stats["dp_unreachable_dropped"] += 1
                            continue
                        _attach_history(ex, s_pos)
                        if source == "wikipedia" and max_wiki_ex > 0 and wiki_written_this_doc >= max_wiki_ex:
                            break
                        if _write_example(ex):
                            if source == "wikipedia":
                                wiki_written_this_doc += 1
                        total_written = stats["examples_written_train"] + stats["examples_written_val"]
                        if args.max_examples > 0 and total_written >= args.max_examples:
                            return stats

                if hist_enabled:
                    if 8 <= len(sent) <= 24:
                        doc_frags.append((s_pos, sent))
                    elif len(sent) > 24:
                        doc_frags.append((s_pos, sent[:20]))
                    if dict_tables is not None:
                        for t_s, t_r in toks:
                            if (
                                2 <= len(t_r) <= 16
                                and _has_kanji_or_katakana(t_s)
                                and is_valid_reading(t_r)
                                and dict_tables.best_surface_by_reading.get(t_r) not in (None, t_s)
                            ):
                                doc_misses.append((s_pos, t_r, t_s))
                prev_doc_tail = (prev_doc_tail + sent)[-48:]

            if hist_enabled:
                for _, fg in doc_frags[-2:]:
                    neg_frag_pool.append((doc_key, fg))
                if len(neg_frag_pool) > max_neg_frags:
                    neg_frag_pool = neg_frag_pool[-max_neg_frags:]
                for _, mr, ms in doc_misses[-2:]:
                    neg_corr_pool.append((doc_key, mr, ms))
                if len(neg_corr_pool) > max_neg_corrs:
                    neg_corr_pool = neg_corr_pool[-max_neg_corrs:]
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare clean-room YAIME Kana-to-Kanji JSONL corpus.")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for train.jsonl and val.jsonl")
    p.add_argument("--recipe", choices=("v5", "v6", "v8"), default="v6", help="Corpus recipe (v8 enables idiomatic readings, reading-char length, DP filter, and <Y_HIST>)")
    p.add_argument("--max-fineweb-docs", type=int, default=200_000, help="Max FineWeb-2 jpn_Jpan documents")
    p.add_argument("--max-fineweb-edu-docs", type=int, default=0, help="Max hotchpotch/fineweb-2-edu-japanese documents (ODC-By v1.0)")
    p.add_argument("--fineweb-edu-config", type=str, default="small_tokens_cleaned", help="Config for fineweb-2-edu-japanese")
    p.add_argument("--fineweb-edu-min-score", type=float, default=0.0, help="Optional minimum edu score filter")
    p.add_argument("--fineweb-edu-skip-rows", type=int, default=None, help="Skip duplicate head rows in fineweb-2-edu-japanese (default: 10000 in v8, 0 otherwise)")
    p.add_argument("--max-fineweb-hq-docs", type=int, default=0, help="Max epfml/FineWeb2-HQ jpn_Jpan documents (ODC-By v1.0)")
    p.add_argument("--max-egov-docs", type=int, default=0, help="Max modern Japanese law documents from nlp-waseda/e_gov (train split)")
    p.add_argument("--mdn-ja-dir", type=str, default="", help="Path to local MDN translated-content files/ja dir (CC BY-SA 2.5->4.0)")
    p.add_argument("--max-mdn-docs", type=int, default=0, help="Max MDN JA markdown articles")
    p.add_argument("--long-span-ratio", type=float, default=None, help="Fraction of spans targeting 12..=32 chars (default: 0.20 in v8, 0.0 otherwise)")
    p.add_argument("--exclude-jsonl", action="append", default=None, help="Holdout JSONL file whose surfaces/URLs/IDs/titles are excluded (repeatable)")
    p.add_argument("--fineweb-split", choices=("train", "test"), default="train", help="FineWeb-2 split (use 'test' for disjoint dev/val)")
    p.add_argument("--sudachi-dict", choices=("core", "full"), default=None, help="Sudachi dictionary edition (default: full in v8, core otherwise)")
    p.add_argument("--max-aozora-docs", type=int, default=1500, help="Max Aozora Bunko 新字新仮名 documents")
    p.add_argument(
        "--max-wikipedia-docs",
        type=int,
        default=0,
        help="Max Japanese Wikipedia articles (opt-in CC-BY-SA 4.0 model track; 0 = excluded)",
    )
    p.add_argument(
        "--max-examples-per-wiki-doc",
        type=int,
        default=None,
        help="Cap K2K examples per Wikipedia article (default: 60 in v8, 18 otherwise; 0 = uncapped)",
    )
    p.add_argument("--wiki-dataset", type=str, default="wikimedia/wikipedia", help="Wikipedia Hugging Face dataset name")
    p.add_argument("--wiki-config", type=str, default="20231101.ja", help="Wikipedia Hugging Face dataset config")
    p.add_argument("--max-examples", type=int, default=0, help="Optional cap on total written examples (0 = no cap)")
    p.add_argument("--val-ratio", type=float, default=0.02, help="Validation split ratio (grouped by document)")
    p.add_argument("--ctx-ratio", type=float, default=0.70, help="Fraction of examples keeping left context")
    p.add_argument("--pure-hira-ratio", type=float, default=None, help="Fraction of pure-hiragana spans retained (default: 1.0 in v6, 0.08 in v5)")
    p.add_argument("--trivial-pure-hira-ratio", type=float, default=None, help="Retention ratio for unambiguous pure-hiragana spans (len<=16; default: 0.2 in v6, 1.0 in v5)")
    p.add_argument("--homophone-boost", action=argparse.BooleanOptionalAction, default=None, help="Emit extra spans for homophone list (default: False in v6, True in v5)")
    p.add_argument("--tech-biz-boost", type=int, default=1, help="Optional repeat multiplier for tech/business FineWeb-2/HQ/MDN docs")
    p.add_argument("--dict-tsv", type=str, default="", help="Optional Apache-2.0 dict TSV, Mozc TSV, or directory with dictionary[0-9][0-9].txt")
    p.add_argument("--overlay-json", type=str, default="", help="Optional Apache-2.0 overlay_dict.json path")
    p.add_argument("--raw-web-homophone-keep-ratio", type=float, default=None, help="Keep ratio for raw FineWeb-2 spans containing DOUKUN_IJI words (default: 0.30 in v8, 1.0 otherwise)")
    p.add_argument("--majority-filter-json", type=str, default="", help="Optional trusted-corpus (prev2+reading->surface) JSON consensus filter for raw FineWeb-2")
    p.add_argument("--contrastive-only", action="store_true", help="Emit only spans containing DOUKUN_IJI homophone words")
    p.add_argument("--unreachable-keep-ratio", type=float, default=None, help="Keep ratio for kanji spans not DP-reachable in dict (default: 0.20 in v8, 1.0 otherwise)")
    p.add_argument("--unctx-short-word-ratio", type=float, default=None, help="Emit uncontextualized 2..=6 kana short word spans (default: 0.03 in v8, 0.0 otherwise)")
    p.add_argument("--hist-ratio", type=float, default=None, help="Override total <Y_HIST> ratio (rescaled across doc/corr/neg shares)")
    p.add_argument("--hist-doc-ratio", type=float, default=None, help="Doc-consistency <Y_HIST> share (default: 0.15 in v8, 0.0 otherwise)")
    p.add_argument("--hist-corr-ratio", type=float, default=None, help="Self-lattice correction <Y_HIST> share (default: 0.05 in v8, 0.0 otherwise)")
    p.add_argument("--hist-neg-ratio", type=float, default=None, help="Unrelated negative <Y_HIST> share (default: 0.10 in v8, 0.0 otherwise)")
    p.add_argument("--max-dedup-hashes", type=int, default=0, help="Optional cap for cross-doc sentence dedup hash set (0 = unbounded, D6)")
    p.add_argument("--num-shards", type=int, default=1, help="Number of dataset shards (>=1)")
    p.add_argument("--shard-index", type=int, default=0, help="0-based dataset shard index")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--eval-tsv",
        action="append",
        default=None,
        help="Evaluation TSV path to blocklist against leaks (repeatable)",
    )
    p.add_argument(
        "--exclude-hashes-file",
        action="append",
        default=None,
        help="SHA-256 hash blocklist file ('s:<hex>' surface, 'r:<hex>' reading; repeatable)",
    )
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    stats = prepare_corpus(args)
    stats_path = Path(args.out_dir) / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
