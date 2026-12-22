#!/usr/bin/env python3
"""Build independent v6 evaluation probes and heldout homophone dev splits.

Two clean-room subcommands:
  1. `probes`: emits an independent synthetic probe TSV covering polyphonic readings,
     hiragana/kanji naturalness, archaic drift resistance, and everyday tech/business
     terms. Strictly checks ZERO overlap against `data/{eval_corpus,heldout_eval,agent_notation}.tsv`
     and any extra TSV passed via `--forbid-tsv` (e.g. a sealed blind set).
  2. `dev-homophone`: extracts contextual homophone evaluation pairs from heldout
     FineWeb-2 JSONL documents using YAIME's own dictionary TSV homophone groups
     (reproducible, automated, leak-free).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prepare_clean_corpus as pcc  # noqa: E402

# General Japanese diagnostic probes (polyphony, kana balance, archaic drift, tech/biz).
# None of these sentences are drawn from eval/heldout/blind corpora.
INDEPENDENT_PROBES: tuple[tuple[str, str, str, str, str], ...] = (
    # Polyphonic readings (Sudachi single-reading blind spots)
    ("polyphony", "watasinobasyo", "", "", "私の場所"),
    ("polyphony", "nihonnnorekisi", "", "", "日本の歴史"),
    ("polyphony", "egaku", "未来の計画を", "", "描く"),
    ("polyphony", "kaita", "水彩で風景を", "", "描いた"),
    ("polyphony", "kaku", "書類に氏名を", "", "書く"),
    ("polyphony", "hiraku", "新しいタブを", "", "開く"),
    ("polyphony", "aku", "会議室のドアが", "", "開く"),
    ("polyphony", "tsurai", "夜勤が続いて", "", "辛い"),
    ("polyphony", "karai", "このラーメンは", "", "辛い"),
    ("polyphony", "ichinichi", "移動だけで", "", "一日"),
    ("polyphony", "tsuitachi", "来月の", "", "一日"),
    ("polyphony", "shijou", "国内の", "", "市場"),
    ("polyphony", "ichiba", "早朝の鮮魚", "", "市場"),
    ("polyphony", "hitori", "玄関で", "", "一人"),
    ("polyphony", "otona", "もう立派な", "", "大人"),
    # Natural hiragana / kanji balance (should NOT over-kanjify common auxiliaries/greetings)
    ("kana_balance", "arigatougozaimasu", "", "", "ありがとうございます"),
    ("kana_balance", "yorosikuonegaisimasu", "", "", "よろしくお願いします"),
    ("kana_balance", "otukaresamadesu", "", "", "お疲れ様です"),
    ("kana_balance", "soredemo", "雨が降っても", "", "それでも"),
    ("kana_balance", "motiron", "参加するのは", "", "もちろん"),
    ("kana_balance", "yahari", "予想どおり", "", "やはり"),
    ("kana_balance", "kanari", "速度が", "", "かなり"),
    ("kana_balance", "itumo", "ご対応", "", "いつも"),
    ("kana_balance", "tokuni", "問題は", "", "とくに"),
    ("kana_balance", "toriaezu", "今回は", "", "とりあえず"),
    # Archaic / Aozora drift resistance
    ("modern_style", "dekimasita", "無事に完了", "", "できました"),
    ("modern_style", "soudesu", "その認識で", "", "そうです"),
    ("modern_style", "omoidasimasita", "大事な手順を", "", "思い出しました"),
    ("modern_style", "mitukeraremasita", "原因をすぐに", "", "見つけられました"),
    ("modern_style", "hikituduki", "明日以降も", "", "引き続き"),
    # Homophone contextual disambiguation
    ("homophone_ctx", "yaku", "フライパンで肉を", "", "焼く"),
    ("homophone_ctx", "hiku", "風邪を", "", "引く"),
    ("homophone_ctx", "hiku", "辞書を", "", "引く"),
    ("homophone_ctx", "noboru", "早朝に山頂へ", "", "登る"),
    ("homophone_ctx", "toru", "議事録を", "", "取る"),
    ("homophone_ctx", "noboru", "エレベーターで上に", "", "昇る"),
    ("homophone_ctx", "tsuku", "駅のホームに", "", "着く"),
    ("homophone_ctx", "tsuku", "新しい役職に", "", "就く"),
    ("homophone_ctx", "tatsu", "予定時刻が", "", "経つ"),
    ("homophone_ctx", "tataku", "太鼓を", "", "叩く"),
    ("homophone_ctx", "kaku", "コードを", "", "書く"),
    ("homophone_ctx", "tatsu", "会場で壇上に", "", "立つ"),
    # Everyday tech / business Japanese
    ("tech_biz", "saisinkoumokuwosakujyo", "", "", "最新項目を削除"),
    ("tech_biz", "riyoukiyakunidoui", "", "", "利用規約に同意"),
    ("tech_biz", "kousokukasareta", "検索処理が", "", "高速化された"),
    ("tech_biz", "kyouyuurinkuwosakusei", "", "", "共有リンクを作成"),
    ("tech_biz", "hikitugimemo", "担当交代の", "", "引き継ぎメモ"),
    ("tech_biz", "nyuuryokukoumokuno", "設定画面の", "", "入力項目の"),
    ("tech_biz", "syuuseianwokakunin", "先方からの", "", "修正案を確認"),
    ("tech_biz", "haifuyouteibiwosettei", "次回の", "", "配布予定日を設定"),
)


def _load_forbidden_texts(paths: list[Path]) -> tuple[set[str], set[str]]:
    surfaces: set[str] = set()
    readings: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) >= 5:
                surfaces.add(cols[4].strip())
                readings.add(cols[1].strip())
    return surfaces, readings


def write_independent_probes(out_path: Path, forbid_paths: list[Path]) -> int:
    forbid_surfaces, forbid_readings = _load_forbidden_texts(forbid_paths)
    rows: list[str] = ["# category\traw\tleft_ctx\tright_ctx\texpected\tnotes"]
    kept = 0
    for cat, raw, lctx, rctx, expected in INDEPENDENT_PROBES:
        full_surface = expected
        if full_surface in forbid_surfaces and raw in forbid_readings:
            raise ValueError(f"Probe overlaps forbidden corpus: {raw!r} -> {full_surface!r}")
        if raw in forbid_readings and len(raw) >= 12:
            raise ValueError(f"Long probe reading overlaps forbidden corpus: {raw!r}")
        if full_surface in forbid_surfaces and len(full_surface) >= 8:
            raise ValueError(f"Long probe surface overlaps forbidden corpus: {full_surface!r}")
        reading = pcc.romaji_to_hiragana(raw)
        if not reading:
            raise ValueError(f"Invalid romaji in probe: {raw!r}")
        rows.append(f"{cat}\t{raw}\t{lctx}\t{rctx}\t{expected}\treading={reading}")
        kept += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return kept


def load_homophone_groups(dict_tsv_path: Path, min_candidates: int = 2) -> dict[str, set[str]]:
    """Loads YAIME dictionary TSV reading -> distinct kanji-containing surfaces."""
    by_reading: dict[str, set[str]] = defaultdict(set)
    with dict_tsv_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 2:
                continue
            reading = cols[0].strip()
            surface = cols[1].strip()
            if not reading or not surface or reading == surface:
                continue
            if not pcc.is_valid_reading(reading):
                continue
            if len(reading) < 1 or len(reading) > 8:
                continue
            if not any("\u4e00" <= ch <= "\u9fff" for ch in surface):
                continue
            by_reading[reading].add(surface)
    return {r: s for r, s in by_reading.items() if len(s) >= min_candidates}


def extract_dev_homophones(
    heldout_jsonl: Path,
    dict_tsv: Path,
    out_path: Path,
    max_items: int = 2000,
    max_per_reading: int = 5,
    seed: int = 42,
) -> int:
    """Extracts leak-free contextual homophone dev pairs from heldout JSONL."""
    groups = load_homophone_groups(dict_tsv, min_candidates=2)
    rng = random.Random(seed)
    candidates: list[dict[str, str]] = []
    with heldout_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            reading = str(obj.get("reading", "")).strip()
            surface = str(obj.get("surface", "")).strip()
            ctx = pcc.normalize_context_v6(str(obj.get("ctx", "")))
            if not ctx or len(ctx) < 4:
                continue
            alts = groups.get(reading)
            if not alts or surface not in alts:
                continue
            candidates.append(
                {
                    "ctx": ctx,
                    "reading": reading,
                    "surface": surface,
                    "n_alts": str(len(alts)),
                }
            )
    rng.shuffle(candidates)
    per_reading: dict[str, int] = defaultdict(int)
    selected: list[dict[str, str]] = []
    for item in candidates:
        r = item["reading"]
        if per_reading[r] >= max_per_reading:
            continue
        per_reading[r] += 1
        selected.append(item)
        if len(selected) >= max_items:
            break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for item in selected:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(selected)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build independent v6 probes and heldout homophone dev splits.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_probes = sub.add_parser("probes", help="Emit independent synthetic probe TSV")
    sp_probes.add_argument("--out", required=True, help="Output TSV path")
    sp_probes.add_argument(
        "--forbid-tsv",
        action="append",
        default=[],
        help="Additional forbidden TSV path for zero-overlap verification (repeatable)",
    )

    sp_dev = sub.add_parser("dev-homophone", help="Extract heldout homophone dev JSONL from FineWeb-2 val spans")
    sp_dev.add_argument("--heldout-jsonl", required=True, help="Heldout JSONL with {ctx, reading, surface}")
    sp_dev.add_argument("--dict-tsv", required=True, help="YAIME dictionary TSV for homophone groups")
    sp_dev.add_argument("--out", required=True, help="Output JSONL path")
    sp_dev.add_argument("--max-items", type=int, default=2000)
    sp_dev.add_argument("--max-per-reading", type=int, default=5)
    sp_dev.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    repo_root = SCRIPT_DIR.parent.parent
    if args.cmd == "probes":
        forbid = [repo_root / rel for rel in pcc.DEFAULT_EVAL_TSVS]
        forbid.extend(Path(x) for x in args.forbid_tsv)
        n = write_independent_probes(Path(args.out), forbid)
        print(f"[probes] wrote {n} independent probes -> {args.out}")
    elif args.cmd == "dev-homophone":
        n = extract_dev_homophones(
            heldout_jsonl=Path(args.heldout_jsonl),
            dict_tsv=Path(args.dict_tsv),
            out_path=Path(args.out),
            max_items=args.max_items,
            max_per_reading=args.max_per_reading,
            seed=args.seed,
        )
        print(f"[dev-homophone] wrote {n} dev pairs -> {args.out}")


if __name__ == "__main__":
    main()
