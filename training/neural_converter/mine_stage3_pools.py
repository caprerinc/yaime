#!/usr/bin/env python3
"""Mine Stage-3 discriminative pools from `yaime-cli dump-pool --reranker` JSONL.

Tags orthographic variants (`same_lexeme`) using Sudachi `normalized_form()` (when installed)
plus pure-Python katakana/hiragana & kanji-skeleton equivalence, filters hard examples
(`max(s_neg) > s_gold - hard_margin`) alongside an `easy_keep_ratio` sample (`is_easy=True`),
caps pools per reading, and balances lattice base-path right/wrong 50/50.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from prepare_clean_corpus import katakana_to_hiragana
from train_stage3_fused import compute_lattice_penalty_nats


def _kanji_skeleton(text: str) -> str:
    return "".join(c for c in text if ("\u4e00" <= c <= "\u9fff") or c == "々")


def is_same_lexeme(
    gold: str,
    cand: str,
    reading: str = "",
    sudachi_tok=None,
    split_mode=None,
) -> bool:
    """Return True if `cand` is an orthographic variant of `gold` (not a distinct homophone)."""
    _ = reading  # reserved for callers passing reading context
    if gold == cand:
        return True
    if not gold or not cand:
        return False

    if katakana_to_hiragana(gold) == katakana_to_hiragana(cand):
        return True

    gk = _kanji_skeleton(gold)
    ck = _kanji_skeleton(cand)
    if gk and ck and gk == ck:
        # e.g., 取組 vs 取り組み; distinct kanji homophones like 雨 vs 飴 stay False.
        return True

    if sudachi_tok is not None:
        g_norm = [m.normalized_form() for m in sudachi_tok.tokenize(gold, split_mode)]
        c_norm = [m.normalized_form() for m in sudachi_tok.tokenize(cand, split_mode)]
        if g_norm and g_norm == c_norm:
            return True

    return False


def _is_finite_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def mine_pools(
    in_paths: list[Path],
    out_path: Path,
    beta: float = 1.0,
    gamma: float = 1.0,
    hard_margin: float = 2.0,
    easy_keep_ratio: float = 0.20,
    max_per_reading: int = 200,
    balance_base: bool = True,
    use_sudachi: bool = True,
    sudachi_dict: str = "core",
    seed: int = 42,
) -> dict[str, int | float]:
    sudachi_tok = None
    split_mode = None
    if use_sudachi:
        try:
            from sudachipy import Dictionary, SplitMode

            sudachi_tok = (
                Dictionary(dict=sudachi_dict).create()
                if sudachi_dict != "core"
                else Dictionary().create()
            )
            split_mode = SplitMode.C
        except ImportError:
            sudachi_tok = None
            split_mode = None

    rng = random.Random(seed)
    stats: dict[str, int | float] = {
        "input_rows": 0,
        "dropped_unscored": 0,
        "dropped_no_gold": 0,
        "dropped_only_same_lexeme": 0,
        "hard_candidates": 0,
        "easy_candidates": 0,
        "easy_kept": 0,
        "same_lexeme_tags": 0,
        "dropped_reading_cap": 0,
        "base_right_kept": 0,
        "base_wrong_kept": 0,
        "output_pools": 0,
        "sudachi_used": 1 if sudachi_tok is not None else 0,
    }

    hard_rows: list[tuple[bool, dict]] = []
    easy_rows: list[tuple[bool, dict]] = []

    for path in in_paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                stats["input_rows"] += 1
                obj = json.loads(raw)
                cands_in = obj.get("candidates") or []
                gold = str(obj.get("gold", ""))
                if not gold or len(cands_in) < 2:
                    stats["dropped_no_gold"] += 1
                    continue
                if not all(
                    _is_finite_num(c.get("s_k2k")) and _is_finite_num(c.get("s_lm"))
                    for c in cands_in
                ):
                    stats["dropped_unscored"] += 1
                    continue
                gold_idx = next((i for i, c in enumerate(cands_in) if c.get("surface") == gold), -1)
                if gold_idx < 0:
                    stats["dropped_no_gold"] += 1
                    continue

                ctx = str(obj.get("ctx", ""))
                reading = str(obj.get("reading", ""))
                base_cost = int(obj.get("base_cost", 0))
                has_ctx = bool(ctx.strip())

                cands_out: list[dict] = []
                fused_scores: list[float] = []
                neg_scores: list[float] = []
                for i, c in enumerate(cands_in):
                    item = dict(c)
                    surf = str(c.get("surface", ""))
                    if i == gold_idx:
                        same_lex = False
                    else:
                        same_lex = is_same_lexeme(
                            gold, surf, reading=reading, sudachi_tok=sudachi_tok, split_mode=split_mode
                        )
                    item["same_lexeme"] = same_lex
                    if same_lex:
                        stats["same_lexeme_tags"] += 1
                    cands_out.append(item)

                    lat_pen = compute_lattice_penalty_nats(
                        int(c.get("lattice_cost", 0)), base_cost, has_ctx
                    )
                    s_val = float(c["s_k2k"]) + float(beta) * float(c["s_lm"]) - float(gamma) * lat_pen
                    fused_scores.append(s_val)
                    if i != gold_idx and not same_lex:
                        neg_scores.append(s_val)

                if not neg_scores:
                    stats["dropped_only_same_lexeme"] += 1
                    continue

                s_gold = fused_scores[gold_idx]
                is_hard = max(neg_scores) > (s_gold - float(hard_margin))
                base_idx = next((i for i, c in enumerate(cands_out) if c.get("source") == "base_path"), 0)
                base_right = base_idx == gold_idx

                out_obj = dict(obj)
                out_obj["candidates"] = cands_out
                out_obj["is_easy"] = not is_hard

                if is_hard:
                    stats["hard_candidates"] += 1
                    hard_rows.append((base_right, out_obj))
                else:
                    stats["easy_candidates"] += 1
                    easy_rows.append((base_right, out_obj))

    # Keep hard pools + deterministic easy_keep_ratio sample of easy pools.
    rng.shuffle(hard_rows)
    rng.shuffle(easy_rows)
    n_easy_keep = int(round(len(easy_rows) * max(0.0, min(1.0, easy_keep_ratio))))
    if easy_rows and easy_keep_ratio > 0.0 and n_easy_keep == 0:
        n_easy_keep = 1
    kept_easy = easy_rows[:n_easy_keep]
    stats["easy_kept"] = len(kept_easy)

    # Apply max_per_reading cap across combined kept pools (hard first, then sampled easy).
    selected: list[tuple[bool, dict]] = []
    reading_counts: dict[str, int] = {}
    for bucket in (hard_rows, kept_easy):
        for base_right, row in bucket:
            r_key = str(row.get("reading", ""))
            cur = reading_counts.get(r_key, 0)
            if max_per_reading > 0 and cur >= max_per_reading:
                stats["dropped_reading_cap"] += 1
                continue
            reading_counts[r_key] = cur + 1
            selected.append((base_right, row))

    if balance_base:
        right_rows = [row for br, row in selected if br]
        wrong_rows = [row for br, row in selected if not br]
        if right_rows and wrong_rows:
            rng.shuffle(right_rows)
            rng.shuffle(wrong_rows)
            k = min(len(right_rows), len(wrong_rows))
            right_rows = right_rows[:k]
            wrong_rows = wrong_rows[:k]
        final_rows = right_rows + wrong_rows
        stats["base_right_kept"] = len(right_rows)
        stats["base_wrong_kept"] = len(wrong_rows)
    else:
        final_rows = [row for _, row in selected]
        stats["base_right_kept"] = sum(1 for br, _ in selected if br)
        stats["base_wrong_kept"] = sum(1 for br, _ in selected if not br)

    rng.shuffle(final_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fout:
        for row in final_rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["output_pools"] = len(final_rows)
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mine Stage-3 discriminative pools.")
    p.add_argument("--input", nargs="+", required=True, help="Input scored dump-pool JSONL path(s)")
    p.add_argument("--out", required=True, help="Output mined pool JSONL path")
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--hard-margin", type=float, default=2.0)
    p.add_argument("--easy-keep-ratio", type=float, default=0.20)
    p.add_argument("--max-per-reading", type=int, default=200)
    p.add_argument("--no-balance-base", action="store_true", help="Disable 50/50 base-right/base-wrong balancing")
    p.add_argument("--no-sudachi", action="store_true", help="Disable Sudachi normalized_form checks")
    p.add_argument("--sudachi-dict", choices=("core", "full"), default="core")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    stats = mine_pools(
        in_paths=[Path(p) for p in args.input],
        out_path=Path(args.out),
        beta=args.beta,
        gamma=args.gamma,
        hard_margin=args.hard_margin,
        easy_keep_ratio=args.easy_keep_ratio,
        max_per_reading=args.max_per_reading,
        balance_base=not args.no_balance_base,
        use_sudachi=not args.no_sudachi,
        sudachi_dict=args.sudachi_dict,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
