#!/usr/bin/env python3
"""Stream clean-room Japanese web text into Stage-1 LM MemmapPackedSamples dirs.

Default source: `HuggingFaceFW/fineweb-2` (`name="jpn_Jpan"`, ODC-By v1.0).
Applies Wikimedia domain exclusion (`prepare_clean_corpus.is_blocked_url`) and
child-directed kana-heavy document rejection (`is_child_or_kana_heavy_doc`),
splits deterministically at the document level, and writes exact `MemmapPackedSamples`
`train/` and `val/` directories with `<s> <Y_CTX> chunk` (`prompt_len=2`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from array import array
from pathlib import Path
from typing import Any, Iterable

import prepare_clean_corpus as pcc


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _SplitWriter:
    """Buffered writer producing exact `MemmapPackedSamples` binary files."""

    FLUSH_EVERY = 100_000

    def __init__(self, out_dir: Path, vocab_size: int, max_seq_len: int, tok_sha256: str) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.tok_sha256 = tok_sha256
        self.typecode = "H" if vocab_size <= 65535 else "I"
        self.dtype_str = "uint16" if self.typecode == "H" else "uint32"

        self.ft = (out_dir / "tokens.bin").open("wb")
        self.fo = (out_dir / "offsets.bin").open("wb")
        self.fp = (out_dir / "prompt_lens.bin").open("wb")
        self.fh = (out_dir / "is_pure_hira.bin").open("wb")
        self.fo.write(array("Q", [0]).tobytes())

        self.tok_buf = array(self.typecode)
        self.off_buf = array("Q")
        self.plen_buf = array("H")
        self.hira_buf = bytearray()
        self.total_tokens = 0
        self.count = 0

    def append(self, ids: list[int], prompt_len: int = 2) -> None:
        self.tok_buf.extend(ids)
        self.total_tokens += len(ids)
        self.off_buf.append(self.total_tokens)
        self.plen_buf.append(prompt_len)
        self.hira_buf.append(0)
        self.count += 1
        if len(self.plen_buf) >= self.FLUSH_EVERY:
            self._flush()

    def _flush(self) -> None:
        if not self.plen_buf:
            return
        self.ft.write(self.tok_buf.tobytes())
        self.fo.write(self.off_buf.tobytes())
        self.fp.write(self.plen_buf.tobytes())
        self.fh.write(self.hira_buf)
        self.tok_buf = array(self.typecode)
        self.off_buf = array("Q")
        self.plen_buf = array("H")
        self.hira_buf.clear()

    def close(self, provenance: dict[str, Any]) -> dict[str, Any]:
        self._flush()
        self.ft.close()
        self.fo.close()
        self.fp.close()
        self.fh.close()
        meta: dict[str, Any] = {
            "count": self.count,
            "total_tokens": self.total_tokens,
            "dtype": self.dtype_str,
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "reading_mode": "char_kana",
            "lm_only": True,
            "tokenizer_sha256": self.tok_sha256,
            **provenance,
        }
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta


def pack_lm_doc_iter(
    doc_iter: Iterable[dict[str, Any]],
    sp,
    out_root: Path,
    *,
    target_tokens: int = 1_500_000_000,
    val_max_seqs: int = 10_000,
    max_seq_len: int = 256,
    min_chunk_tokens: int = 32,
    tokenizer_sha256: str = "",
    log_every_docs: int = 50_000,
    dataset_name: str = "HuggingFaceFW/fineweb-2",
    dataset_config: str = "jpn_Jpan",
    wiki_doc_iter: Iterable[dict[str, Any]] | None = None,
    wiki_ratio: float = 0.0,
    wiki_dataset_name: str = "wikimedia/wikipedia",
    wiki_dataset_config: str = "20231101.ja",
    blocked_urls: set[str] | None = None,
    blocked_ids: set[str] | None = None,
    blocked_titles: set[str] | None = None,
    skip_rows: int = 0,
    egov_modern_only: bool = False,
) -> dict[str, Any]:
    """Pack `{text, url?, id?, title?}` iterables into `out_root/{train,val}` memmaps.

    By default (`wiki_ratio=0.0`) Wikimedia URLs in `doc_iter` are excluded (ODC-By 1.0).
    Passing `wiki_ratio > 0` with `wiki_doc_iter` blends cleaned Japanese Wikipedia articles
    for the opt-in CC-BY-SA 4.0 model track while keeping Wikimedia excluded from `doc_iter`.
    """
    if not (0.0 <= wiki_ratio <= 0.5):
        raise ValueError(f"wiki_ratio must be in [0.0, 0.5], got {wiki_ratio}")

    vocab_size = int(sp.get_piece_size())
    bos_id = int(sp.bos_id())
    ctx_id = int(sp.piece_to_id("<Y_CTX>"))
    body_len = max_seq_len - 2
    if body_len < 2:
        raise ValueError(f"max_seq_len too small: {max_seq_len}")

    train_w = _SplitWriter(out_root / "train", vocab_size, max_seq_len, tokenizer_sha256)
    val_w = _SplitWriter(out_root / "val", vocab_size, max_seq_len, tokenizer_sha256)

    docs_seen = 0
    docs_kept = 0
    wikimedia_skipped = 0
    child_kana_skipped = 0
    short_skipped = 0
    wiki_docs_seen = 0
    wiki_docs_kept = 0
    fw_train_tokens = 0
    wiki_train_tokens = 0
    fw_val_seqs = 0
    wiki_val_seqs = 0

    use_wiki = wiki_ratio > 0.0 and wiki_doc_iter is not None
    wiki_target_tokens = int(target_tokens * wiki_ratio) if use_wiki else 0
    fw_target_tokens = target_tokens - wiki_target_tokens
    wiki_val_target = (max(1, int(val_max_seqs * wiki_ratio)) if val_max_seqs > 0 else 0) if use_wiki else 0
    fw_val_target = val_max_seqs - wiki_val_target

    fw_it = iter(doc_iter)
    wiki_it = iter(wiki_doc_iter) if use_wiki else None
    fw_exhausted = False
    wiki_exhausted = not use_wiki
    fw_raw_idx = 0
    excluded_skipped = 0
    t0 = time.time()

    try:
        while True:
            if train_w.total_tokens >= target_tokens and val_w.count >= val_max_seqs:
                break
            if fw_exhausted and wiki_exhausted:
                break

            pick_wiki = False
            if use_wiki and not wiki_exhausted:
                want_wiki = wiki_train_tokens < wiki_target_tokens or wiki_val_seqs < wiki_val_target
                want_fw = (not fw_exhausted) and (fw_train_tokens < fw_target_tokens or fw_val_seqs < fw_val_target)
                if want_wiki and (
                    not want_fw
                    or (wiki_train_tokens / max(wiki_target_tokens, 1))
                    <= (fw_train_tokens / max(fw_target_tokens, 1))
                ):
                    pick_wiki = True
                elif fw_exhausted:
                    pick_wiki = True

            if pick_wiki:
                try:
                    doc = next(wiki_it)  # type: ignore[arg-type]
                except StopIteration:
                    wiki_exhausted = True
                    continue
                docs_seen += 1
                wiki_docs_seen += 1
                w_id = str(doc.get("id") or "").strip()
                w_title = str(doc.get("title") or "").strip()
                if (blocked_ids and w_id in blocked_ids) or (blocked_titles and w_title in blocked_titles):
                    excluded_skipped += 1
                    continue
                wiki_body = pcc.clean_wikipedia_text(
                    str(doc.get("text") or ""),
                    title=w_title,
                )
                if not wiki_body:
                    short_skipped += 1
                    continue
                cleaned = pcc.clean_text(wiki_body, preserve_japanese_punct=True)
                if len(cleaned) < 60:
                    short_skipped += 1
                    continue
                if pcc.is_child_or_kana_heavy_doc(cleaned):
                    child_kana_skipped += 1
                    continue
                doc_key = f"wiki:{doc.get('id') or doc.get('title') or cleaned[:128]}"
            else:
                if fw_exhausted:
                    continue
                try:
                    doc = next(fw_it)
                except StopIteration:
                    fw_exhausted = True
                    continue
                cur_idx = fw_raw_idx
                fw_raw_idx += 1
                if skip_rows > 0 and cur_idx < skip_rows:
                    continue
                docs_seen += 1
                url = doc.get("url")
                if url is not None and pcc.is_blocked_url(str(url)):
                    wikimedia_skipped += 1
                    continue
                norm_url = pcc._normalize_doc_url(str(url)) if url is not None else ""
                if blocked_urls and norm_url and norm_url in blocked_urls:
                    excluded_skipped += 1
                    continue
                meta_d = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
                doc_id_s = str(meta_d.get("LawNum") or doc.get("id") or "").strip()
                if blocked_ids and doc_id_s and doc_id_s in blocked_ids:
                    excluded_skipped += 1
                    continue
                raw_text = str(doc.get("text") or "")
                if egov_modern_only and pcc.is_archaic_law_text(raw_text, meta_d):
                    short_skipped += 1
                    continue
                cleaned = pcc.clean_text(raw_text, preserve_japanese_punct=True)
                if len(cleaned) < 60:
                    short_skipped += 1
                    continue
                if pcc.is_child_or_kana_heavy_doc(cleaned):
                    child_kana_skipped += 1
                    continue
                doc_key = str(doc.get("id") or url or cleaned[:128])

            encoded = sp.encode(cleaned, out_type=int)
            chunks: list[list[int]] = []
            for start in range(0, len(encoded), body_len):
                chunk = encoded[start : start + body_len]
                if len(chunk) >= min_chunk_tokens:
                    chunks.append(chunk)
            if not chunks:
                short_skipped += 1
                continue

            bucket = int.from_bytes(hashlib.blake2b(doc_key.encode("utf-8"), digest_size=8).digest(), "little") % 1000
            to_val = bucket < 5 and val_w.count < val_max_seqs

            if to_val:
                written_any = False
                for chunk in chunks:
                    if val_w.count >= val_max_seqs:
                        break
                    val_w.append([bos_id, ctx_id] + chunk, prompt_len=2)
                    written_any = True
                    if pick_wiki:
                        wiki_val_seqs += 1
                    else:
                        fw_val_seqs += 1
                if written_any:
                    docs_kept += 1
                    if pick_wiki:
                        wiki_docs_kept += 1
            elif train_w.total_tokens < target_tokens:
                written_any = False
                for chunk in chunks:
                    if train_w.total_tokens >= target_tokens:
                        break
                    seq = [bos_id, ctx_id] + chunk
                    train_w.append(seq, prompt_len=2)
                    written_any = True
                    if pick_wiki:
                        wiki_train_tokens += len(seq)
                    else:
                        fw_train_tokens += len(seq)
                if written_any:
                    docs_kept += 1
                    if pick_wiki:
                        wiki_docs_kept += 1

            if log_every_docs > 0 and docs_seen % log_every_docs == 0:
                elapsed = max(time.time() - t0, 1e-6)
                print(
                    f"[pack_lm] docs={docs_seen:,} kept={docs_kept:,} "
                    f"train_tok={train_w.total_tokens:,}/{target_tokens:,} (fw={fw_train_tokens:,},wiki={wiki_train_tokens:,}) "
                    f"val_seqs={val_w.count:,}/{val_max_seqs:,} "
                    f"skip(wiki_url={wikimedia_skipped:,},kana={child_kana_skipped:,},short={short_skipped:,}) "
                    f"tok/s={train_w.total_tokens/elapsed:,.0f}",
                    flush=True,
                )
    finally:
        prov = {
            "dataset": dataset_name,
            "dataset_config": dataset_config,
            "docs_seen": docs_seen,
            "docs_kept": docs_kept,
            "wikimedia_skipped": wikimedia_skipped,
            "excluded_skipped": excluded_skipped,
            "child_kana_skipped": child_kana_skipped,
            "short_skipped": short_skipped,
            "min_chunk_tokens": min_chunk_tokens,
            "fw_tokens": fw_train_tokens,
            "wiki_tokens": wiki_train_tokens,
            "wiki_ratio": wiki_ratio if use_wiki else 0.0,
            "wiki_dataset": wiki_dataset_name if use_wiki else "",
            "wiki_config": wiki_dataset_config if use_wiki else "",
            "wiki_docs_seen": wiki_docs_seen,
            "wiki_docs_kept": wiki_docs_kept,
            "license_tag": "CC-BY-SA-4.0" if use_wiki else "ODC-By-1.0",
        }
        train_meta = train_w.close(prov)
        val_meta = val_w.close(prov)

    return {"train": train_meta, "val": val_meta}


def _shard_streaming_dataset(ds, num_shards: int, shard_index: int):
    if num_shards <= 1:
        return ds
    try:
        return ds.shard(num_shards=num_shards, index=shard_index)
    except (AttributeError, ValueError, TypeError):
        return (row for idx, row in enumerate(ds) if (idx % num_shards) == shard_index)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stream clean-room Japanese web text to Stage-1 LM memmaps.")
    p.add_argument("--sp-model", required=True, help="SentencePiece .model file")
    p.add_argument("--out-dir", required=True, help="Output root directory (creates train/ and val/)")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-2")
    p.add_argument("--dataset-config", default="jpn_Jpan")
    p.add_argument("--target-tokens", type=int, default=1_500_000_000)
    p.add_argument("--val-max-seqs", type=int, default=10_000)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--min-chunk-tokens", type=int, default=32)
    p.add_argument("--log-every-docs", type=int, default=50_000)
    p.add_argument(
        "--wiki-ratio",
        type=float,
        default=0.0,
        help="Fraction of Stage-1 LM tokens from Japanese Wikipedia (opt-in CC-BY-SA 4.0 model track; 0 = excluded)",
    )
    p.add_argument("--wiki-dataset", default="wikimedia/wikipedia")
    p.add_argument("--wiki-config", default="20231101.ja")
    p.add_argument("--num-shards", type=int, default=1, help="Number of parallel dataset shards (>=1)")
    p.add_argument("--shard-index", type=int, default=0, help="0-based dataset shard index")
    p.add_argument("--exclude-jsonl", action="append", default=None, help="Holdout JSONL file whose URLs/IDs/titles are excluded (repeatable)")
    p.add_argument("--skip-rows", type=int, default=0, help="Skip duplicate head rows in primary dataset stream (applied on shard 0)")
    p.add_argument("--egov-modern-only", action="store_true", help="Filter out Meiji/Taisho/early-Showa katakana-bungo statutes")
    p.add_argument("--mdn-ja-dir", type=str, default="", help="Optional local MDN files/ja dir to use instead of --dataset (CC BY-SA 2.5->4.0)")
    return p


def main() -> None:
    import sentencepiece as spm
    from datasets import load_dataset

    args = build_arg_parser().parse_args()
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"Invalid shard config: num_shards={args.num_shards}, shard_index={args.shard_index}")
    sp_path = Path(args.sp_model)
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    tok_sha = _sha256_file(sp_path)

    excl_paths = [Path(p) for p in (args.exclude_jsonl or [])]
    _, excl_urls, excl_ids, excl_titles = pcc.load_exclude_jsonl_full(excl_paths)
    if args.mdn_ja_dir:
        print(
            f"[pack_lm] iterating local MDN JA {args.mdn_ja_dir} "
            f"shard={args.shard_index}/{args.num_shards} target_tokens={args.target_tokens:,}",
            flush=True,
        )
        ds = (
            {"id": doc_id, "text": txt}
            for doc_id, txt in pcc.iter_mdn_ja_docs(
                Path(args.mdn_ja_dir),
                1_000_000,
                num_shards=args.num_shards,
                shard_index=args.shard_index,
                blocked_ids=excl_ids or None,
                with_meta=True,
            )
        )
        eff_dataset_name = "mdn/translated-content"
        eff_dataset_cfg = "files/ja"
    else:
        print(
            f"[pack_lm] streaming {args.dataset} ({args.dataset_config}) "
            f"shard={args.shard_index}/{args.num_shards} "
            f"target_tokens={args.target_tokens:,} val_max_seqs={args.val_max_seqs:,} "
            f"max_seq_len={args.max_seq_len} wiki_ratio={args.wiki_ratio:.3f} tok_sha={tok_sha}",
            flush=True,
        )
        load_kwargs: dict[str, Any] = {"split": "train", "streaming": True}
        if args.dataset_config:
            ds_raw = load_dataset(args.dataset, name=args.dataset_config, **load_kwargs)
        else:
            ds_raw = load_dataset(args.dataset, **load_kwargs)
        ds = _shard_streaming_dataset(ds_raw, args.num_shards, args.shard_index)
        eff_dataset_name = args.dataset
        eff_dataset_cfg = args.dataset_config
    wiki_ds = None
    if args.wiki_ratio > 0.0:
        print(
            f"[pack_lm] blending Wikipedia {args.wiki_dataset} ({args.wiki_config}) "
            f"ratio={args.wiki_ratio:.3f} shard={args.shard_index}/{args.num_shards} (CC-BY-SA-4.0)",
            flush=True,
        )
        wiki_ds = _shard_streaming_dataset(
            load_dataset(args.wiki_dataset, name=args.wiki_config, split="train", streaming=True),
            args.num_shards,
            args.shard_index,
        )
    eff_skip = max(0, int(args.skip_rows)) if args.shard_index == 0 else 0
    summary = pack_lm_doc_iter(
        ds,
        sp,
        Path(args.out_dir),
        target_tokens=args.target_tokens,
        val_max_seqs=args.val_max_seqs,
        max_seq_len=args.max_seq_len,
        min_chunk_tokens=args.min_chunk_tokens,
        tokenizer_sha256=tok_sha,
        log_every_docs=args.log_every_docs,
        dataset_name=eff_dataset_name,
        dataset_config=eff_dataset_cfg,
        wiki_doc_iter=wiki_ds,
        wiki_ratio=args.wiki_ratio,
        wiki_dataset_name=args.wiki_dataset,
        wiki_dataset_config=args.wiki_config,
        blocked_urls=excl_urls or None,
        blocked_ids=excl_ids or None,
        blocked_titles=excl_titles or None,
        skip_rows=eff_skip,
        egov_modern_only=args.egov_modern_only,
    )
    print(json.dumps(summary, indent=2), flush=True)
    import os
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
