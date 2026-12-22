#!/usr/bin/env python3
"""Pre-tokenize YAIME JSONL corpora into compact numpy memmap files for fast GPU startup.

Writes under --out-dir:
  - tokens.bin       (uint16 if vocab <= 65535 else uint32)
  - offsets.bin      (uint64, length N + 1)
  - prompt_lens.bin  (uint16, length N)
  - is_pure_hira.bin (uint8,  length N; 1 iff target surface == reading)
  - meta.json        (count, dtype, max_seq_len, reading_mode, lm_only, tokenizer_sha256)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from array import array
from pathlib import Path

from train_converter import encode_example_packed, encode_hist_tokens


def is_pure_hiragana_surface(surface: str, reading: str) -> bool:
    return bool(surface) and surface == reading


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_sample_keep(key: str, sample_ratio: float) -> bool:
    if sample_ratio >= 1.0:
        return True
    if sample_ratio <= 0.0:
        return False
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little") / float(1 << 64)
    return val < sample_ratio


def pack_jsonl_to_memmap(
    jsonl_path: Path,
    sp,
    out_dir: Path,
    max_seq_len: int = 256,
    reading_mode: str = "char_kana",
    lm_only: bool = False,
    lm_view: bool = False,
    sample_ratio: float = 1.0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab_size = sp.get_piece_size()
    typecode = "H" if vocab_size <= 65535 else "I"
    dtype_str = "uint16" if typecode == "H" else "uint32"

    bos_id = sp.bos_id()
    ctx_id = sp.piece_to_id("<Y_CTX>")
    eff_lm_only = lm_only or lm_view

    tokens_path = out_dir / "tokens.bin"
    offsets_path = out_dir / "offsets.bin"
    plens_path = out_dir / "prompt_lens.bin"
    hira_path = out_dir / "is_pure_hira.bin"

    tok_buf = array(typecode)
    off_buf = array("Q", [0])
    plen_buf = array("H")
    hira_buf = bytearray()
    total_tokens = 0
    count = 0
    seen = 0
    FLUSH_EVERY = 200_000

    with (
        jsonl_path.open("r", encoding="utf-8") as src,
        tokens_path.open("wb") as ft,
        offsets_path.open("wb") as fo,
        plens_path.open("wb") as fp,
        hira_path.open("wb") as fh,
    ):
        fo.write(off_buf.tobytes())
        off_buf = array("Q")
        for line in src:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            seen += 1
            if sample_ratio < 1.0:
                if lm_view:
                    s_key = f"{obj.get('ctx', '')}\t{obj.get('reading', '')}\t{obj.get('surface', '')}"
                else:
                    s_key = raw
                if not _hash_sample_keep(s_key, sample_ratio):
                    continue
            if lm_view:
                surface = str(obj.get("surface", "")).strip()
                if not surface:
                    continue
                ctx = str(obj.get("ctx", ""))
                surf_ids = sp.encode(surface, out_type=int)
                if not surf_ids or len(surf_ids) > max_seq_len - 2:
                    continue
                ctx_ids = sp.encode(ctx, out_type=int) if ctx else []
                max_ctx_ids = max_seq_len - 2 - len(surf_ids)
                if len(ctx_ids) > max_ctx_ids:
                    ctx_ids = ctx_ids[-max_ctx_ids:] if max_ctx_ids > 0 else []
                hist = obj.get("hist")
                hist_corr = obj.get("hist_corr")
                hist_part: list[int] = []
                if hist or hist_corr:
                    rem = max_seq_len - 2 - len(ctx_ids) - len(surf_ids)
                    eff_max_hist = min(96, rem)
                    if eff_max_hist >= 2:
                        hist_part = encode_hist_tokens(
                            sp, hist, hist_corr, reading_mode=reading_mode, max_hist_tokens=eff_max_hist
                        )
                ids = [bos_id] + hist_part + [ctx_id] + ctx_ids + surf_ids
                prompt_len = 1 + len(hist_part) + 1
                pure_hira = 0
            elif lm_only:
                text = str(obj.get("text") or obj.get("ctx") or obj.get("surface") or "").strip()
                if not text:
                    continue
                encoded = sp.encode(text, out_type=int)
                if len(encoded) < 2:
                    continue
                body = encoded[: max_seq_len - 2]
                ids = [bos_id, ctx_id] + body
                prompt_len = 2
                pure_hira = 0
            else:
                reading = str(obj.get("reading", "")).strip()
                surface = str(obj.get("surface", "")).strip()
                if not reading or not surface:
                    continue
                ctx = str(obj.get("ctx", ""))
                enc = encode_example_packed(
                    sp,
                    ctx,
                    reading,
                    surface,
                    max_seq_len,
                    reading_mode=reading_mode,
                    hist=obj.get("hist"),
                    hist_corr=obj.get("hist_corr"),
                )
                if enc is None:
                    continue
                ids, prompt_len = enc[0], enc[1]
                pure_hira = 1 if is_pure_hiragana_surface(surface, reading) else 0

            tok_buf.extend(ids)
            total_tokens += len(ids)
            off_buf.append(total_tokens)
            plen_buf.append(prompt_len)
            hira_buf.append(pure_hira)
            count += 1

            if len(plen_buf) >= FLUSH_EVERY:
                ft.write(tok_buf.tobytes())
                fo.write(off_buf.tobytes())
                fp.write(plen_buf.tobytes())
                fh.write(hira_buf)
                tok_buf = array(typecode)
                off_buf = array("Q")
                plen_buf = array("H")
                hira_buf.clear()

        if plen_buf:
            ft.write(tok_buf.tobytes())
            fo.write(off_buf.tobytes())
            fp.write(plen_buf.tobytes())
            fh.write(hira_buf)

    meta = {
        "count": count,
        "seen": seen,
        "total_tokens": total_tokens,
        "dtype": dtype_str,
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "reading_mode": reading_mode,
        "lm_only": eff_lm_only,
    }
    if lm_view:
        meta["lm_view"] = True
    if sample_ratio < 1.0:
        meta["sample_ratio"] = sample_ratio
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _copy_file_chunked(src: Path, dst_fh, chunk_bytes: int = 4 * 1024 * 1024) -> None:
    with src.open("rb") as sf:
        while True:
            buf = sf.read(chunk_bytes)
            if not buf:
                break
            dst_fh.write(buf)


def merge_memmap_dirs(shard_dirs: list[Path], out_dir: Path) -> dict:
    """Stream-merge compatible memmap shard dirs into a single memmap dir."""
    metas: list[tuple[Path, dict]] = []
    for sd in shard_dirs:
        mp = sd / "meta.json"
        if not mp.exists():
            raise FileNotFoundError(f"Missing meta.json in shard dir: {sd}")
        m = json.loads(mp.read_text(encoding="utf-8"))
        if int(m.get("count", 0)) == 0:
            continue
        metas.append((sd, m))
    if not metas:
        raise ValueError("No non-empty memmap shards to merge")

    ref = metas[0][1]
    for key in ("dtype", "vocab_size", "max_seq_len", "reading_mode", "lm_only"):
        ref_val = ref.get(key)
        for sd, m in metas[1:]:
            if m.get(key) != ref_val:
                raise ValueError(f"Shard {sd} mismatch on {key}: {m.get(key)!r} != {ref_val!r}")
    ref_tok_sha = str(ref.get("tokenizer_sha256") or "")
    if ref_tok_sha:
        for sd, m in metas[1:]:
            other_sha = str(m.get("tokenizer_sha256") or "")
            if other_sha and other_sha != ref_tok_sha:
                raise ValueError(f"Shard {sd} tokenizer_sha256 mismatch: {other_sha} != {ref_tok_sha}")

    out_dir.mkdir(parents=True, exist_ok=True)
    running_tokens = 0
    off_chunk_elems = 524_288

    with (
        (out_dir / "tokens.bin").open("wb") as ft,
        (out_dir / "offsets.bin").open("wb") as fo,
        (out_dir / "prompt_lens.bin").open("wb") as fp,
        (out_dir / "is_pure_hira.bin").open("wb") as fh,
    ):
        fo.write(array("Q", [0]).tobytes())
        for sd, m in metas:
            _copy_file_chunked(sd / "tokens.bin", ft)
            _copy_file_chunked(sd / "prompt_lens.bin", fp)
            hira_p = sd / "is_pure_hira.bin"
            if hira_p.exists():
                _copy_file_chunked(hira_p, fh)
            else:
                fh.write(bytes(int(m["count"])))

            last_off = running_tokens
            with (sd / "offsets.bin").open("rb") as sfo:
                first_raw = sfo.read(8)
                if len(first_raw) != 8:
                    raise ValueError(f"Corrupt offsets.bin in {sd}")
                while True:
                    raw = sfo.read(off_chunk_elems * 8)
                    if not raw:
                        break
                    arr = array("Q")
                    arr.frombytes(raw)
                    if running_tokens:
                        arr = array("Q", (v + running_tokens for v in arr))
                    last_off = int(arr[-1])
                    fo.write(arr.tobytes())
            running_tokens = last_off

    sum_fields = (
        "count",
        "total_tokens",
        "seen",
        "docs_seen",
        "docs_kept",
        "wikimedia_skipped",
        "child_kana_skipped",
        "short_skipped",
        "fw_tokens",
        "wiki_tokens",
        "wiki_docs_seen",
        "wiki_docs_kept",
    )
    merged_meta: dict = {
        "dtype": ref["dtype"],
        "vocab_size": ref["vocab_size"],
        "max_seq_len": ref["max_seq_len"],
        "reading_mode": ref["reading_mode"],
        "lm_only": ref["lm_only"],
    }
    if ref_tok_sha:
        merged_meta["tokenizer_sha256"] = ref_tok_sha
    for field in ("dataset", "dataset_config", "wiki_dataset", "wiki_config", "wiki_ratio", "min_chunk_tokens", "lm_view", "sample_ratio"):
        if field in ref:
            merged_meta[field] = ref[field]
    for field in sum_fields:
        if any(field in m for _, m in metas):
            merged_meta[field] = sum(int(m.get(field, 0)) for _, m in metas)
    merged_meta["total_tokens"] = running_tokens
    merged_meta["merged_shards"] = len(metas)
    merged_meta["shard_slices"] = [
        {"name": sd.name, "count": int(m["count"])} for sd, m in metas
    ]
    if any(m.get("license_tag") == "CC-BY-SA-4.0" for _, m in metas):
        merged_meta["license_tag"] = "CC-BY-SA-4.0"
    elif "license_tag" in ref:
        merged_meta["license_tag"] = ref["license_tag"]

    (out_dir / "meta.json").write_text(json.dumps(merged_meta, indent=2) + "\n", encoding="utf-8")
    return merged_meta


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-tokenize JSONL to compact memmap arrays, or merge shards.")
    p.add_argument("--jsonl", default="", help="Input train.jsonl or val.jsonl")
    p.add_argument("--sp-model", default="", help="SentencePiece .model file")
    p.add_argument("--merge-shards", nargs="+", default=None, help="Merge multiple memmap shard dirs into --out-dir")
    p.add_argument("--out-dir", required=True, help="Output directory for memmap files")
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--reading-mode", choices=("shared_spm", "char_kana"), default="char_kana")
    p.add_argument("--lm-only", action="store_true", help="Pack raw text in <s><Y_CTX>text LM slot")
    p.add_argument("--lm-view", action="store_true", help="Pack K2K (ctx, surface) as <s><Y_CTX>+ctx+surface (no EOS, prompt_len=2, lm_only=True)")
    p.add_argument("--sample-ratio", type=float, default=1.0, help="Deterministic hash subsampling ratio in (0, 1]")
    args = p.parse_args()

    if args.merge_shards:
        meta = merge_memmap_dirs([Path(d) for d in args.merge_shards], Path(args.out_dir))
        print(json.dumps(meta, indent=2))
        return

    if not args.jsonl or not args.sp_model:
        p.error("--jsonl and --sp-model are required unless --merge-shards is provided")

    import sentencepiece as spm

    sp_path = Path(args.sp_model)
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    meta = pack_jsonl_to_memmap(
        Path(args.jsonl),
        sp,
        Path(args.out_dir),
        max_seq_len=args.max_seq_len,
        reading_mode=args.reading_mode,
        lm_only=args.lm_only,
        lm_view=args.lm_view,
        sample_ratio=args.sample_ratio,
    )
    meta["tokenizer_sha256"] = sha256_file(sp_path)
    (Path(args.out_dir) / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
