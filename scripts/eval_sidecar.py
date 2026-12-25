#!/usr/bin/env python3
# Copyright 2026 YAIME Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib CPU-pinned evaluation sidecar for YAIME HF snapshot checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
CONVERTER_DIR = SCRIPT_DIR.parent / "training" / "neural_converter"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(CONVERTER_DIR) not in sys.path:
    sys.path.insert(0, str(CONVERTER_DIR))

from eval_stats import (  # noqa: E402
    MIN_RECOMMENDED_N,
    assert_eval_gate,
    bootstrap_proportion_ci,
    paired_bootstrap_diff_ci,
)

try:
    from colab_runner import apply_cpu_affinity, parse_cpu_list  # noqa: E402
except ImportError:
    def parse_cpu_list(spec: str) -> list[int]:
        raw = spec.strip()
        if not raw:
            raise ValueError("CPU list specification must not be empty")
        cpus: set[int] = set()
        for part in raw.split(","):
            tok = part.strip()
            if not tok:
                raise ValueError(f"Empty segment in CPU list: {spec!r}")
            if "-" in tok:
                a_s, b_s = tok.split("-", 1)
                a, b = int(a_s.strip()), int(b_s.strip())
                if a < 0 or b < a:
                    raise ValueError(f"Invalid CPU range {tok!r}")
                cpus.update(range(a, b + 1))
            else:
                idx = int(tok)
                if idx < 0:
                    raise ValueError(f"Negative CPU index {idx}")
                cpus.add(idx)
        return sorted(cpus)

    def apply_cpu_affinity(cpus: list[int]) -> bool:
        setter = getattr(os, "sched_setaffinity", None)
        if setter is None or not cpus:
            return False
        setter(0, set(cpus))
        return True

REQUIRED_SNAPSHOT_FILES = ("config.json", "model.safetensors", "sp.model")
STEP_DIR_RE = re.compile(r"^step_(\d+)_hf$")
STATE_FILE_NAME = "sidecar_state.json"


def _snapshot_sort_key(path: Path) -> tuple[int, int, str]:
    name = path.name
    m = STEP_DIR_RE.match(name)
    if m:
        return (0, int(m.group(1)), name)
    if name == "best_hf":
        return (1, 0, name)
    if name == "final":
        return (2, 0, name)
    return (3, 0, name)


def discover_ready_snapshots(watch_dir: Path) -> list[Path]:
    """Find complete step_<N>_hf, best_hf, and final snapshots, ignoring .tmp directories."""
    if not watch_dir.is_dir():
        return []

    found: list[Path] = []
    for entry in watch_dir.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        if name.endswith(".tmp") or name.endswith(".part"):
            continue
        if not (STEP_DIR_RE.match(name) or name in ("best_hf", "final")):
            continue
        ready = True
        for req in REQUIRED_SNAPSHOT_FILES:
            fpath = entry / req
            try:
                if not fpath.is_file() or fpath.stat().st_size <= 0:
                    ready = False
                    break
            except OSError:
                ready = False
                break
        if ready:
            found.append(entry)

    found.sort(key=_snapshot_sort_key)
    return found


def snapshot_fingerprint(snap_dir: Path) -> str:
    """Fast deterministic SHA-256 over required snapshot filenames, sizes, and mtime_ns."""
    digest = hashlib.sha256()
    for req in REQUIRED_SNAPSHOT_FILES:
        fpath = snap_dir / req
        st = fpath.stat()
        digest.update(f"{req}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(dir_path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def load_state(state_path: Path) -> dict[str, Any]:
    """Load persisted sidecar evaluation state."""
    if not state_path.is_file():
        return {"evaluated": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"evaluated": {}}
    if not isinstance(data, dict) or not isinstance(data.get("evaluated"), dict):
        return {"evaluated": {}}
    return data


def save_state_atomic(state_path: Path, state: dict[str, Any]) -> None:
    """Atomically write sidecar state JSON using temp file + fsync + os.replace."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_name(f".{state_path.name}.{os.getpid()}.tmp")
    encoded = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        with tmp_path.open("wb") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, state_path)
        _fsync_dir(state_path.parent)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _append_jsonl_durable(out_jsonl: Path, record: dict[str, Any]) -> None:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with out_jsonl.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _parse_eval_json(stdout: str) -> dict[str, Any] | None:
    stripped = stdout.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for line in reversed(stripped.splitlines()):
        cand = line.strip()
        if not cand.startswith("{"):
            continue
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _cpu_only_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    return env


def _build_eval_cmd(template: str, snap_dir: Path, gguf_path: Path) -> list[str]:
    tokens = shlex.split(template)
    if not tokens:
        raise ValueError("--eval-cmd must not be empty")
    return [
        tok.replace("{snapshot_dir}", str(snap_dir)).replace("{gguf_path}", str(gguf_path))
        for tok in tokens
    ]


def _extract_stats(
    payload: dict[str, Any],
    *,
    n_resamples: int,
) -> tuple[float | None, int | None, dict[str, Any] | None, dict[str, Any] | None, bool]:
    outcomes = payload.get("outcomes")
    baseline_outcomes = payload.get("baseline_outcomes")
    ci_95: dict[str, Any] | None = None
    paired_vs_base: dict[str, Any] | None = None
    accuracy: float | None = None
    n: int | None = None

    if isinstance(outcomes, list):
        ci_95 = bootstrap_proportion_ci(outcomes, n_resamples=n_resamples)
        accuracy = float(ci_95["rate"])
        n = int(ci_95["n"])
        if isinstance(baseline_outcomes, list) and len(baseline_outcomes) == len(outcomes):
            paired_vs_base = paired_bootstrap_diff_ci(
                baseline_outcomes, outcomes, n_resamples=n_resamples
            )
    else:
        for key in ("accuracy", "acc", "rate"):
            if key in payload and payload[key] is not None:
                val = float(payload[key])
                if math.isfinite(val):
                    accuracy = val
                    break
        for key in ("n", "total"):
            if key in payload and payload[key] is not None:
                n = int(payload[key])
                break

    low_n_warning = True if n is None else (n < MIN_RECOMMENDED_N)
    return accuracy, n, ci_95, paired_vs_base, low_n_warning


def evaluate_snapshot(
    snap_dir: Path,
    *,
    out_dir: Path,
    eval_cmd: str = "",
    export_script: str = "",
    quant: str = "q4_k_m",
    cli_bin: str = "",
    dict_path: str = "",
    pool_jsonl: str = "",
    min_acc: float | None = None,
    n_resamples: int = 2000,
) -> tuple[dict[str, Any], bool]:
    """Evaluate a single snapshot on CPU and return (record, completed)."""
    fp = snapshot_fingerprint(snap_dir)
    env = _cpu_only_env()
    gguf_path = out_dir / "gguf" / f"{snap_dir.name}-{quant}.gguf"
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    need_export = bool(export_script) and (
        "{gguf_path}" in eval_cmd or (bool(cli_bin) and bool(dict_path) and bool(pool_jsonl))
    )
    if need_export:
        gguf_path.parent.mkdir(parents=True, exist_ok=True)
        exp_cmd = [
            sys.executable,
            export_script,
            "--model-dir",
            str(snap_dir),
            "--out",
            str(gguf_path),
            "--quant",
            quant,
        ]
        exp_proc = subprocess.run(exp_cmd, env=env, capture_output=True, text=True, check=False)
        if exp_proc.returncode != 0:
            return (
                {
                    "timestamp": timestamp,
                    "snapshot": snap_dir.name,
                    "snapshot_dir": str(snap_dir),
                    "fingerprint": fp,
                    "gguf_path": None,
                    "status": "export_error",
                    "returncode": exp_proc.returncode,
                    "error": (exp_proc.stderr or exp_proc.stdout).strip()[-2000:],
                    "accuracy": None,
                    "n": None,
                    "ci_95": None,
                    "paired_vs_base": None,
                    "low_n_warning": True,
                    "min_acc": min_acc,
                    "gate_passed": False,
                    "regression": True,
                    "gate_message": f"export failed with code {exp_proc.returncode}",
                },
                False,
            )

    payload: dict[str, Any] | None = None
    returncode = 0
    error_text = ""

    if eval_cmd:
        cmd = _build_eval_cmd(eval_cmd, snap_dir, gguf_path)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        returncode = proc.returncode
        payload = _parse_eval_json(proc.stdout)
        if returncode != 0 and payload is None:
            error_text = (proc.stderr or proc.stdout).strip()[-2000:]
    elif cli_bin and dict_path and pool_jsonl:
        scored_pool = out_dir / "pools" / f"{snap_dir.name}.scored.jsonl"
        report_json = out_dir / "pools" / f"{snap_dir.name}.report.json"
        scored_pool.parent.mkdir(parents=True, exist_ok=True)
        model_arg = str(gguf_path) if gguf_path.exists() else str(snap_dir)
        dump_cmd = [
            cli_bin,
            "dump-pool",
            "--dict",
            dict_path,
            "--reranker",
            model_arg,
            "--input",
            pool_jsonl,
            "--out",
            str(scored_pool),
        ]
        dump_proc = subprocess.run(dump_cmd, env=env, capture_output=True, text=True, check=False)
        if dump_proc.returncode != 0:
            returncode = dump_proc.returncode
            error_text = (dump_proc.stderr or dump_proc.stdout).strip()[-2000:]
        else:
            eval_script = CONVERTER_DIR / "eval_pool_rerank.py"
            pool_proc = subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    "--input",
                    str(scored_pool),
                    "--out-json",
                    str(report_json),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            returncode = pool_proc.returncode
            if pool_proc.returncode == 0 and report_json.is_file():
                rep = json.loads(report_json.read_text(encoding="utf-8"))
                best_name = rep.get("best_fused", {}).get("name")
                best_row = next(
                    (r for r in rep.get("sweep", []) if r.get("name") == best_name),
                    None,
                )
                total = int(rep.get("summary", {}).get("total", 0))
                if best_row is not None:
                    payload = {
                        "accuracy": float(best_row["passed"]) / total if total else 0.0,
                        "n": total,
                        "ci_95": best_row.get("ci_95"),
                        "paired_vs_base": best_row.get("paired_vs_base"),
                        "best_fused": rep.get("best_fused"),
                    }
            else:
                error_text = (pool_proc.stderr or pool_proc.stdout).strip()[-2000:]
    else:
        return (
            {
                "timestamp": timestamp,
                "snapshot": snap_dir.name,
                "snapshot_dir": str(snap_dir),
                "fingerprint": fp,
                "gguf_path": str(gguf_path) if gguf_path.exists() else None,
                "status": "no_eval_command",
                "returncode": 0,
                "accuracy": None,
                "n": None,
                "ci_95": None,
                "paired_vs_base": None,
                "low_n_warning": True,
                "min_acc": min_acc,
                "gate_passed": min_acc is None,
                "regression": False,
                "gate_message": "no evaluation command configured",
            },
            True,
        )

    accuracy: float | None = None
    n: int | None = None
    ci_95: dict[str, Any] | None = None
    paired_vs_base: dict[str, Any] | None = None
    low_n_warning = True

    if payload is not None:
        accuracy, n, ci_95, paired_vs_base, low_n_warning = _extract_stats(
            payload, n_resamples=n_resamples
        )
        if ci_95 is None and isinstance(payload.get("ci_95"), dict):
            ci_95 = payload["ci_95"]
        if paired_vs_base is None and isinstance(payload.get("paired_vs_base"), dict):
            paired_vs_base = payload["paired_vs_base"]

    gate_passed = True
    regression = False
    gate_message: str | None = None
    if min_acc is not None:
        obs = float("nan") if accuracy is None else accuracy
        sample_n = 0 if n is None else n
        try:
            assert_eval_gate(snap_dir.name, obs, min_acc, sample_n)
            gate_message = (
                f"PASS: {snap_dir.name} accuracy={obs:.4f} >= {min_acc:.4f} (N={sample_n})"
            )
        except AssertionError as exc:
            gate_passed = False
            regression = True
            gate_message = str(exc)
            print(f"[eval_sidecar] [REGRESSION] {gate_message}", file=sys.stderr, flush=True)

    completed = (returncode == 0) or (payload is not None)
    record: dict[str, Any] = {
        "timestamp": timestamp,
        "snapshot": snap_dir.name,
        "snapshot_dir": str(snap_dir),
        "fingerprint": fp,
        "gguf_path": str(gguf_path) if gguf_path.exists() else None,
        "status": "ok" if completed else "eval_error",
        "returncode": returncode,
        "accuracy": accuracy,
        "n": n,
        "ci_95": ci_95,
        "paired_vs_base": paired_vs_base,
        "low_n_warning": low_n_warning,
        "min_acc": min_acc,
        "gate_passed": gate_passed,
        "regression": regression,
        "gate_message": gate_message,
    }
    if error_text:
        record["error"] = error_text
    return record, completed


def run_once(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run a single scan-and-evaluate pass over watch_dir."""
    watch_dir = Path(args.watch_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl) if args.out_jsonl else (out_dir / "eval_sidecar.jsonl")
    state_path = out_dir / STATE_FILE_NAME
    state = load_state(state_path)
    evaluated: dict[str, str] = state["evaluated"]

    records: list[dict[str, Any]] = []
    for snap_dir in discover_ready_snapshots(watch_dir):
        fp = snapshot_fingerprint(snap_dir)
        if evaluated.get(snap_dir.name) == fp:
            continue
        record, completed = evaluate_snapshot(
            snap_dir,
            out_dir=out_dir,
            eval_cmd=args.eval_cmd,
            export_script=args.export_script,
            quant=args.quant,
            cli_bin=args.cli_bin,
            dict_path=args.dict,
            pool_jsonl=args.pool_jsonl,
            min_acc=args.min_acc,
            n_resamples=args.n_resamples,
        )
        _append_jsonl_durable(out_jsonl, record)
        records.append(record)
        if completed:
            evaluated[snap_dir.name] = fp
            save_state_atomic(state_path, state)
        print(
            f"[eval_sidecar] evaluated {snap_dir.name} status={record['status']} "
            f"acc={record['accuracy']} N={record['n']} gate_passed={record['gate_passed']}",
            flush=True,
        )
    return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CPU-pinned evaluation sidecar watching HF checkpoint snapshots."
    )
    parser.add_argument("--watch-dir", required=True, help="Directory containing step_*_hf, best_hf, final snapshots.")
    parser.add_argument("--out-dir", required=True, help="Output directory for state, GGUFs, and reports.")
    parser.add_argument("--out-jsonl", default="", help="Optional JSONL output path (default: <out-dir>/eval_sidecar.jsonl).")
    parser.add_argument("--poll-sec", type=float, default=30.0, help="Polling interval in seconds.")
    parser.add_argument("--once", action="store_true", help="Run a single scan pass and exit.")
    parser.add_argument("--sidecar-cpus", default="", help="Optional Linux CPU list to pin sidecar process.")
    parser.add_argument("--eval-cmd", default="", help="Evaluation command template supporting {snapshot_dir} and {gguf_path}.")
    parser.add_argument("--export-script", default="", help="Optional GGUF export script path.")
    parser.add_argument("--quant", default="q4_k_m", help="Quantization preset for export.")
    parser.add_argument("--cli-bin", default="", help="Optional yaime-cli binary path for pool evaluation.")
    parser.add_argument("--dict", default="", help="Optional dictionary path for pool evaluation.")
    parser.add_argument("--pool-jsonl", default="", help="Optional pool JSONL path for pool evaluation.")
    parser.add_argument("--min-acc", type=float, default=None, help="Strict minimum accuracy gate in [0, 1].")
    parser.add_argument("--n-resamples", type=int, default=2000, help="Bootstrap resample count for 95%% CIs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"

    args = build_arg_parser().parse_args(argv)
    if args.min_acc is not None and (not math.isfinite(args.min_acc) or not (0.0 <= args.min_acc <= 1.0)):
        print(f"[eval_sidecar] --min-acc must be in [0, 1], got {args.min_acc!r}", file=sys.stderr, flush=True)
        return 2

    if args.sidecar_cpus.strip():
        try:
            cpus = parse_cpu_list(args.sidecar_cpus)
            apply_cpu_affinity(cpus)
        except ValueError as exc:
            print(f"[eval_sidecar] invalid --sidecar-cpus: {exc}", file=sys.stderr, flush=True)
            return 2

    if args.once:
        run_once(args)
        return 0

    poll_sec = max(1.0, float(args.poll_sec))
    try:
        while True:
            run_once(args)
            time.sleep(poll_sec)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
