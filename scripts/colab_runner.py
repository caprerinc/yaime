#!/usr/bin/env python3
# Copyright 2026 YAIME Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib Colab training runner with CPU pinning, cache restore, and atomic mirroring."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any

MANIFEST_NAME = "mirror_sha256.json"
HASH_CHUNK_BYTES = 1024 * 1024
DEFAULT_IGNORE_SUFFIXES = (".tmp", ".part")


def parse_cpu_list(spec: str) -> list[int]:
    """Parse a Linux CPU list such as '0-3,8,10-11' into sorted unique ints."""
    raw = spec.strip()
    if not raw:
        raise ValueError("CPU list specification must not be empty")

    cpus: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty segment in CPU list: {spec!r}")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                raise ValueError(f"Invalid CPU range {token!r} in {spec!r}")
            try:
                start = int(bounds[0].strip())
                end = int(bounds[1].strip())
            except ValueError as exc:
                raise ValueError(f"Non-integer CPU range {token!r} in {spec!r}") from exc
            if start < 0 or end < 0:
                raise ValueError(f"Negative CPU index in range {token!r}")
            if end < start:
                raise ValueError(f"Reversed CPU range {token!r} in {spec!r}")
            cpus.update(range(start, end + 1))
        else:
            try:
                idx = int(token)
            except ValueError as exc:
                raise ValueError(f"Non-integer CPU index {token!r} in {spec!r}") from exc
            if idx < 0:
                raise ValueError(f"Negative CPU index {idx}")
            cpus.add(idx)

    if not cpus:
        raise ValueError(f"No CPUs parsed from {spec!r}")
    return sorted(cpus)


def apply_cpu_affinity(cpus: list[int]) -> bool:
    """Apply CPU affinity to the current process on platforms that support it."""
    if not cpus:
        return False
    for idx in cpus:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError(f"Invalid CPU index: {idx!r}")
    setter = getattr(os, "sched_setaffinity", None)
    if setter is None:
        return False
    try:
        setter(0, set(cpus))
    except (AttributeError, NotImplementedError):
        return False
    return True


def _slugify_hw_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or "gpu"


def detect_hardware_tag() -> str:
    """Detect the active accelerator tag using env overrides, TPU probes, or nvidia-smi."""
    override = os.environ.get("YAIME_HW_TAG_OVERRIDE", "").strip()
    if override:
        normalized = re.sub(r"[^a-z0-9_.-]+", "-", override.lower()).strip("-")
        return normalized or "cpu"

    tpu_env = os.environ.get("TPU_NAME", "").strip() or os.environ.get("COLAB_TPU_ADDR", "").strip()
    vfio_dir = Path("/dev/vfio")
    has_vfio_device = False
    if vfio_dir.is_dir():
        try:
            has_vfio_device = any(p.name.isdigit() for p in vfio_dir.iterdir())
        except OSError:
            has_vfio_device = False

    if tpu_env or has_vfio_device:
        accel_hint = " ".join(
            [
                os.environ.get("TPU_ACCELERATOR_TYPE", ""),
                os.environ.get("TPU_NAME", ""),
            ]
        ).lower()
        for tag in ("v6e", "v5p", "v5e", "v4", "v3"):
            if tag in accel_hint:
                return tag
        return "tpu"

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return "cpu"

    if proc.returncode != 0:
        return "cpu"

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return "cpu"

    low = lines[0].lower()
    if "v6e" in low:
        return "v6e"
    if "h100" in low:
        return "h100"
    if "rtx pro 6000" in low or "blackwell" in low or re.search(r"\bg4\b", low):
        return "g4"
    if "a100" in low:
        return "a100"
    if "l4" in low:
        return "l4"
    if "t4" in low:
        return "t4"
    return _slugify_hw_name(low)


def check_allowed_hw_tags(detected: str, allowed_csv: str) -> bool:
    """Return True if allowed_csv is empty or detected matches any allowed tag token."""
    allowed = [tok.strip().lower() for tok in allowed_csv.split(",") if tok.strip()]
    if not allowed:
        return True
    det = detected.strip().lower()
    if not det:
        return False
    return any(tok == det or tok in det for tok in allowed)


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


def _validate_tar_member(member: tarfile.TarInfo, target_resolved: Path) -> None:
    name = member.name
    if not name or name.startswith(("/", "\\")):
        raise ValueError(f"Unsafe absolute path in cache archive: {name!r}")
    if "\x00" in name:
        raise ValueError(f"NUL byte in cache archive member name: {name!r}")
    parts = re.split(r"[/\\]", name)
    if ".." in parts:
        raise ValueError(f"Path traversal in cache archive member: {name!r}")
    if member.issym() or member.islnk() or member.isdev() or member.isfifo():
        raise ValueError(f"Unsupported special entry in cache archive: {name!r}")
    posix_rel = PurePosixPath(name)
    if posix_rel.is_absolute():
        raise ValueError(f"Unsafe absolute POSIX path in cache archive: {name!r}")
    dest = (target_resolved / Path(*posix_rel.parts)).resolve()
    try:
        dest.relative_to(target_resolved)
    except ValueError as exc:
        raise ValueError(f"Cache archive member escapes target dir: {name!r}") from exc


def restore_cache_archive(archive_path: Path, target_dir: Path) -> bool:
    """Safely extract a .tar.gz cache archive into target_dir if it exists."""
    if not archive_path.is_file():
        return False

    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    with tarfile.open(archive_path, mode="r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            _validate_tar_member(member, target_resolved)
        if hasattr(tarfile, "data_filter"):
            tf.extractall(path=target_resolved, members=members, filter="data")
        else:
            tf.extractall(path=target_resolved, members=members)
    return True


def save_cache_archive_atomic(
    source_dir: Path,
    archive_path: Path,
    ignore_suffixes: tuple[str, ...] = DEFAULT_IGNORE_SUFFIXES,
) -> bool:
    """Atomically pack source_dir into a .tar.gz archive via .tmp + fsync + os.replace."""
    if not source_dir.is_dir():
        return False

    files: list[tuple[Path, str]] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source_dir)
        if any(part.endswith(ignore_suffixes) for part in rel.parts):
            continue
        files.append((path, rel.as_posix()))

    if not files:
        return False

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = archive_path.with_name(f".{archive_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as raw_out:
            with tarfile.open(fileobj=raw_out, mode="w:gz") as tf:
                for src_path, arcname in files:
                    tf.add(src_path, arcname=arcname, recursive=False)
            raw_out.flush()
            os.fsync(raw_out.fileno())
        os.replace(tmp_path, archive_path)
        _fsync_dir(archive_path.parent)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return True


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(k): v
        for k, v in data.items()
        if isinstance(v, dict) and isinstance(v.get("sha256"), str)
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        with tmp_path.open("wb") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _rotate_and_replace(tmp_path: Path, dst_file: Path) -> None:
    """Swap tmp_path into dst_file while preserving the previous version as <name>.prev."""
    if dst_file.exists():
        prev_path = dst_file.with_name(f"{dst_file.name}.prev")
        prev_tmp = dst_file.with_name(f".{dst_file.name}.prev.{os.getpid()}.tmp")
        linked = False
        try:
            prev_tmp.unlink(missing_ok=True)
            os.link(dst_file, prev_tmp)
            os.replace(prev_tmp, prev_path)
            linked = True
        except OSError:
            prev_tmp.unlink(missing_ok=True)
        if not linked:
            os.replace(dst_file, prev_path)
    os.replace(tmp_path, dst_file)
    _fsync_dir(dst_file.parent)


def mirror_dir_atomic_verified(
    src_dir: Path,
    dst_dir: Path,
    ignore_suffixes: tuple[str, ...] = DEFAULT_IGNORE_SUFFIXES,
) -> dict[str, int]:
    """Mirror new/changed files from src_dir to dst_dir with SHA-256 verification and .prev swap."""
    counts = {"copied": 0, "skipped": 0, "errors": 0}
    if not src_dir.is_dir():
        return counts

    dst_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dst_dir / MANIFEST_NAME
    manifest = _load_manifest(manifest_path)
    manifest_dirty = False

    for src_path in sorted(src_dir.rglob("*")):
        if not src_path.is_file():
            continue
        rel_obj = src_path.relative_to(src_dir)
        if any(part.endswith(ignore_suffixes) for part in rel_obj.parts):
            continue
        rel = rel_obj.as_posix()
        if rel == MANIFEST_NAME:
            continue

        src_stat = src_path.stat()
        src_size = int(src_stat.st_size)
        src_mtime_ns = int(src_stat.st_mtime_ns)
        dst_file = dst_dir / Path(*rel_obj.parts)
        entry = manifest.get(rel)

        src_sha: str | None = None
        if dst_file.is_file():
            dst_stat = dst_file.stat()
            if (
                int(dst_stat.st_size) == src_size
                and int(dst_stat.st_mtime_ns) == src_mtime_ns
                and entry is not None
                and entry.get("size") == src_size
            ):
                counts["skipped"] += 1
                continue

            if int(dst_stat.st_size) == src_size:
                src_sha = compute_file_sha256(src_path)
                dst_sha_existing = compute_file_sha256(dst_file)
                if dst_sha_existing == src_sha:
                    if entry != {"sha256": src_sha, "size": src_size}:
                        manifest[rel] = {"sha256": src_sha, "size": src_size}
                        manifest_dirty = True
                    try:
                        os.utime(dst_file, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))
                    except OSError:
                        pass
                    counts["skipped"] += 1
                    continue

        if src_sha is None:
            src_sha = compute_file_sha256(src_path)

        dst_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dst_file.with_name(f".{dst_file.name}.{os.getpid()}.tmp")
        try:
            with src_path.open("rb") as src_f, tmp_path.open("wb") as dst_f:
                while True:
                    chunk = src_f.read(HASH_CHUNK_BYTES)
                    if not chunk:
                        break
                    dst_f.write(chunk)
                dst_f.flush()
                os.fsync(dst_f.fileno())

            dst_sha = compute_file_sha256(tmp_path)
            if dst_sha != src_sha:
                raise IOError(
                    f"SHA-256 mismatch mirroring {rel}: src={src_sha} dst={dst_sha}"
                )
            try:
                os.utime(tmp_path, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))
            except OSError:
                pass

            _rotate_and_replace(tmp_path, dst_file)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        manifest[rel] = {"sha256": dst_sha, "size": src_size}
        manifest_dirty = True
        counts["copied"] += 1

    if manifest_dirty or not manifest_path.is_file():
        _write_json_atomic(manifest_path, manifest)
    return counts


def _split_runner_and_child_args(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        idx = argv.index("--")
        return argv[:idx], argv[idx + 1 :]
    return argv, []


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a training command with hardware guard, CPU pinning, cache restore, and atomic Drive mirroring."
    )
    parser.add_argument("--save-dir", required=True, help="Local checkpoint directory to mirror.")
    parser.add_argument("--xla-cache-dir", default="", help="Persistent JAX XLA compilation cache directory.")
    parser.add_argument("--inductor-cache-dir", default="", help="Persistent TorchInductor cache directory.")
    parser.add_argument("--drive-cache-archive", default="", help="Optional .tar.gz archive for persistent compiler cache.")
    parser.add_argument("--drive-mirror-dir", default="", help="Optional mirror destination directory.")
    parser.add_argument("--mirror-interval-sec", type=float, default=60.0, help="Background mirror interval in seconds.")
    parser.add_argument("--allowed-hw-tags", default="", help="Comma-separated allowed hardware tags (empty allows all).")
    parser.add_argument("--train-cpus", default="", help="Optional Linux CPU list to pin the child process (e.g. 0-3,8).")
    parser.add_argument("--grace-sec", type=float, default=120.0, help="Seconds to wait after SIGTERM before SIGKILL.")
    parser.add_argument("--auto-unassign", action="store_true", help="Call google.colab.runtime.unassign() when child exits 0.")
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    runner_argv, child_cmd = _split_runner_and_child_args(raw_argv)
    args = build_arg_parser().parse_args(runner_argv)

    if not child_cmd:
        print("[colab_runner] error: missing child command after '--'", file=sys.stderr, flush=True)
        return 2

    hw_tag = detect_hardware_tag()
    if args.allowed_hw_tags and not check_allowed_hw_tags(hw_tag, args.allowed_hw_tags):
        print(
            f"[colab_runner] hardware tag {hw_tag!r} rejected by --allowed-hw-tags={args.allowed_hw_tags!r}",
            file=sys.stderr,
            flush=True,
        )
        return 2

    train_cpus: list[int] = []
    if args.train_cpus.strip():
        try:
            train_cpus = parse_cpu_list(args.train_cpus)
        except ValueError as exc:
            print(f"[colab_runner] invalid --train-cpus: {exc}", file=sys.stderr, flush=True)
            return 2

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    xla_cache_dir = Path(args.xla_cache_dir) if args.xla_cache_dir else None
    inductor_cache_dir = Path(args.inductor_cache_dir) if args.inductor_cache_dir else None
    archive_path = Path(args.drive_cache_archive) if args.drive_cache_archive else None
    mirror_dir = Path(args.drive_mirror_dir) if args.drive_mirror_dir else None
    cache_target_dir = xla_cache_dir or inductor_cache_dir

    if archive_path is not None and cache_target_dir is not None:
        try:
            restored = restore_cache_archive(archive_path, cache_target_dir)
            print(
                f"[colab_runner] cache restore {'ok' if restored else 'skipped (missing archive)'}: "
                f"{archive_path} -> {cache_target_dir}",
                flush=True,
            )
        except Exception as exc:
            print(f"[colab_runner] warning: failed to restore cache archive: {exc}", file=sys.stderr, flush=True)

    env = os.environ.copy()
    if xla_cache_dir is not None:
        xla_cache_dir.mkdir(parents=True, exist_ok=True)
        env["JAX_COMPILATION_CACHE_DIR"] = str(xla_cache_dir.resolve())
    env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "0"
    env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "1"
    if inductor_cache_dir is not None:
        inductor_cache_dir.mkdir(parents=True, exist_ok=True)
        env["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_cache_dir.resolve())

    preexec_fn = None
    if train_cpus and hasattr(os, "sched_setaffinity"):
        pinned = list(train_cpus)

        def _pin_child() -> None:
            apply_cpu_affinity(pinned)

        preexec_fn = _pin_child

    print(f"[colab_runner] hw={hw_tag} launching: {' '.join(child_cmd)}", flush=True)

    shutdown_event = threading.Event()
    received_signal: list[int] = []

    def _handle_signal(signum: int, _frame: Any) -> None:
        if not received_signal:
            received_signal.append(signum)
        shutdown_event.set()

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
    prev_sigint = signal.signal(signal.SIGINT, _handle_signal)

    stop_mirror = threading.Event()
    mirror_thread: threading.Thread | None = None
    mirror_lock = threading.Lock()
    interval = max(1.0, float(args.mirror_interval_sec))

    def _mirror_loop() -> None:
        assert mirror_dir is not None
        while not stop_mirror.wait(timeout=interval):
            with mirror_lock:
                try:
                    stats = mirror_dir_atomic_verified(save_dir, mirror_dir)
                    if stats["copied"] > 0:
                        print(
                            f"[colab_runner] mirror sync: copied={stats['copied']} skipped={stats['skipped']}",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[colab_runner] warning: mirror sync failed: {exc}", file=sys.stderr, flush=True)

    proc: subprocess.Popen[bytes] | None = None
    child_rc = 1
    try:
        proc = subprocess.Popen(child_cmd, env=env, preexec_fn=preexec_fn)
        if mirror_dir is not None:
            mirror_thread = threading.Thread(target=_mirror_loop, name="yaime-mirror", daemon=True)
            mirror_thread.start()

        forwarded = False
        kill_deadline = 0.0
        while True:
            rc = proc.poll()
            if rc is not None:
                child_rc = rc
                break
            if shutdown_event.is_set():
                if not forwarded:
                    sig_num = received_signal[0] if received_signal else signal.SIGTERM
                    print(
                        f"[colab_runner] caught signal {sig_num}; forwarding SIGTERM to child pid={proc.pid}",
                        flush=True,
                    )
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        pass
                    forwarded = True
                    kill_deadline = time.monotonic() + max(0.0, float(args.grace_sec))
                elif time.monotonic() >= kill_deadline:
                    print(
                        f"[colab_runner] grace period expired; sending SIGKILL to child pid={proc.pid}",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    child_rc = proc.wait()
                    break
            if forwarded:
                try:
                    child_rc = proc.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    pass
            else:
                shutdown_event.wait(timeout=0.1)
    finally:
        stop_mirror.set()
        if mirror_thread is not None:
            mirror_thread.join(timeout=30.0)
        if mirror_dir is not None:
            with mirror_lock:
                try:
                    stats = mirror_dir_atomic_verified(save_dir, mirror_dir)
                    print(
                        f"[colab_runner] final mirror sync: copied={stats['copied']} skipped={stats['skipped']}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[colab_runner] error: final mirror sync failed: {exc}", file=sys.stderr, flush=True)
        if archive_path is not None and cache_target_dir is not None:
            try:
                saved = save_cache_archive_atomic(cache_target_dir, archive_path)
                print(
                    f"[colab_runner] cache save {'ok' if saved else 'skipped (empty dir)'}: "
                    f"{cache_target_dir} -> {archive_path}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[colab_runner] error: failed to save cache archive: {exc}", file=sys.stderr, flush=True)
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    exit_code = (128 + abs(child_rc)) if child_rc < 0 else child_rc
    if args.auto_unassign and exit_code == 0:
        try:
            from google.colab import runtime  # type: ignore[import-not-found]

            print("[colab_runner] child exited cleanly; unassigning Colab runtime", flush=True)
            runtime.unassign()
        except ImportError:
            print("[colab_runner] google.colab not available; skipping auto-unassign", file=sys.stderr, flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
