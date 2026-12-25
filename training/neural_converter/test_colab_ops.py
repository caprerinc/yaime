#!/usr/bin/env python3
# Copyright 2026 YAIME Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib unit tests for scripts/colab_runner.py and scripts/eval_sidecar.py."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_runner  # noqa: E402
import eval_sidecar  # noqa: E402


def _make_snapshot(root: Path, name: str, payload: bytes = b"weights-v1") -> Path:
    snap = root / name
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text('{"hidden_size": 64}\n', encoding="utf-8")
    (snap / "model.safetensors").write_bytes(payload)
    (snap / "sp.model").write_bytes(b"sp-bytes")
    return snap


class TestColabRunner(unittest.TestCase):
    def test_parse_cpu_list_valid_and_invalid(self) -> None:
        self.assertEqual(colab_runner.parse_cpu_list("0-3,8,10-11"), [0, 1, 2, 3, 8, 10, 11])
        self.assertEqual(colab_runner.parse_cpu_list(" 5, 2-3, 3 "), [2, 3, 5])
        for bad in ("", "   ", "0,,2", "-1", "4-2", "1-2-3", "abc"):
            with self.assertRaises(ValueError, msg=f"should fail for {bad!r}"):
                colab_runner.parse_cpu_list(bad)

    def test_detect_and_check_hw_tags(self) -> None:
        with mock.patch.dict(os.environ, {"YAIME_HW_TAG_OVERRIDE": "v6e"}, clear=False):
            self.assertEqual(colab_runner.detect_hardware_tag(), "v6e")
        with mock.patch.dict(os.environ, {"YAIME_HW_TAG_OVERRIDE": "RTX Pro 6000"}, clear=False):
            self.assertEqual(colab_runner.detect_hardware_tag(), "rtx-pro-6000")

        self.assertTrue(colab_runner.check_allowed_hw_tags("cpu", ""))
        self.assertTrue(colab_runner.check_allowed_hw_tags("v6e-8", "v6e,h100"))
        self.assertTrue(colab_runner.check_allowed_hw_tags("H100", "a100, h100"))
        self.assertFalse(colab_runner.check_allowed_hw_tags("t4", "v6e,h100,a100"))

    def test_cache_archive_roundtrip_and_traversal_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src = base / "cache_src"
            (src / "sub").mkdir(parents=True)
            (src / "entry.bin").write_bytes(b"hello-xla")
            (src / "sub" / "nested.bin").write_bytes(b"nested-xla")
            (src / "ignore.tmp").write_bytes(b"tmp")

            archive = base / "archives" / "xla.tar.gz"
            self.assertTrue(colab_runner.save_cache_archive_atomic(src, archive))
            self.assertTrue(archive.is_file())

            dst = base / "cache_dst"
            self.assertTrue(colab_runner.restore_cache_archive(archive, dst))
            self.assertEqual((dst / "entry.bin").read_bytes(), b"hello-xla")
            self.assertEqual((dst / "sub" / "nested.bin").read_bytes(), b"nested-xla")
            self.assertFalse((dst / "ignore.tmp").exists())

            empty_dir = base / "empty"
            empty_dir.mkdir()
            self.assertFalse(colab_runner.save_cache_archive_atomic(empty_dir, base / "none.tar.gz"))
            self.assertFalse(colab_runner.restore_cache_archive(base / "missing.tar.gz", dst))

            evil_traversal = base / "evil_trav.tar.gz"
            with tarfile.open(evil_traversal, "w:gz") as tf:
                data = b"pwned"
                info = tarfile.TarInfo(name="../escape.txt")
                info.size = len(data)
                import io

                tf.addfile(info, io.BytesIO(data))
            with self.assertRaises(ValueError):
                colab_runner.restore_cache_archive(evil_traversal, base / "out_trav")

            evil_abs = base / "evil_abs.tar.gz"
            with tarfile.open(evil_abs, "w:gz") as tf:
                data = b"pwned"
                info = tarfile.TarInfo(name="/tmp/escape.txt")
                info.size = len(data)
                import io

                tf.addfile(info, io.BytesIO(data))
            with self.assertRaises(ValueError):
                colab_runner.restore_cache_archive(evil_abs, base / "out_abs")

    def test_mirror_dir_atomic_verified_rotation_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src = base / "save"
            dst = base / "mirror"
            src.mkdir()
            ckpt = src / "model.safetensors"
            ckpt.write_bytes(b"v1-bytes")
            (src / "partial.tmp").write_bytes(b"ignore-me")

            first = colab_runner.mirror_dir_atomic_verified(src, dst)
            self.assertEqual(first, {"copied": 1, "skipped": 0, "errors": 0})
            self.assertFalse((dst / "partial.tmp").exists())
            manifest = json.loads((dst / "mirror_sha256.json").read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["model.safetensors"]["sha256"],
                colab_runner.compute_file_sha256(ckpt),
            )
            self.assertEqual(manifest["model.safetensors"]["size"], len(b"v1-bytes"))

            second = colab_runner.mirror_dir_atomic_verified(src, dst)
            self.assertEqual(second, {"copied": 0, "skipped": 1, "errors": 0})

            ckpt.write_bytes(b"v2-bytes-updated")
            os.utime(ckpt, (time.time() + 2, time.time() + 2))
            third = colab_runner.mirror_dir_atomic_verified(src, dst)
            self.assertEqual(third, {"copied": 1, "skipped": 0, "errors": 0})
            self.assertEqual((dst / "model.safetensors").read_bytes(), b"v2-bytes-updated")
            self.assertEqual((dst / "model.safetensors.prev").read_bytes(), b"v1-bytes")
            manifest2 = json.loads((dst / "mirror_sha256.json").read_text(encoding="utf-8"))
            self.assertEqual(
                manifest2["model.safetensors"]["sha256"],
                colab_runner.compute_file_sha256(ckpt),
            )

    def test_mirror_sha256_mismatch_raises_and_cleans_temp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src = base / "save"
            dst = base / "mirror"
            src.mkdir()
            (src / "a.bin").write_bytes(b"good-data")

            with mock.patch.object(
                colab_runner,
                "compute_file_sha256",
                side_effect=["aaa", "bbb"],
            ):
                with self.assertRaises(IOError):
                    colab_runner.mirror_dir_atomic_verified(src, dst)
            self.assertEqual(list(dst.glob("*.tmp")), [])
            self.assertFalse((dst / "a.bin").exists())

    def test_cli_rejects_disallowed_hw_tag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env["YAIME_HW_TAG_OVERRIDE"] = "t4"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "colab_runner.py"),
                    "--save-dir",
                    str(Path(td) / "save"),
                    "--allowed-hw-tags",
                    "v6e,h100",
                    "--",
                    sys.executable,
                    "-c",
                    "print('should not run')",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn("should not run", proc.stdout)

    def test_cli_sigterm_forwards_and_final_mirrors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            save_dir = base / "save"
            mirror_dir = base / "mirror"
            ready_file = base / "ready"
            child_script = base / "child.py"
            child_script.write_text(
                "import pathlib, signal, sys, time\n"
                "save_dir = pathlib.Path(sys.argv[1])\n"
                "ready = pathlib.Path(sys.argv[2])\n"
                "stop = False\n"
                "def handler(_sig, _frm):\n"
                "    global stop\n"
                "    stop = True\n"
                "    (save_dir / 'sigterm_ckpt.bin').write_bytes(b'flushed-on-term')\n"
                "signal.signal(signal.SIGTERM, handler)\n"
                "ready.write_text('ok', encoding='utf-8')\n"
                "while not stop:\n"
                "    time.sleep(0.05)\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["YAIME_HW_TAG_OVERRIDE"] = "cpu"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "colab_runner.py"),
                    "--save-dir",
                    str(save_dir),
                    "--drive-mirror-dir",
                    str(mirror_dir),
                    "--mirror-interval-sec",
                    "300",
                    "--grace-sec",
                    "10",
                    "--",
                    sys.executable,
                    str(child_script),
                    str(save_dir),
                    str(ready_file),
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + 10.0
            while not ready_file.is_file() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(ready_file.is_file(), "child failed to become ready")
            proc.send_signal(signal.SIGTERM)
            _out, _err = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0)
            self.assertEqual((mirror_dir / "sigterm_ckpt.bin").read_bytes(), b"flushed-on-term")
            self.assertTrue((mirror_dir / "mirror_sha256.json").is_file())


class TestEvalSidecar(unittest.TestCase):
    def test_discover_ready_snapshots_ordering_and_ignore_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            watch = Path(td)
            _make_snapshot(watch, "final")
            _make_snapshot(watch, "step_1000_hf")
            _make_snapshot(watch, "step_200_hf")
            _make_snapshot(watch, "best_hf")
            _make_snapshot(watch, "step_300_hf.tmp")
            incomplete = watch / "step_50_hf"
            incomplete.mkdir()
            (incomplete / "config.json").write_text("{}", encoding="utf-8")

            snaps = eval_sidecar.discover_ready_snapshots(watch)
            self.assertEqual(
                [p.name for p in snaps],
                ["step_200_hf", "step_1000_hf", "best_hf", "final"],
            )

    def test_once_eval_state_persistence_and_strict_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            watch = base / "watch"
            out_dir = base / "out"
            out_jsonl = out_dir / "evals.jsonl"
            _make_snapshot(watch, "step_100_hf", b"w1")

            mock_eval = base / "mock_eval.py"
            mock_eval.write_text(
                "import json, sys\n"
                "snap = sys.argv[1]\n"
                "if 'step_100_hf' in snap:\n"
                "    out = {'outcomes': [1, 1, 1, 1, 1, 0, 1, 1], 'baseline_outcomes': [1, 0, 1, 0, 1, 0, 1, 0]}\n"
                "else:\n"
                "    out = {'outcomes': [0, 0, 0, 1, 0, 0, 0, 0], 'baseline_outcomes': [1, 0, 1, 0, 1, 0, 1, 0]}\n"
                "print(json.dumps(out))\n",
                encoding="utf-8",
            )

            eval_cmd = f"{sys.executable} {mock_eval} {{snapshot_dir}}"
            cmd = [
                sys.executable,
                str(SCRIPTS_DIR / "eval_sidecar.py"),
                "--watch-dir",
                str(watch),
                "--out-dir",
                str(out_dir),
                "--out-jsonl",
                str(out_jsonl),
                "--once",
                "--min-acc",
                "0.75",
                "--n-resamples",
                "200",
                "--eval-cmd",
                eval_cmd,
            ]
            p1 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)
            lines1 = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines1), 1)
            rec1 = lines1[0]
            self.assertEqual(rec1["snapshot"], "step_100_hf")
            self.assertEqual(rec1["n"], 8)
            self.assertAlmostEqual(rec1["accuracy"], 7 / 8)
            self.assertTrue(rec1["low_n_warning"])
            self.assertTrue(rec1["gate_passed"])
            self.assertFalse(rec1["regression"])
            self.assertIsNotNone(rec1["ci_95"])
            self.assertIsNotNone(rec1["paired_vs_base"])
            self.assertTrue((out_dir / "sidecar_state.json").is_file())

            # Re-running without snapshot changes must skip step_100_hf.
            p2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(p2.returncode, 0, msg=p2.stderr)
            lines2 = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines2), 1)

            # Adding a regressing snapshot must record gate_passed=False and regression=True.
            _make_snapshot(watch, "best_hf", b"w2")
            p3 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(p3.returncode, 0, msg=p3.stderr)
            self.assertIn("[REGRESSION]", p3.stderr)
            lines3 = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines3), 2)
            rec2 = lines3[1]
            self.assertEqual(rec2["snapshot"], "best_hf")
            self.assertFalse(rec2["gate_passed"])
            self.assertTrue(rec2["regression"])
            self.assertEqual(rec2["n"], 8)
            self.assertAlmostEqual(rec2["accuracy"], 1 / 8)


if __name__ == "__main__":
    unittest.main()
