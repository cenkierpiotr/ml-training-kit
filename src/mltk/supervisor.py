"""Uniwersalny nadzorca procesow treningowych (flock, SIGTERM=75, stop-loss)."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import threading
import time
from typing import Any

from mltk.contracts import (
    DatasetGateArtifact,
    StopLossPolicy,
    TrainManifestArtifact,
    load_artifact,
    utc_now_iso,
    write_artifact,
    write_json_atomic,
)

EXIT_PAUSED = 75
EXIT_STOP_LOSS = 76
EXIT_GATE_BLOCKED = 2

_NAN_INF_RE = re.compile(
    r"(?:\b(?:loss|train_loss|val_loss|grad_norm)\s*[:=]\s*(?:nan|inf|-inf)\b|\bnan\b(?=.*loss))",
    re.IGNORECASE,
)


def _discover_checkpoints(run_dir: Path) -> list[str]:
    ckpt_root = run_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return []
    return sorted(p.name for p in ckpt_root.iterdir() if p.is_dir() or p.is_file())


def _drain_stdout(pipe: Any, out_queue: queue.Queue[str | None]) -> None:
    try:
        for line in iter(pipe.readline, ""):
            out_queue.put(line)
    finally:
        out_queue.put(None)


def _terminate_gracefully(proc: subprocess.Popen[str], timeout_s: float = 10.0) -> int:
    if proc.poll() is not None:
        return int(proc.returncode)
    try:
        proc.send_signal(signal.SIGTERM)
    except ProcessLookupError:
        return int(proc.poll() or 0)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            return int(rc)
        time.sleep(0.05)
    try:
        proc.kill()
    except ProcessLookupError:
        pass
    return int(proc.wait())


def run_supervised(
    *,
    command: list[str],
    run_dir: Path | str,
    adapter_id: str,
    method: str,
    modality: str,
    config_fingerprint: str,
    stop_loss: StopLossPolicy | None = None,
    require_dataset_gate: bool = True,
    env: dict[str, str] | None = None,
) -> TrainManifestArtifact:
    """Uruchamia proces treningowy pod twardym nadzorem bramki, flock, sygnalow i stop-loss."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    policy = stop_loss or StopLossPolicy()
    run_id = run_path.name or "run"

    dataset_fingerprint = "unverified"
    gate_path = run_path / "dataset_gate.json"
    if require_dataset_gate:
        if not gate_path.is_file():
            manifest = TrainManifestArtifact(
                run_id=run_id,
                adapter_id=adapter_id,
                method=method,
                modality=modality,
                dataset_fingerprint=dataset_fingerprint,
                config_fingerprint=config_fingerprint,
                status="failed",
                exit_code=EXIT_GATE_BLOCKED,
                stop_reason="missing_dataset_gate",
            )
            write_artifact(run_path, "train_manifest.json", manifest)
            return manifest
        gate_artifact = load_artifact(gate_path, DatasetGateArtifact)
        dataset_fingerprint = gate_artifact.sha256_fingerprint
        if gate_artifact.status == "FAIL":
            manifest = TrainManifestArtifact(
                run_id=run_id,
                adapter_id=adapter_id,
                method=method,
                modality=modality,
                dataset_fingerprint=dataset_fingerprint,
                config_fingerprint=config_fingerprint,
                status="failed",
                exit_code=EXIT_GATE_BLOCKED,
                stop_reason="dataset_gate_failed",
            )
            write_artifact(run_path, "train_manifest.json", manifest)
            return manifest
    elif gate_path.is_file():
        try:
            dataset_fingerprint = load_artifact(gate_path, DatasetGateArtifact).sha256_fingerprint
        except Exception:
            pass

    lock_path = run_path / "train.lock"
    lock_fh = lock_path.open("w", encoding="utf-8")
    try:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Katalog biegu {run_path} jest juz zablokowany przez inny proces.") from exc

        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)

        running_manifest = TrainManifestArtifact(
            run_id=run_id,
            adapter_id=adapter_id,
            method=method,
            modality=modality,
            dataset_fingerprint=dataset_fingerprint,
            config_fingerprint=config_fingerprint,
            status="running",
            exit_code=0,
            checkpoints=_discover_checkpoints(run_path),
        )
        write_artifact(run_path, "train_manifest.json", running_manifest)

        log_path = run_path / "train.log"
        start_time = time.monotonic()
        nan_count = 0
        stop_reason: str | None = None
        external_sigterm = False

        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=merged_env,
        )

        def _forward_sig(signum: int, _frame: Any) -> None:
            nonlocal external_sigterm
            external_sigterm = True
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass

        in_main_thread = threading.current_thread() is threading.main_thread()
        prev_term = signal.getsignal(signal.SIGTERM) if in_main_thread else None
        prev_int = signal.getsignal(signal.SIGINT) if in_main_thread else None
        if in_main_thread:
            signal.signal(signal.SIGTERM, _forward_sig)
            signal.signal(signal.SIGINT, _forward_sig)

        q: queue.Queue[str | None] = queue.Queue()
        reader = threading.Thread(target=_drain_stdout, args=(proc.stdout, q), daemon=True)
        reader.start()

        try:
            with log_path.open("a", encoding="utf-8") as log_fh:
                stream_open = True
                while stream_open or proc.poll() is None:
                    try:
                        item = q.get(timeout=min(0.1, policy.check_interval_s))
                        if item is None:
                            stream_open = False
                        else:
                            log_fh.write(item)
                            log_fh.flush()
                            if _NAN_INF_RE.search(item):
                                nan_count += 1
                    except queue.Empty:
                        pass

                    elapsed = time.monotonic() - start_time
                    est_cost = (elapsed / 3600.0) * policy.hourly_rate_usd if policy.hourly_rate_usd > 0 else 0.0

                    if stop_reason is None and not external_sigterm:
                        if policy.max_wall_seconds is not None and elapsed >= policy.max_wall_seconds:
                            stop_reason = "wall_clock_limit"
                        elif (
                            policy.max_cost_usd > 0.0
                            and policy.hourly_rate_usd > 0.0
                            and est_cost >= policy.max_cost_usd
                        ):
                            stop_reason = "budget_limit_usd"
                        elif nan_count >= policy.max_nan_events:
                            stop_reason = "nan_divergence"

                        if stop_reason is not None:
                            _terminate_gracefully(proc)
                            break

                # Doproznij reszte bufora wyjscia po wyjsciu z petli
                while stream_open:
                    try:
                        item = q.get(timeout=0.5)
                        if item is None:
                            stream_open = False
                        else:
                            log_fh.write(item)
                            log_fh.flush()
                    except queue.Empty:
                        break
        finally:
            if in_main_thread:
                signal.signal(signal.SIGTERM, prev_term)
                signal.signal(signal.SIGINT, prev_int)

        rc = int(proc.wait())
        elapsed = round(time.monotonic() - start_time, 4)
        est_cost = round((elapsed / 3600.0) * policy.hourly_rate_usd, 6) if policy.hourly_rate_usd > 0 else 0.0

        if stop_reason is not None:
            final_status: Any = "stopped_loss"
            final_rc = EXIT_STOP_LOSS
        elif rc == EXIT_PAUSED or (external_sigterm and rc != 0):
            final_status = "paused"
            final_rc = EXIT_PAUSED
        elif rc == 0:
            final_status = "completed"
            final_rc = 0
            write_json_atomic(
                run_path / "DONE",
                {
                    "status": "done",
                    "adapter_id": adapter_id,
                    "method": method,
                    "completed_at": utc_now_iso(),
                },
            )
        else:
            final_status = "failed"
            final_rc = rc

        final_manifest = TrainManifestArtifact(
            run_id=run_id,
            adapter_id=adapter_id,
            method=method,
            modality=modality,
            dataset_fingerprint=dataset_fingerprint,
            config_fingerprint=config_fingerprint,
            status=final_status,
            exit_code=final_rc,
            stop_reason=stop_reason,
            elapsed_seconds=elapsed,
            estimated_cost_usd=est_cost,
            resume_verified=(run_path / "latest.json").is_file() and final_status in {"paused", "completed"},
            checkpoints=_discover_checkpoints(run_path),
        )
        write_artifact(run_path, "train_manifest.json", final_manifest)
        return final_manifest
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        lock_fh.close()
