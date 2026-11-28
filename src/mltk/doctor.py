"""Diagnoza sprzętu i środowiska Python dla ml-training-kit."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any, Literal

AcceleratorType = Literal["cuda", "rocm", "mps", "cpu"]
DoctorStatus = Literal["ok", "warn", "fail"]

CORE_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "datasets",
    "accelerate",
    "pyyaml",
    "pydantic",
)

MIN_DISK_WARN_GB = 15.0
MIN_DISK_FAIL_GB = 10.0

_BF16_NVIDIA_RE = re.compile(
    r"\b(?:RTX\s*[345]\d{3}|A10\d*|A30|A40|A100|L4\d*|H100|H200|B100|B200|RTX\s*A\d{4})\b",
    re.IGNORECASE,
)


@dataclass
class HardwareProfile:
    """Profil sprzętu wykryty lokalnie lub przekazany w testach."""

    os_name: str
    python_version: str
    cpu_cores: int
    ram_gb: float
    free_disk_gb: float
    accelerator: AcceleratorType
    gpu_count: int
    gpu_name: str | None
    vram_gb: float
    bf16_supported: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DoctorReport:
    """Wynik diagnozy środowiska uruchomieniowego."""

    hardware: HardwareProfile
    packages: dict[str, str | None]
    status: DoctorStatus
    missing: list[str]
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware.to_dict(),
            "packages": dict(self.packages),
            "status": self.status,
            "missing": list(self.missing),
            "recommendations": list(self.recommendations),
        }


def _detect_ram_gb() -> float:
    try:
        import psutil  # type: ignore[import-untyped]

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        return round(kb / (1024**2), 2)
        except Exception:
            pass

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if isinstance(page_size, int) and isinstance(phys_pages, int) and page_size > 0 and phys_pages > 0:
                return round((page_size * phys_pages) / (1024**3), 2)
        except Exception:
            pass

    return 0.0


def _detect_free_disk_gb(path: Path | None = None) -> float:
    target = path if path is not None else Path.cwd()
    try:
        usage = shutil.disk_usage(target)
        return round(usage.free / (1024**3), 2)
    except Exception:
        return 0.0


def _probe_packages(package_names: tuple[str, ...] = CORE_PACKAGES) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for pkg in package_names:
        ver: str | None = None
        for candidate in (pkg, pkg.capitalize(), "PyYAML" if pkg == "pyyaml" else pkg):
            try:
                ver = metadata.version(candidate)
                break
            except metadata.PackageNotFoundError:
                continue
            except Exception:
                continue
        result[pkg] = ver
    return result


def _probe_nvidia_smi() -> tuple[AcceleratorType, int, str | None, float, bool] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return None

    first_parts = [p.strip() for p in lines[0].split(",")]
    gpu_name = first_parts[0] if first_parts else "NVIDIA GPU"
    vram_gb = 0.0
    if len(first_parts) >= 2:
        try:
            vram_gb = round(float(first_parts[1]) / 1024.0, 2)
        except ValueError:
            vram_gb = 0.0
    bf16 = bool(_BF16_NVIDIA_RE.search(gpu_name))
    return ("cuda", len(lines), gpu_name, vram_gb, bf16)


def _probe_rocm_smi() -> tuple[AcceleratorType, int, str | None, float, bool] | None:
    exe = shutil.which("rocm-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "--showproductname", "--showmeminfo", "vram", "--json"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    try:
        data = json.loads(proc.stdout)
    except Exception:
        return ("rocm", 1, "AMD ROCm GPU", 0.0, True)

    if not isinstance(data, dict) or not data:
        return None

    cards = [v for k, v in data.items() if isinstance(v, dict) and k.lower().startswith("card")]
    if not cards:
        return None

    first = cards[0]
    gpu_name = (
        first.get("Card Series")
        or first.get("Card Model")
        or first.get("Card series")
        or "AMD ROCm GPU"
    )
    vram_bytes = first.get("VRAM Total Memory (B)")
    vram_gb = 0.0
    if vram_bytes is not None:
        try:
            vram_gb = round(float(vram_bytes) / (1024**3), 2)
        except (TypeError, ValueError):
            vram_gb = 0.0
    return ("rocm", len(cards), str(gpu_name), vram_gb, True)


def _probe_accelerator(os_name: str, ram_gb: float) -> tuple[AcceleratorType, int, str | None, float, bool]:
    try:
        import torch  # type: ignore[import-untyped]

        if torch.cuda.is_available():
            is_rocm = bool(getattr(getattr(torch, "version", None), "hip", None))
            accel: AcceleratorType = "rocm" if is_rocm else "cuda"
            count = int(torch.cuda.device_count())
            name = str(torch.cuda.get_device_name(0)) if count > 0 else None
            vram_gb = 0.0
            bf16 = False
            if count > 0:
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(props.total_memory / (1024**3), 2)
                try:
                    bf16 = bool(torch.cuda.is_bf16_supported())
                except Exception:
                    bf16 = bool(getattr(props, "major", 0) >= 8)
            return (accel, count, name, vram_gb, bf16)

        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            unified_vram = round(ram_gb * 0.75, 2) if ram_gb > 0 else 0.0
            return ("mps", 1, "Apple Silicon (MPS)", unified_vram, False)
    except Exception:
        pass

    nvidia = _probe_nvidia_smi()
    if nvidia is not None:
        return nvidia

    rocm = _probe_rocm_smi()
    if rocm is not None:
        return rocm

    if os_name == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        unified_vram = round(ram_gb * 0.75, 2) if ram_gb > 0 else 0.0
        return ("mps", 1, "Apple Silicon (MPS)", unified_vram, False)

    return ("cpu", 0, None, 0.0, False)


def _probe_live_environment() -> tuple[HardwareProfile, dict[str, str | None]]:
    os_name = platform.system() or "Unknown"
    python_version = platform.python_version()
    cpu_cores = os.cpu_count() or 1
    ram_gb = _detect_ram_gb()
    free_disk_gb = _detect_free_disk_gb()
    accelerator, gpu_count, gpu_name, vram_gb, bf16_supported = _probe_accelerator(os_name, ram_gb)

    hw = HardwareProfile(
        os_name=os_name,
        python_version=python_version,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        free_disk_gb=free_disk_gb,
        accelerator=accelerator,
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        bf16_supported=bf16_supported,
    )
    packages = _probe_packages()
    return hw, packages


def run_doctor(probe_override: dict[str, Any] | None = None) -> DoctorReport:
    """Przeprowadza diagnozę sprzętu i pakietów Python oraz buduje zalecenia."""
    hw_keys = {
        "os_name",
        "python_version",
        "cpu_cores",
        "ram_gb",
        "free_disk_gb",
        "accelerator",
        "gpu_count",
        "gpu_name",
        "vram_gb",
        "bf16_supported",
    }

    if probe_override is not None and hw_keys.issubset(probe_override.keys()) and "packages" in probe_override:
        hardware = HardwareProfile(
            os_name=str(probe_override["os_name"]),
            python_version=str(probe_override["python_version"]),
            cpu_cores=int(probe_override["cpu_cores"]),
            ram_gb=float(probe_override["ram_gb"]),
            free_disk_gb=float(probe_override["free_disk_gb"]),
            accelerator=probe_override["accelerator"],
            gpu_count=int(probe_override["gpu_count"]),
            gpu_name=probe_override["gpu_name"],
            vram_gb=float(probe_override["vram_gb"]),
            bf16_supported=bool(probe_override["bf16_supported"]),
        )
        packages = {str(k): (str(v) if v is not None else None) for k, v in probe_override["packages"].items()}
    else:
        hardware, packages = _probe_live_environment()
        if probe_override is not None:
            hw_data = hardware.to_dict()
            for key in hw_keys:
                if key in probe_override:
                    hw_data[key] = probe_override[key]
            hardware = HardwareProfile(**hw_data)
            if "packages" in probe_override and isinstance(probe_override["packages"], dict):
                packages = {
                    str(k): (str(v) if v is not None else None)
                    for k, v in probe_override["packages"].items()
                }

    missing: list[str] = []
    recommendations: list[str] = []
    has_fail = False
    has_warn = False

    for pkg in CORE_PACKAGES:
        if packages.get(pkg) is None:
            missing.append(f"Brak wymaganego pakietu Python: {pkg}")
            has_fail = True

    if hardware.free_disk_gb < MIN_DISK_FAIL_GB:
        missing.append(
            f"Krytycznie mało wolnego miejsca na dysku ({hardware.free_disk_gb:.1f} GB; wymagane min. {MIN_DISK_WARN_GB:.0f} GB)."
        )
        has_fail = True
    elif hardware.free_disk_gb < MIN_DISK_WARN_GB:
        missing.append(
            f"Mało wolnego miejsca na dysku ({hardware.free_disk_gb:.1f} GB; zalecane min. {MIN_DISK_WARN_GB:.0f} GB na modele i checkpointy)."
        )
        has_warn = True

    if hardware.accelerator == "cuda":
        if hardware.vram_gb >= 16.0:
            if hardware.bf16_supported:
                recommendations.append(
                    "Zalecany framework: Axolotl z precyzją bf16 i Flash Attention (QLoRA lub LoRA w zależności od rozmiaru modelu)."
                )
            else:
                recommendations.append(
                    "Zalecany framework: Axolotl z QLoRA i precyzją fp16 (karta bez sprzętowego wsparcia bf16)."
                )
        else:
            recommendations.append(
                "Dla karty z ograniczonym VRAM (<= 12 GB) zalecane są Unsloth oraz QLoRA 4-bit z gradient checkpointing."
            )
            if hardware.bf16_supported:
                recommendations.append("Karta obsługuje bf16; użyj nf4 + bf16 po krótkim biegu kalibracyjnym.")
            else:
                recommendations.append("Brak wsparcia bf16; użyj nf4 + fp16 i mniejszej długości kontekstu.")
    elif hardware.accelerator == "rocm":
        recommendations.append(
            "Wykryto GPU AMD ROCm: wspierane przez Axolotl i Unsloth (ścieżka ROCm oznaczona jako nieprzetestowana lokalnie; uruchom najpierw smoke test i test wznowienia)."
        )
        if hardware.vram_gb < 16.0:
            recommendations.append("Przy mniejszym VRAM zastosuj QLoRA 4-bit i oszczędny batch.")
    elif hardware.accelerator == "mps":
        recommendations.append(
            "Wykryto Apple Silicon (MPS): dla małych modeli dostępna ścieżka Unsloth (MPS/MLX, nieprzetestowana lokalnie)."
        )
        recommendations.append(
            "Dla większych treningów LLM rozważ wypożyczone GPU w chmurze (zawsze po jawnej zgodzie i z limitem kosztów)."
        )
    else:
        has_warn = True
        recommendations.append(
            "Brak wykrytego GPU (tryb CPU): lokalnie działają dobór metody, ocena datasetu, planowanie oraz mały przykład edukacyjny i test wznowienia."
        )
        recommendations.append(
            "Do pełnego treningu LLM potrzebne jest lokalne GPU (NVIDIA CUDA lub AMD ROCm) albo wypożyczone GPU w chmurze (po zgodzie i z ustawionym limitem kosztów)."
        )

    if any("Brak wymaganego pakietu" in item for item in missing):
        recommendations.append(
            "Zainstaluj brakujące zależności poleceniem z scripts/install.sh lub przez uv pip install z przypiętymi wersjami."
        )

    if has_fail:
        status: DoctorStatus = "fail"
    elif has_warn:
        status = "warn"
    else:
        status = "ok"

    return DoctorReport(
        hardware=hardware,
        packages=packages,
        status=status,
        missing=missing,
        recommendations=recommendations,
    )


def format_doctor_report(report: DoctorReport) -> str:
    """Formatuje raport diagnozy środowiska jako czytelny tekst po polsku."""
    hw = report.hardware
    gpu_desc = f"{hw.gpu_name} (liczba: {hw.gpu_count}, VRAM: {hw.vram_gb:.1f} GB)" if hw.gpu_name else "brak"
    bf16_label = "tak" if hw.bf16_supported else "nie"

    lines = [
        f"Status: {report.status}",
        f"System: {hw.os_name} | Python: {hw.python_version}",
        f"CPU: {hw.cpu_cores} rdzeni | RAM: {hw.ram_gb:.1f} GB | Wolny dysk: {hw.free_disk_gb:.1f} GB",
        f"Akcelerator: {hw.accelerator} | GPU: {gpu_desc} | bf16: {bf16_label}",
        "Pakiety:",
    ]
    for pkg, ver in report.packages.items():
        lines.append(f"  - {pkg}: {ver if ver is not None else 'BRAK'}")

    if report.missing:
        lines.append("Braki:")
        for item in report.missing:
            lines.append(f"  - {item}")

    lines.append("Zalecenia:")
    for rec in report.recommendations:
        lines.append(f"  - {rec}")

    return "\n".join(lines)
