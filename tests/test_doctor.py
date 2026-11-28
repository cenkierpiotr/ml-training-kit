from __future__ import annotations

from mltk.doctor import DoctorReport, HardwareProfile, format_doctor_report, run_doctor


def test_doctor_live_probe_succeeds_without_gpu_crash() -> None:
    report = run_doctor()
    assert isinstance(report, DoctorReport)
    assert isinstance(report.hardware, HardwareProfile)
    assert report.hardware.cpu_cores >= 1
    assert report.hardware.ram_gb > 0
    assert report.hardware.free_disk_gb >= 0
    assert report.hardware.accelerator in {"cuda", "rocm", "mps", "cpu"}
    assert report.status in {"ok", "warn", "fail"}
    text = format_doctor_report(report)
    assert "Akcelerator:" in text
    assert "Zalecenia:" in text


def test_doctor_nvidia_ampere_24gb_recommends_axolotl() -> None:
    report = run_doctor(
        probe_override={
            "os_name": "Linux",
            "python_version": "3.12.3",
            "cpu_cores": 8,
            "ram_gb": 32.0,
            "free_disk_gb": 120.0,
            "accelerator": "cuda",
            "gpu_count": 1,
            "gpu_name": "NVIDIA RTX 4090",
            "vram_gb": 24.0,
            "bf16_supported": True,
            "packages": {
                "torch": "2.15.0",
                "transformers": "5.24.1",
                "trl": "1.19.0",
                "peft": "0.22.0",
                "datasets": "5.2.0",
                "accelerate": "1.16.0",
                "pyyaml": "6.0.4",
                "pydantic": "2.14.4",
            },
        }
    )
    assert report.status == "ok"
    assert report.missing == []
    joined = " ".join(report.recommendations).lower()
    assert "axolotl" in joined
    assert "bf16" in joined


def test_doctor_weak_gpu_8gb_recommends_unsloth_and_qlora() -> None:
    report = run_doctor(
        probe_override={
            "os_name": "Linux",
            "python_version": "3.12.3",
            "cpu_cores": 8,
            "ram_gb": 16.0,
            "free_disk_gb": 80.0,
            "accelerator": "cuda",
            "gpu_count": 1,
            "gpu_name": "NVIDIA RTX 3070",
            "vram_gb": 8.0,
            "bf16_supported": True,
            "packages": {
                "torch": "2.15.0",
                "transformers": "5.24.1",
                "trl": "1.19.0",
                "peft": "0.22.0",
                "datasets": "5.2.0",
                "accelerate": "1.16.0",
                "pyyaml": "6.0.4",
                "pydantic": "2.14.4",
            },
        }
    )
    joined = " ".join(report.recommendations).lower()
    assert "unsloth" in joined
    assert "qlora" in joined


def test_doctor_amd_rocm_and_apple_mps_paths() -> None:
    amd = run_doctor(
        probe_override={
            "os_name": "Linux",
            "python_version": "3.12.3",
            "cpu_cores": 16,
            "ram_gb": 64.0,
            "free_disk_gb": 200.0,
            "accelerator": "rocm",
            "gpu_count": 1,
            "gpu_name": "AMD Radeon RX 7900 XTX",
            "vram_gb": 24.0,
            "bf16_supported": True,
            "packages": {
                "torch": "2.15.0",
                "transformers": "5.24.1",
                "trl": "1.19.0",
                "peft": "0.22.0",
                "datasets": "5.2.0",
                "accelerate": "1.16.0",
                "pyyaml": "6.0.4",
                "pydantic": "2.14.4",
            },
        }
    )
    assert any("rocm" in r.lower() for r in amd.recommendations)

    mac = run_doctor(
        probe_override={
            "os_name": "Darwin",
            "python_version": "3.12.3",
            "cpu_cores": 10,
            "ram_gb": 32.0,
            "free_disk_gb": 100.0,
            "accelerator": "mps",
            "gpu_count": 1,
            "gpu_name": "Apple Silicon M3 Pro",
            "vram_gb": 24.0,
            "bf16_supported": False,
            "packages": {
                "torch": "2.15.0",
                "transformers": "5.24.1",
                "trl": "1.19.0",
                "peft": "0.22.0",
                "datasets": "5.2.0",
                "accelerate": "1.16.0",
                "pyyaml": "6.0.4",
                "pydantic": "2.14.4",
            },
        }
    )
    assert any("unsloth" in r.lower() or "chmur" in r.lower() for r in mac.recommendations)


def test_doctor_cpu_only_low_disk_and_missing_packages_fails_clearly() -> None:
    report = run_doctor(
        probe_override={
            "os_name": "Linux",
            "python_version": "3.12.3",
            "cpu_cores": 4,
            "ram_gb": 16.0,
            "free_disk_gb": 8.0,
            "accelerator": "cpu",
            "gpu_count": 0,
            "gpu_name": None,
            "vram_gb": 0.0,
            "bf16_supported": False,
            "packages": {
                "torch": None,
                "transformers": None,
                "trl": None,
                "peft": None,
                "datasets": None,
                "accelerate": None,
                "pyyaml": "6.0.4",
                "pydantic": "2.14.4",
            },
        }
    )
    assert report.status == "fail"
    assert any("torch" in m for m in report.missing)
    assert any("dysk" in m.lower() or "disk" in m.lower() for m in report.missing)
    assert any("chmur" in r.lower() or "gpu" in r.lower() for r in report.recommendations)


def test_doctor_low_disk_between_10_and_15gb_warns_and_no_em_dash() -> None:
    report = run_doctor(
        probe_override={
            "os_name": "Linux",
            "python_version": "3.12.3",
            "cpu_cores": 8,
            "ram_gb": 32.0,
            "free_disk_gb": 12.0,
            "accelerator": "cuda",
            "gpu_count": 1,
            "gpu_name": "NVIDIA RTX 4090",
            "vram_gb": 24.0,
            "bf16_supported": True,
            "packages": {
                "torch": "2.15.0",
                "transformers": "5.24.1",
                "trl": "1.19.0",
                "peft": "0.22.0",
                "datasets": "5.2.0",
                "accelerate": "1.16.0",
                "pyyaml": "6.0.4",
                "pydantic": "2.14.4",
            },
        }
    )
    assert report.status == "warn"
    assert any("dysk" in m.lower() for m in report.missing)
    formatted = format_doctor_report(report)
    assert "\u2014" not in formatted
    assert report.to_dict()["hardware"]["vram_gb"] == 24.0


def test_doctor_missing_smi_tools_falls_back_gracefully(monkeypatch) -> None:
    import mltk.doctor as doctor_mod

    monkeypatch.setattr(doctor_mod.shutil, "which", lambda _name: None)
    assert doctor_mod._probe_nvidia_smi() is None
    assert doctor_mod._probe_rocm_smi() is None

