"""Deklaratywne pakiety domenowe (Domain Packs) dla szerokiego kompendium treningu."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from mltk.adapters.base import AdapterValidation, RunSpec, TrainingAdapter
from mltk.catalog import TrustTier
from mltk.contracts import write_json_atomic
from mltk.doctor import HardwareProfile


class DeclarativeDomainPackAdapter(TrainingAdapter):
    """Lekki adapter deklaratywny materializujacy config YAML dla izolowanego runtime uv/OCI."""

    def __init__(
        self,
        *,
        adapter_id: str,
        display_name: str,
        modalities: tuple[str, ...],
        methods: tuple[str, ...],
        trust_tier: TrustTier,
        runtime_env: str,
        requires_gpu: bool,
        upstream_tool: str,
    ) -> None:
        self.adapter_id = adapter_id
        self.display_name = display_name
        self.modalities = modalities
        self.methods = methods
        self.trust_tier = trust_tier
        self.runtime_env = runtime_env
        self.requires_gpu = requires_gpu
        self.upstream_tool = upstream_tool

    def validate(self, spec: RunSpec, hw: HardwareProfile) -> AdapterValidation:
        errors: list[str] = []
        warnings: list[str] = []
        if self.requires_gpu and hw.accelerator == "cpu":
            errors.append(
                f"Adapter '{self.adapter_id}' ({self.upstream_tool}) wymaga akceleratora GPU; wykryto CPU."
            )
        if not Path(spec.train_file).is_file():
            warnings.append(f"Plik train_file jeszcze nie istnieje lokalnie: {spec.train_file}")
        warnings.append(
            f"Pakiet domenowy '{self.adapter_id}' ma status '{self.trust_tier}'; uruchom w izolowanym runtime '{self.runtime_env}'."
        )
        return AdapterValidation(ok=not errors, errors=errors, warnings=warnings)

    def materialize(self, spec: RunSpec, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run_dir / "spec.json", spec.model_dump())
        payload = {
            "adapter_id": self.adapter_id,
            "upstream_tool": self.upstream_tool,
            "trust_tier": self.trust_tier,
            "runtime_env": self.runtime_env,
            "method": spec.method,
            "modality": spec.modality,
            "train_file": spec.train_file,
            "val_file": spec.val_file,
            "model_name_or_path": spec.model_name_or_path,
            "max_steps": spec.max_steps,
            "seed": spec.seed,
            "hyperparams": spec.hyperparams,
        }
        cfg_path = run_dir / f"{self.adapter_id}_config.yaml"
        cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return cfg_path

    def build_command(self, run_dir: Path, resume: bool = False) -> list[str]:
        raise NotImplementedError(
            f"Pakiet '{self.adapter_id}' jest adapterem deklaratywnym ({self.runtime_env}). "
            "Zainstaluj odpowiedni pakiet domenowy lub uzyj 'mltk eject'."
        )

    def parse_state(self, run_dir: Path) -> dict[str, Any]:
        return {"adapter_id": self.adapter_id, "trust_tier": self.trust_tier, "status": "materialized"}


def build_domain_pack_adapters() -> list[TrainingAdapter]:
    """Zwraca 9 deklaratywnych pakietow domenowych pokrywajacych pozostale modalnosci i paradygmaty."""
    return [
        DeclarativeDomainPackAdapter(
            adapter_id="vision_timm",
            display_name="Vision Pack (timm / MONAI)",
            modalities=("vision", "vision_medical"),
            methods=("vision_classification", "vision_segmentation", "vision_detection", "transfer_learning"),
            trust_tier="runnable",
            runtime_env="uv:backends/pack-vision",
            requires_gpu=True,
            upstream_tool="timm / MONAI",
        ),
        DeclarativeDomainPackAdapter(
            adapter_id="diffusion_flow",
            display_name="Diffusion & Flow Matching Pack (Diffusers / SimpleTuner / FastVideo)",
            modalities=("vision", "video"),
            methods=("vision_diffusion", "flow_matching", "video_dit_flow", "consistency_models"),
            trust_tier="runnable",
            runtime_env="uv:backends/pack-diffusion",
            requires_gpu=True,
            upstream_tool="Diffusers / SimpleTuner",
        ),
        DeclarativeDomainPackAdapter(
            adapter_id="embeddings_st",
            display_name="Embeddings & Reranking Pack (Sentence-Transformers)",
            modalities=("text", "embeddings"),
            methods=("embeddings_rerankers", "infonce", "triplet_loss", "ranking_losses"),
            trust_tier="runnable",
            runtime_env="uv:backends/pack-embeddings",
            requires_gpu=False,
            upstream_tool="sentence-transformers",
        ),
        DeclarativeDomainPackAdapter(
            adapter_id="timeseries_chronos",
            display_name="Time-Series Foundation & Forecasting Pack (Chronos / TSLib)",
            modalities=("time_series", "signals"),
            methods=("timeseries_foundation_chronos", "time_series_signals"),
            trust_tier="runnable",
            runtime_env="uv:backends/pack-timeseries",
            requires_gpu=False,
            upstream_tool="chronos / Time-Series-Library",
        ),
        DeclarativeDomainPackAdapter(
            adapter_id="audio_whisper",
            display_name="Audio & Speech Pack (Whisper / ESPnet / NeMo / F5-TTS)",
            modalities=("audio", "speech"),
            methods=("audio_speech",),
            trust_tier="runnable",
            runtime_env="uv:backends/pack-audio",
            requires_gpu=True,
            upstream_tool="transformers / ESPnet",
        ),
        DeclarativeDomainPackAdapter(
            adapter_id="agentic_rl_verl",
            display_name="Agentic & Distributed RL Pack (veRL / SkyRL / OpenRLHF)",
            modalities=("text", "rl"),
            methods=("agentic_multi_turn_rl", "gspo_cispo", "dapo", "rlhf_ppo", "reinforcement_learning"),
            trust_tier="runnable",
            runtime_env="oci:verl-ray-vllm",
            requires_gpu=True,
            upstream_tool="veRL / SkyRL",
        ),
        DeclarativeDomainPackAdapter(
            adapter_id="pretrain_torchtitan",
            display_name="Pretraining & Mid-training Pack (TorchTitan / Muon / FSDP2)",
            modalities=("text",),
            methods=("from_scratch", "wsd_midtraining", "muon_optimizer", "fp8_nvfp4_training"),
            trust_tier="runnable",
            runtime_env="uv:backends/pack-pretrain",
            requires_gpu=True,
            upstream_tool="TorchTitan",
        ),
        DeclarativeDomainPackAdapter(
            adapter_id="robotics_lerobot",
            display_name="Robotics & VLA Pack (LeRobot / OpenVLA)",
            modalities=("robotics", "vision"),
            methods=("vla_robotics", "behavioral_cloning", "dagger"),
            trust_tier="runnable",
            runtime_env="uv:backends/pack-robotics",
            requires_gpu=True,
            upstream_tool="LeRobot",
        ),
        DeclarativeDomainPackAdapter(
            adapter_id="graph_sciml",
            display_name="Graph, Causal, Bayesian & SciML Pack (PyG / PhysicsNeMo / DoWhy / PyMC)",
            modalities=("graph", "sciml", "tabular"),
            methods=("graph_neural_networks", "physics_informed_pinn", "causal_ml", "bayesian_probabilistic_ml"),
            trust_tier="runnable",
            runtime_env="uv:backends/pack-graph-sciml",
            requires_gpu=False,
            upstream_tool="PyG / PhysicsNeMo / DoWhy / PyMC",
        ),
    ]
