---
name: hardware-doctor
description: Diagnozuje lokalny sprzęt (CPU, GPU NVIDIA/AMD/Apple Silicon, VRAM, RAM, dysk) oraz zainstalowane pakiety Pythona za pomocą mltk doctor i wskazuje realną ścieżkę treningu.
---

# Diagnoza sprzętu i środowiska (`hardware-doctor`)

Ten skill zbiera twarde fakty o maszynie użytkownika zanim dobierzemy model, metodę i budżet czasu.

## Warunki wejścia

- Dostęp do powłoki lokalnej w katalogu projektu z zainstalowanym `mltk` (lub gotowość do uruchomienia `scripts/install.sh`).

## Warunki wyjścia

- Wygenerowany raport `mltk doctor` (tekstowy lub JSON) zawierający: system, CPU, RAM, wolny dysk, typ akceleratora (`cuda`, `rocm`, `mps`, `cpu`), model GPU, VRAM, wsparcie `bf16`, listę pakietów i braki.
- Jednoznaczna decyzja o ścieżce sprzętowej: lokalne GPU, lokalny przykład na CPU albo rozważenie chmury przez `cloud-gpu-budget`.

## Procedura

1. Uruchom `mltk doctor` (oraz `mltk doctor --json`, jeśli wynik będzie przekazywany dalej do `config-planner`).
2. Jeśli brakuje zależności lub środowisko jest świeże, wskaż instalację przez `scripts/install.sh` z przypiętymi wersjami z `pyproject.toml`.
3. Zinterpretuj wynik akceleratora zgodnie ze statusem weryfikacji (`docs/verification-status.md`):
   - **NVIDIA CUDA (Ampere+ z `bf16` i >= 16-24 GB VRAM)**: pełna ścieżka lokalna LLM (domyślnie Axolotl + QLoRA/LoRA; konfiguracje GPU oznaczone do weryfikacji na docelowej karcie).
   - **NVIDIA CUDA ze słabszą kartą (8-12 GB VRAM)**: zalecaj Unsloth lub QLoRA 4-bit z mniejszym kontekstem i gradient checkpointing.
   - **AMD ROCm**: wspierane przez Axolotl i Unsloth; oznacz ścieżkę jako nieprzetestowaną lokalnie i zacznij od smoke testu.
   - **Apple Silicon (MPS/MLX)**: wspierane w ekosystemie Unsloth/MLX jako nieprzetestowane lokalnie; sprawdź pamięć zunifikowaną.
   - **Tylko CPU**: działa cały proces doboru metody, budowa i ocena datasetu, planowanie, test wznowienia oraz mały przykład edukacyjny `mltk e2e`. Do realnego treningu większych LLM wskaż lokalne GPU albo `cloud-gpu-budget`.
4. Sprawdź wolne miejsce na dysku: przy wolnym miejscu poniżej 15 GB ostrzeż przed pobieraniem wag i zapisem 3 checkpointów (każdy pełny checkpoint zajmuje wielokrotność rozmiaru adaptera lub modelu).
5. Przekaż raport dalej do `method-selector` i `config-planner`.
