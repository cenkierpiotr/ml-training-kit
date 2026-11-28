#!/usr/bin/env bash
# Instalator środowiska Python dla ml-training-kit z przypiętymi wersjami pakietów.
# Obsługiwane profile: cpu | cuda | rocm | mac
# Uwaga: profil cpu jest przetestowany lokalnie; cuda, rocm i mac są profilami referencyjnymi.

set -euo pipefail

DRY_RUN=0
VENV_DIR="${MLTK_VENV_DIR:-.venv}"
PROFILE="cpu"

usage() {
  cat <<'EOF'
Użycie:
  scripts/install.sh [--dry-run] [--venv SCIEZKA] [cpu|cuda|rocm|mac]

Profile sprzętowe:
  cpu   - PyTorch CPU + transformers/trl/peft/datasets (przetestowane lokalnie)
  cuda  - NVIDIA CUDA (szablon nieprzetestowany lokalnie; wymaga sterownika NVIDIA)
  rocm  - AMD ROCm (szablon nieprzetestowany lokalnie; wymaga ROCm w systemie)
  mac   - Apple Silicon MPS/MLX (szablon nieprzetestowany lokalnie)

Opcje:
  --dry-run       Wypisuje planowane komendy bez pobierania pakietów z sieci
  --venv SCIEZKA  Docelowy katalog venv (domyślnie: .venv)
  -h, --help      Wyświetla pomoc
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --venv)
      VENV_DIR="${2:-}"
      if [[ -z "$VENV_DIR" ]]; then
        echo "[BŁĄD] Opcja --venv wymaga podania ścieżki." >&2
        exit 2
      fi
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    cpu|cuda|rocm|mac)
      PROFILE="$1"
      shift
      ;;
    *)
      echo "[BŁĄD] Nieznany argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CORE_PKGS=(
  "pyyaml==6.0.4"
  "pydantic==2.14.4"
  "psutil==7.2.2"
  "transformers==5.24.1"
  "trl==1.19.0"
  "peft==0.22.0"
  "datasets==5.2.0"
  "accelerate==1.16.0"
  "pytest==9.2.0"
)

TORCH_SPEC="torch==2.15.0"
TORCH_INDEX_ARGS=()

case "$PROFILE" in
  cpu)
    TORCH_INDEX_ARGS=(--index-url "https://download.pytorch.org/whl/cpu")
    ;;
  cuda)
    TORCH_INDEX_ARGS=(--index-url "https://download.pytorch.org/whl/cu124")
    ;;
  rocm)
    TORCH_INDEX_ARGS=(--index-url "https://download.pytorch.org/whl/rocm6.2")
    ;;
  mac)
    TORCH_INDEX_ARGS=()
    ;;
esac

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[DRY-RUN] %s\n' "$*"
  else
    "$@"
  fi
}

echo "[ml-training-kit] Profil: ${PROFILE} | Katalog venv: ${VENV_DIR}"
if [[ "$PROFILE" != "cpu" ]]; then
  echo "[UWAGA] Profil '${PROFILE}' ma status: szablon nieprzetestowany lokalnie. Zweryfikuj kompatybilność sterowników GPU."
fi

if command -v uv >/dev/null 2>&1; then
  INSTALLER="uv"
  run_cmd uv venv "${VENV_DIR}" --python 3.12
  run_cmd uv pip install --python "${VENV_DIR}/bin/python" "${TORCH_INDEX_ARGS[@]}" "${TORCH_SPEC}"
  run_cmd uv pip install --python "${VENV_DIR}/bin/python" "${CORE_PKGS[@]}"
  run_cmd uv pip install --python "${VENV_DIR}/bin/python" --no-deps -e "${REPO_ROOT}"
else
  INSTALLER="pip"
  run_cmd python3 -m venv "${VENV_DIR}"
  run_cmd "${VENV_DIR}/bin/python" -m pip install --upgrade pip
  run_cmd "${VENV_DIR}/bin/python" -m pip install "${TORCH_INDEX_ARGS[@]}" "${TORCH_SPEC}"
  run_cmd "${VENV_DIR}/bin/python" -m pip install "${CORE_PKGS[@]}"
  run_cmd "${VENV_DIR}/bin/python" -m pip install --no-deps -e "${REPO_ROOT}"
fi

echo "[ml-training-kit] Zakończono (instalator: ${INSTALLER}, dry_run: ${DRY_RUN})."
echo "[ml-training-kit] Kolejny krok: ${VENV_DIR}/bin/mltk doctor"
