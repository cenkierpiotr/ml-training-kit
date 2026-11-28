#!/usr/bin/env bash
# Kontroler treningu w tle dla ml-training-kit (nohup + flock + PID + log + kod pauzy 75).
# Niezależny od sesji Claude Code. Przy resume nigdy nie usuwa ani nie nadpisuje checkpointów.

set -euo pipefail

PYTHON_BIN="${MLTK_PYTHON:-python3}"

usage() {
  cat <<'EOF'
Użycie:
  scripts/train_ctl.sh start  --run-dir KATALOG [-- ...argumenty dla mltk.trainer]
  scripts/train_ctl.sh resume --run-dir KATALOG [-- ...argumenty dla mltk.trainer]
  scripts/train_ctl.sh status --run-dir KATALOG
  scripts/train_ctl.sh stop   --run-dir KATALOG
  scripts/train_ctl.sh help

Kody wyjścia procesu treningowego:
  0  - trening zakończony (tworzy plik DONE)
  75 - bezpieczna pauza (zapisany atomowy checkpoint, gotowy do resume)
  2  - błąd ścisłego wznawiania (brak/uszkodzony checkpoint lub niezgodny fingerprint)
  1  - inny błąd treningu
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

ACTION="$1"
shift

if [[ "$ACTION" == "help" || "$ACTION" == "-h" || "$ACTION" == "--help" ]]; then
  usage
  exit 0
fi

RUN_DIR=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir)
      RUN_DIR="${2:-}"
      if [[ -z "$RUN_DIR" ]]; then
        echo "[BŁĄD] Wymagana ścieżka po --run-dir." >&2
        exit 2
      fi
      shift 2
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$RUN_DIR" ]]; then
  echo "[BŁĄD] Podaj --run-dir KATALOG." >&2
  exit 2
fi

PID_FILE="${RUN_DIR}/train.pid"
LOCK_FILE="${RUN_DIR}/train.lock"
LOG_FILE="${RUN_DIR}/train.log"
EXIT_FILE="${RUN_DIR}/last_exit_code"
DONE_FILE="${RUN_DIR}/DONE"
LATEST_FILE="${RUN_DIR}/latest.json"

is_running() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

launch_training() {
  local mode="$1"
  mkdir -p "$RUN_DIR"

  if [[ -f "$DONE_FILE" ]]; then
    echo "[ml-training-kit] Bieg w ${RUN_DIR} jest już zakończony (istnieje plik DONE)."
    exit 0
  fi

  if [[ "$mode" == "resume" && ! -f "$LATEST_FILE" ]]; then
    echo "[BŁĄD] Brak pliku ${LATEST_FILE}. Wznowienie zablokowane (nigdy nie zaczynamy od zera)." >&2
    exit 2
  fi

  if is_running; then
    echo "[ml-training-kit] Trening już działa (PID $(cat "$PID_FILE"))."
    exit 0
  fi

  local resume_flag=()
  if [[ "$mode" == "resume" ]]; then
    resume_flag=(--resume)
  fi

  local cmd=("$PYTHON_BIN" -m mltk.trainer --run-dir "$RUN_DIR" "${resume_flag[@]}" "${EXTRA_ARGS[@]}")

  nohup bash -c '
    set -u
    lock_file="$1"
    exit_file="$2"
    shift 2
    exec 9>"$lock_file"
    if ! flock -n 9; then
      echo "[BŁĄD] Nie udało się uzyskać blokady flock na $lock_file." >&2
      exit 1
    fi
    "$@" &
    child_pid=$!
    forward_signal() {
      kill -TERM "$child_pid" 2>/dev/null || true
    }
    trap forward_signal TERM INT
    rc=0
    while true; do
      wait "$child_pid"
      rc=$?
      if ! kill -0 "$child_pid" 2>/dev/null; then
        break
      fi
    done
    printf "%s\n" "$rc" > "$exit_file"
    exit "$rc"
  ' _ "$LOCK_FILE" "$EXIT_FILE" "${cmd[@]}" >>"$LOG_FILE" 2>&1 < /dev/null &

  local bg_pid=$!
  printf "%s\n" "$bg_pid" > "$PID_FILE"
  echo "[ml-training-kit] Uruchomiono (${mode}) PID=${bg_pid} | log: ${LOG_FILE}"
}

case "$ACTION" in
  start)
    launch_training "start"
    ;;
  resume)
    launch_training "resume"
    ;;
  status)
    if is_running; then
      echo "STATUS=RUNNING PID=$(cat "$PID_FILE") LOG=${LOG_FILE}"
    elif [[ -f "$DONE_FILE" ]]; then
      echo "STATUS=DONE RUN_DIR=${RUN_DIR}"
    elif [[ -f "$EXIT_FILE" ]]; then
      last_rc="$(cat "$EXIT_FILE" 2>/dev/null || echo unknown)"
      if [[ "$last_rc" == "75" ]]; then
        echo "STATUS=PAUSED EXIT_CODE=75 CHECKPOINT=${LATEST_FILE}"
      else
        echo "STATUS=STOPPED EXIT_CODE=${last_rc} LOG=${LOG_FILE}"
      fi
    else
      echo "STATUS=NOT_STARTED RUN_DIR=${RUN_DIR}"
    fi
    ;;
  stop)
    if ! is_running; then
      echo "[ml-training-kit] Brak aktywnego procesu treningu dla ${RUN_DIR}."
      exit 0
    fi
    pid="$(cat "$PID_FILE")"
    echo "[ml-training-kit] Wysyłam SIGTERM do PID=${pid} (oczekiwany zapis checkpointu i kod 75)..."
    kill -TERM "$pid"
    for _ in $(seq 1 60); do
      if ! kill -0 "$pid" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "[UWAGA] Proces PID=${pid} nadal zapisuje stan; sprawdź log: ${LOG_FILE}" >&2
      exit 1
    fi
    last_rc="$(cat "$EXIT_FILE" 2>/dev/null || echo unknown)"
    echo "[ml-training-kit] Zatrzymano PID=${pid} (kod wyjścia: ${last_rc})."
    ;;
  *)
    echo "[BŁĄD] Nieznana akcja: ${ACTION}" >&2
    usage >&2
    exit 2
    ;;
esac
