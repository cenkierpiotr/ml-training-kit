# Konfiguracja MCP i zasady bezpieczeństwa

`ml-training-kit` korzysta wyłącznie z gotowych serwerów MCP (bez własnego serwera treningowego). Domyślna konfiguracja w `.mcp.json` jest bezpieczna lokalnie i nie zawiera żadnych sekretów.

## Zweryfikowane serwery MCP

### 1. Hugging Face MCP (domyślnie w `.mcp.json`)

Służy do przeglądania kart modeli, licencji i publicznych zbiorów danych bez ręcznego przeklikiwania stron.

```json
{
  "mcpServers": {
    "huggingface": {
      "type": "http",
      "url": "https://huggingface.co/mcp?login"
    }
  }
}
```

- Autoryzacja odbywa się przez OAuth w przeglądarce (`?login`) lub opcjonalnie przez `HF_TOKEN` w lokalnym pliku `.env` (dla modeli gated).
- Nie wysyłaj przez ten MCP żadnych prywatnych danych ani przykładów treningowych.

### 2. MLflow MCP (domyślnie w `.mcp.json`, lokalne śledzenie bez chmury)

Zalecane domyślne śledzenie eksperymentów, ponieważ działa w pełni lokalnie pod `http://127.0.0.1:5000`.

```json
{
  "mcpServers": {
    "mlflow": {
      "command": "uv",
      "args": [
        "run",
        "--with",
        "mlflow[mcp]>=3.5.1",
        "mlflow",
        "mcp",
        "run"
      ],
      "env": {
        "MLFLOW_TRACKING_URI": "${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
      }
    }
  }
}
```

- Wymagany pakiet: `mlflow[mcp]>=3.5.1` (uruchamiany komendą `mlflow mcp run` przez `uv`).
- Przed użyciem uruchom lokalny serwer śledzenia (np. `uv run --with mlflow mlflow server --host 127.0.0.1 --port 5000`).

### 3. Weights & Biases MCP (opcjonalny, chmurowy)

Jeśli wolisz W&B zamiast lokalnego MLflow, dodaj opcjonalny wpis do swojej lokalnej konfiguracji MCP:

```json
{
  "mcpServers": {
    "wandb": {
      "type": "http",
      "url": "https://mcp.withwandb.com/mcp"
    }
  }
}
```

- Wymaga konta W&B oraz klucza `WANDB_API_KEY` w lokalnym pliku `.env`.
- Domyślnie w `.env.example` ustawiono `WANDB_MODE=offline`, aby żaden bieg nie wysyłał logów do chmury przypadkiem.
- Status: integracja zdalna nieprzetestowana lokalnie (wymaga własnego konta).

### 4. RunPod MCP (opcjonalny, płatne GPU w chmurze)

Jeśli lokalny sprzęt nie wystarcza i chcesz zarządzać podami GPU przez MCP:

```json
{
  "mcpServers": {
    "runpod": {
      "type": "http",
      "url": "https://mcp.runpod.io/"
    }
  }
}
```

- Wymaga klucza `RUNPOD_API_KEY` w `.env`, a przed uruchomieniem jakiejkolwiek płatnej maszyny obowiązuje procedura zgody i limitu kosztu opisana w `docs/cost-and-cloud-gpu.md`.
- Status: integracja zdalna nieprzetestowana lokalnie (wymaga własnego konta i budżetu).

## Zasady sekretów i prywatności

1. **Zero sekretów w repozytorium**: kopiuj `.env.example` do `.env` (plik `.env` jest ignorowany przez `.gitignore`). Przed każdym commitem lub udostępnieniem uruchom `mltk secret-scan`.
2. **Telemetria i wysyłka wyłączone domyślnie**: `.env.example` ustawia `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`, `MLTK_AUTO_PUSH_TO_HUB=0` oraz `MLTK_CLOUD_BUDGET_LIMIT_USD=0`.
3. **Brak surowych danych wrażliwych w MCP i chmurze**: nie przekazuj danych osobowych, wrażliwych ani poufnych do zdalnych serwerów MCP ani w nazwach eksperymentów.
4. **Ograniczenia hooka prywatności i odpowiedzialności prawnej**:
   - Hook `hooks/privacy-guard.py` (blokujący oczywiste próby odczytu katalogu `private_data/`) jest wyłącznie **dodatkowym zabezpieczeniem** i **nie stanowi gwarancji prawnej ani bezpieczeństwa**.
   - Paczka `ml-training-kit` nie wykonuje anonimizacji, nie zastępuje audytu bezpieczeństwa oraz **nie rozstrzyga podstawy prawnej RODO ani regulacji branżowych**. Za legalność przetwarzania danych i zgodność regulacyjną odpowiada użytkownik.
