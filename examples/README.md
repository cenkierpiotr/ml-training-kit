# Przykłady zapytań do `mltk select` (kopiuj i dostosuj)

Każdy plik to kompletne wejście dla `mltk select --request-json examples/request_<scenariusz>.json`.
Brakujące pola uzupełni agent podczas rozmowy; wymagane pola wymienia `mltk select` w odpowiedzi.

## Mapa scenariuszy

- `request_sft_qlora_8gb.json` - standardowy fine-tuning instrukcyjny na GPU 8-12 GB.
- `request_sft_qlora_24gb.json` - większa karta (16-24 GB), LoRA w bf16.
- `request_preferences_dpo.json` - pary preferencji (DPO/ORPO).
- `request_preferences_small_vram.json` - pary preferencji przy < 8 GB VRAM (SFT na chosen).
- `request_text_classification.json` - klasyfikacja tekstu etykietami klas (enkoder + PEFT, nie SFT LLM).
- `request_cpu_tiny_edu.json` - edukacyjny LoRA na CPU (ścieżka e2e po sprawdzeniu promptingu).
- `request_dont_train_small.json` - za mało przykładów (mniej niż 100): prompting/RAG zamiast treningu.
- `request_mac_mps.json` - Apple Silicon (MPS): LoRA pełna precyzja, bez QLoRA 4-bit.
- `request_vision_classification.json` - klasyfikacja obrazów (timm, transfer learning).
- `request_tabular.json` - dane tabelaryczne (GBDT na CPU).
- `request_dont_train_budget.json` - płatne GPU bez zgody i limitu kosztu: decyzja insufficient_resources.

## Jak użyć

```bash
mltk select --request-json examples/request_sft_qlora_8gb.json
mltk plan --profile zbalansowany --model-params-b 3 --method qlora --dataset-rows 2000 --avg-tokens 512 --time-budget-hours 4
```

`mltk plan` wymaga podania sprzętu ręcznie (--ram-gb, --vram-gb), gdy działa na maszynie bez GPU;
na docelowym sprzęcie agent przekaże wynik `mltk doctor` do planera.
