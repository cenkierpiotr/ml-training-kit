from __future__ import annotations

import csv
import json
from pathlib import Path

from mltk.dataset_eval import DatasetGateReport, evaluate_dataset


def _write_jsonl(path: Path, rows: list[dict | str]) -> Path:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            if isinstance(row, str):
                handle.write(row + "\n")
            else:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def test_clean_dataset_passes_gate(tmp_path: Path) -> None:
    train = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"text": "Klient pyta o termin dostawy zamówienia numer sto jeden.", "label": "dostawa"},
            {"text": "Prośba o korektę faktury VAT za usługi informatyczne.", "label": "faktura"},
            {"text": "Zgłoszenie usterki ekranu w laptopie po aktualizacji systemu.", "label": "serwis"},
            {"text": "Pytanie o warunki zwrotu towaru zakupionego przez internet.", "label": "zwrot"},
        ],
    )
    val = _write_jsonl(
        tmp_path / "val.jsonl",
        [
            {"text": "Kiedy kurier dostarczy przesyłkę z magazynu centralnego?", "label": "dostawa"},
            {"text": "Potrzebny duplikat dokumentu sprzedaży za poprzedni miesiąc.", "label": "faktura"},
        ],
    )
    test = _write_jsonl(
        tmp_path / "test.jsonl",
        [
            {"text": "Urządzenie nie uruchamia się po ładowaniu baterii w nocy.", "label": "serwis"},
            {"text": "Chcę odstąpić od umowy zawartej na odległość w tym tygodniu.", "label": "zwrot"},
        ],
    )

    report = evaluate_dataset(
        splits={"train": train, "val": val, "test": test},
        required_fields=["text", "label"],
        text_field="text",
        label_field="label",
    )

    assert isinstance(report, DatasetGateReport)
    assert report.gate == "gotowy"
    assert report.counts == {"train": 4, "val": 2, "test": 2}
    assert report.schema_errors == []
    assert report.split_leaks == []
    assert report.pii_findings == []
    assert report.blockers == []
    assert report.length_stats["train"]["min"] > 0
    assert report.class_distribution["train"]["dostawa"] == 1


def test_schema_errors_bad_json_and_missing_required_field_block(tmp_path: Path) -> None:
    train = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"text": "Poprawny rekord numer jeden do klasyfikacji zgłoszeń.", "label": "ok"},
            "{to nie jest poprawny json",
            {"label": "ok"},
        ],
    )
    val = _write_jsonl(
        tmp_path / "val.jsonl",
        [{"text": "Osobny rekord walidacyjny bez błędów schematu.", "label": "ok"}],
    )

    report = evaluate_dataset(
        splits={"train": train, "val": val},
        required_fields=["text", "label"],
        text_field="text",
        label_field="label",
    )

    assert report.gate == "nie trenować"
    assert len(report.schema_errors) == 2
    assert report.blockers


def test_exact_duplicate_and_near_duplicate_inside_train_warn(tmp_path: Path) -> None:
    train = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"text": "Klient zgłasza opóźnienie przesyłki kurierskiej do oddziału w Gdańsku dzisiaj.", "label": "dostawa"},
            {"text": "Klient zgłasza opóźnienie przesyłki kurierskiej do oddziału w Gdańsku dzisiaj.", "label": "dostawa"},
            {"text": "Klient zgłasza opóźnienie przesyłki kurierskiej do oddziału w Gdańsku!", "label": "dostawa"},
            {"text": "Prośba o wystawienie nowej faktury korygującej na inne dane firmy.", "label": "faktura"},
            {"text": "Reklamacja uszkodzonego opakowania dostarczonego przez firmę spedycyjną.", "label": "dostawa"},
            {"text": "Pytanie o rabat ilościowy przy zamówieniu pięćdziesięciu licencji rocznych.", "label": "faktura"},
        ],
    )
    val = _write_jsonl(
        tmp_path / "val.jsonl",
        [
            {"text": "Weryfikacja statusu płatności przelewem ekspresowym w systemie księgowym.", "label": "faktura"},
            {"text": "Zmiana adresu doręczenia paczki przed przyjazdem kuriera rano.", "label": "dostawa"},
        ],
    )

    report = evaluate_dataset(
        splits={"train": train, "val": val},
        required_fields=["text", "label"],
        text_field="text",
        label_field="label",
        near_dup_threshold=0.85,
    )

    assert report.gate == "z zastrzeżeniami"
    assert report.exact_duplicates["train"] >= 1
    assert len(report.near_duplicates) >= 1
    assert report.warnings


def test_split_leakage_exact_and_normalized_triggers_critical_blocker(tmp_path: Path) -> None:
    train = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"text": "Wniosek o przedłużenie gwarancji na sprzęt biurowy.", "label": "serwis"},
            {"text": "Zapytanie o ofertę szkolenia z analizy danych w firmie.", "label": "oferta"},
        ],
    )
    test = _write_jsonl(
        tmp_path / "test.jsonl",
        [
            {"text": "   WNIOSEK   o przedłużenie gwarancji   na sprzęt biurowy.  ", "label": "serwis"},
        ],
    )

    report = evaluate_dataset(
        splits={"train": train, "test": test},
        required_fields=["text", "label"],
        text_field="text",
        label_field="label",
    )

    assert report.gate == "nie trenować"
    assert len(report.split_leaks) >= 1
    assert any(leak["match_type"] in {"exact", "normalized"} for leak in report.split_leaks)
    assert any("wyciek" in b.lower() for b in report.blockers)


def test_pii_email_phone_pesel_and_api_key_are_flagged_without_raw_leak(tmp_path: Path) -> None:
    secret_key = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWx"
    email = "jan.kowalski@example.com"
    pesel = "90010112349"
    phone = "+48 601 234 567"

    train = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"text": f"Kontakt do klienta: {email}, tel. {phone}."},
            {"text": f"Numer identyfikacyjny PESEL {pesel} w formularzu."},
            {"text": f"Token dostępowy do repozytorium: {secret_key}."},
        ],
    )
    val = _write_jsonl(
        tmp_path / "val.jsonl",
        [{"text": "Zwykłe zdanie bez danych wrażliwych ani kluczy."}],
    )

    report = evaluate_dataset(
        splits={"train": train, "val": val},
        required_fields=["text"],
        text_field="text",
    )

    assert report.gate == "nie trenować"
    found_types = {item["pii_type"] for item in report.pii_findings}
    assert {"email", "phone_pl", "pesel", "api_key"}.issubset(found_types)

    serialized = json.dumps(report.model_dump(), ensure_ascii=False)
    assert email not in serialized
    assert pesel not in serialized
    assert secret_key not in serialized
    assert "601 234 567" not in serialized


def test_severe_class_imbalance_triggers_warning_and_csv_supported(tmp_path: Path) -> None:
    train_csv = tmp_path / "train.csv"
    with train_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label"])
        writer.writeheader()
        for idx in range(10):
            writer.writerow({"text": f"Unikalny komunikat klasy dominującej numer {idx} w systemie.", "label": "czesta"})
        writer.writerow({"text": "Pojedyncze zdarzenie klasy rzadkiej wymagające uwagi zespołu.", "label": "rzadka"})

    val_csv = tmp_path / "val.csv"
    with val_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerow({"text": "Walidacyjny komunikat dla weryfikacji klasy częstej.", "label": "czesta"})
        writer.writerow({"text": "Walidacyjny komunikat dla weryfikacji klasy rzadkiej.", "label": "rzadka"})

    report = evaluate_dataset(
        splits={"train": train_csv, "val": val_csv},
        required_fields=["text", "label"],
        text_field="text",
        label_field="label",
    )

    assert report.gate == "z zastrzeżeniami"
    assert report.counts == {"train": 11, "val": 2}
    assert any("niezbalans" in w.lower() for w in report.warnings)
    assert "\u2014" not in json.dumps(report.model_dump(), ensure_ascii=False)


def test_near_duplicate_split_leak_also_blocks_training(tmp_path: Path) -> None:
    train = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"text": "Proszę o wystawienie faktury korygującej za usługę wdrożenia systemu CRM w maju."},
            {"text": "Zgłoszenie problemu z logowaniem do panelu klienta po zmianie hasła."},
        ],
    )
    val = _write_jsonl(
        tmp_path / "val.jsonl",
        [
            {"text": "Proszę o wystawienie faktury korygującej za usługę wdrożenia systemu CRM w maju!"},
        ],
    )

    report = evaluate_dataset(
        splits={"train": train, "val": val},
        required_fields=["text"],
        text_field="text",
        near_dup_threshold=0.85,
    )

    assert report.gate == "nie trenować"
    assert any(leak["match_type"] == "near_duplicate" for leak in report.split_leaks)
    assert report.blockers

