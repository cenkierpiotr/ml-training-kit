"""Ocena jakości datasetu i twarda bramka przed treningiem dla ml-training-kit."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from mltk.contracts import DatasetGateArtifact, sha256_paths

GateStatus = Literal["gotowy", "z zastrzeżeniami", "nie trenować"]

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_PESEL_RE = re.compile(r"(?<!\d)(\d{11})(?!\d)")
_PESEL_CTX_RE = re.compile(r"pesel", re.IGNORECASE)
_PHONE_PL_RE = re.compile(
    r"(?<!\d)(?:\+48[\s-]?|0048[\s-]?)?(?:[4-8]\d{2}[\s-]?\d{3}[\s-]?\d{3}|[1-9]\d[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2})(?!\d)"
)
_API_KEY_RE = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,})\b"
)
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

_PESEL_WEIGHTS = (1, 3, 7, 9, 1, 3, 7, 9, 1, 3)


class DatasetGateReport(BaseModel):
    """Raport oceny datasetu i decyzja bramki jakościowej."""

    gate: GateStatus
    counts: dict[str, int] = Field(default_factory=dict)
    schema_errors: list[dict[str, Any]] = Field(default_factory=list)
    missing_values: dict[str, dict[str, int]] = Field(default_factory=dict)
    exact_duplicates: dict[str, int] = Field(default_factory=dict)
    near_duplicates: list[dict[str, Any]] = Field(default_factory=list)
    split_leaks: list[dict[str, Any]] = Field(default_factory=list)
    class_distribution: dict[str, dict[str, int]] = Field(default_factory=dict)
    length_stats: dict[str, dict[str, float]] = Field(default_factory=dict)
    pii_findings: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip().casefold())


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tokenize_counts(text: str) -> Counter[str]:
    return Counter(_TOKEN_RE.findall(text.casefold()))


def _multiset_jaccard(c1: Counter[str], c2: Counter[str]) -> float:
    if not c1 or not c2:
        return 0.0
    inter = sum((c1 & c2).values())
    union = sum((c1 | c2).values())
    if union == 0:
        return 0.0
    return inter / union


def _is_valid_pesel(digits: str) -> bool:
    if len(digits) != 11 or not digits.isdigit():
        return False
    month_raw = int(digits[2:4])
    day = int(digits[4:6])
    month = month_raw % 20
    if month < 1 or month > 12 or day < 1 or day > 31:
        return False
    checksum = sum(int(digits[i]) * _PESEL_WEIGHTS[i] for i in range(10))
    control = (10 - (checksum % 10)) % 10
    return control == int(digits[10])


def _scan_pii_in_text(text: str) -> dict[str, int]:
    """Zwraca liczbę wykryć poszczególnych typów PII bez przechowywania surowych wartości."""
    counts: dict[str, int] = {}

    emails = _EMAIL_RE.findall(text)
    if emails:
        counts["email"] = len(emails)

    api_keys = _API_KEY_RE.findall(text)
    if api_keys:
        counts["api_key"] = len(api_keys)

    pesel_spans: list[tuple[int, int]] = []
    for match in _PESEL_RE.finditer(text):
        digits = match.group(1)
        start = max(0, match.start() - 20)
        end = min(len(text), match.end() + 20)
        nearby = text[start:end]
        if _is_valid_pesel(digits) or _PESEL_CTX_RE.search(nearby):
            pesel_spans.append(match.span())
    if pesel_spans:
        counts["pesel"] = len(pesel_spans)

    phone_count = 0
    for match in _PHONE_PL_RE.finditer(text):
        m_start, m_end = match.span()
        overlaps_pesel = any(not (m_end <= p_start or m_start >= p_end) for p_start, p_end in pesel_spans)
        if not overlaps_pesel:
            phone_count += 1
    if phone_count:
        counts["phone_pl"] = phone_count

    return counts


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 2)


def _compute_length_stats(lengths: list[int]) -> dict[str, float]:
    if not lengths:
        return {"min": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    ordered = sorted(lengths)
    return {
        "min": float(ordered[0]),
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "max": float(ordered[-1]),
        "mean": round(sum(ordered) / len(ordered), 2),
    }


def _load_split_records(
    split_name: str,
    path: Path,
    schema_errors: list[dict[str, Any]],
) -> list[tuple[int, dict[str, Any]]]:
    records: list[tuple[int, dict[str, Any]]] = []
    if not path.exists():
        schema_errors.append(
            {
                "split": split_name,
                "line": 0,
                "error": f"Plik podziału '{split_name}' nie istnieje: {path.name}",
            }
        )
        return records

    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None:
                    schema_errors.append(
                        {"split": split_name, "line": 1, "error": "Plik CSV nie zawiera nagłówka."}
                    )
                    return records
                for line_no, row in enumerate(reader, start=2):
                    if None in row:
                        schema_errors.append(
                            {
                                "split": split_name,
                                "line": line_no,
                                "error": "Wiersz CSV zawiera nadmiarowe kolumny względem nagłówka.",
                            }
                        )
                    cleaned = {k: v for k, v in row.items() if k is not None}
                    records.append((line_no, cleaned))
        except Exception as exc:
            schema_errors.append(
                {"split": split_name, "line": 0, "error": f"Błąd odczytu pliku CSV: {exc}"}
            )
        return records

    if suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            schema_errors.append(
                {"split": split_name, "line": 1, "error": f"Błąd parsowania JSON: {exc}"}
            )
            return records
        if not isinstance(payload, list):
            schema_errors.append(
                {"split": split_name, "line": 1, "error": "Plik JSON musi zawierać listę obiektów."}
            )
            return records
        for idx, item in enumerate(payload, start=1):
            if not isinstance(item, dict):
                schema_errors.append(
                    {"split": split_name, "line": idx, "error": "Element listy JSON nie jest obiektem."}
                )
                continue
            records.append((idx, item))
        return records

    # Domyślnie strumieniowy JSONL (.jsonl, .ndjson)
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    schema_errors.append(
                        {
                            "split": split_name,
                            "line": line_no,
                            "error": f"Niepoprawny JSON w linii {line_no}: {exc.msg}",
                        }
                    )
                    continue
                if not isinstance(obj, dict):
                    schema_errors.append(
                        {
                            "split": split_name,
                            "line": line_no,
                            "error": f"Rekord w linii {line_no} nie jest obiektem JSON.",
                        }
                    )
                    continue
                records.append((line_no, obj))
    except Exception as exc:
        schema_errors.append(
            {"split": split_name, "line": 0, "error": f"Błąd odczytu pliku JSONL: {exc}"}
        )
    return records


def evaluate_dataset(
    splits: dict[str, Path | str],
    required_fields: list[str],
    text_field: str = "text",
    label_field: str | None = None,
    near_dup_threshold: float = 0.85,
    group_field: str | None = None,
    time_field: str | None = None,
) -> DatasetGateReport:
    """Ocenia podziały datasetu i zwraca raport wraz z twardą decyzją bramki."""
    counts: dict[str, int] = {}
    schema_errors: list[dict[str, Any]] = []
    missing_values: dict[str, dict[str, int]] = {}
    exact_duplicates: dict[str, int] = {}
    near_duplicates: list[dict[str, Any]] = []
    split_leaks: list[dict[str, Any]] = []
    class_distribution: dict[str, dict[str, int]] = {}
    length_stats: dict[str, dict[str, float]] = {}
    pii_findings: list[dict[str, Any]] = []
    warnings: list[str] = []
    blockers: list[str] = []

    if not splits:
        blockers.append("Nie przekazano żadnego podziału datasetu do oceny.")
        return DatasetGateReport(gate="nie trenować", blockers=blockers)

    # Przechowywane metadane rekordów do wykrywania duplikatów i wycieków bez raw tekstu w raporcie
    entries: list[dict[str, Any]] = []
    raw_hash_index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    norm_hash_index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    group_index: dict[str, list[tuple[str, int]]] = defaultdict(list)
    time_values: dict[str, list[str]] = defaultdict(list)

    for split_name, raw_path in splits.items():
        path = Path(raw_path)
        records = _load_split_records(split_name, path, schema_errors)
        counts[split_name] = len(records)
        missing_values[split_name] = {field: 0 for field in required_fields}
        exact_duplicates[split_name] = 0
        lengths: list[int] = []
        labels: Counter[str] = Counter()
        seen_norm_in_split: set[str] = set()

        if len(records) == 0:
            blockers.append(f"Podział '{split_name}' nie zawiera żadnych poprawnych rekordów.")

        for line_no, record in records:
            for field in required_fields:
                if field not in record:
                    schema_errors.append(
                        {
                            "split": split_name,
                            "line": line_no,
                            "error": f"Brak wymaganego pola '{field}' w linii {line_no}.",
                        }
                    )
                    missing_values[split_name][field] += 1
                else:
                    val = record[field]
                    if val is None or (isinstance(val, str) and not val.strip()):
                        missing_values[split_name][field] += 1

            # Skanowanie PII po wszystkich polach tekstowych
            for field_name, field_val in record.items():
                if isinstance(field_val, str) and field_val.strip():
                    detected = _scan_pii_in_text(field_val)
                    for pii_type, pii_count in detected.items():
                        pii_findings.append(
                            {
                                "split": split_name,
                                "line": line_no,
                                "field": field_name,
                                "pii_type": pii_type,
                                "count": pii_count,
                            }
                        )

            # Etykiety
            if label_field is not None and label_field in record:
                raw_label = record[label_field]
                if raw_label is not None and str(raw_label).strip():
                    labels[str(raw_label).strip()] += 1

            # Grupowanie i znacznik czasu (kontrola wyciekow encji i chronologii)
            if group_field is not None and group_field in record:
                raw_group = record[group_field]
                if raw_group is not None and str(raw_group).strip():
                    group_index[str(raw_group).strip()].append((split_name, line_no))

            if time_field is not None and time_field in record:
                raw_time = record[time_field]
                if raw_time is not None and str(raw_time).strip():
                    time_values[split_name].append(str(raw_time).strip())

            # Analiza pola tekstowego
            raw_text = record.get(text_field)
            if isinstance(raw_text, str) and raw_text.strip():
                lengths.append(len(raw_text))
                norm_text = _normalize_text(raw_text)
                raw_hash = _hash_text(raw_text)
                norm_hash = _hash_text(norm_text)

                if norm_hash in seen_norm_in_split:
                    exact_duplicates[split_name] += 1
                else:
                    seen_norm_in_split.add(norm_hash)

                tokens = _tokenize_counts(norm_text)
                entry = {
                    "split": split_name,
                    "line": line_no,
                    "raw_hash": raw_hash,
                    "norm_hash": norm_hash,
                    "tokens": tokens,
                    "token_total": sum(tokens.values()),
                }
                entries.append(entry)
                raw_hash_index[raw_hash].append(entry)
                norm_hash_index[norm_hash].append(entry)

        length_stats[split_name] = _compute_length_stats(lengths)
        if label_field is not None:
            class_distribution[split_name] = dict(labels)

    # 1. Wycieki między podziałami (dokładne i po normalizacji spacji/wielkości liter)
    reported_leak_pairs: set[tuple[str, int, str, int]] = set()
    for norm_hash, group in norm_hash_index.items():
        splits_in_group = {e["split"] for e in group}
        if len(splits_in_group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if a["split"] == b["split"]:
                    continue
                pair_key = (a["split"], a["line"], b["split"], b["line"])
                if pair_key in reported_leak_pairs:
                    continue
                reported_leak_pairs.add(pair_key)
                match_type = "exact" if a["raw_hash"] == b["raw_hash"] else "normalized"
                split_leaks.append(
                    {
                        "split_a": a["split"],
                        "index_a": a["line"],
                        "split_b": b["split"],
                        "index_b": b["line"],
                        "match_type": match_type,
                        "similarity": 1.0,
                        "hash_prefix": norm_hash[:12],
                    }
                )

    # 2. Bliskie duplikaty (token multiset Jaccard) wewnątrz i pomiędzy podziałami
    # Grupujemy po unikalnym (split, norm_hash), aby nie powielać dokładnych duplikatów
    unique_entries: list[dict[str, Any]] = []
    seen_split_norm: set[tuple[str, str]] = set()
    for entry in entries:
        key = (entry["split"], entry["norm_hash"])
        if key not in seen_split_norm and entry["token_total"] > 0:
            seen_split_norm.add(key)
            unique_entries.append(entry)

    # Indeks odwrócony po tokenach przyspiesza porównania bez eksplozji O(N^2)
    token_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, entry in enumerate(unique_entries):
        for tok in entry["tokens"]:
            token_to_indices[tok].append(idx)

    max_entries_for_near_dup = 5000
    if len(unique_entries) > max_entries_for_near_dup:
        warnings.append(
            f"Zbiór zawiera {len(unique_entries)} unikalnych tekstów; kontrola bliskich duplikatów objęła pierwsze {max_entries_for_near_dup} rekordów."
        )
        candidate_limit = max_entries_for_near_dup
    else:
        candidate_limit = len(unique_entries)

    checked_pairs: set[tuple[int, int]] = set()
    for i in range(candidate_limit):
        a = unique_entries[i]
        candidate_js: set[int] = set()
        for tok in a["tokens"]:
            posting = token_to_indices[tok]
            if len(posting) > 200:
                continue
            for j in posting:
                if i < j < candidate_limit:
                    candidate_js.add(j)

        for j in sorted(candidate_js):
            if (i, j) in checked_pairs:
                continue
            checked_pairs.add((i, j))
            b = unique_entries[j]
            if a["norm_hash"] == b["norm_hash"]:
                continue

            min_len = min(a["token_total"], b["token_total"])
            max_len = max(a["token_total"], b["token_total"])
            if max_len == 0 or (min_len / max_len) < near_dup_threshold:
                continue

            sim = _multiset_jaccard(a["tokens"], b["tokens"])
            if sim >= near_dup_threshold:
                sim_rounded = round(sim, 4)
                if a["split"] != b["split"]:
                    pair_key = (a["split"], a["line"], b["split"], b["line"])
                    if pair_key not in reported_leak_pairs:
                        reported_leak_pairs.add(pair_key)
                        split_leaks.append(
                            {
                                "split_a": a["split"],
                                "index_a": a["line"],
                                "split_b": b["split"],
                                "index_b": b["line"],
                                "match_type": "near_duplicate",
                                "similarity": sim_rounded,
                                "hash_prefix": a["norm_hash"][:12],
                            }
                        )
                else:
                    near_duplicates.append(
                        {
                            "split_a": a["split"],
                            "index_a": a["line"],
                            "split_b": b["split"],
                            "index_b": b["line"],
                            "similarity": sim_rounded,
                        }
                    )

    # 2b. Wycieki grupowe po ID encji oraz wycieki czasowe
    if group_field is not None:
        for grp_val, occurrences in group_index.items():
            splits_seen = {sp for sp, _ in occurrences}
            if len(splits_seen) < 2:
                continue
            first_split, first_line = occurrences[0]
            for sp, ln in occurrences[1:]:
                if sp != first_split:
                    split_leaks.append(
                        {
                            "split_a": first_split,
                            "index_a": first_line,
                            "split_b": sp,
                            "index_b": ln,
                            "match_type": "group_leak",
                            "similarity": 1.0,
                            "group_key": grp_val,
                        }
                    )
                    break

    if time_field is not None and time_values.get("train"):
        def _parse_time_vals(vals: list[str]) -> tuple[bool, list[Any]]:
            try:
                return True, [float(v) for v in vals]
            except ValueError:
                return False, list(vals)

        train_num, train_parsed = _parse_time_vals(time_values["train"])
        train_max = max(train_parsed)
        for other_split in ("val", "test"):
            other_vals = time_values.get(other_split)
            if not other_vals:
                continue
            other_num, other_parsed = _parse_time_vals(other_vals)
            if train_num != other_num:
                train_max_cmp: Any = max(time_values["train"])
                other_min_cmp: Any = min(other_vals)
            else:
                train_max_cmp = train_max
                other_min_cmp = min(other_parsed)
            if train_max_cmp > other_min_cmp:
                blockers.append(
                    f"Wykryto wyciek czasowy (time_leak) w polu '{time_field}': "
                    f"max(train)={train_max_cmp} > min({other_split})={other_min_cmp}."
                )

    # 3. Reguły blokerów i ostrzeżeń
    if schema_errors:
        blockers.append(
            f"Wykryto błędy schematu lub formatu pliku ({len(schema_errors)}). Napraw dane przed treningiem."
        )

    if split_leaks:
        blockers.append(
            f"Wykryto krytyczny wyciek danych między podziałami ({len(split_leaks)} par). Usuń wspólne i bliskie rekordy z val/test."
        )

    if pii_findings:
        pii_types_sorted = sorted({item["pii_type"] for item in pii_findings})
        blockers.append(
            f"Wykryto potencjalne dane wrażliwe lub sekrety ({', '.join(pii_types_sorted)}; liczba wykryć: {len(pii_findings)}). Usuń je przed treningiem i nie wysyłaj do chmury."
        )

    for split_name, field_counts in missing_values.items():
        split_total = max(1, counts.get(split_name, 0))
        for field, miss_cnt in field_counts.items():
            if miss_cnt > 0:
                ratio = miss_cnt / split_total
                msg = f"Podział '{split_name}': brakujące lub puste wartości w polu '{field}' ({miss_cnt}/{split_total})."
                if ratio >= 0.25:
                    blockers.append(msg)
                else:
                    warnings.append(msg)

    for split_name, dup_cnt in exact_duplicates.items():
        if dup_cnt > 0:
            split_total = max(1, counts.get(split_name, 0))
            ratio = dup_cnt / split_total
            msg = f"Podział '{split_name}': wykryto dokładne duplikaty ({dup_cnt}/{split_total})."
            if ratio >= 0.5:
                blockers.append(msg + " Zbyt wysoki udział duplikatów (>= 50%).")
            else:
                warnings.append(msg + " Zalecana deduplikacja przed treningiem.")

    if near_duplicates:
        warnings.append(
            f"Wykryto bliskie duplikaty wewnątrz podziałów ({len(near_duplicates)} par przy progu Jaccard >= {near_dup_threshold:.2f})."
        )

    # Rozkład klas i niezbalansowanie
    if label_field is not None:
        for split_name, dist in class_distribution.items():
            if len(dist) == 1 and counts.get(split_name, 0) > 1:
                warnings.append(
                    f"Podział '{split_name}': wszystkie rekordy mają jedną etykietę w polu '{label_field}'."
                )
            elif len(dist) >= 2:
                max_c = max(dist.values())
                min_c = min(dist.values())
                if min_c > 0 and (max_c / min_c) >= 5.0:
                    warnings.append(
                        f"Podział '{split_name}': silne niezbalansowanie klas w polu '{label_field}' (proporcja {max_c}:{min_c})."
                    )

        train_labels = set(class_distribution.get("train", {}).keys())
        if train_labels:
            for split_name, dist in class_distribution.items():
                if split_name == "train":
                    continue
                unseen = set(dist.keys()) - train_labels
                if unseen:
                    warnings.append(
                        f"Podział '{split_name}' zawiera etykiety nieobecne w train: {', '.join(sorted(unseen))}."
                    )

    if blockers:
        gate: GateStatus = "nie trenować"
    elif warnings:
        gate = "z zastrzeżeniami"
    else:
        gate = "gotowy"

    return DatasetGateReport(
        gate=gate,
        counts=counts,
        schema_errors=schema_errors,
        missing_values=missing_values,
        exact_duplicates=exact_duplicates,
        near_duplicates=near_duplicates,
        split_leaks=split_leaks,
        class_distribution=class_distribution,
        length_stats=length_stats,
        pii_findings=pii_findings,
        warnings=warnings,
        blockers=blockers,
    )


def build_gate_artifact(
    report: DatasetGateReport,
    splits: dict[str, Path | str],
    modality: str = "text",
    split_policy: str = "random",
) -> DatasetGateArtifact:
    """Konwertuje raport bramki danych do znormalizowanego kontraktu DatasetGateArtifact."""
    status_map: dict[GateStatus, Literal["PASS", "WARN", "FAIL"]] = {
        "gotowy": "PASS",
        "z zastrzeżeniami": "WARN",
        "nie trenować": "FAIL",
    }
    return DatasetGateArtifact(
        modality=modality,
        status=status_map[report.gate],
        sha256_fingerprint=sha256_paths(splits),
        split_policy=split_policy,
        counts=dict(report.counts),
        leakage_count=len(report.split_leaks),
        pii_count=len(report.pii_findings),
        blockers=list(report.blockers),
        warnings=list(report.warnings),
    )
