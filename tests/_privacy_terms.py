"""Lokalna lista prywatnych terminow do testow prywatnosci.

Publiczne repo nie moze zawierac nazw prywatnych projektow ani klientow,
wiec sama lista lezy poza gitem: plik wskazany przez FT_PRIVATE_TERMS_FILE
albo .ai/private-terms.txt (jeden termin na linie, # = komentarz).
Bez pliku testy sprawdzaja tylko terminy ogolne.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def private_terms() -> list[str]:
    path = Path(os.environ.get("FT_PRIVATE_TERMS_FILE", REPO_ROOT / ".ai" / "private-terms.txt"))
    if not path.is_file():
        return []
    terms = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip().lower()
        if line and not line.startswith("#"):
            terms.append(line)
    return terms
