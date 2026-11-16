"""Télécharge les prix quotidiens des actions du S&P 500 dans data/raw/ (153 Mo).

Usage :
    python scripts/download_sp500.py

Source : jeu Hugging Face `jwigginton/timeseries-daily-sp500` (503 actions, 1980–2024, prix
ajustés). Ce sont les constituants actuels de l'indice : biais du survivant. Le fichier brut
n'est jamais modifié ni versionné.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/jwigginton/timeseries-daily-sp500/resolve/main/"
    "data/train-00000-of-00001.parquet"
)
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "sp500_daily.parquet"


def main() -> None:
    if TARGET.exists():
        print(f"Déjà présent : {TARGET}")
        return
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, TARGET)
    print(f"Téléchargé : {TARGET} ({TARGET.stat().st_size / 1e6:.0f} Mo)")


if __name__ == "__main__":
    main()
