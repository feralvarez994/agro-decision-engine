import os
import sys
from datetime import date, timedelta
from pathlib import Path

import requests

BASE_URL = "https://www.longpaddock.qld.gov.au/cgi-bin/silo/DataDrillDataset.php"
RAW_DIR = Path("data/raw/silo")

# Puntos de grilla (lat, lon). Deben ser múltiplos de 0.05.
# Son ejemplos: los cambiamos por las regiones que elijas.
LOCATIONS = {
    "central_qld": (-23.40, 150.50),
    "riverina_nsw": (-35.10, 147.35),
}

START = "20000101"
FINISH = (date.today() - timedelta(days=1)).strftime("%Y%m%d")  # SILO llega hasta ayer


def fetch_point(name, lat, lon, email):
    params = {
        "lat": f"{lat:.2f}",
        "lon": f"{lon:.2f}",
        "start": START,
        "finish": FINISH,
        "format": "csv",
        "comment": "RXN",  # R = lluvia, X = temp. máxima, N = temp. mínima
        "username": email,
        "password": "apirequest",
    }
    response = requests.get(BASE_URL, params=params, timeout=120)
    response.raise_for_status()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}_{START}_{FINISH}.csv"
    path.write_text(response.text, encoding="utf-8")  # crudo, sin tocar
    print(f"{name}: guardado en {path} ({len(response.text.splitlines())} líneas)")
    print("Primeras líneas:")
    print("\n".join(response.text.splitlines()[:5]))


def main():
    email = os.environ.get("SILO_EMAIL")
    if not email:
        sys.exit("Falta la variable de entorno SILO_EMAIL")
    for name, (lat, lon) in LOCATIONS.items():
        fetch_point(name, lat, lon, email)


if __name__ == "__main__":
    main()
