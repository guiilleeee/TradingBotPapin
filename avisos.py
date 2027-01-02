"""Avisos de preu creats des del tauler (docs/avisos.json).

El servidor l'executa cada 15 minuts (deploy/run_job.sh refresh). Cada avís
s'envia una sola vegada; els ja enviats queden a avisos_enviats.json (local).
Només avisa: no compra ni ven.
"""

from __future__ import annotations

import json
import logging

AVISOS = "docs/avisos.json"
ENVIATS = "avisos_enviats.json"


def _llegir(path, per_defecte):
    try:
        with open(path, encoding="utf-8") as fitxer:
            return json.load(fitxer)
    except (OSError, ValueError):
        return per_defecte


def darrer_preu(ticker):
    import yfinance as yf

    tancaments = yf.Ticker(ticker).history(period="5d")["Close"].dropna()
    return float(tancaments.iloc[-1]) if len(tancaments) else None


def complert(avis, preu):
    preu = round(preu, 2)  # el preu de Yahoo porta decimals de sobra
    return preu >= avis["preu"] if avis["sentit"] == "sobre" else preu <= avis["preu"]


def revisar(avisos, enviats, preu_de, envia):
    """Envia els avisos que toquen i retorna els identificadors ja enviats."""
    enviats = set(enviats)
    for avis in avisos:
        try:
            if avis["id"] in enviats:
                continue
            if avis["sentit"] == "prova":
                envia("Prova: els avisos de preu funcionen")
                enviats.add(avis["id"])
                continue
            preu = preu_de(avis["ticker"])
            if preu is None or not complert(avis, preu):
                continue
            paraula = "ha arribat a" if avis["sentit"] == "sobre" else "ha baixat fins a"
            envia(f"{avis['ticker']} {paraula} {avis['preu']:g} (ara {preu:.2f})")
            enviats.add(avis["id"])
        except Exception as exc:  # noqa: BLE001 - un avís dolent no atura els altres
            logging.error(f"Avis no revisat: {type(exc).__name__}")
    # els avisos esborrats no cal recordar-los
    return sorted(enviats & {a.get("id") for a in avisos})


def main():
    from notifications import _notify

    avisos = _llegir(AVISOS, {}).get("avisos", [])
    enviats = revisar(avisos, _llegir(ENVIATS, []), darrer_preu, _notify)
    with open(ENVIATS, "w", encoding="utf-8") as fitxer:
        json.dump(enviats, fitxer)


if __name__ == "__main__":
    main()
