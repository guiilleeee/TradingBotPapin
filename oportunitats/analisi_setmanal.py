"""Analisi setmanal: busca accions europees amb el patro (caiguda, lateral, a punt de trencar).
No compra ni ven res. Deixa el resultat a dashboard/setmanal.json i en guarda una copia amb data.
Prova sense internet: python analisi_setmanal.py CARPETA_DE_CSV"""
import datetime as dt
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

from universe import TICKERS

LLISTA = {"AUTO.L": 588, "SIKA.SW": 197.6, "WPP.L": 430, "NOVO-B.CO": 296, "ORSTED.CO": 158, "HIK.L": 1762}


def mira(d):
    millor = None
    for w in (39, 34, 30, 26, 22, 17):
        if len(d) < w + 104:
            continue
        b, abans = d.iloc[-w:], d.iloc[-w - 104:-w]
        sostre, terra = b.High.quantile(.94), b.Low.quantile(.06)
        preu = b.Close.iloc[-1]
        ample, caiguda = sostre / terra - 1, 1 - terra / abans.High.max()
        pos = preu / sostre
        if not (0.08 <= ample <= 0.35 and caiguda >= 0.35 and 0.92 <= pos <= 1.04):
            continue
        pla = b.Close.iloc[w // 2:].median() / b.Close.iloc[:w // 2].median() - 1
        if abs(pla) > 0.12:
            continue
        nota = caiguda - ample * 0.8 - abs(1 - pos) * 2 - abs(pla)
        if millor is None or nota > millor["nota"]:
            millor = dict(setmanes=w, comprar=round(float(sostre), 2), caiguda=round(float(caiguda) * 100),
                          ample=round(float(ample) * 100), falta=round(float(sostre / preu - 1) * 100, 1),
                          nota=round(float(nota), 3))
    return millor


def baixa():
    import yfinance as yf
    for t in TICKERS:
        try:
            d = yf.Ticker(t).history(period="5y", interval="1wk", auto_adjust=True)
            yield t, d[["Open", "High", "Low", "Close", "Volume"]].dropna()
        except Exception as e:
            print(f"ERROR {t}: {e}")


def de_carpeta(carpeta):
    for f in glob.glob(os.path.join(carpeta, "*.csv")):
        t = os.path.basename(f)[:-4]
        if t in TICKERS:
            yield t, pd.read_csv(f, index_col=0).dropna(subset=["Close"])


def main():
    candidates, llista, llegides, ultima = [], [], 0, ""
    for t, d in (de_carpeta(sys.argv[1]) if len(sys.argv) > 1 else baixa()):
        if len(d) < 121:
            continue
        llegides += 1
        ultima = max(ultima, str(d.index[-1])[:10])
        preu = round(float(d.Close.iloc[-1]), 2)
        grafic = [round(float(x), 2) for x in d.Close.iloc[-104:]]
        if t in LLISTA:
            llista.append(dict(accio=t, preu=preu, comprar=LLISTA[t], stop=round(LLISTA[t] * .9, 2),
                               falta=round((LLISTA[t] / preu - 1) * 100, 1), grafic=grafic))
        # un salt setmanal de mes del 80 % sol ser una dada dolenta
        if d.Close.iloc[-160:].pct_change().abs().max() > 0.8:
            continue
        m = mira(d)
        if m:
            candidates.append(dict(accio=t, preu=preu, stop=round(m["comprar"] * .9, 2), grafic=grafic, **m))
    if llegides < len(TICKERS) * 0.8:
        sys.exit(f"Nomes s'han llegit {llegides} de {len(TICKERS)} accions. No guardo res; torna-ho a provar.")
    candidates.sort(key=lambda x: -x["nota"])
    avui = dt.date.today().isoformat()
    res = dict(generat=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), data=avui, preus_de=ultima, llegides=llegides, llista=llista, candidates=candidates[:15])
    out = Path(__file__).parent / "dashboard"
    out.mkdir(exist_ok=True)
    text = json.dumps(res, ensure_ascii=False)
    (out / "setmanal.json").write_text(text, encoding="utf-8")
    copia = out / f"setmanal_{dt.datetime.now():%Y-%m-%d_%H%M%S}.json"
    copia.write_text(text, encoding="utf-8")
    print(f"{llegides} accions, {len(candidates)} amb el patro. Guardat a {copia}")
    for c in candidates[:15]:
        print(f"{c['accio']:10} preu {c['preu']:>10}  comprar {c['comprar']:>10}  falta {c['falta']} %")


if __name__ == "__main__":
    main()
