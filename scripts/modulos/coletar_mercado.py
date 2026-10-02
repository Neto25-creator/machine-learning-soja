import os
import sys
import json
import csv
import urllib.request
from datetime import datetime, timezone, timedelta
import pandas as pd

DIRETORIO_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if DIRETORIO_PROJETO not in sys.path:
    sys.path.insert(0, DIRETORIO_PROJETO)

os.makedirs("data/base", exist_ok=True)

COORDENADAS = {
    "Parana": {"lat": -24.9578, "lon": -53.4595, "nome": "Cascavel/PR (Cinturão Oeste PR)"},
    "Passo_Fundo": {"lat": -28.2628, "lon": -52.4067, "nome": "Passo Fundo/RS"}
}

def atualizar_yahoo(ticker, nome_arquivo, data_inicio="2022-10-01"):
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}?range=5y&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    
    try:
        with urllib.request.urlopen(req, timeout=15) as response:
            data = json.loads(response.read().decode('utf-8'))
    except Exception:
        return False

    result = data.get("chart", {}).get("result", [])
    if not result:
        return False

    timestamps = result[0].get("timestamp", [])
    quotes = result[0].get("indicators", {}).get("quote", [{}])[0]
    
    opens = quotes.get("open", [])
    highs = quotes.get("high", [])
    lows = quotes.get("low", [])
    closes = quotes.get("close", [])
    volumes = quotes.get("volume", [])
    
    linhas = []
    dt_inicio = datetime.strptime(data_inicio, "%Y-%m-%d").date()
    
    for i, ts in enumerate(timestamps):
        dt = datetime.fromtimestamp(ts, tz=timezone.utc).date()
        if dt < dt_inicio:
            continue
        c = closes[i] if i < len(closes) else None
        if c is None:
            continue
            
        linhas.append({
            "Data": dt.strftime("%Y-%m-%d"),
            "Abertura": round(opens[i], 4) if i < len(opens) and opens[i] is not None else "",
            "Maxima": round(highs[i], 4) if i < len(highs) and highs[i] is not None else "",
            "Minima": round(lows[i], 4) if i < len(lows) and lows[i] is not None else "",
            "Fechamento": round(c, 4),
            "Volume": volumes[i] if i < len(volumes) and volumes[i] is not None else 0
        })

    caminho = os.path.join("data/base", nome_arquivo)
    with open(caminho, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Data", "Abertura", "Maxima", "Minima", "Fechamento", "Volume"])
        writer.writeheader()
        writer.writerows(linhas)
    return True

def atualizar_clima(regiao="Parana"):
    info = COORDENADAS.get(regiao, COORDENADAS["Parana"])
    lat, lon = info["lat"], info["lon"]
    
    data_ontem = (datetime.now() - timedelta(days=4)).strftime("%Y-%m-%d")
    url_hist = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date=2022-10-01&end_date={data_ontem}&daily=precipitation_sum,temperature_2m_max&timezone=America%2FSao_Paulo"
    url_prev = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&daily=precipitation_sum,temperature_2m_max&past_days=5&forecast_days=8&timezone=America%2FSao_Paulo"
    
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res_h = json.loads(urllib.request.urlopen(urllib.request.Request(url_hist, headers=headers), timeout=15).read().decode('utf-8'))
        res_p = json.loads(urllib.request.urlopen(urllib.request.Request(url_prev, headers=headers), timeout=15).read().decode('utf-8'))
        
        df_h = pd.DataFrame({"Data": res_h["daily"]["time"], "chuva_mm": res_h["daily"]["precipitation_sum"], "temp_max_c": res_h["daily"]["temperature_2m_max"]})
        df_p = pd.DataFrame({"Data": res_p["daily"]["time"], "chuva_mm": res_p["daily"]["precipitation_sum"], "temp_max_c": res_p["daily"]["temperature_2m_max"]})
        
        df_clima = pd.concat([df_h, df_p]).drop_duplicates(subset=["Data"], keep="last").sort_values("Data").reset_index(drop=True)
        df_clima.to_csv("data/base/clima_historico_previsao.csv", index=False)
        return df_clima
    except Exception:
        return None

def executar_coleta_mercado(regiao="Parana"):
    print("[CAMADA 1/3: COLETA DE DADOS DE MERCADO E CLIMA]")
    s_chi = atualizar_yahoo("ZS=F", "chicago_soja.csv")
    s_dol = atualizar_yahoo("BRL=X", "dolar.csv")
    s_ole = atualizar_yahoo("ZL=F", "oleo_soja.csv")
    s_far = atualizar_yahoo("ZM=F", "farelo_soja.csv")
    df_clima = atualizar_clima(regiao)

    print(f"   * Soja Grão Chicago (CBOT):  {'[ATUALIZADO]' if s_chi else '[BASE LOCAL]'}")
    print(f"   * Dólar Comercial (BRL=X):   {'[ATUALIZADO]' if s_dol else '[BASE LOCAL]'}")
    print(f"   * Óleo de Soja (CBOT):       {'[ATUALIZADO]' if s_ole else '[BASE LOCAL]'}")
    print(f"   * Farelo de Soja (CBOT):     {'[ATUALIZADO]' if s_far else '[BASE LOCAL]'}")
    print(f"   * Clima Open-Meteo ({regiao}): {'[ATUALIZADO]' if df_clima is not None else '[BASE LOCAL]'}")

if __name__ == "__main__":
    executar_coleta_mercado()
