import os
import sys
import pickle
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

DIRETORIO_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if DIRETORIO_PROJETO not in sys.path:
    sys.path.insert(0, DIRETORIO_PROJETO)

os.makedirs("models", exist_ok=True)
os.makedirs("data/processados", exist_ok=True)
os.makedirs("data/previsoes", exist_ok=True)

def calcular_rsi(serie, janela=14):
    delta = serie.diff()
    ganho = delta.clip(lower=0)
    perda = -delta.clip(upper=0)
    media_ganho = ganho.rolling(janela).mean()
    media_perda = perda.rolling(janela).mean()
    rs = media_ganho / (media_perda + 1e-9)
    return 100 - (100 / (1 + rs))

def carregar_cepea(caminho_xls="data/base/cepea_soja.xls"):
    df_raw = pd.read_excel(caminho_xls, skiprows=3, engine_kwargs={"ignore_workbook_corruption": True})
    col_data = df_raw.columns[0]
    col_preco = df_raw.columns[1]
    
    df = df_raw[[col_data, col_preco]].copy()
    df.columns = ["Data", "soja_fechamento"]
    df["Data"] = pd.to_datetime(df["Data"], format="%d/%m/%Y", errors="coerce")
    df["soja_fechamento"] = pd.to_numeric(df["soja_fechamento"], errors="coerce")
    
    df = df.dropna(subset=["Data", "soja_fechamento"]).sort_values("Data")
    df = df[df["Data"].dt.dayofweek < 5].reset_index(drop=True)
    return df

def construir_dataset_completo(preco_manual=None):
    df_soja = carregar_cepea()
    
    if preco_manual is not None:
        hoje_str = datetime.now().strftime("%Y-%m-%d")
        if df_soja["Data"].max().strftime("%Y-%m-%d") == hoje_str:
            df_soja.loc[df_soja.index[-1], "soja_fechamento"] = float(preco_manual)
        else:
            nova_linha = pd.DataFrame([{"Data": pd.to_datetime(hoje_str), "soja_fechamento": float(preco_manual)}])
            df_soja = pd.concat([df_soja, nova_linha], ignore_index=True)
        print(f"   * Cotação informada manualmente: R$ {float(preco_manual):.2f} / saca")

    df_mercado = pd.read_csv("data/processados/dados_mercado_limpos.csv")
    df_mercado["Data"] = pd.to_datetime(df_mercado["Data"])
    
    df = pd.merge(df_mercado, df_soja, on="Data", how="left")
    df = df.sort_values("Data").reset_index(drop=True)
    df["soja_fechamento"] = df["soja_fechamento"].ffill().bfill()

    # Features da Soja
    df["soja_retorno_1d"] = df["soja_fechamento"].pct_change(1)
    df["soja_retorno_5d"] = df["soja_fechamento"].pct_change(5)
    df["soja_lag1"] = df["soja_fechamento"].shift(1)
    df["soja_lag2"] = df["soja_fechamento"].shift(2)
    df["soja_lag3"] = df["soja_fechamento"].shift(3)
    df["soja_lag5"] = df["soja_fechamento"].shift(5)
    df["soja_mm7"] = df["soja_fechamento"].rolling(7).mean()
    df["soja_mm21"] = df["soja_fechamento"].rolling(21).mean()
    df["soja_mm50"] = df["soja_fechamento"].rolling(50).mean()
    df["soja_dist_mm21"] = (df["soja_fechamento"] / df["soja_mm21"]) - 1
    df["soja_volatilidade_7d"] = df["soja_retorno_1d"].rolling(7).std()

    # Paridade e Momentum
    df["soja_basis_paridade"] = df["soja_fechamento"] - df["paridade_teorica_rs"]
    df["soja_rsi14"] = calcular_rsi(df["soja_fechamento"])
    df["dolar_rsi14"] = calcular_rsi(df["dolar_fechamento"])
    df["chicago_rsi14"] = calcular_rsi(df["chicago_fechamento"])
    df["soja_aceleracao"] = df["soja_retorno_1d"].diff()

    # Alvos Futuros D+1 a D+4
    for i in range(1, 5):
        df[f"alvo_d{i}"] = df["soja_fechamento"].shift(-i)

    df_modelo = df[df["Data"] >= "2023-01-01"].copy().reset_index(drop=True).bfill()
    df_modelo.to_csv("data/processados/dataset_treino_soja.csv", index=False)
    return df_modelo

def treinar_e_prever(df_modelo):
    alvos_nominais = ["alvo_d1", "alvo_d2", "alvo_d3", "alvo_d4"]
    colunas_ignorar = ["Data"] + alvos_nominais + [c for c in df_modelo.columns if "delta" in c]
    features = [c for c in df_modelo.columns if c not in colunas_ignorar]

    df_treino = df_modelo.dropna(subset=alvos_nominais).copy()
    X_train = df_treino[features]

    dias = np.arange(len(df_treino))
    pesos = np.exp(0.001 * dias)
    pesos /= pesos.max()

    margens_residuos = {}
    for i in range(1, 5):
        y_train = df_treino[f"alvo_d{i}"]
        xgb = XGBRegressor(
            n_estimators=140,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42
        )
        xgb.fit(X_train, y_train, sample_weight=pesos)
        
        residuos = y_train - xgb.predict(X_train)
        std_res = float(np.std(residuos[-60:]))
        margens_residuos[i] = 1.645 * std_res

        with open(f"models/xgb_modelo_d{i}.pkl", "wb") as f:
            pickle.dump(xgb, f)

    with open("models/features_list.pkl", "wb") as f:
        pickle.dump(features, f)
    with open("models/margens_residuos.pkl", "wb") as f:
        pickle.dump(margens_residuos, f)

    # Inferência para os próximos 4 dias
    ultima_linha = df_modelo.iloc[[-1]]
    preco_base = float(ultima_linha["soja_fechamento"].iloc[0])
    data_base = ultima_linha["Data"].iloc[0]

    # Dias úteis futuros
    data_futura = data_base
    dias_uteis = []
    while len(dias_uteis) < 4:
        data_futura += timedelta(days=1)
        if data_futura.weekday() < 5:
            dias_uteis.append(data_futura)

    df_clima_map = pd.read_csv("data/base/clima_historico_previsao.csv").set_index("Data")["chuva_mm"].to_dict()
    dias_semana_pt = {0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sab", 6: "Dom"}

    print("\n" + "=" * 105)
    print(f" PAINEL DE PREVISÃO - DATA BASE: {data_base.strftime('%d/%m/%Y')} | FECHAMENTO: R$ {preco_base:.2f}/sc")
    print("=" * 105)
    print(f"{'Dia':<6} | {'Data':<14} | {'Chuva Prev.':<12} | {'Previsão Central':<18} | {'Variação':<16} | {'Intervalo 90% (P10 - P90)'}")
    print("-" * 105)

    previsoes = []
    for i in range(1, 5):
        with open(f"models/xgb_modelo_d{i}.pkl", "rb") as f:
            m = pickle.load(f)
        pred = float(m.predict(ultima_linha[features])[0])
        margem = margens_residuos[i]
        p10 = pred - margem
        p90 = pred + margem

        dt_prev = dias_uteis[i - 1]
        dt_str = dt_prev.strftime("%Y-%m-%d")
        dia_sem = dias_semana_pt[dt_prev.weekday()]
        label_data = f"{dt_prev.strftime('%d/%m/%Y')} ({dia_sem})"

        chuva_prev = df_clima_map.get(dt_str, 0.0)
        str_chuva = f"{chuva_prev:.1f} mm"

        var_rs = pred - preco_base
        var_pct = (var_rs / preco_base) * 100
        sinal = "+" if var_rs >= 0 else ""

        str_pred = f"R$ {pred:.2f}"
        str_var = f"{sinal}R$ {abs(var_rs):.2f} ({var_pct:+.2f}%)"
        str_faixa = f"[R$ {p10:.2f} - R$ {p90:.2f}]"

        print(f"D+{i:<4} | {label_data:<14} | {str_chuva:<12} | {str_pred:<18} | {str_var:<16} | {str_faixa}")

        previsoes.append({
            "Horizonte": f"D+{i}",
            "Data_Prevista": dt_str,
            "Chuva_Prevista_mm": round(chuva_prev, 1),
            "Preco_Previsto": round(pred, 2),
            "Variacao_R$": round(var_rs, 2),
            "Variacao_Pct": round(var_pct, 2),
            "P10": round(p10, 2),
            "P90": round(p90, 2)
        })

    print("=" * 105)
    caminho_prev = "data/previsoes/previsao_probabilistica_4_dias.csv"
    pd.DataFrame(previsoes).to_csv(caminho_prev, index=False)
    print(f"Previsões salvas em: {caminho_prev}\n")

def executar_treinamento_e_previsao(preco_manual=None):
    df_modelo = construir_dataset_completo(preco_manual)
    treinar_e_prever(df_modelo)

if __name__ == "__main__":
    executar_treinamento_e_previsao()
