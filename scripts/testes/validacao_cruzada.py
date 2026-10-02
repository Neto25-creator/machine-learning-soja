import os
import sys
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

DIRETORIO_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
os.chdir(DIRETORIO_PROJETO)
if DIRETORIO_PROJETO not in sys.path:
    sys.path.insert(0, DIRETORIO_PROJETO)

def executar_validacao_cruzada(num_cortes=10):
    print("=" * 95)
    print("VALIDAÇÃO CRUZADA TEMPORAL (WALK-FORWARD BACKTESTING) MULTI-SEMANAS")
    print("=" * 95)

    caminho = "data/processados/dataset_treino_soja.csv"
    if not os.path.exists(caminho):
        print(f"Erro: {caminho} não encontrado. Execute a rotina diária primeiro.")
        return

    df = pd.read_csv(caminho)
    df["Data"] = pd.to_datetime(df["Data"])
    df = df.sort_values("Data").reset_index(drop=True)

    alvos = [f"alvo_d{i}" for i in range(1, 5)]
    colunas_ignorar = ["Data"] + alvos + [c for c in df.columns if "delta" in c]
    features = [c for c in df.columns if c not in colunas_ignorar]

    total_rows = len(df)
    espacamento = 5  # a cada 5 dias úteis (1 semana)
    cortes = [total_rows - (i * espacamento) - 5 for i in range(num_cortes, 0, -1)]

    resultados = []
    print(f"{'Data Base':<12} | {'Preço Base':<12} | {'Var Real (D+4)':<16} | {'Var Prevista':<16} | {'MAE Médio':<12} | {'Assertividade'}")
    print("-" * 95)

    for c in cortes:
        dt = df.loc[c, "Data"]
        p0 = float(df.loc[c, "soja_fechamento"])
        reais = df.iloc[c + 1 : c + 5]["soja_fechamento"].values
        if len(reais) < 4:
            continue

        df_tr = df.iloc[: c - 3].copy()
        dias = np.arange(len(df_tr))
        pesos = np.exp(0.001 * dias)
        pesos /= pesos.max()

        X_tr = df_tr[features].bfill()
        X_te = df.loc[[c], features].bfill()

        preds = []
        for i in range(1, 5):
            m = XGBRegressor(n_estimators=140, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, random_state=42)
            m.fit(X_tr, df_tr[f"alvo_d{i}"], sample_weight=pesos)
            preds.append(float(m.predict(X_te)[0]))

        mae = float(np.mean(np.abs(np.array(preds) - reais)))
        mape = float(np.mean(np.abs(np.array(preds) - reais) / reais * 100))
        var_r = reais[-1] - p0
        var_p = preds[-1] - p0
        s_r = "+" if var_r >= 0 else ""
        s_p = "+" if var_p >= 0 else ""

        print(f"{dt.strftime('%d/%m/%Y'):<12} | R$ {p0:<9.2f} | {s_r}R$ {var_r:<12.2f} | {s_p}R$ {var_p:<12.2f} | R$ {mae:<9.2f} | {100-mape:<6.2f}%")
        resultados.append(mae)

    print("-" * 95)
    print(f"Média Geral de Erro (MAE) em {len(resultados)} semanas cegas: R$ {np.mean(resultados):.2f} / saca")
    print("=" * 95 + "\n")

if __name__ == "__main__":
    executar_validacao_cruzada()
