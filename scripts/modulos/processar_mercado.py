import os
import sys
import pandas as pd
import numpy as np

DIRETORIO_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if DIRETORIO_PROJETO not in sys.path:
    sys.path.insert(0, DIRETORIO_PROJETO)

os.makedirs("data/processados", exist_ok=True)

def carregar_e_padronizar(caminho_csv, prefixo):
    df = pd.read_csv(caminho_csv)
    df["Data"] = pd.to_datetime(df["Data"])
    df = df.sort_values("Data").drop_duplicates(subset=["Data"]).reset_index(drop=True)
    
    colunas_renomear = {
        "Abertura": f"{prefixo}_abertura",
        "Maxima": f"{prefixo}_maxima",
        "Minima": f"{prefixo}_minima",
        "Fechamento": f"{prefixo}_fechamento",
        "Volume": f"{prefixo}_volume"
    }
    colunas_presentes = {k: v for k, v in colunas_renomear.items() if k in df.columns}
    df = df[["Data"] + list(colunas_presentes.keys())].rename(columns=colunas_presentes)
    return df

def processar_e_limpar_mercado():
    print("[CAMADA 2/3: PROCESSAMENTO E ENGENHARIA DE MERCADO]")
    
    df_dolar = carregar_e_padronizar("data/base/dolar.csv", "dolar")
    df_chicago = carregar_e_padronizar("data/base/chicago_soja.csv", "chicago")
    df_oleo = carregar_e_padronizar("data/base/oleo_soja.csv", "oleo")
    df_farelo = carregar_e_padronizar("data/base/farelo_soja.csv", "farelo")

    # Clima
    df_clima = pd.read_csv("data/base/clima_historico_previsao.csv")
    df_clima["Data"] = pd.to_datetime(df_clima["Data"])
    df_clima = df_clima.rename(columns={"chuva_mm": "clima_chuva_mm", "temp_max_c": "clima_temp_max"})

    # Grid de dias úteis completo
    data_inicio = max(df_dolar["Data"].min(), df_chicago["Data"].min(), pd.to_datetime("2023-01-01"))
    data_fim = max(df_dolar["Data"].max(), df_chicago["Data"].max())
    calendario = pd.date_range(start=data_inicio, end=data_fim, freq="B")
    df_final = pd.DataFrame({"Data": calendario})

    # Cruzamento de todas as bases
    for df_base in [df_dolar, df_chicago, df_oleo, df_farelo, df_clima]:
        df_final = pd.merge(df_final, df_base, on="Data", how="left")

    df_final = df_final.ffill().bfill()

    # Indicadores Macroeconômicos e Volatilidades
    for ativo in ["dolar", "chicago", "oleo", "farelo"]:
        fech = f"{ativo}_fechamento"
        if fech in df_final.columns:
            df_final[f"{ativo}_retorno_1d"] = df_final[fech].pct_change(1)
            df_final[f"{ativo}_retorno_5d"] = df_final[fech].pct_change(5)
            df_final[f"{ativo}_volatilidade_7d"] = df_final[f"{ativo}_retorno_1d"].rolling(7).std()
            df_final[f"{ativo}_mm7"] = df_final[fech].rolling(7).mean()
            df_final[f"{ativo}_mm21"] = df_final[fech].rolling(21).mean()
            df_final[f"{ativo}_mm50"] = df_final[fech].rolling(50).mean()
            df_final[f"{ativo}_dist_mm21"] = (df_final[fech] / df_final[f"{ativo}_mm21"]) - 1

    # Paridade Teórica Internacional (R$ por saca de 60kg)
    # Chicago em cents/bushel: 1 saca (60kg) = 2.20462 bushels
    df_final["paridade_teorica_rs"] = (df_final["chicago_fechamento"] / 100.0) * 2.20462 * df_final["dolar_fechamento"]
    df_final["paridade_retorno_1d"] = df_final["paridade_teorica_rs"].pct_change(1)
    df_final["paridade_mm7"] = df_final["paridade_teorica_rs"].rolling(7).mean()

    # Margem Bruta de Esmagamento (Crush Spread em US$/tonelada)
    # 1 bushel de soja (~27.2kg) produz ~11 lbs de óleo e ~44 lbs de farelo
    df_final["crush_spread"] = (
        (df_final["oleo_fechamento"] * 0.11) + 
        (df_final["farelo_fechamento"] * 0.022) - 
        (df_final["chicago_fechamento"] / 100.0)
    )

    # Clima acumulado (Chuva dos últimos 7 dias)
    df_final["clima_chuva_acum7d"] = df_final["clima_chuva_mm"].rolling(7).sum()

    df_final = df_final.bfill().sort_values("Data").reset_index(drop=True)
    caminho_saida = "data/processados/dados_mercado_limpos.csv"
    df_final.to_csv(caminho_saida, index=False)
    print(f"   * Base processada: {caminho_saida} ({len(df_final)} dias úteis, {len(df_final.columns)-1} variáveis)")
    return df_final

if __name__ == "__main__":
    processar_e_limpar_mercado()
