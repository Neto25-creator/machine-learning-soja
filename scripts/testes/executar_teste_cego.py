import os
import sys
import pickle
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

DIRETORIO_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
os.chdir(DIRETORIO_PROJETO)
if DIRETORIO_PROJETO not in sys.path:
    sys.path.insert(0, DIRETORIO_PROJETO)

def formatar_data_input(dt_arg):
    try:
        if "/" in dt_arg:
            partes = dt_arg.split("/")
            if len(partes[0]) == 4:
                return pd.to_datetime(dt_arg)
            else:
                return pd.to_datetime(dt_arg, format="%d/%m/%Y")
        return pd.to_datetime(dt_arg)
    except Exception:
        return None

def rodar_teste_cego(data_str=None, dias_esquecer=4):
    print("\n" + "=" * 115)
    print("      TESTE CEGO DINÂMICO 100% BLINDADO (ZERO DATA LEAKAGE)")
    print("      Validação Temporal Estrita em Períodos Históricos Reais")
    print("=" * 115)

    caminho_base = "data/processados/dataset_treino_soja.csv"
    if not os.path.exists(caminho_base):
        print(f"Erro: Arquivo {caminho_base} não encontrado. Execute primeiro scripts/rotina_diaria.py")
        return

    df = pd.read_csv(caminho_base)
    df["Data"] = pd.to_datetime(df["Data"])
    df = df.sort_values("Data").reset_index(drop=True)

    # 1. Definir data de corte
    if data_str is not None:
        data_corte = formatar_data_input(data_str)
        if data_corte is None or data_corte not in df["Data"].values:
            datas_anteriores = df[df["Data"] <= pd.to_datetime(data_str, errors="coerce")]
            if len(datas_anteriores) > 0:
                data_corte = datas_anteriores["Data"].max()
            else:
                data_corte = pd.to_datetime("2026-09-25")
    else:
        data_corte = pd.to_datetime("2026-09-25")

    idx_corte = df[df["Data"] == data_corte].index[0]

    if idx_corte + dias_esquecer >= len(df):
        print(f"Erro: A data {data_corte.strftime('%d/%m/%Y')} não possui {dias_esquecer} dias úteis posteriores para teste cego.")
        return

    preco_base = float(df.loc[idx_corte, "soja_fechamento"])
    df_reais = df.iloc[idx_corte + 1 : idx_corte + 1 + dias_esquecer].copy()
    valores_reais = df_reais["soja_fechamento"].values
    var_mercado_total = valores_reais[-1] - preco_base
    sinal_var_mercado = "+" if var_mercado_total >= 0 else ""

    print(f"\n1. CONFIGURAÇÃO DO TESTE CEGO:")
    print(f"   * Data Base Simulada: {data_corte.strftime('%d/%m/%Y')} ({data_corte.strftime('%A')})")
    print(f"   * Preço no Fechamento Base: R$ {preco_base:.2f} / saca")
    print(f"   * Período Ocultado: {len(df_reais)} dias úteis ({df_reais['Data'].min().strftime('%d/%m/%Y')} a {df_reais['Data'].max().strftime('%d/%m/%Y')})")
    print(f"   * Variação Real no Mercado Físico nesses 4 dias: {sinal_var_mercado}R$ {var_mercado_total:.2f} / saca")

    # 2. Blindagem e Purgação Temporal (Zero Leakage)
    alvos_nominais = ["alvo_d1", "alvo_d2", "alvo_d3", "alvo_d4"]
    colunas_ignorar = ["Data"] + alvos_nominais + [c for c in df.columns if "delta" in c]
    features = [c for c in df.columns if c not in colunas_ignorar]

    idx_fim_treino = idx_corte - 4
    if idx_fim_treino < 50:
        print("Erro: Histórico insuficiente antes desta data de corte.")
        return

    df_treino_puro = df.iloc[: idx_fim_treino + 1].copy()

    dias = np.arange(len(df_treino_puro))
    pesos = np.exp(0.001 * dias)
    pesos /= pesos.max()

    print(f"\n2. BLINDAGEM MATEMÁTICA:")
    print(f"   * Última data permitida no treino: {df_treino_puro['Data'].max().strftime('%d/%m/%Y')}")
    print(f"   * Total de dias de treino: {len(df_treino_puro)} dias úteis")
    print(f"   * Variáveis ativas: {len(features)}")
    print(f"   * Status: [BLINDADO] Zero vazamento de dados do futuro.")

    X_train = df_treino_puro[features].bfill()
    X_teste_cego = df.loc[[idx_corte], features].bfill()

    print(f"\n3. TREINANDO MODELOS BLINDADOS A PARTIR DO PASSADO...")
    
    comparativo = []
    print("\n" + "=" * 115)
    print(f"{'Dia':<6} | {'Data':<10} | {'Preço Real':<12} | {'Preço Previsto':<16} | {'Faixa P10-P90':<18} | {'Erro (R$)':<10} | {'Erro (%)':<10} | {'Assertividade'}")
    print("=" * 115)

    for i in range(1, 5):
        y_train = df_treino_puro[f"alvo_d{i}"]

        xgb = XGBRegressor(
            n_estimators=140,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42
        )
        xgb.fit(X_train, y_train, sample_weight=pesos)
        pred = float(xgb.predict(X_teste_cego)[0])

        residuos = y_train - xgb.predict(X_train)
        std_res = float(np.std(residuos[-60:]))
        margem = 1.645 * std_res
        p10 = pred - margem
        p90 = pred + margem

        linha_real = df_reais.iloc[i - 1]
        dt_str = linha_real["Data"].strftime("%d/%m/%Y")
        real = float(linha_real["soja_fechamento"])

        erro_rs = pred - real
        erro_abs = abs(erro_rs)
        erro_pct = (erro_abs / real) * 100
        assertividade = 100.0 - erro_pct
        sinal = "+" if erro_rs > 0 else "-"
        str_faixa = f"[{p10:.2f} - {p90:.2f}]"

        print(f"D+{i:<4} | {dt_str:<10} | R$ {real:<9.2f} | R$ {pred:<13.2f} | {str_faixa:<18} | {sinal}R$ {erro_abs:<7.2f} | {erro_pct:<8.2f}% | {assertividade:<6.2f}%")

        comparativo.append({
            "Horizonte": f"D+{i}",
            "Data": dt_str,
            "Preco_Real": real,
            "Preco_Previsto": round(pred, 2),
            "P10": round(p10, 2),
            "P90": round(p90, 2),
            "Erro_R$": round(erro_rs, 2),
            "Erro_Absoluto": round(erro_abs, 2),
            "Erro_Percentual": round(erro_pct, 2),
            "Assertividade": round(assertividade, 2)
        })

    print("=" * 115)
    caminho_saida = "data/previsoes/resultado_teste_cego_manual.csv"
    df_res = pd.DataFrame(comparativo)
    df_res.to_csv(caminho_saida, index=False)

    mae = df_res["Erro_Absoluto"].mean()
    mape = df_res["Erro_Percentual"].mean()
    var_prevista = comparativo[-1]["Preco_Previsto"] - preco_base
    sinal_prev = "+" if var_prevista >= 0 else ""

    print(f"\nRESUMO DO TESTE:")
    print(f"  * Movimento Real do Mercado: {sinal_var_mercado}R$ {var_mercado_total:.2f} por saca")
    print(f"  * Movimento Projetado pelo Modelo: {sinal_prev}R$ {var_prevista:.2f} por saca")
    print(f"  * Erro Médio Absoluto (MAE): R$ {mae:.2f} por saca")
    print(f"  * Assertividade Média Real: {100.0 - mape:.2f}%\n")
    print(f"-> Relatório salvo em: {caminho_saida}")

if __name__ == "__main__":
    data_param = sys.argv[1] if len(sys.argv) > 1 else None
    rodar_teste_cego(data_param)
