import os
import sys

# Garantir que a raiz do projeto esteja no caminho
DIRETORIO_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(DIRETORIO_PROJETO)
if DIRETORIO_PROJETO not in sys.path:
    sys.path.insert(0, DIRETORIO_PROJETO)

from scripts.modulos.coletar_mercado import executar_coleta_mercado
from scripts.modulos.processar_mercado import processar_e_limpar_mercado
from scripts.modulos.treinar_modelo import executar_treinamento_e_previsao

def executar_rotina_diaria(preco_manual=None, regiao="Parana"):
    print("\n" + "=" * 105)
    print("      SISTEMA INTELIGENTE DE PREVISÃO DA SOJA - ROTINA DIÁRIA MULTI-CAMADAS")
    print(f"      Região Monitorada: {regiao}")
    print("=" * 105 + "\n")

    # 1. Coleta dos dados online (Yahoo Finance + Open-Meteo)
    executar_coleta_mercado(regiao)

    # 2. Processamento e Limpeza (Paridades, Médias Móveis, Crush Spread)
    print()
    processar_e_limpar_mercado()

    # 3. Treinamento Calibrado e Inferência dos Próximos 4 Dias
    print("\n[CAMADA 3/3: PREVISÃO DE ALTA PRECISÃO (XGBOOST CALIBRADO)]")
    executar_treinamento_e_previsao(preco_manual)

if __name__ == "__main__":
    preco_arg = None
    if len(sys.argv) > 1:
        try:
            preco_arg = float(sys.argv[1].replace(",", "."))
        except ValueError:
            pass
    executar_rotina_diaria(preco_arg)
