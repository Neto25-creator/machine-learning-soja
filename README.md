# Sistema Inteligente de Previsão de Preços da Soja (Machine Learning)

Sistema preditivo multi-camadas de curto prazo ($D+1, D+2, D+3, D+4$) para a comercialização de soja física no Brasil, integrando cotações internacionais (CBOT), câmbio (USD/BRL), complexo soja (óleo e farelo), meteorologia em tempo real e paridades de exportação.

---

## 📁 Estrutura de Pastas e Arquivos

```text
soja/
├── data/                                # Dados do Sistema
│   ├── base/                           # Tabelas brutas coletadas de fontes oficiais
│   │   ├── cepea_soja.xls              # Série histórica do preço físico (CEPEA / Cooperativa)
│   │   ├── dolar.csv                   # Cotações diárias do Dólar Comercial (BRL=X)
│   │   ├── chicago_soja.csv            # Contratos futuros de Soja Grão CBOT (ZS=F)
│   │   ├── oleo_soja.csv               # Óleo de Soja CBOT (ZL=F)
│   │   ├── farelo_soja.csv             # Farelo de Soja CBOT (ZM=F)
│   │   └── clima_historico_previsao.csv # Histórico e previsão de chuva/temp (Open-Meteo)
│   │
│   ├── processados/                    # Tabelas tratadas e alinhadas para Machine Learning
│   │   ├── dados_mercado_limpos.csv    # 55 variáveis macroeconômicas, médias móveis e crush spread
│   │   └── dataset_treino_soja.csv     # Base final com 72 features e alvos futuros
│   │
│   └── previsoes/                      # Relatórios e Saídas geradas pelo modelo
│       ├── previsao_probabilistica_4_dias.csv  # Previsão diária oficial dos próximos 4 dias
│       └── resultado_teste_cego_manual.csv    # Relatório detalhado do teste cego
│
├── models/                             # Modelos de Inteligência Artificial Treinados
│   ├── xgb_modelo_d1.pkl               # Modelo preditor calibrado para D+1
│   ├── xgb_modelo_d2.pkl               # Modelo preditor calibrado para D+2
│   ├── xgb_modelo_d3.pkl               # Modelo preditor calibrado para D+3
│   ├── xgb_modelo_d4.pkl               # Modelo preditor calibrado para D+4
│   ├── margens_residuos.pkl            # Incertezas dinâmicas para o intervalo de 90% (P10 - P90)
│   └── features_list.pkl               # Lista ordenada das variáveis ativas
│
├── scripts/                            # Códigos e Rotinas
│   ├── rotina_diaria.py                # ⭐ SCRIPT PRINCIPAL DE PRODUÇÃO (Uso Diário)
│   │
│   ├── modulos/                        # Motores internos de suporte
│   │   ├── coletar_mercado.py          # Atualiza dados de Yahoo Finance e Open-Meteo
│   │   ├── processar_mercado.py        # Calcula médias móveis, paridade e crush spread
│   │   └── treinar_modelo.py           # Treina XGBoost e gera projeções
│   │
│   └── testes/                         # Scripts de Validação e Testes Cegos
│       ├── executar_teste_cego.py      # Executa teste cego dinâmico em qualquer data
│       └── validacao_cruzada.py        # Backtest walk-forward em múltiplas semanas
│
└── requirements.txt                    # Dependências do Python
```

---

## 🚀 Como Operar no Dia a Dia

### 1. Rotina Diária de Previsão (Uso Definitivo)
Execute no final da tarde (a partir das **18h15**, após o fechamento de Chicago e do Dólar):

```powershell
# Executa a rotina com o balcão CEPEA padrão:
.venv\Scripts\python.exe scripts/rotina_diaria.py

# OU informando o preço pago pela sua cooperativa hoje (Recomendado):
.venv\Scripts\python.exe scripts/rotina_diaria.py 138.50
```

---

### 2. Validação e Testes Cegos (Sem Vazamento de Dados)
Para testar como o modelo teria se comportado no passado antes de um movimento de alta ou queda:

```powershell
# Teste cego padrão (última semana):
.venv\Scripts\python.exe scripts/testes/executar_teste_cego.py

# Teste cego em data específica de alta (29/06/2026):
.venv\Scripts\python.exe scripts/testes/executar_teste_cego.py 2026-06-29

# Teste cego em data específica de queda (22/09/2026):
.venv\Scripts\python.exe scripts/testes/executar_teste_cego.py 2026-09-22

# Backtest em 10 semanas históricas consecutivas:
.venv\Scripts\python.exe scripts/testes/validacao_cruzada.py
```
