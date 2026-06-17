# Discriminação de preço × competição nas rotas aéreas dos EUA

Pipeline que reproduz o estudo a partir da base pública **DB1C** (US DOT/BTS): trata os
bilhetes, monta um painel **rota × mês** com concentração de mercado (HHI) e prêmio de
compra de última hora, estima a regressão CRE/Mundlak e gera as figuras.

Este README explica só **como reproduzir**. A discussão teórica e os resultados estão no
documento do trabalho.

---

## 1. Pré-requisitos

- Python 3.9+
- Instalar as dependências:

```powershell
pip install -r requirements.txt
```

---

## 2. Onde acessar os dados

A base bruta **não está no repositório** (~7 GB, redistribuição restrita). O repositório
**já inclui o painel final e os resultados** (`dados/`), então boa parte da análise roda
sem baixar nada (ver passo 3). Os parquets intermediários de `dados/processado/` não são
versionados (pesados e regeneráveis pela fase 1).

Para reproduzir do zero, baixe os **8 arquivos mensais** no portal **TranStats** do *Bureau
of Transportation Statistics* (BTS) → *Airline Origin and Destination Survey (DB1B/DB1C)* →

O&D40 Monthly Data Sets

link: https://www.bts.gov/topics/airlines-and-airports/origin-and-destination-survey-data-product

tabela **DB1C PUBLIC**:

- Meses: **jul, ago, set, out, nov, dez/2025 + jan e mar/2026** (fevereiro/2026 estava
  indisponível na fonte; a série não é contígua nesse ponto).
- Os arquivos têm nome `DB1C.PUBLIC.AAAAMM.REL...zip` (~1 GB cada).
- Coloque os 8 `.zip` numa pasta **`DB1C/`** na raiz do projeto.

Dicionário oficial dos campos: `DB1C_Description.pdf`.

---

## 3. Como rodar

`run.py` é o único ponto de entrada. Ele roda uma fase isolada ou o pipeline inteiro, na
ordem certa, e avisa o que precisa da base bruta.

```powershell
python run.py all      # pipeline completo (precisa da base bruta em DB1C/)
python run.py 4        # roda só uma fase (aqui, a regressão)
python run.py 1 202507 # fase 1 para um único mês (AAAAMM)
python run.py          # lista as fases e mostra se a base bruta está presente
```

| Fase | Script | O que faz | Precisa de `DB1C/`? |
|---|---|---|---|
| 1 | `01_extrair_filtrar` | Lê cada zip, filtra, salva 1 parquet enxuto/mês | sim |
| 2 | `02_montar_painel` | Agrega os meses no painel rota×mês e valida | sim |
| 3 | `03_estatisticas` | Tabelas descritivas | não |
| 4 | `04_regressao_cre` | Regressão CRE/Mundlak | não |
| 5 | `05_robustez` | Bateria de robustez | não |
| 6 | `06_auditoria` | Recomputa o funil e exporta os 4 modelos | sim |
| 7 | `07_figuras` | Figuras do trabalho | usa o funil da fase 6 |

**Dois modos de uso:**

- **Sem baixar nada** — como o painel já está versionado, as fases **3, 4 e 5** rodam
  direto (estatísticas, regressão, robustez):
  ```powershell
  python run.py 3 ; python run.py 4 ; python run.py 5
  ```
- **Do zero** — com os 8 `.zip` em `DB1C/`, `python run.py all` refaz tudo, desde a
  filtragem até as figuras.

A base bruta em `DB1C/` **nunca é alterada**: cada fase só grava arquivos novos.

---

## 4. O que sai

- `dados/processado/db1c_AAAAMM.parquet` — 8 meses filtrados (intermediários, não versionados)
- `dados/painel_rota_mes.{parquet,csv}` — painel final, 1 linha por rota×mês
- `dados/estatisticas/*.csv` — descritivas e DP por faixa de HHI
- `dados/regressao/` — coeficientes, relatório e robustez
- `dados/auditoria/` — funil recomputado e coeficientes dos 4 modelos
- `figuras/*.png` — funil, distribuições e concentração × prêmio

---

## 5. Estrutura

```
run.py                     # ponto de entrada único
scripts/
  pipeline_db1c.py         # filtros + montagem do painel (lógica pura)
  analise_cre.py           # estimação CRE/Mundlak (lógica pura)
  robustez_lib.py          # robustez (lógica pura)
  01..07_*.py              # as 7 fases (I/O + chamada da lógica)
dados/                     # saídas versionadas
figuras/                   # figuras
```

**Nenhum tratamento de dados ocorre fora de `scripts/`.** O pipeline é determinístico:
rodar do zero reproduz os mesmos arquivos byte a byte.
