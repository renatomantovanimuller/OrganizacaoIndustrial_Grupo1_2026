# Bateria de robustez do modelo CRE/Mundlak. Lê dados/painel_rota_mes.{parquet,csv}
# e escreve dados/regressao/robustez.csv. Não altera nenhum script existente.
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from robustez_lib import (
    preparar, nivel_rota, filtrar_finas, winsorizar, vif, BASE_CRE,
)

PAINEL_PARQUET = Path("dados/painel_rota_mes.parquet")
PAINEL_CSV = Path("dados/painel_rota_mes.csv")
DIR_OUT = Path("dados/regressao")


def carregar_painel():
    if PAINEL_PARQUET.exists():
        return pd.read_parquet(PAINEL_PARQUET)
    return pd.read_csv(PAINEL_CSV)


def estimar(y, X, weights=None, grupos=None):
    # OLS (ou WLS se houver pesos), com erros agrupados se grupos for dado, senão HC1.
    Xc = sm.add_constant(X.astype(float), has_constant="add")
    yv = y.astype(float).reset_index(drop=True)
    Xc = Xc.reset_index(drop=True)
    if weights is not None:
        modelo = sm.WLS(yv, Xc, weights=weights.astype(float).reset_index(drop=True))
    else:
        modelo = sm.OLS(yv, Xc)
    if grupos is not None:
        return modelo.fit(cov_type="cluster",
                          cov_kwds={"groups": grupos.reset_index(drop=True)})
    return modelo.fit(cov_type="HC1")


def _linha(bloco, esp, termo, fit, nome, n_rotas):
    return {"bloco": bloco, "especificacao": esp, "termo": termo,
            "valor": float(fit.params[nome]), "ep": float(fit.bse[nome]),
            "p": float(fit.pvalues[nome]), "n_obs": int(fit.nobs), "n_rotas": n_rotas}


def bloco_a(df):
    # Forma funcional da concentração, no nível de rota (comparação entre rotas).
    g = nivel_rota(df)
    nr = len(g)
    out = []
    f = estimar(g["premium"], g[["hhi", "log_pax", "log_dist"]])
    out.append(_linha("A_forma", "linear", "concentracao", f, "hhi", nr))
    f = estimar(g["premium"], g[["hhi", "hhi_sq", "log_pax", "log_dist"]])
    out.append(_linha("A_forma", "quadratica", "concentracao", f, "hhi", nr))
    out.append(_linha("A_forma", "quadratica", "concentracao_quad", f, "hhi_sq", nr))
    f = estimar(g["premium"], g[["hhi", "monop", "log_pax", "log_dist"]])
    out.append(_linha("A_forma", "monop_dummy", "concentracao", f, "hhi", nr))
    out.append(_linha("A_forma", "monop_dummy", "monopolio", f, "monop", nr))
    dcat = pd.get_dummies(g["cat_carriers"], prefix="carr", drop_first=True).astype(float)
    X = pd.concat([dcat.reset_index(drop=True),
                   g[["log_pax", "log_dist"]].reset_index(drop=True)], axis=1)
    f = estimar(g["premium"], X)
    for c in dcat.columns:
        out.append(_linha("A_forma", "num_companhias", c, f, c, nr))
    return out


def bloco_b(df):
    # Sensibilidade a rotas finas: pisos de passageiros/registros e winsorização.
    out = []
    specs = [("completa", df),
             ("pax>=50", filtrar_finas(df, min_pax=50)),
             ("pax>=100", filtrar_finas(df, min_pax=100)),
             ("janela>=5", filtrar_finas(df, min_janela=5))]
    for nome, sub in specs:
        d = preparar(sub)
        f = estimar(d["premium"], d[BASE_CRE], grupos=d["rota"])
        out.append(_linha("B_finas", nome, "concentracao_entre", f, "hhi_mean",
                          d["rota"].nunique()))
    d = preparar(df)
    d["premium"] = winsorizar(d["premium"], 0.01)
    f = estimar(d["premium"], d[BASE_CRE], grupos=d["rota"])
    out.append(_linha("B_finas", "winsorizado", "concentracao_entre", f, "hhi_mean",
                      d["rota"].nunique()))
    return out


def bloco_c(df):
    # Ponderação: não ponderado versus ponderado por passageiros.
    d = preparar(df)
    nr = d["rota"].nunique()
    out = []
    f = estimar(d["premium"], d[BASE_CRE], grupos=d["rota"])
    out.append(_linha("C_peso", "nao_ponderado", "concentracao_entre", f, "hhi_mean", nr))
    f = estimar(d["premium"], d[BASE_CRE], weights=d["pax_total"], grupos=d["rota"])
    out.append(_linha("C_peso", "ponderado_pax", "concentracao_entre", f, "hhi_mean", nr))
    return out


def bloco_e(df):
    # Mesmo coeficiente, erros-padrão sob agrupamentos alternativos.
    d = preparar(df)
    nr = d["rota"].nunique()
    out = []
    f = estimar(d["premium"], d[BASE_CRE], grupos=d["rota"])
    out.append(_linha("E_inferencia", "cluster_rota", "concentracao_entre", f, "hhi_mean", nr))
    f = estimar(d["premium"], d[BASE_CRE], grupos=d["citymkt_a"])
    out.append(_linha("E_inferencia", "cluster_cidade_origem", "concentracao_entre", f, "hhi_mean", nr))
    f = estimar(d["premium"], d[BASE_CRE])
    out.append(_linha("E_inferencia", "robusto_hc1", "concentracao_entre", f, "hhi_mean", nr))
    return out


def bloco_f(df):
    # Estabilidade em subperíodos e fator de inflação de variância do desenho.
    # Subperíodos = trimestres de calendário (ano, mês), de modo a tratar corretamente
    # uma série que cruza o ano. Só entram os trimestres efetivamente presentes na base.
    out = []
    # 2026Q1 só tem jan e mar (fev não está na base)
    trimestres = [
        ("2025Q3", 2025, [7, 8, 9]),
        ("2025Q4", 2025, [10, 11, 12]),
        ("2026Q1 (sem fev)", 2026, [1, 2, 3]),
    ]
    for nome, ano, meses in trimestres:
        sub = df[(df["ano"] == ano) & (df["mes"].isin(meses))]
        if sub.empty:
            continue
        d = preparar(sub)
        f = estimar(d["premium"], d[BASE_CRE], grupos=d["rota"])
        out.append(_linha("F_estabilidade", nome, "concentracao_entre", f, "hhi_mean",
                          d["rota"].nunique()))
    d = preparar(df)
    for col, val in vif(d[BASE_CRE]).items():
        out.append({"bloco": "F_vif", "especificacao": "vif", "termo": col,
                    "valor": val, "ep": None, "p": None,
                    "n_obs": len(d), "n_rotas": d["rota"].nunique()})
    return out


def main():
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    df = carregar_painel()
    linhas = bloco_a(df) + bloco_b(df) + bloco_c(df) + bloco_e(df) + bloco_f(df)
    tab = pd.DataFrame(linhas)
    tab.to_csv(DIR_OUT / "robustez.csv", index=False, encoding="utf-8")
    return tab.to_string(index=False)


if __name__ == "__main__":
    main()
