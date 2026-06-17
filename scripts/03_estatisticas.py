# Gera tabelas de estatísticas descritivas do painel rota x mês em CSV.
# Lê dados/painel_rota_mes.parquet e escreve dados/estatisticas/*.csv.
# Organiza em torno das duas perguntas do estudo:
#   (1) existe discriminação de preço?  (2) concentração afeta a discriminação?
# Genérico: funciona com 1 ou N meses (toda tabela traz a coluna do mês).
from pathlib import Path

import numpy as np
import pandas as pd

PAINEL = Path("dados/painel_rota_mes.parquet")
DIR_OUT = Path("dados/estatisticas")

COLS_DESC = ["pax_total", "n_carriers", "hhi", "preco_21AP", "preco_2290",
             "preco_91UP", "dp", "dp_rel", "dist_media"]

# Faixas fixas de HHI; cortes automáticos não funcionam porque a maioria das rotas é monopólio (hhi==1). Nesse sentido, fixamos as faixas
FAIXAS_HHI = [0, 0.4, 0.6, 0.8, 0.9999, 1.0001]
ROTULOS_HHI = ["<0.4 (competitivo)", "0.4-0.6", "0.6-0.8", "0.8-1.0", "=1.0 (monopolio)"]


def resumo_por_mes(d):
    # Construímos indicadores-chave por mês
    linhas = []
    for (ano, mes), g in d.groupby(["ano", "mes"]):
        linhas.append({
            "ano": ano, "mes": mes,
            "n_rotas": len(g),
            "pax_total": int(g["pax_total"].sum()),
            "pct_monopolio": round((g["hhi"] == 1).mean() * 100, 2),
            "hhi_medio": round(g["hhi"].mean(), 4),
            "preco_21AP_medio": round(g["preco_21AP"].mean(), 2),
            "preco_91UP_medio": round(g["preco_91UP"].mean(), 2),
            "dp_medio": round(g["dp"].mean(), 2),
            "dp_mediano": round(g["dp"].median(), 2),
            "dp_rel_medio": round(g["dp_rel"].mean(), 4),
            "dp_rel_mediano": round(g["dp_rel"].median(), 4),
            "pct_dp_positivo": round((g["dp"] > 0).mean() * 100, 2),
            "corr_hhi_dp": round(g["hhi"].corr(g["dp"]), 4),
            "corr_hhi_dp_rel": round(g["hhi"].corr(g["dp_rel"]), 4),
        })
    return pd.DataFrame(linhas)


def descritivas(d):
    # describe() das colunas-chave e do prêmio em log, juntando todos os meses.
    d = d.copy()
    d["premio"] = np.log(d["preco_21AP"] / d["preco_91UP"])
    t = d[COLS_DESC + ["premio"]].describe().round(3)
    t.index.name = "estatistica"
    return t.reset_index()


def composicao_meses(d):
    # Distribuição das rotas pelo nº de meses (rota×mês) em que são observadas.
    n_por_rota = d.groupby("rota").size()
    tab = (n_por_rota.value_counts().sort_index()
           .rename_axis("n_meses").reset_index(name="n_rotas"))
    tab["participacao_pct"] = (tab["n_rotas"] / tab["n_rotas"].sum() * 100).round(2)
    return tab


def dp_por_faixa_hhi_pooled(d):
    # Faixas de concentração juntando todos os meses. Usamos o prêmio em log e a mediana do prêmio relativo, que aguenta as caudas das rotas cujo preço antecipado médio fica perto de zero.
    d = d.copy()
    d["premio"] = np.log(d["preco_21AP"] / d["preco_91UP"])
    d["faixa_hhi"] = pd.cut(d["hhi"], FAIXAS_HHI, labels=ROTULOS_HHI)
    n = len(d)
    return d.groupby("faixa_hhi", observed=True).agg(
        n_rotas=("dp", "size"),
        hhi_medio=("hhi", "mean"),
        premio_medio=("premio", "mean"),
        dp_rel_mediano=("dp_rel", "median"),
        pct_dp_positivo=("dp", lambda s: (s > 0).mean() * 100),
    ).round(3).assign(
        participacao_pct=lambda t: (t["n_rotas"] / n * 100).round(2)
    ).reset_index()


def dp_por_faixa_hhi(d):
    d = d.copy()
    d["faixa_hhi"] = pd.cut(d["hhi"], FAIXAS_HHI, labels=ROTULOS_HHI)
    return d.groupby(["ano", "mes", "faixa_hhi"], observed=True).agg(
        n_rotas=("dp", "size"),
        hhi_medio=("hhi", "mean"),
        dp_medio=("dp", "mean"),
        dp_rel_medio=("dp_rel", "mean"),
        pct_dp_positivo=("dp", lambda s: (s > 0).mean() * 100),
    ).round(3).reset_index()


def dp_por_n_carriers(d):
    return d.groupby(["ano", "mes", "n_carriers"]).agg(
        n_rotas=("dp", "size"),
        dp_medio=("dp", "mean"),
        dp_rel_medio=("dp_rel", "mean"),
        pct_dp_positivo=("dp", lambda s: (s > 0).mean() * 100),
    ).round(3).reset_index()


def main():
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(PAINEL)
    tabelas = {
        "resumo_por_mes": resumo_por_mes(d),
        "descritivas": descritivas(d),
        "composicao_meses": composicao_meses(d),
        "dp_por_faixa_hhi": dp_por_faixa_hhi(d),
        "dp_por_faixa_hhi_pooled": dp_por_faixa_hhi_pooled(d),
        "dp_por_n_carriers": dp_por_n_carriers(d),
    }
    for nome, t in tabelas.items():
        t.to_csv(DIR_OUT / f"{nome}.csv", index=False, encoding="utf-8")
    return f"{len(tabelas)} tabelas -> {DIR_OUT}/"


if __name__ == "__main__":
    main()
