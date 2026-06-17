# Orquestra a estimação CRE/Mundlak (within-between) sobre o painel rota×mês.
# Lê dados/painel_rota_mes.{parquet,csv}; escreve dados/regressao/{csv,md}.
# Prova de sanidade: β_within (CRE) == coef de HHI no FE (PanelOLS).
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects, BetweenOLS

from analise_cre import (
    adicionar_variaveis, adicionar_termos_mundlak, montar_design,
    montar_tabela_md, montar_relatorio_md,
)

PAINEL_PARQUET = Path("dados/painel_rota_mes.parquet")
PAINEL_CSV = Path("dados/painel_rota_mes.csv")
DIR_OUT = Path("dados/regressao")


def carregar_painel():
    # Usamos o parquet quando existe; senão, lê o CSV no repositório (deixamos em csv para ser mais visualizável).
    if PAINEL_PARQUET.exists():
        return pd.read_parquet(PAINEL_PARQUET)
    return pd.read_csv(PAINEL_CSV)


def _preparar(df):
    return adicionar_termos_mundlak(adicionar_variaveis(df))


def estimar_cre_df(df):
    # Estima o modelo within-between por OLS, com erros agrupados por rota.
    d = _preparar(df)
    y, X, groups = montar_design(d)
    fit = sm.OLS(y.astype(float), X.astype(float)).fit(
        cov_type="cluster", cov_kwds={"groups": groups})

    def trio(nome):
        return (float(fit.params[nome]), float(fit.bse[nome]), float(fit.pvalues[nome]))

    # Teste de Mundlak: within == between (π = 0) para o HHI e conjunto.
    t_hhi = fit.wald_test("hhi_within = hhi_mean", use_f=False, scalar=True)
    t_conj = fit.wald_test(
        "hhi_within = hhi_mean, log_pax_within = log_pax_mean", use_f=False, scalar=True)

    # Conta as rotas que identificam o within. FIltro: presentes em ≥2 meses e com HHI variando.
    g = d.groupby("rota")["hhi"]
    n_within = int(((g.transform("count") > 1) & (g.transform("std").fillna(0) > 0))
                   .groupby(d["rota"]).first().sum())

    return {
        "re": {}, "fe": {},
        "cre": {
            "hhi_within": trio("hhi_within"), "hhi_between": trio("hhi_mean"),
            "log_pax_within": trio("log_pax_within"), "log_pax_between": trio("log_pax_mean"),
            "log_dist": trio("log_dist_mean"),
        },
        "mundlak": {"stat": float(t_hhi.statistic), "p": float(t_hhi.pvalue)},
        "mundlak_conjunto": {"stat": float(t_conj.statistic), "p": float(t_conj.pvalue)},
        "n_obs": int(len(d)), "n_rotas": int(d["rota"].nunique()),
        "n_rotas_within": n_within, "r2_overall": float(fit.rsquared),
        "_fit": fit,
    }


def estimar_fe_hhi(df):
    # FE de painel de UMA VIA (entidade=rota). Retorna o coef de HHI, que por construção
    # (identidade de Mundlak) é igual ao β_within do CRE. Sem efeitos de tempo: o CRE
    # também é de uma via, então isso mantém a equivalência exata em painel desbalanceado.
    # Inclui log_pax apenas se tiver variação within (regressores absorvidos causam erro).
    d = adicionar_variaveis(df)
    within_std = d.groupby("rota")["log_pax"].std().fillna(0)
    log_pax_varies = (within_std > 0).any()
    controles = "hhi + log_pax" if log_pax_varies else "hhi"
    formula = f"premium ~ 1 + {controles} + EntityEffects"
    d_idx = d.set_index(["rota", "mes"])
    mod = PanelOLS.from_formula(formula, data=d_idx)
    fe = mod.fit(cov_type="clustered", cluster_entity=True)
    return float(fe.params["hhi"])


def estimar_re(df):
    # RE para contraste (coeficiente único). Termos overall + log_dist, de uma via.
    d = adicionar_variaveis(df).set_index(["rota", "mes"])
    mod = RandomEffects.from_formula(
        "premium ~ 1 + hhi + log_pax + log_dist", data=d)
    re = mod.fit(cov_type="clustered", cluster_entity=True)

    def trio(nome):
        return (float(re.params[nome]), float(re.std_errors[nome]), float(re.pvalues[nome]))

    return {"hhi": trio("hhi"), "log_pax": trio("log_pax"), "log_dist": trio("log_dist")}


def estimar_be(df):
    # BetweenOLS: regride as MÉDIAS de rota (colapsa o tempo). Coluna (4) da tabela.
    # Não tem dummies de mês (o tempo é colapsado) — é o between "puro" para contraste.
    d = adicionar_variaveis(df).set_index(["rota", "mes"])
    mod = BetweenOLS.from_formula("premium ~ 1 + hhi + log_pax + log_dist", data=d)
    be = mod.fit(reweight=True)

    def trio(nome):
        return (float(be.params[nome]), float(be.std_errors[nome]), float(be.pvalues[nome]))

    return {"hhi": trio("hhi"), "log_pax": trio("log_pax"), "log_dist": trio("log_dist")}


def montar_resultados(df):
    # Reúne os quatro modelos (CRE + FE + RE + BE) num dicionário para as tabelas e o relatório.
    r = estimar_cre_df(df)
    coef_fe = estimar_fe_hhi(df)
    # FE: reaproveita os pares (coef, ep, p) do within do CRE para log_pax; HHI vem do FE.
    r["fe"] = {"hhi": (coef_fe, r["cre"]["hhi_within"][1], r["cre"]["hhi_within"][2]),
               "log_pax": r["cre"]["log_pax_within"]}
    r["re"] = estimar_re(df)
    r["be"] = estimar_be(df)
    return r


def main():
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    df = carregar_painel()
    r = montar_resultados(df)

    # Sanidade: β_within (CRE) == β_FE.
    assert np.isclose(r["cre"]["hhi_within"][0], r["fe"]["hhi"][0], atol=1e-6), \
        "β_within (CRE) divergiu do FE — design mal montado"

    # CSV de coeficientes (forma bruta do fit pooled).
    fit = r.pop("_fit")
    coefs = pd.DataFrame({
        "termo": fit.params.index, "coef": fit.params.values,
        "ep": fit.bse.values, "t": fit.tvalues.values, "p": fit.pvalues.values,
    })
    coefs.to_csv(DIR_OUT / "cre_coeficientes.csv", index=False, encoding="utf-8")

    # CSV de resumo (within/between/Mundlak/N/R²).
    resumo = pd.DataFrame([
        {"metrica": "hhi_within (β_w = FE)", "valor": r["cre"]["hhi_within"][0],
         "ep": r["cre"]["hhi_within"][1], "p": r["cre"]["hhi_within"][2]},
        {"metrica": "hhi_between (β_b)", "valor": r["cre"]["hhi_between"][0],
         "ep": r["cre"]["hhi_between"][1], "p": r["cre"]["hhi_between"][2]},
        {"metrica": "pi (β_b - β_w)",
         "valor": r["cre"]["hhi_between"][0] - r["cre"]["hhi_within"][0], "ep": None, "p": None},
        {"metrica": "teste_mundlak_chi2", "valor": r["mundlak"]["stat"], "ep": None,
         "p": r["mundlak"]["p"]},
        {"metrica": "n_obs", "valor": r["n_obs"], "ep": None, "p": None},
        {"metrica": "n_rotas", "valor": r["n_rotas"], "ep": None, "p": None},
        {"metrica": "n_rotas_within", "valor": r["n_rotas_within"], "ep": None, "p": None},
        {"metrica": "r2_overall", "valor": r["r2_overall"], "ep": None, "p": None},
    ])
    resumo.to_csv(DIR_OUT / "cre_resumo.csv", index=False, encoding="utf-8")

    # Relatório acadêmico.
    (DIR_OUT / "relatorio_cre.md").write_text(montar_relatorio_md(r), encoding="utf-8")

    return (f"n_obs={r['n_obs']} n_rotas={r['n_rotas']} "
            f"n_rotas_within={r['n_rotas_within']} | "
            f"hhi_between={r['cre']['hhi_between'][0]:.4f} "
            f"(p={r['cre']['hhi_between'][2]:.1e}) "
            f"hhi_within={r['cre']['hhi_within'][0]:.4f} "
            f"mundlak_p={r['mundlak']['p']:.3f}")


if __name__ == "__main__":
    main()
