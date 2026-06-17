# Lógica pura da bateria de robustez do modelo CRE/Mundlak (sem I/O).
# Importa, em modo leitura, as funções já existentes em analise_cre.py.
import numpy as np
import pandas as pd

from analise_cre import adicionar_variaveis, adicionar_termos_mundlak

# Regressores do desenho CRE de uma via (within-between), reaproveitado nos blocos.
BASE_CRE = ["hhi_within", "hhi_mean", "log_pax_within", "log_pax_mean", "log_dist_mean"]


def preparar(df):
    # Acrescenta prêmio, logs, termos de Mundlak e a distância como média de rota.
    d = adicionar_termos_mundlak(adicionar_variaveis(df))
    d["log_dist_mean"] = d.groupby("rota")["log_dist"].transform("mean")
    return d


def nivel_rota(df):
    # Colapsa para uma linha por rota (médias), base dos testes de forma funcional.
    d = adicionar_variaveis(df)
    g = d.groupby("rota").agg(
        premium=("premium", "mean"), hhi=("hhi", "mean"),
        log_pax=("log_pax", "mean"), log_dist=("log_dist", "mean"),
        n_carriers=("n_carriers", "mean"),
    ).reset_index()
    g["hhi_sq"] = g["hhi"] ** 2
    g["monop"] = (g["hhi"] >= 0.9999).astype(float)
    g["cat_carriers"] = np.where(g["n_carriers"] < 1.5, "1",
                                 np.where(g["n_carriers"] < 2.5, "2", "3mais"))
    return g


def filtrar_finas(df, min_pax=0, min_janela=0):
    # Mantém observações com passageiros e registros por janela acima dos pisos.
    m = (df["pax_total"] >= min_pax) & (np.minimum(df["n_21AP"], df["n_91UP"]) >= min_janela)
    return df[m].copy()


def winsorizar(s, p=0.01):
    # Apara as caudas da série nos percentis p e 1-p.
    lo, hi = s.quantile(p), s.quantile(1 - p)
    return s.clip(lo, hi)


def vif(X):
    # Fator de inflação de variância de cada coluna: 1/(1-R²) da regressão da coluna
    # sobre as demais. Detecta colinearidade entre os termos do desenho.
    cols = list(X.columns)
    M = X.values.astype(float)
    out = {}
    for j, c in enumerate(cols):
        y = M[:, j]
        Z = np.delete(M, j, axis=1)
        Z = np.column_stack([np.ones(len(Z)), Z])
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        resid = y - Z @ beta
        ss_res = float((resid ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        out[c] = float(1 / (1 - r2)) if r2 < 1 else float("inf")
    return out
