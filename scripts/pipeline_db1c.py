# Lógica de domínio do pipeline DB1C. Sem I/O.
import numpy as np
import pandas as pd

# Traduz os nomes da base para nomes mais simples utilizados no código
COLMAP = {
    "RpYear": "ano",
    "RpMonth": "mes",
    "CouponSeg": "cupons",
    "TotalAmt": "total",
    "TaxAmt": "tax",
    "NumPax": "numpax",
    "PurWinGrp": "janela",
    "WAC_1": "wac_o",
    "CityMktID_1": "citymkt_o",
    "Apt_1": "apt_o",
    "MktCarrier_1": "carrier",
    "Coupon_SegDist_1": "dist",
    "CityWAC_2": "wac_d",
    "CityMktID_2": "citymkt_d",
    "Apt_2": "apt_d",
    "TripBk19_7_2": "trip_break",
}
# Selecionamos as 16 colunas de interesse (já que só queremos rotas diretas)
COLS_PARQUET = list(COLMAP)

# CONUS = 48 estados contíguos + DC. Exclui {1 AK, 2 HI, 3 PR, 4 VI, 5 Pacífico}.
CONUS_WAC = frozenset({
    11, 12, 13, 14, 15, 16,
    21, 22, 23,
    31, 32, 33, 34, 35, 36, 37, 38, 39,
    41, 42, 43, 44, 45,
    51, 52, 53, 54,
    61, 62, 63, 64, 65, 66, 67,
    71, 72, 73, 74,
    81, 82, 83, 84, 85, 86, 87, 88,
    91, 92, 93,
})

JANELAS = ("21AP", "2290", "91UP")


def aplicar_filtros(df):
    # Aplicamos os filtros em ordem e contamos quantas linhas restam para cada filtragem
    contagens = [("bruto", len(df))]

    df = df[df["cupons"] == 1]
    contagens.append(("cupons==1", len(df)))

    df = df[df["trip_break"] == "X"]
    contagens.append(("trip_break=='X'", len(df)))

    df = df[df["wac_o"].isin(CONUS_WAC) & df["wac_d"].isin(CONUS_WAC)]
    contagens.append(("conus_od", len(df)))

    df = df[df["total"].notna() & df["tax"].notna()]
    contagens.append(("preco_nao_nulo", len(df)))

    # Tarifa líquida = total - tax. Quando dá zero, o bilhete foi premiado (milhas)
    # ou cortesia: não é preço de mercado e distorceria o DP, então cortamos.
    df = df[(df["total"] - df["tax"]) > 0]
    contagens.append(("tarifa_positiva", len(df)))

    df = df[df["janela"].isin(JANELAS)]
    contagens.append(("janela_valida", len(df)))

    return df.copy(), contagens


def chave_rota(citymkt_o, citymkt_d):
    # Rota não-direcional: par ordenado (a <= b).
    if citymkt_o <= citymkt_d:
        return citymkt_o, citymkt_d
    return citymkt_d, citymkt_o


def hhi_grupo(pax_por_carrier):
    # HHI = soma dos quadrados das participações de passageiros.
    total = pax_por_carrier.sum()
    shares = pax_por_carrier / total
    return float((shares ** 2).sum())


def montar_painel(df):
    # Agregamos os bilhetes em um painel por rota x mês, para auxílio na visibilidade, regressão e tratamento dos dados.
    df = df.copy()
    # Rota não-direcional (vetorizado).
    df["citymkt_a"] = np.minimum(df["citymkt_o"], df["citymkt_d"])
    df["citymkt_b"] = np.maximum(df["citymkt_o"], df["citymkt_d"])
    # Criamos um numerador da média de preços ponderada por passageiros (construído de forma robusta para futuras estimações no caso numpax > 1)
    df["preco_x_pax"] = df["preco"] * df["numpax"]
    g = ["citymkt_a", "citymkt_b", "ano", "mes"]

    # HHI: share de passageiros por carrier, somado ao quadrado.
    pc = df.groupby(g + ["carrier"], as_index=False)["numpax"].sum()
    tot = pc.groupby(g)["numpax"].transform("sum")
    pc["share2"] = (pc["numpax"] / tot) ** 2
    hhi = pc.groupby(g)["share2"].sum().rename("hhi")

    # Base por rota x mês.
    base = df.groupby(g).agg(
        pax_total=("numpax", "sum"),
        n_carriers=("carrier", "nunique"),
        dist_media=("dist", "mean"),
    )

    # Preço médio ponderado e contagem por janela.
    pj = df.groupby(g + ["janela"]).agg(
        soma_pp=("preco_x_pax", "sum"),
        soma_pax=("numpax", "sum"),
        n=("preco", "size"),
    )
    pj["preco"] = pj["soma_pp"] / pj["soma_pax"]
    preco_wide = pj["preco"].unstack("janela")
    n_wide = pj["n"].unstack("janela")

    painel = base.join(hhi).join(
        preco_wide.rename(columns={
            "21AP": "preco_21AP", "2290": "preco_2290", "91UP": "preco_91UP",
        })
    ).join(
        n_wide.rename(columns={
            "21AP": "n_21AP", "2290": "n_2290", "91UP": "n_91UP",
        })
    )

    # Garante as colunas das 3 janelas mesmo se alguma não ocorrer.
    for c in ["preco_21AP", "preco_2290", "preco_91UP"]:
        if c not in painel:
            painel[c] = np.nan
    for c in ["n_21AP", "n_2290", "n_91UP"]:
        if c not in painel:
            painel[c] = 0
        painel[c] = painel[c].fillna(0).astype(int)

    # Só entram rotas × mês com as duas janelas extremas (21AP e 91UP) presentes.
    painel = painel[(painel["n_21AP"] >= 1) & (painel["n_91UP"] >= 1)].copy()

    painel["dp"] = painel["preco_21AP"] - painel["preco_91UP"]
    painel["dp_rel"] = painel["dp"] / painel["preco_91UP"]

    painel = painel.reset_index()
    painel["rota"] = painel["citymkt_a"].astype(str) + "-" + painel["citymkt_b"].astype(str)

    cols = [
        "rota", "citymkt_a", "citymkt_b", "ano", "mes",
        "pax_total", "n_carriers", "hhi",
        "preco_21AP", "preco_2290", "preco_91UP",
        "n_21AP", "n_2290", "n_91UP",
        "dp", "dp_rel", "dist_media",
    ]
    return painel[cols]
