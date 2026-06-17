# Gera as figuras do trabalho acadêmico a partir do painel rota×mês e exporta, para
# cada figura, os dados que a produziram em dados/figuras/*.csv. Sem efeito no pipeline.
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR_OUT = Path("figuras")
DIR_DADOS = Path("dados/figuras")
PAINEL = Path("dados/painel_rota_mes.parquet")
FUNIL_AUDITORIA = Path("dados/auditoria/funil.csv")
RESUMO_REGRESSAO = Path("dados/regressao/cre_resumo.csv")

# Rótulos amigáveis para as etapas técnicas do funil (coluna 'etapa' da auditoria).
ROTULOS_FUNIL = {
    "bruto": "Bruto",
    "cupons==1": "1 cupom",
    "trip_break=='X'": "Doméstico puro",
    "conus_od": "Origem e destino no CONUS",
    "preco_nao_nulo": "Preço não nulo",
    "tarifa_positiva": "Tarifa positiva",
    "janela_valida": "Janela válida",
}

MESES_PT = {1: "janeiro", 2: "fevereiro", 3: "março", 4: "abril", 5: "maio",
            6: "junho", 7: "julho", 8: "agosto", 9: "setembro", 10: "outubro",
            11: "novembro", 12: "dezembro"}


def periodo_str(df):
    # Monta o intervalo a partir dos meses do painel.
    chaves = sorted(set(zip(df["ano"], df["mes"])))
    (a0, m0), (a1, m1) = chaves[0], chaves[-1]
    return f"{MESES_PT[m0]} de {a0} a {MESES_PT[m1]} de {a1}"


def coef_entre_rotas():
    # Lê a inclinação entre rotas (β_b do HHI) do resumo da regressão.
    r = pd.read_csv(RESUMO_REGRESSAO)
    sel = r.loc[r["metrica"] == "hhi_between (β_b)", "valor"]
    if sel.empty:
        raise KeyError("métrica 'hhi_between (β_b)' não encontrada em cre_resumo.csv "
                       "— verifique a saída de 04_regressao_cre.py")
    return float(sel.iloc[0])


def carregar():
    df = pd.read_parquet(PAINEL)
    df["premio"] = np.log(df["preco_21AP"] / df["preco_91UP"])
    return df


def fig_funil(periodo):
    # Lê o funil que a auditoria (fase 6) recomputou.
    if not FUNIL_AUDITORIA.exists():
        raise FileNotFoundError(
            f"{FUNIL_AUDITORIA} não existe — rode 06_auditoria.py antes de 07_figuras.py")
    if FUNIL_AUDITORIA.stat().st_mtime < PAINEL.stat().st_mtime:
        raise RuntimeError(
            f"{FUNIL_AUDITORIA} é mais antigo que o painel — rode 06_auditoria.py "
            "para recomputar o funil antes de gerar as figuras")
    aud = pd.read_csv(FUNIL_AUDITORIA)
    rot = [ROTULOS_FUNIL.get(e, e) for e in aud["etapa"]]
    val = list(aud["bilhetes_restantes"])
    pd.DataFrame({"etapa": rot, "bilhetes": val}).to_csv(
        DIR_DADOS / "funil.csv", index=False, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = range(len(val))
    ax.barh(list(y), [v / 1e6 for v in val], color="#3b6ea5")
    ax.set_yticks(list(y))
    ax.set_yticklabels(rot)
    ax.invert_yaxis()
    ax.set_xlabel("Bilhetes (milhões)")
    ax.set_title(f"Funil de amostra: filtros aplicados ({periodo})")
    for i, v in enumerate(val):
        ax.text(v / 1e6 + 0.6, i, f"{v/1e6:.1f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(DIR_OUT / "fig_funil.png", dpi=130)
    plt.close(fig)


def fig_hist_concentracao(df):
    fig, ax = plt.subplots(figsize=(7, 4))
    contagem, bordas = np.histogram(df["hhi"], bins=40)
    ax.hist(df["hhi"], bins=bordas, color="#3b6ea5", edgecolor="white")
    pd.DataFrame({"limite_inferior": bordas[:-1], "limite_superior": bordas[1:],
                  "contagem": contagem}).to_csv(
        DIR_DADOS / "hist_concentracao.csv", index=False, encoding="utf-8")
    ax.set_xlabel("Índice de concentração de mercado (0 a 1)")
    ax.set_ylabel("Observações de rota e mês")
    ax.set_title("Distribuição da concentração de mercado")
    pct_mono = (df["hhi"] >= 0.9999).mean() * 100
    ax.text(0.55, ax.get_ylim()[1] * 0.85,
            f"Monopólio (concentração = 1): {pct_mono:.1f}%", fontsize=9)
    fig.tight_layout()
    fig.savefig(DIR_OUT / "fig_concentracao.png", dpi=130)
    plt.close(fig)


def fig_hist_premio(df):
    fig, ax = plt.subplots(figsize=(7, 4))
    # Limitamos a faixa mostrada para não criar um pico falso.
    p = df["premio"][(df["premio"] >= -1.0) & (df["premio"] <= 2.0)]
    contagem, bordas = np.histogram(p, bins=50)
    ax.hist(p, bins=bordas, color="#a5673b", edgecolor="white")
    pd.DataFrame({"limite_inferior": bordas[:-1], "limite_superior": bordas[1:],
                  "contagem": contagem}).to_csv(
        DIR_DADOS / "hist_premio.csv", index=False, encoding="utf-8")
    ax.axvline(0, color="black", lw=1, ls="--")
    ax.set_xlabel("Prêmio de antecedência (log da razão entre preço de última hora e antecipado)")
    ax.set_ylabel("Observações de rota e mês")
    ax.set_title("Distribuição do prêmio de antecedência (eixo truncado)")
    pct_pos = (df["premio"] > 0).mean() * 100
    ax.text(0.9, ax.get_ylim()[1] * 0.85, f"Prêmio positivo: {pct_pos:.1f}%", fontsize=9)
    fig.tight_layout()
    fig.savefig(DIR_OUT / "fig_premio.png", dpi=130)
    plt.close(fig)


def fig_concentracao_premio(df):
    # Comparação entre rotas: colapsa para médias de rota e agrupa a concentração em faixas
    g = df.groupby("rota").agg(hhi=("hhi", "mean"), premio=("premio", "mean"))
    cortes = np.linspace(g["hhi"].min(), 1.0, 13)
    g["faixa"] = pd.cut(g["hhi"], cortes, include_lowest=True)
    binned = g.groupby("faixa", observed=True).agg(
        hhi=("hhi", "mean"), premio=("premio", "mean"), n=("premio", "size"))
    # Dados granulares (uma linha por rota, base do gráfico de dispersão) e os binados.
    g.reset_index()[["rota", "hhi", "premio"]].rename(
        columns={"hhi": "hhi_medio", "premio": "premio_medio"}).to_csv(
        DIR_DADOS / "concentracao_premio_rotas.csv", index=False, encoding="utf-8")
    binned.reset_index().rename(columns={
        "faixa": "faixa_concentracao", "hhi": "hhi_medio",
        "premio": "premio_medio", "n": "n_rotas"}).to_csv(
        DIR_DADOS / "concentracao_premio_binado.csv", index=False, encoding="utf-8")
    coef = coef_entre_rotas()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.scatter(binned["hhi"], binned["premio"], s=binned["n"] / 3,
               color="#3b6ea5", alpha=0.8, label="Médias por faixa (área ∝ nº de rotas)")
    # Inclinação estimada entre rotas (β_b do HHI), ancorada na média global.
    x = np.array([g["hhi"].min(), 1.0])
    y0 = g["premio"].mean() - coef * g["hhi"].mean()
    ax.plot(x, y0 + coef * x, color="#a5673b", lw=2,
            label=f"Inclinação estimada entre rotas ({coef:.2f})".replace(".", ","))
    ax.set_xlabel("Concentração média da rota")
    ax.set_ylabel("Prêmio de antecedência médio da rota")
    ax.set_title("Concentração e prêmio de antecedência: comparação entre rotas")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIR_OUT / "fig_concentracao_premio.png", dpi=130)
    plt.close(fig)


def main():
    DIR_OUT.mkdir(exist_ok=True)
    DIR_DADOS.mkdir(parents=True, exist_ok=True)
    df = carregar()
    fig_funil(periodo_str(df))
    fig_hist_concentracao(df)
    fig_hist_premio(df)
    fig_concentracao_premio(df)
    return f"4 figuras -> {DIR_OUT}/ | dados das figuras -> {DIR_DADOS}/"


if __name__ == "__main__":
    main()
