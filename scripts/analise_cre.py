# Cérebro puro da estimação CRE/Mundlak (sem I/O).
import numpy as np
import pandas as pd

# Colunas time-varying que recebem o device de Mundlak (média da rota + desvio).
COLS_MUNDLAK = ("hhi", "log_pax")


def adicionar_variaveis(df):
    # Variável dependente = prêmio de última hora em log: log(preco_21AP/preco_91UP).
    # Adimensional, simétrica e cancela choques de nível da rota-mês. Logs nos controles.
    out = df.copy()
    out["premium"] = np.log(out["preco_21AP"] / out["preco_91UP"])
    out["log_pax"] = np.log(out["pax_total"])
    out["log_dist"] = np.log(out["dist_media"])
    return out


def adicionar_termos_mundlak(df, cols=COLS_MUNDLAK):
    # Para cada coluna time-varying: média da rota ({c}_mean) e desvio within ({c}_within).
    # A média é o device de Mundlak; o desvio é a parte "dentro da rota" (= FE).
    out = df.copy()
    g = out.groupby("rota")
    for c in cols:
        media = g[c].transform("mean")
        out[f"{c}_mean"] = media
        out[f"{c}_within"] = out[c] - media
    return out


def montar_design(df):
    # Monta (y, X, groups) na forma within-between (REWB), de UMA VIA (efeitos de
    # entidade via device de Mundlak):
    #   premium ~ const + [hhi_within + hhi_mean] + [log_pax_within + log_pax_mean]
    #             + log_dist_mean
    # Coef de *_within = efeito within (= FE); coef de *_mean = efeito between.
    # A distancia entra como MEDIA de rota (atributo entre rotas), e nao ha dummies de
    # mes: ambas as escolhas garantem que o coef de *_within seja EXATAMENTE o estimador
    # de efeitos fixos (identidade de Mundlak). Em painel desbalanceado, dummies de mes
    # cruas e a variacao within residual de log_dist quebrariam essa identidade exata.
    # A sazonalidade de nivel ja se cancela na razao de precos do premium.
    termos = []
    for c in COLS_MUNDLAK:
        termos += [f"{c}_within", f"{c}_mean"]
    X = df[termos].copy()
    X["log_dist_mean"] = df.groupby("rota")["log_dist"].transform("mean")
    X = X.reset_index(drop=True)
    X.insert(0, "const", 1.0)
    y = df["premium"].reset_index(drop=True)
    groups = df["rota"].reset_index(drop=True)
    return y, X, groups


def estrela(p):
    # Significância convencional: *** 1%, ** 5%, * 10%.
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def fmt_coef(trio):
    # trio = (coef, ep, p) -> "coef*** (ep)". Vazio vira "—".
    if trio is None:
        return "—"
    b, se, p = trio
    return f"{b:.4f}{estrela(p)} ({se:.4f})"


def montar_tabela_md(r):
    # Tabela publication-style de 4 colunas: (1) RE, (2) FE, (3) CRE within-between, (4) BE.
    re_, fe, cre, be = r["re"], r["fe"], r["cre"], r["be"]
    linhas = [
        "| Termo | (1) RE | (2) FE | (3) CRE within-between | (4) BE |",
        "|---|---|---|---|---|",
        f"| HHI (overall, RE) | {fmt_coef(re_.get('hhi'))} | — | — | — |",
        f"| HHI (within) | — | {fmt_coef(fe.get('hhi'))} | {fmt_coef(cre.get('hhi_within'))} | — |",
        f"| HHI (between) | — | — | {fmt_coef(cre.get('hhi_between'))} | {fmt_coef(be.get('hhi'))} |",
        f"| log(pax) (overall/within) | {fmt_coef(re_.get('log_pax'))} | {fmt_coef(fe.get('log_pax'))} | {fmt_coef(cre.get('log_pax_within'))} | {fmt_coef(be.get('log_pax'))} |",
        f"| log(pax) (between) | — | — | {fmt_coef(cre.get('log_pax_between'))} | — |",
        f"| log(dist) média | {fmt_coef(re_.get('log_dist'))} | absorvido | {fmt_coef(cre.get('log_dist'))} | {fmt_coef(be.get('log_dist'))} |",
        "| Heterogeneidade de rota | aleatória | efeitos fixos | médias (Mundlak) | colapsada |",
        f"| Observações | {r['n_obs']} | {r['n_obs']} | {r['n_obs']} | {r['n_rotas']} |",
        f"| Rotas | {r['n_rotas']} | {r['n_rotas']} | {r['n_rotas']} | {r['n_rotas']} |",
        f"| Rotas que identificam o within | — | {r['n_rotas_within']} | {r['n_rotas_within']} | — |",
        f"| Teste de Mundlak (within=between, χ²) | — | — | {r['mundlak']['stat']:.2f} (p={r['mundlak']['p']:.3f}) | — |",
    ]
    return "\n".join(linhas)


def ler_resultado(r):
    # Leitura baseada em regras sobre os sinais/significâncias reais.
    b_b, _, p_b = r["cre"]["hhi_between"]
    b_w, _, p_w = r["cre"]["hhi_within"]
    p_m = r["mundlak"]["p"]

    dir_b = "negativo" if b_b < 0 else "positivo"
    sig_b = "significativo a 5%" if p_b < 0.05 else "não significativo a 5%"
    if b_b < 0:
        sentido = ("mais concentração → MENOR prêmio de última hora; ou seja, rotas mais "
                   "competitivas discriminam MAIS — coerente com Borenstein & Rose (1994) e "
                   "contrário à hipótese inicial do estudo")
    else:
        sentido = ("mais concentração → MAIOR prêmio de última hora — coerente com a hipótese "
                   "inicial do estudo")

    sig_w = "não significativo a 5%" if p_w >= 0.05 else "significativo a 5%"
    # Triangulação só faz sentido se o within for distinguível de zero; caso contrário,
    # o sinal do ponto estimado é ruído e não corrobora nem contradiz o between.
    if p_w >= 0.05:
        triang = ("impreciso demais para distinguir de zero, então não corrobora "
                  "nem contradiz conclusivamente o between")
    elif (b_w < 0) == (b_b < 0):
        triang = "na mesma direção do between (corrobora a associação)"
    else:
        triang = "significativo e em direção oposta ao between (alerta de confundimento no between)"

    div = ("diferentes (rejeita-se within=between)" if p_m < 0.05
           else "indistinguíveis (não se rejeita within=between)")

    return (
        f"**Efeito between (destaque).** O coeficiente *between* do HHI é {dir_b} "
        f"(β_between = {b_b:.4f}, {sig_b}): {sentido}.\n\n"
        f"**Efeito within (diagnóstico, não efeito de interesse).** É {sig_w} "
        f"(β_within = {b_w:.4f}), como esperado pela estrutura grudada nos oito meses, pelo erro de "
        f"medida amostral e pela massa de monopólio. Seu ponto estimado está {triang}.\n\n"
        f"**Teste de Mundlak.** within e between são {div} (p={p_m:.3f}). Isso justifica preferir "
        f"o CRE ao RE: o coeficiente único do RE seria uma média enviesada dos dois canais."
    )


# Texto estático, derivado da spec (seções não-numéricas).
_MODELO_TXT = (
    "Estima-se, sobre o painel rota×mês (jul/2025–mar/2026, sem fevereiro de 2026), o modelo Correlated Random Effects "
    "(Mundlak) na forma within-between, de uma via (efeitos de entidade=rota):\n\n"
    "`premium_it = β_w·(HHI_it − HHĪ_i) + β_b·HHĪ_i + δ_w·(logpax_it − logpax‾_i) + "
    "δ_b·logpax‾_i + θ·log(dist)‾_i + a_i + u_it`\n\n"
    "onde `premium_it = log(preco_21AP/preco_91UP)` é o prêmio de última hora. "
    "Estimação por OLS pooled aumentado, com erros-padrão **agrupados por rota**. "
    "A distância entra como média de rota (atributo entre rotas). Não há dummies de mês: "
    "a sazonalidade de nível se cancela na razão de preços, e a forma de uma via garante "
    "que `β_w` seja **exatamente** o estimador de efeitos fixos (identidade de Mundlak). "
    "`β_w` é o efeito *dentro da rota*; `β_b` é o efeito *entre rotas* — o destaque."
)

_LIMITACOES_TXT = (
    "- O **efeito between (destaque) não é purgado de heterogeneidade não-observada da rota** "
    "(hub, lazer, elasticidade-base): é **associação condicional, não causa**.\n"
    "- O **efeito within é fraco e atenuado** por erro de medida amostral (DB1C 40%) e pela massa "
    "de monopólio (>54% das rotas têm HHI=1, sem variação temporal). Não se lê 'within pequeno' "
    "como 'efeito causal nulo'.\n"
    "- **Sazonalidade não é controlada por dummies de mês** (a forma de uma via as omite "
    "para preservar a identidade β_within==FE). A razão de preços já cancela a sazonalidade "
    "de *nível*; como efeito colateral, o controle `log_pax_within` absorve parte da variação "
    "sazonal de demanda. Efeitos de mês explícitos e endogeneidade do HHI (que exigiria "
    "variável instrumental) ficam como próximos passos."
)

_REFS_TXT = (
    "- Mundlak, Y. (1978). *On the Pooling of Time Series and Cross Section Data.* Econometrica.\n"
    "- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data,* 2ª ed.\n"
    "- Bell, A., & Jones, K. (2015). *Explaining Fixed Effects.* PSRM.\n"
    "- Borenstein, S., & Rose, N. L. (1994). *Competition and Price Dispersion...* JPE."
)


def montar_relatorio_md(r):
    return "\n\n".join([
        "# Concentração de mercado e discriminação de preço por janela de compra",
        "## Estimação Correlated Random Effects (Mundlak), forma within-between",
        "## 1. Modelo e variáveis",
        _MODELO_TXT,
        "## 2. Resultados",
        montar_tabela_md(r),
        "EP agrupados por rota entre parênteses. *** p<0.01, ** p<0.05, * p<0.10.",
        "## 3. Teste de Mundlak (within = between?)",
        f"Estatística χ² = {r['mundlak']['stat']:.2f} (p = {r['mundlak']['p']:.3f}); "
        f"teste conjunto (todos os termos de média) χ² = {r['mundlak_conjunto']['stat']:.2f} "
        f"(p = {r['mundlak_conjunto']['p']:.3f}).",
        "## 4. Leitura dos resultados",
        ler_resultado(r),
        "## 5. Identificação e limitações",
        _LIMITACOES_TXT,
        "## Referências",
        _REFS_TXT,
    ])
