# Concentração de mercado e discriminação de preço por janela de compra

## Estimação Correlated Random Effects (Mundlak), forma within-between

## 1. Modelo e variáveis

Estima-se, sobre o painel rota×mês (jul/2025–mar/2026, sem fevereiro de 2026), o modelo Correlated Random Effects (Mundlak) na forma within-between, de uma via (efeitos de entidade=rota):

`premium_it = β_w·(HHI_it − HHĪ_i) + β_b·HHĪ_i + δ_w·(logpax_it − logpax‾_i) + δ_b·logpax‾_i + θ·log(dist)‾_i + a_i + u_it`

onde `premium_it = log(preco_21AP/preco_91UP)` é o prêmio de última hora. Estimação por OLS pooled aumentado, com erros-padrão **agrupados por rota**. A distância entra como média de rota (atributo entre rotas). Não há dummies de mês: a sazonalidade de nível se cancela na razão de preços, e a forma de uma via garante que `β_w` seja **exatamente** o estimador de efeitos fixos (identidade de Mundlak). `β_w` é o efeito *dentro da rota*; `β_b` é o efeito *entre rotas* — o destaque.

## 2. Resultados

| Termo | (1) RE | (2) FE | (3) CRE within-between | (4) BE |
|---|---|---|---|---|
| HHI (overall, RE) | -0.2549*** (0.0388) | — | — | — |
| HHI (within) | — | 0.0577 (0.0469) | 0.0577 (0.0469) | — |
| HHI (between) | — | — | -0.9942*** (0.0561) | -0.9942*** (0.0522) |
| log(pax) (overall/within) | -0.0333*** (0.0061) | -0.0345*** (0.0103) | -0.0345*** (0.0103) | -0.0772*** (0.0088) |
| log(pax) (between) | — | — | -0.0772*** (0.0080) | — |
| log(dist) média | -0.0741*** (0.0110) | absorvido | -0.1165*** (0.0111) | -0.1165*** (0.0127) |
| Heterogeneidade de rota | aleatória | efeitos fixos | médias (Mundlak) | colapsada |
| Observações | 19183 | 19183 | 19183 | 3178 |
| Rotas | 3178 | 3178 | 3178 | 3178 |
| Rotas que identificam o within | — | 1461 | 1461 | — |
| Teste de Mundlak (within=between, χ²) | — | — | 200.86 (p=0.000) | — |

EP agrupados por rota entre parênteses. *** p<0.01, ** p<0.05, * p<0.10.

## 3. Teste de Mundlak (within = between?)

Estatística χ² = 200.86 (p = 0.000); teste conjunto (todos os termos de média) χ² = 294.03 (p = 0.000).

## 4. Leitura dos resultados

**Efeito between (destaque).** O coeficiente *between* do HHI é negativo (β_between = -0.9942, significativo a 5%): mais concentração → MENOR prêmio de última hora; ou seja, rotas mais competitivas discriminam MAIS — coerente com Borenstein & Rose (1994) e contrário à hipótese inicial do estudo.

**Efeito within (diagnóstico, não efeito de interesse).** É não significativo a 5% (β_within = 0.0577), como esperado pela estrutura grudada nos oito meses, pelo erro de medida amostral e pela massa de monopólio. Seu ponto estimado está impreciso demais para distinguir de zero, então não corrobora nem contradiz conclusivamente o between.

**Teste de Mundlak.** within e between são diferentes (rejeita-se within=between) (p=0.000). Isso justifica preferir o CRE ao RE: o coeficiente único do RE seria uma média enviesada dos dois canais.

## 5. Identificação e limitações

- O **efeito between (destaque) não é purgado de heterogeneidade não-observada da rota** (hub, lazer, elasticidade-base): é **associação condicional, não causa**.
- O **efeito within é fraco e atenuado** por erro de medida amostral (DB1C 40%) e pela massa de monopólio (>54% das rotas têm HHI=1, sem variação temporal). Não se lê 'within pequeno' como 'efeito causal nulo'.
- **Sazonalidade não é controlada por dummies de mês** (a forma de uma via as omite para preservar a identidade β_within==FE). A razão de preços já cancela a sazonalidade de *nível*; como efeito colateral, o controle `log_pax_within` absorve parte da variação sazonal de demanda. Efeitos de mês explícitos e endogeneidade do HHI (que exigiria variável instrumental) ficam como próximos passos.

## Referências

- Mundlak, Y. (1978). *On the Pooling of Time Series and Cross Section Data.* Econometrica.
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data,* 2ª ed.
- Bell, A., & Jones, K. (2015). *Explaining Fixed Effects.* PSRM.
- Borenstein, S., & Rose, N. L. (1994). *Competition and Price Dispersion...* JPE.