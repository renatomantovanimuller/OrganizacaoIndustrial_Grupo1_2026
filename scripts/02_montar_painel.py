# Lê os meses enxutos, monta o painel rota x mês e valida.
from pathlib import Path

import pandas as pd

from pipeline_db1c import montar_painel

DIR_PROC = Path("dados/processado")
SAIDA = Path("dados/painel_rota_mes")

# Só estas colunas alimentam montar_painel;
COLS_PAINEL = ["citymkt_o", "citymkt_d", "ano", "mes",
               "carrier", "numpax", "preco", "dist", "janela"]


def validar(painel):
    # Verifica as invariantes do painel e aborta se alguma falhar.
    assert painel["hhi"].between(0, 1).all(), "HHI fora de (0,1]"
    assert (painel["hhi"] > 0).all(), "HHI deve ser > 0"
    assert painel["dp"].notna().all(), "dp não pode ter nulo"
    assert painel["dp_rel"].notna().all(), "dp_rel não pode ter nulo"
    assert (painel["preco_91UP"] > 0).all(), "preco_91UP deve ser > 0"
    assert (painel["n_21AP"] >= 1).all() and (painel["n_91UP"] >= 1).all()


def main():
    # Montamos o painel em rota x mês
    arquivos = sorted(DIR_PROC.glob("db1c_*.parquet"))
    paineis = [montar_painel(pd.read_parquet(a, columns=COLS_PAINEL)) for a in arquivos]
    painel = pd.concat(paineis, ignore_index=True)
    validar(painel)

    painel.to_parquet(SAIDA.with_suffix(".parquet"), index=False)
    painel.to_csv(SAIDA.with_suffix(".csv"), index=False)

    return (f"painel: {painel.shape[0]:,} rotas x mes | "
            f"{painel['rota'].nunique()} rotas | "
            f"DP>0 em {(painel['dp'] > 0).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
