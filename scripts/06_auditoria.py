# Auditoria dos numeros do estudo. Recomputa o funil de filtros a partir da base
# bruta (DB1C/), registrando o corte de CADA filtro, e exporta os coeficientes dos
# quatro modelos (com erro padrao, estatistica e p), os diagnosticos e a distribuicao
# do numero de cupons na base bruta (descritivo antes do tratamento).
# Saidas em dados/auditoria/. Nenhum numero do artigo deve ser digitado a mao: todos
# saem destes CSV.
import importlib
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_db1c import COLS_PARQUET, COLMAP, aplicar_filtros

DIR_ZIP = Path("DB1C")
DIR_OUT = Path("dados/auditoria")
TAM_LOTE = 500_000


def _abrir_parquet(zip_path):
    # Carregamos os parquet aninhados num buffer em memória (Extraímos e carregamos diretamente do ZIP)
    z = zipfile.ZipFile(zip_path)
    nome = [n for n in z.namelist() if n.endswith(".parquet")][0]
    with z.open(nome) as f:
        dados = f.read()
    return pq.ParquetFile(pa.BufferReader(dados))


def auditar_funil():
    # Soma o funil (contagem apos cada filtro) sobre todos os meses, lendo so as colunas
    # de filtro e descartando os dados. Tambem acumula a distribuicao do numero de
    # cupons na base bruta, descritivo do ponto de partida antes do tratamento.
    zips = sorted(DIR_ZIP.glob("DB1C.PUBLIC.*.zip"))
    acc = None
    cupons = pd.Series(dtype="float64")
    for zp in zips:
        pf = _abrir_parquet(zp)
        for batch in pf.iter_batches(batch_size=TAM_LOTE, columns=COLS_PARQUET):
            df = batch.to_pandas().rename(columns=COLMAP)
            cupons = cupons.add(df["cupons"].value_counts(), fill_value=0)
            _, contagens = aplicar_filtros(df)
            if acc is None:
                acc = [[rot, n] for rot, n in contagens]
            else:
                for i, (_, n) in enumerate(contagens):
                    acc[i][1] += n
    val = [n for _, n in acc]
    bruto = val[0]
    linhas = []
    for i, (rot, n) in enumerate(acc):
        anterior = val[i - 1] if i > 0 else n
        corte = anterior - n
        linhas.append({
            "ordem": i, "etapa": rot, "bilhetes_restantes": n,
            "corte_absoluto": corte,
            "corte_pct_etapa": round(corte / anterior * 100, 4) if anterior else 0.0,
            "restante_pct_bruto": round(n / bruto * 100, 4),
        })
    funil = pd.DataFrame(linhas)
    dist = (cupons.rename_axis("cupons").reset_index(name="bilhetes")
            .sort_values("cupons"))
    dist["bilhetes"] = dist["bilhetes"].astype("int64")
    dist["pct"] = (dist["bilhetes"] / dist["bilhetes"].sum() * 100).round(4)
    return funil, dist


def auditar_coeficientes():
    # Reaproveitamos a estimação da fase 4 e exportamos os quatro modelos juntos.
    orq = importlib.import_module("04_regressao_cre")
    df = orq.carregar_painel()
    r = orq.montar_resultados(df)
    linhas = []

    def add(modelo, termo, trio):
        if trio:
            b, se, p = trio
            linhas.append({"modelo": modelo, "termo": termo, "coef": b, "ep": se, "p": p})

    for termo, chave in [("concentracao", "hhi"), ("tamanho", "log_pax"),
                         ("distancia", "log_dist")]:
        add("efeitos_aleatorios", termo, r["re"].get(chave))
    add("efeitos_fixos", "concentracao_within", r["fe"].get("hhi"))
    add("efeitos_fixos", "tamanho_within", r["fe"].get("log_pax"))
    add("cre_mundlak", "concentracao_within", r["cre"]["hhi_within"])
    add("cre_mundlak", "concentracao_between", r["cre"]["hhi_between"])
    add("cre_mundlak", "tamanho_within", r["cre"]["log_pax_within"])
    add("cre_mundlak", "tamanho_between", r["cre"]["log_pax_between"])
    add("cre_mundlak", "distancia", r["cre"]["log_dist"])
    for termo, chave in [("concentracao", "hhi"), ("tamanho", "log_pax"),
                         ("distancia", "log_dist")]:
        add("entre_medias", termo, r["be"].get(chave))
    coef = pd.DataFrame(linhas)
    diag = pd.DataFrame([
        {"metrica": "mundlak_chi2", "valor": r["mundlak"]["stat"], "p": r["mundlak"]["p"]},
        {"metrica": "mundlak_conjunto_chi2", "valor": r["mundlak_conjunto"]["stat"], "p": r["mundlak_conjunto"]["p"]},
        {"metrica": "n_obs", "valor": r["n_obs"], "p": None},
        {"metrica": "n_rotas", "valor": r["n_rotas"], "p": None},
        {"metrica": "n_rotas_within", "valor": r["n_rotas_within"], "p": None},
        {"metrica": "r2_overall", "valor": r["r2_overall"], "p": None},
    ])
    return coef, diag


def main():
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    coef, diag = auditar_coeficientes()
    coef.to_csv(DIR_OUT / "coeficientes_modelos.csv", index=False, encoding="utf-8")
    diag.to_csv(DIR_OUT / "diagnosticos.csv", index=False, encoding="utf-8")
    funil, dist = auditar_funil()
    funil.to_csv(DIR_OUT / "funil.csv", index=False, encoding="utf-8")
    dist.to_csv(DIR_OUT / "antes_distribuicao_cupons.csv", index=False, encoding="utf-8")
    return funil.to_string(index=False)


if __name__ == "__main__":
    main()
