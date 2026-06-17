# Lê cada zip mensal por lotes, filtra e salva um parquet enxuto por mês.
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline_db1c import COLS_PARQUET, COLMAP, aplicar_filtros

DIR_ZIP = Path("DB1C")
DIR_OUT = Path("dados/processado")
TAM_LOTE = 500_000


def abrir_parquet(zip_path):
    # Carregamos os parquet aninhados num buffer em memória (Extraímos e carregamos diretamente do ZIP)
    z = zipfile.ZipFile(zip_path)
    nome = [n for n in z.namelist() if n.endswith(".parquet")][0]
    with z.open(nome) as f:
        dados = f.read()
    return pq.ParquetFile(pa.BufferReader(dados))


def processar(zip_path):
    # Filtra o mês em lotes, empilha o resultado e acrescenta o preço líquido.
    pf = abrir_parquet(zip_path)
    partes = []
    for batch in pf.iter_batches(batch_size=TAM_LOTE, columns=COLS_PARQUET):
        df = batch.to_pandas().rename(columns=COLMAP)
        df, _ = aplicar_filtros(df)
        partes.append(df)
    out = pd.concat(partes, ignore_index=True)
    out["preco"] = out["total"] - out["tax"]
    return out


def main(meses=None):
    # meses: quais AAAAMM processar; Devolve um resumo (linhas filtradas por mês) para o run.py mostrar.
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    escritos = []
    for zp in sorted(DIR_ZIP.glob("DB1C.PUBLIC.*.zip")):
        # O mês (AAAAMM) vem do nome do arquivo: DB1C.PUBLIC.<AAAAMM>.REL...
        aaaamm = zp.name.split(".")[2]
        if meses and aaaamm not in meses:
            continue
        out = processar(zp)
        out.to_parquet(DIR_OUT / f"db1c_{aaaamm}.parquet", index=False)
        escritos.append(len(out))
    return f"{len(escritos)} mes(es) -> {DIR_OUT}/ ({sum(escritos):,} linhas filtradas)"


if __name__ == "__main__":
    # Args opcionais: AAAAMM a processar (ex.: python 01_extrair_filtrar.py 202507).
    # Sem args, processa todos os meses disponíveis em DB1C/ (8 atualmente).
    main(set(sys.argv[1:]) or None)
