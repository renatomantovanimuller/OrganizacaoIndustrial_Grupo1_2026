# Ponto de entrada único do estudo DB1C. Roda uma fase isolada ou o pipeline inteiro,
# narrando cada fase e o resultado que ela produziu. Os scripts de fase são
# silenciosos (só tratam dados e gravam arquivos); quem apresenta os resultados e
# guia o usuário é este arquivo.
#
#   python run.py all          # pipeline completo, na ordem de dependência
#   python run.py 4            # só a fase 4 (regressão)
#   python run.py 1 202507     # fase 1 para um único mês (AAAAMM)
#   python run.py              # mostra o menu de fases e o estado da base bruta
import importlib
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
# Os scripts de fase vivem em scripts/ e se importam por nome simples
# (ex.: `from pipeline_db1c import ...`); por isso scripts/ entra no path.
sys.path.insert(0, str(RAIZ / "scripts"))
# Toda fase usa caminhos relativos à raiz do repositório (DB1C/, dados/, figuras/).
os.chdir(RAIZ)

DIR_BRUTA = RAIZ / "DB1C"

# Número da fase -> (módulo, descrição curta).
FASES = {
    "1": ("01_extrair_filtrar", "extrai e filtra os zips mensais"),
    "2": ("02_montar_painel", "monta o painel rota×mês"),
    "3": ("03_estatisticas", "tabelas descritivas do painel"),
    "4": ("04_regressao_cre", "regressão CRE/Mundlak"),
    "5": ("05_robustez", "bateria de robustez"),
    "6": ("06_auditoria", "funil e coeficientes auditados"),
    "7": ("07_figuras", "figuras do trabalho"),
}
# Fases que leem a base bruta em DB1C/ (ausente por padrão no repositório).
PRECISA_BRUTA = {"1", "2", "6"}
# A numeração já segue as dependências: o painel (2) alimenta 3/4/5; a auditoria (6)
# recompõe o funil que as figuras (7) desenham. Por isso a ordem é sequencial.
ORDEM = ["1", "2", "3", "4", "5", "6", "7"]


def base_bruta_disponivel():
    # A base está presente se há ao menos um zip mensal em DB1C/.
    return any(DIR_BRUTA.glob("DB1C.PUBLIC.*.zip"))


def rodar(fase, extra):
    mod = importlib.import_module(FASES[fase][0])
    # Só a fase 1 aceita meses como argumento; conjunto vazio = todos os meses.
    return mod.main(set(extra) or None) if fase == "1" else mod.main()


def menu():
    print("Fases (uso: python run.py <n> | all):")
    for n in sorted(FASES):
        marca = "   [requer a base bruta DB1C/]" if n in PRECISA_BRUTA else ""
        print(f"  {n}  {FASES[n][1]}{marca}")
    if base_bruta_disponivel():
        print("\nBase bruta DB1C/: presente. 'python run.py all' roda o pipeline inteiro.")
    else:
        print("\nBase bruta DB1C/: AUSENTE. As fases 3, 4 e 5 rodam com o painel já "
              "versionado;\n  as fases 1, 2, 6 e 7 precisam dos zips do BTS "
              "(ver README, seção 'Os dados').")


def executar(fases, extra):
    tem_base = base_bruta_disponivel()
    for fase in fases:
        _, desc = FASES[fase]
        print(f"\n=== fase {fase}: {desc} ===")
        # Pula com aviso claro o que não dá para rodar sem a base bruta, em vez de
        # deixar estourar um erro cru lá dentro.
        if fase in PRECISA_BRUTA and not tem_base:
            print("  ignorada: precisa da base bruta em DB1C/. Baixe os zips do BTS "
                  "(ver README) e rode de novo.")
            continue
        if fase == "7" and not tem_base:
            print("  ignorada: depende do funil recomputado pela fase 6, que precisa "
                  "da base bruta em DB1C/.")
            continue
        try:
            resumo = rodar(fase, extra)
        except Exception as e:
            # Ex.: a fase 7 aborta se o funil (fase 6) estiver ausente ou desatualizado.
            print(f"  não concluída: {e}")
            continue
        if resumo:
            print(resumo)


def main(argv):
    if not argv:
        menu()
        return
    alvo, extra = argv[0], argv[1:]
    if alvo == "all":
        executar(ORDEM, extra)
    elif alvo in FASES:
        executar([alvo], extra)
    else:
        sys.exit(f"fase desconhecida: {alvo!r} (use 1–7 ou 'all')")


if __name__ == "__main__":
    main(sys.argv[1:])
