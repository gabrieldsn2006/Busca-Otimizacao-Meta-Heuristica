"""Preenche os marcadores @@...@@ de corpo.tex com os números de resultados/*.json."""
import json
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(AQUI), "resultados")


def br(v, casas=2):
    s = f"{v:,.{casas}f}"
    return s.replace(",", "X").replace(".", "{,}").replace("X", ".")


def inteiro(v):
    return f"{int(v):,}".replace(",", ".")


q = json.load(open(os.path.join(RES, "rainhas_sa.json"), encoding="utf-8"))
ts = {n: json.load(open(os.path.join(RES, f"caixeiro_ga_nst{n}.json"), encoding="utf-8"))
      for n in (3, 5)}
t = ts[5]
c = json.load(open(os.path.join(RES, "comparacao_ga_sa.json"), encoding="utf-8"))

m = {}
# ---------------- 8 rainhas
m["Q_EXEC"] = inteiro(q["execucoes"])
m["Q_TAXA"] = br(100 * q["taxa_sucesso"], 1)
m["Q_AVAL"] = inteiro(q["avaliacoes_totais"])
m["Q_DELTA"] = br(q["piora_media"], 3)
m["Q_T0"] = br(q["T0"], 2)
aval_exec = q["avaliacoes_totais"] / q["execucoes"]
m["Q_AVAL_EXEC"] = inteiro(round(aval_exec))
m["Q_FRAC"] = br(100 * aval_exec / q["espaco_estados"], 4)
nomes = {"geometrico": r"Geométrico ($\alpha=0{,}99$)",
         "raiz": r"$T/(1+\beta\sqrt{T})$, $\beta=0{,}01$",
         "linear": r"Linear ($T_f=0{,}01$)"}
linhas = []
for k, v in q["comparacao_escalonamentos"].items():
    linhas.append(f"{nomes[k]} & {br(100 * v['taxa_sucesso'], 1)}\\% & "
                  f"{inteiro(round(v['it_media']))} & {inteiro(round(v['it_mediana']))}\\\\")
m["Q_TAB_ESC"] = "\n".join(linhas)
m["Q_MED"] = inteiro(round(q["it_sucesso_mediana"]))
m["Q_LIN"] = br(100 * q["comparacao_escalonamentos"]["linear"]["taxa_sucesso"], 0)
m["Q_TAB"] = "\n".join([
    f"Execuções da TS & {inteiro(q['execucoes'])}\\\\",
    f"Execuções que atingiram $f=28$ & {inteiro(q['sucessos'])} ({br(100 * q['taxa_sucesso'], 1)}\\%)\\\\",
    f"Iterações totais & {inteiro(q['iteracoes_totais'])}\\\\",
    f"Avaliações de $f$ & {inteiro(q['avaliacoes_totais'])}\\\\",
    f"It. até o ótimo (média / mediana) & {inteiro(round(q['it_sucesso_media']))} / {inteiro(round(q['it_sucesso_mediana']))}\\\\",
    f"Tempo total & {br(q['tempo_s'], 1)} s\\\\",
    f"Tempo por execução & {br(q['tempo_por_execucao_ms'], 1)} ms\\\\",
    f"Confere com \\textit{{backtracking}} & {'sim' if q['confere_backtracking'] else 'não'}\\\\",
])

# ---------------- caixeiro
m["T_K"] = str(t["k"])
m["T_N"] = str(t["N"])
m["T_G"] = inteiro(t["max_ger"])
m["T_NST"] = str(t["n_st"])
m["T_PC"] = br(t["pc"], 1)
m["T_R"] = str(t["estudo"][next(iter(t["estudo"]))]["R"])
nes = list(t["estudo"].keys())
m["T_NELIST"] = ", ".join(nes)
m["T_REF"] = br(t["psi_ref"], 1)
m["T_EPSPCT"] = br(100 * t["eps"], 0)
m["T_AC"] = br(t["psi_aceitavel"], 1)

linhas = []
for n, tt in ts.items():
    for ne, e in tt["estudo"].items():
        if e["sucessos"]:
            cl = e["moda_classe_100"]
            linhas.append(
                f"{n} & {ne} & {e['sucessos']}/{e['R']} & {inteiro(cl[0])}--{inteiro(cl[1])} ({e['freq_classe']}) & "
                f"{inteiro(round(e['ger_mediana']))} & {inteiro(e['ger_min'])}--{inteiro(e['ger_max'])} & "
                f"{br(e['psi_media'], 0)} $\\pm$ {br(e['psi_dp'], 0)}\\\\")
        else:
            linhas.append(f"{n} & {ne} & 0/{e['R']} & -- & -- & -- & "
                          f"{br(e['psi_media'], 0)} $\\pm$ {br(e['psi_dp'], 0)}\\\\")
    linhas.append("\\hline")
m["T_TAB"] = "\n".join(linhas[:-1])
for n, tt in ts.items():
    for ne, v in tt["final_sem_parada"].items():
        m[f"T_FIN_{n}_{ne}"] = br(v, 0)
    for ne, e in tt["estudo"].items():
        m[f"T_SUC_{n}_{ne}"] = f"{e['sucessos']}/{e['R']}"
        if e["sucessos"]:
            m[f"T_MED_{n}_{ne}"] = inteiro(round(e["ger_mediana"]))
            cl = e["moda_classe_100"]
            m[f"T_MODA_{n}_{ne}"] = f"{inteiro(cl[0])}--{inteiro(cl[1])}"

# ---------------- comparação
m["C_G"] = inteiro(c["max_ger"])
m["C_R"] = str(c["R"])
m["C_NLIST"] = ", ".join(c["pop"].keys())
linhas = []
for N, e in c["pop"].items():
    linhas.append(f"{N} & {br(e['f_media'], 1)} $\\pm$ {br(e['f_dp'], 1)} & {br(e['f_min'], 1)} & "
                  f"{inteiro(e['avaliacoes'])} & {inteiro(e['memoria_floats'])} & {br(e['tempo_medio_s'], 2)}\\\\")
m["C_TAB_POP"] = "\n".join(linhas)
cg, cs = c["comparacao"]["GA"], c["comparacao"]["TS"]
m["C_NESC"] = str(c["N_escolhido"])
m["C_ORC"] = inteiro(c["orcamento_avaliacoes"])
m["C_TAB_COMP"] = "\n".join([
    f"GA ($N={c['N_escolhido']}$) & {br(cg['f_media'], 1)} $\\pm$ {br(cg['f_dp'], 1)} & {br(cg['f_min'], 1)} & "
    f"{inteiro(cg['memoria_floats'])} & {br(cg['tempo_medio_s'], 2)}\\\\",
    f"Têmpera Simulada & {br(cs['f_media'], 1)} $\\pm$ {br(cs['f_dp'], 1)} & {br(cs['f_min'], 1)} & "
    f"{inteiro(cs['memoria_floats'])} & {br(cs['tempo_medio_s'], 2)}\\\\",
])
for k in ("GA", "TS"):
    for kk in ("f_media", "f_dp", "f_min", "tempo_medio_s"):
        m[f"C_{k}_{kk}"] = br(c["comparacao"][k][kk], 1 if kk != "tempo_medio_s" else 2)

texto = open(os.path.join(AQUI, "corpo.tex"), encoding="utf-8").read()
# marcadores podem conter outros marcadores (blocos de texto): substitui até estabilizar
for _ in range(3):
    for k, v in m.items():
        texto = texto.replace(f"@@{k}@@", v)
restantes = sorted(set(p.split("@@")[0] for p in texto.split("@@")[1::2]))
if "@@" in texto:
    print("Marcadores não preenchidos:", restantes)
open(os.path.join(AQUI, "corpo_final.tex"), "w", encoding="utf-8").write(texto)
print("ok ->", os.path.join(AQUI, "corpo_final.tex"))
