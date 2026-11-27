"""
Parte 2.1 - Problema das 8 rainhas resolvido por Têmpera Simulada (Simulated Annealing).

Representação: x = [x_1, ..., x_8], x_j in {1,...,8} é a linha da rainha na coluna j
(uma rainha por coluna, conforme o enunciado).

Aptidão: f(x) = 28 - h(x), em que h(x) é o número de pares de rainhas que se atacam.
         Problema de MAXIMIZAÇÃO, ótimo f(x*) = 28 (h = 0).
"""
import os
import time
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(AQUI, "figuras")
RES = os.path.join(AQUI, "resultados")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

P = 8                       # número de rainhas / colunas
F_OTIMO = P * (P - 1) // 2  # 28 pares possíveis
_I, _J = np.triu_indices(P, k=1)   # todos os 28 pares (i < j)


# ----------------------------------------------------------------------------
# 1) Função aptidão
# ----------------------------------------------------------------------------
def h(x):
    """Número de pares de rainhas que se atacam (mesma linha ou mesma diagonal)."""
    x = np.asarray(x)
    mesma_linha = x[_I] == x[_J]
    mesma_diag = np.abs(x[_I] - x[_J]) == (_J - _I)
    return int(np.sum(mesma_linha | mesma_diag))


def f(x):
    """Aptidão f(x) = 28 - h(x) (maximizar)."""
    return F_OTIMO - h(x)


# ----------------------------------------------------------------------------
# 4) Perturbação controlada: altera a linha de UMA rainha escolhida ao acaso,
#    sorteando uma nova linha diferente da atual. A vizinhança de x tem apenas
#    8 * 7 = 56 estados (de 8^8 = 16.777.216), ou seja, uma porção controlada.
# ----------------------------------------------------------------------------
def perturb(x, rng):
    x_cand = x.copy()
    col = rng.integers(P)
    nova = rng.integers(1, P)           # 1..7
    if nova >= x_cand[col]:            # pula a linha atual -> 7 opções distintas
        nova += 1
    x_cand[col] = nova
    return x_cand


# ----------------------------------------------------------------------------
# 2) Temperatura inicial: escolhida de modo que, no início, uma piora "típica"
#    seja aceita com probabilidade ~ P0 (Kirkpatrick). Estima-se E[|delta f|]
#    de pioras sobre perturbações de estados aleatórios.
# ----------------------------------------------------------------------------
def estimar_T0(rng, P0=0.8, amostras=5000):
    pioras = []
    for _ in range(amostras):
        x = rng.integers(1, P + 1, size=P)
        d = f(perturb(x, rng)) - f(x)
        if d < 0:
            pioras.append(-d)
    media = float(np.mean(pioras))
    return -media / np.log(P0), media


# ----------------------------------------------------------------------------
# 3) Escalonamento da temperatura (slides): T_{i+1} = alpha * T_i
# ----------------------------------------------------------------------------
#    As outras duas opções dos slides são usadas apenas para comparação:
#    T_{i+1} = T_i / (1 + beta*sqrt(T_i))   e   T_{i+1} = T_i - dT, dT = (T0 - Tf)/nt
def escalona(T, alpha):
    return alpha * T


def escalonador(tipo, T0, alpha=0.99, beta=0.01, Tf=0.01, nt=5000):
    if tipo == "geometrico":
        return lambda T: alpha * T
    if tipo == "raiz":
        return lambda T: T / (1 + beta * np.sqrt(T))
    if tipo == "linear":
        dT = (T0 - Tf) / nt
        return lambda T: max(T - dT, 1e-12)
    raise ValueError(tipo)


def tempera_simulada(rng, T0, alpha=0.99, max_it=5000, guardar_hist=False, passo=None):
    """Retorna (x_best, f_best, iterações usadas, histórico)."""
    if passo is None:
        passo = lambda T: escalona(T, alpha)
    x_opt = rng.integers(1, P + 1, size=P)       # candidato inicial ~ U{1..8}
    f_opt = f(x_opt)
    T = T0
    hist = [f_opt] if guardar_hist else None
    it = 0
    # 5) para no máximo de iterações OU quando f atinge o ótimo (28)
    while it < max_it and f_opt < F_OTIMO:
        x_cand = perturb(x_opt, rng)
        f_cand = f(x_cand)
        # maximização: P = exp(-(f_opt - f_cand)/T)
        if f_cand > f_opt or np.exp(-(f_opt - f_cand) / T) >= rng.uniform(0, 1):
            x_opt, f_opt = x_cand, f_cand
        T = passo(T)
        it += 1
        if guardar_hist:
            hist.append(f_opt)
    return x_opt, f_opt, it, hist


# ----------------------------------------------------------------------------
# Verificação: as 92 soluções por backtracking (apenas para conferência)
# ----------------------------------------------------------------------------
def todas_solucoes_backtracking():
    sols = []

    def coloca(parcial):
        c = len(parcial)
        if c == P:
            sols.append(tuple(parcial))
            return
        for lin in range(1, P + 1):
            if all(lin != parcial[k] and abs(lin - parcial[k]) != c - k for k in range(c)):
                coloca(parcial + [lin])
    coloca([])
    return set(sols)


def desenha_tabuleiro(ax, x, titulo):
    for i in range(P):
        for j in range(P):
            cor = "#d9d9d9" if (i + j) % 2 else "white"
            ax.add_patch(plt.Rectangle((j + 0.5, i + 0.5), 1, 1, color=cor, ec="k", lw=0.5))
    for col, lin in enumerate(x, start=1):
        ax.text(col, lin, "♛", ha="center", va="center", fontsize=20)
    ax.set_xlim(0.5, P + 0.5)
    ax.set_ylim(0.5, P + 0.5)
    ax.set_xticks(range(1, P + 1))
    ax.set_yticks(range(1, P + 1))
    ax.set_aspect("equal")
    ax.set_title(titulo, fontsize=9)


def main(seed=42, alpha=0.99, max_it=5000):
    rng = np.random.default_rng(seed)
    T0, delta_medio = estimar_T0(rng)
    T0 = float(np.round(T0, 2))
    print(f"E[piora] = {delta_medio:.3f}  ->  T0 = {T0}")

    # exemplo do enunciado
    x_ex = np.array([5, 1, 4, 2, 6, 1, 4, 7])
    print(f"Exemplo do enunciado: h = {h(x_ex)}, f = {f(x_ex)}")

    # ------------------------------------------------------------------
    # Comparação dos escalonamentos de temperatura (200 execuções cada)
    # ------------------------------------------------------------------
    comp = {}
    for tipo in ["geometrico", "raiz", "linear"]:
        r2 = np.random.default_rng(seed + 1)
        passo = escalonador(tipo, T0, alpha=alpha, nt=max_it)
        its, ok = [], 0
        for _ in range(200):
            _, fx, it, _ = tempera_simulada(r2, T0, max_it=max_it, passo=passo)
            ok += fx == F_OTIMO
            its.append(it)
        comp[tipo] = {"taxa_sucesso": ok / 200, "it_media": float(np.mean(its)),
                      "it_mediana": float(np.median(its))}
        print(tipo, comp[tipo])

    # ------------------------------------------------------------------
    # Uma execução para ilustrar a convergência
    # ------------------------------------------------------------------
    x1, f1, it1, hist1 = tempera_simulada(rng, T0, alpha, max_it, guardar_hist=True)
    print(f"Execução ilustrativa: x = {x1}, f = {f1}, iterações = {it1}")

    # ------------------------------------------------------------------
    # Executa até encontrar as 92 soluções distintas
    # ------------------------------------------------------------------
    encontradas = {}
    execucoes = 0
    sucessos = 0
    total_it = 0
    total_aval = 0
    its_sucesso = []
    curva = []                      # (execuções, soluções distintas)
    t_ini = time.perf_counter()
    while len(encontradas) < 92:
        x, fx, it, _ = tempera_simulada(rng, T0, alpha, max_it)
        execucoes += 1
        total_it += it
        total_aval += it + 1        # 1 avaliação do inicial + 1 por iteração
        if fx == F_OTIMO:
            sucessos += 1
            its_sucesso.append(it)
            t = tuple(int(v) for v in x)
            if t not in encontradas:
                encontradas[t] = execucoes
        curva.append((execucoes, len(encontradas)))
    t_total = time.perf_counter() - t_ini

    ref = todas_solucoes_backtracking()
    confere = set(encontradas) == ref

    res = {
        "seed": seed, "T0": T0, "piora_media": delta_medio, "alpha": alpha, "max_it": max_it,
        "execucoes": execucoes, "sucessos": sucessos, "taxa_sucesso": sucessos / execucoes,
        "iteracoes_totais": total_it, "avaliacoes_totais": total_aval,
        "tempo_s": t_total, "tempo_por_execucao_ms": 1e3 * t_total / execucoes,
        "it_sucesso_media": float(np.mean(its_sucesso)),
        "it_sucesso_mediana": float(np.median(its_sucesso)),
        "it_sucesso_max": int(np.max(its_sucesso)),
        "confere_backtracking": confere,
        "espaco_estados": P ** P,
        "exemplo_solucao": list(map(int, x1)),
        "comparacao_escalonamentos": comp,
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    with open(os.path.join(RES, "rainhas_sa.json"), "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2, ensure_ascii=False)
    with open(os.path.join(RES, "rainhas_92_solucoes.txt"), "w", encoding="utf-8") as fp:
        for k, (s, ex) in enumerate(sorted(encontradas.items(), key=lambda kv: kv[1]), 1):
            fp.write(f"{k:2d}: {list(s)}  (execução {ex})\n")

    # ------------------------------------------------------------------
    # Figuras
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(hist1, lw=1)
    ax[0].axhline(F_OTIMO, color="r", ls="--", lw=0.8, label="ótimo (28)")
    ax[0].set_xlabel("iteração")
    ax[0].set_ylabel("f(x) = 28 - h(x)")
    ax[0].set_title("Convergência de uma execução da TS")
    ax[0].legend()
    Ts = T0 * alpha ** np.arange(len(hist1))
    ax2 = ax[0].twinx()
    ax2.plot(Ts, color="tab:orange", lw=0.8, alpha=0.7)
    ax2.set_ylabel("T", color="tab:orange")
    e, s = zip(*curva)
    ax[1].plot(e, s, lw=1.2)
    ax[1].axhline(92, color="r", ls="--", lw=0.8)
    ax[1].set_xlabel("execuções da TS")
    ax[1].set_ylabel("soluções distintas")
    ax[1].set_title("Descoberta das 92 soluções")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rainhas_convergencia.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(6, 3))
    desenha_tabuleiro(ax[0], x_ex, f"Exemplo do enunciado: f = {f(x_ex)}")
    desenha_tabuleiro(ax[1], x1, f"Solução da TS: f = {f1}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rainhas_tabuleiro.png"), dpi=200)
    plt.close(fig)
    return res


if __name__ == "__main__":
    main()
