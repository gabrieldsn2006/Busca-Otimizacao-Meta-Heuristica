"""
Parte 2.2 - Caixeiro-viajante 3D (drone) resolvido com Algoritmo Genético.

Cada indivíduo é uma rota [Ori, p_1, ..., p_k, Ori]; apenas os k genes internos
(os pontos a visitar) são passíveis de mudança. Aptidão/custo:
    Psi(x) = soma das distâncias euclidianas 3D entre pontos consecutivos da rota
(problema de MINIMIZAÇÃO).

Operadores:
  - seleção por torneio (n_st indivíduos sorteados, vence o de menor custo);
  - recombinação de dois pontos para permutações: o trecho entre os cortes é
    herdado de um pai na mesma posição e o restante é completado, em ordem, com
    os pontos do outro pai que ainda não aparecem (sem repetição);
  - mutação por troca (swap): cada gene, com prob. p_m = 1%, troca de lugar com
    outro gene da mesma sequência;
  - elitismo opcional com N_e indivíduos.
"""
import os
import time
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
FIG = os.path.join(AQUI, "figuras")
RES = os.path.join(AQUI, "resultados")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


# ----------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------
def carrega_pontos(n_por_regiao=40, rng=None):
    """Lê CaixeiroGruposGA.csv (x, y, z, grupo). Grupo 0 = origem.
    Se n_por_regiao < pontos disponíveis, sorteia n_por_regiao de cada região."""
    d = np.loadtxt(os.path.join(RAIZ, "CaixeiroGruposGA.csv"), delimiter=",")
    origem = d[d[:, 3] == 0][:, :3]
    blocos, grupos = [origem], [0]
    for g in np.unique(d[:, 3])[1:]:
        s = d[d[:, 3] == g]
        if n_por_regiao < len(s):
            s = s[rng.choice(len(s), n_por_regiao, replace=False)]
        blocos.append(s[:, :3])
        grupos += [int(g)] * len(s)
    return np.vstack(blocos), np.array(grupos)


def matriz_distancias(P):
    diff = P[:, None, :] - P[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


def custo(pop, D):
    """Psi(x) de cada linha de pop (genes internos); origem = índice 0."""
    n = pop.shape[0]
    zeros = np.zeros((n, 1), dtype=pop.dtype)
    rota = np.hstack([zeros, pop, zeros])
    return D[rota[:, :-1], rota[:, 1:]].sum(axis=1)


# ----------------------------------------------------------------------------
# Operadores genéticos
# ----------------------------------------------------------------------------
def torneio(psi, n_st, rng):
    """Índice do vencedor de um torneio com n_st indivíduos (menor custo)."""
    cand = rng.integers(len(psi), size=n_st)
    return cand[np.argmin(psi[cand])]


def recombina_dois_pontos(p1, p2, rng):
    """Variação da recombinação de dois pontos para permutações."""
    k = len(p1)
    a, b = np.sort(rng.choice(k + 1, 2, replace=False))   # trecho [a, b)

    def filho(pa, pb):
        c = np.empty(k, dtype=pa.dtype)
        c[a:b] = pa[a:b]                                   # trecho propagado
        presente = np.zeros(k + 1, dtype=bool)
        presente[pa[a:b]] = True
        resto = pb[~presente[pb]]                          # ordem do outro pai
        c[:a] = resto[:a]
        c[b:] = resto[a:]
        return c
    return filho(p1, p2), filho(p2, p1)


def mutacao_troca(x, pm, rng):
    """Para cada gene, com probabilidade pm, troca-o com outro gene da sequência."""
    x = x.copy()
    k = len(x)
    for i in np.flatnonzero(rng.uniform(size=k) < pm):
        j = rng.integers(k - 1)
        j += j >= i
        x[i], x[j] = x[j], x[i]
    return x


# ----------------------------------------------------------------------------
# Algoritmo genético
# ----------------------------------------------------------------------------
def ga(D, rng, N=100, max_ger=5000, n_st=5, pc=0.9, pm=0.01, Ne=0,
       psi_aceitavel=-np.inf, guardar_hist=False):
    k = D.shape[0] - 1
    pop = np.array([rng.permutation(k) + 1 for _ in range(N)])
    psi = custo(pop, D)
    hist_best, hist_med = [psi.min()], [psi.mean()]
    ger_aceitavel = None
    if psi.min() <= psi_aceitavel:
        ger_aceitavel = 0
    g = 0
    while g < max_ger and ger_aceitavel is None:
        # --- seleção por torneio (N torneios de n_st indivíduos, vetorizado)
        cand = rng.integers(N, size=(N, n_st))
        pais = cand[np.arange(N), np.argmin(psi[cand], axis=1)]
        # --- recombinação (pares consecutivos de pais selecionados)
        prole = pop[pais].copy()
        for i in range(0, N - 1, 2):
            if rng.uniform() <= pc:
                prole[i], prole[i + 1] = recombina_dois_pontos(prole[i], prole[i + 1], rng)
        # --- mutação por troca, gene a gene com probabilidade pm
        for i, j in zip(*np.nonzero(rng.uniform(size=prole.shape) < pm)):
            jj = rng.integers(k - 1)
            jj += jj >= j
            prole[i, j], prole[i, jj] = prole[i, jj], prole[i, j]
        psi_prole = custo(prole, D)
        # --- elitismo: os Ne melhores pais substituem os Ne piores filhos
        if Ne > 0:
            elite = np.argsort(psi)[:Ne]
            piores = np.argsort(psi_prole)[-Ne:]
            prole[piores] = pop[elite]
            psi_prole[piores] = psi[elite]
        pop, psi = prole, psi_prole
        g += 1
        if guardar_hist:
            hist_best.append(psi.min())
            hist_med.append(psi.mean())
        # --- parada antecipada: solução aceitável encontrada
        if psi.min() <= psi_aceitavel:
            ger_aceitavel = g
    ib = np.argmin(psi)
    return {"x": pop[ib], "psi": float(psi[ib]), "geracoes": g,
            "ger_aceitavel": ger_aceitavel,
            "hist_best": hist_best, "hist_med": hist_med}


# ----------------------------------------------------------------------------
# Referência (apenas para definir o "ótimo aceitável"): vizinho mais próximo +
# 2-opt, implementados à mão, com vários pontos de partida.
# ----------------------------------------------------------------------------
def referencia_2opt(D, rng, inicios=20):
    n = D.shape[0]
    melhor = np.inf
    melhor_rota = None
    for s in range(inicios):
        # vizinho mais próximo partindo da origem, primeiro passo aleatório
        rota = [0]
        livre = np.ones(n, dtype=bool)
        livre[0] = False
        prox = rng.integers(1, n)
        while True:
            rota.append(prox)
            livre[prox] = False
            if not livre.any():
                break
            dist = np.where(livre, D[prox], np.inf)
            prox = int(np.argmin(dist))
        rota = np.array(rota + [0])
        # 2-opt (first improvement, vetorizado por i)
        melhorou = True
        while melhorou:
            melhorou = False
            for i in range(1, n - 1):
                j = np.arange(i + 1, n)
                a, b = rota[i - 1], rota[i]
                c, d = rota[j], rota[j + 1]
                ganho = D[a, b] + D[c, d] - D[a, c] - D[b, d]
                m = np.argmax(ganho)
                if ganho[m] > 1e-9:
                    jj = j[m]
                    rota[i:jj + 1] = rota[i:jj + 1][::-1]
                    melhorou = True
        c = D[rota[:-1], rota[1:]].sum()
        if c < melhor:
            melhor, melhor_rota = c, rota.copy()
    return float(melhor), melhor_rota


# ----------------------------------------------------------------------------
def plota_rota(P, grupos, x, titulo, arq):
    cores = {0: "k", 1: "tab:red", 2: "tab:blue", 3: "tab:green", 4: "tab:purple"}
    rota = np.concatenate([[0], x, [0]])
    fig = plt.figure(figsize=(5.2, 4.4))
    ax = fig.add_subplot(111, projection="3d")
    for g, c in cores.items():
        m = grupos == g
        ax.scatter(*P[m].T, c=c, s=40 if g == 0 else 10)
    ax.plot(*P[rota].T, c="gray", lw=0.7)
    ax.set_title(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(arq, dpi=200)
    plt.close(fig)


def moda(v):
    v = np.asarray(v)
    vals, cont = np.unique(v, return_counts=True)
    return int(vals[np.argmax(cont)]), int(cont.max())


def main(n_st=5, seed=7, n_por_regiao=40, N=100, max_ger=5000, pc=0.9, pm=0.01,
         eps=1.25, R=30, Ne_lista=(0, 1, 5, 10)):
    rng = np.random.default_rng(seed)
    P, grupos = carrega_pontos(n_por_regiao, rng)
    D = matriz_distancias(P)
    k = len(P) - 1
    print(f"{k} pontos a visitar ({n_por_regiao} por região) + origem", flush=True)

    psi_ref, rota_ref = referencia_2opt(D, rng)
    psi_ac = (1 + eps) * psi_ref
    print(f"Psi_ref (2-opt) = {psi_ref:.2f}; Psi_aceitavel = {psi_ac:.2f}", flush=True)

    # ---- curva de convergência típica (sem parada antecipada)
    hist = {}
    for Ne in Ne_lista:
        r = ga(D, np.random.default_rng(seed + 100), N, max_ger, n_st, pc, pm, Ne,
               guardar_hist=True)
        hist[Ne] = r
        print(f"n_st={n_st} Ne={Ne}: Psi final = {r['psi']:.2f}", flush=True)

    # ---- R execuções com parada antecipada por solução aceitável
    estudo = {}
    for Ne in Ne_lista:
        gers, psis, tempos = [], [], []
        for rr in range(R):
            t0 = time.perf_counter()
            r = ga(D, np.random.default_rng(1000 * seed + rr), N, max_ger, n_st, pc, pm,
                   Ne, psi_aceitavel=psi_ac)
            tempos.append(time.perf_counter() - t0)
            gers.append(r["ger_aceitavel"] if r["ger_aceitavel"] is not None else -1)
            psis.append(r["psi"])
        gers = np.array(gers)
        ok = gers[gers >= 0]
        e = {"sucessos": int(len(ok)), "R": R,
             "psi_media": float(np.mean(psis)), "psi_dp": float(np.std(psis)),
             "psi_min": float(np.min(psis)), "psi_max": float(np.max(psis)),
             "tempo_medio_s": float(np.mean(tempos))}
        if len(ok):
            e["moda_ger"], e["freq_moda"] = moda(ok)
            # moda em classes de 100 gerações (valores quase todos distintos)
            classes = (ok // 100) * 100
            c, fc = moda(classes)
            e["moda_classe_100"] = [c, c + 99]
            e["freq_classe"] = fc
            e["ger_media"] = float(ok.mean())
            e["ger_mediana"] = float(np.median(ok))
            e["ger_min"] = int(ok.min())
            e["ger_max"] = int(ok.max())
        e["geracoes"] = gers.tolist()
        estudo[Ne] = e
        print(f"n_st={n_st} Ne={Ne}: "
              f"{json.dumps({kk: v for kk, v in e.items() if kk != 'geracoes'})}", flush=True)

    res = {"seed": seed, "k": k, "n_por_regiao": n_por_regiao, "N": N, "max_ger": max_ger,
           "n_st": n_st, "pc": pc, "pm": pm, "eps": eps, "psi_ref": psi_ref,
           "psi_aceitavel": psi_ac, "estudo": estudo,
           "final_sem_parada": {Ne: hist[Ne]["psi"] for Ne in Ne_lista},
           "hist_best": {Ne: [float(v) for v in hist[Ne]["hist_best"]] for Ne in Ne_lista},
           "rota_final": {Ne: hist[Ne]["x"].tolist() for Ne in Ne_lista}}
    with open(os.path.join(RES, f"caixeiro_ga_nst{n_st}.json"), "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False)
    return res


def figuras(n_st_lista=(3, 5)):
    """Gera as figuras a partir dos JSONs de cada pressão seletiva."""
    res = {n: json.load(open(os.path.join(RES, f"caixeiro_ga_nst{n}.json"), encoding="utf-8"))
           for n in n_st_lista}
    r0 = res[n_st_lista[0]]
    P, grupos = carrega_pontos(r0["n_por_regiao"], np.random.default_rng(r0["seed"]))

    fig, axs = plt.subplots(1, len(n_st_lista), figsize=(9, 3.3), sharey=True)
    for ax, n in zip(axs, n_st_lista):
        for Ne, h in res[n]["hist_best"].items():
            ax.plot(h, lw=1, label=f"$N_e$={Ne}")
        ax.axhline(res[n]["psi_aceitavel"], color="r", ls="--", lw=0.8, label="$\\Psi_{ac}$")
        ax.set_yscale("log")
        ax.set_xlabel("geração")
        ax.set_title(f"torneio $n_{{st}}$={n}")
    axs[0].set_ylabel("melhor $\\Psi(x)$")
    axs[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "caixeiro_convergencia.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    dados, rot = [], []
    for n in n_st_lista:
        for Ne, e in res[n]["estudo"].items():
            g = np.array(e["geracoes"])
            g = g[g >= 0]
            dados.append(g if len(g) else [np.nan])
            rot.append(f"{n}/{Ne}\n({e['sucessos']}/{e['R']})")
    ax.boxplot(dados, tick_labels=rot)
    ax.set_xlabel("$n_{st}$ / $N_e$ (sucessos)")
    ax.set_ylabel("gerações até $\\Psi_{ac}$")
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "caixeiro_geracoes.png"), dpi=200)
    plt.close(fig)

    # rotas: pior caso sem elitismo x melhor caso com elitismo
    cand = [(n, Ne, v) for n in n_st_lista for Ne, v in res[n]["final_sem_parada"].items()]
    sem = max(((n, Ne, v) for n, Ne, v in cand if Ne == "0"), key=lambda t: t[2])
    com = min(((n, Ne, v) for n, Ne, v in cand if Ne != "0"), key=lambda t: t[2])
    plota_rota(P, grupos, np.array(res[sem[0]]["rota_final"][sem[1]]),
               f"Sem elitismo ($n_{{st}}$={sem[0]}): $\\Psi$ = {sem[2]:.0f}",
               os.path.join(FIG, "caixeiro_rota_sem_elitismo.png"))
    plota_rota(P, grupos, np.array(res[com[0]]["rota_final"][com[1]]),
               f"$n_{{st}}$={com[0]}, $N_e$={com[1]}: $\\Psi$ = {com[2]:.0f}",
               os.path.join(FIG, "caixeiro_rota.png"))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "figuras":
        figuras()
    elif len(sys.argv) > 1:
        main(n_st=int(sys.argv[1]))
    else:
        for n in (3, 5):
            main(n_st=n)
        figuras()
