"""
Parte 2.3 - Comparação entre métodos.

Minimizar f(x) = 10 n + sum_i (x_i^2 - 10 cos(pi x_i)),  n = 50,
com x_i em [-5.12, 5.12] (restrição em caixa). Mínimo global f(0) = 0.

Métodos:
  * GA não canônico (representação em ponto flutuante):
      - seleção por torneio;
      - recombinação SBX com eta = 1;
      - mutação gaussiana: x <- x + sigma (x_u - x_l) . n,  n ~ N(0, I);
      - elitismo com N_e indivíduos.
  * Têmpera Simulada (baixo custo de memória: guarda apenas x_best e x_cand),
    com o mesmo número de avaliações da função que o GA.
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

n = 50
XL, XU = -5.12, 5.12


def f(X):
    """Aceita um vetor (p,) ou uma matriz (N, p) de candidatos."""
    X = np.atleast_2d(X)
    return 10 * n + np.sum(X ** 2 - 10 * np.cos(np.pi * X), axis=1)


# ----------------------------------------------------------------------------
# GA não canônico
# ----------------------------------------------------------------------------
def sbx(X1, X2, eta, rng):
    """SBX vetorial (slides): filhos simétricos em torno dos pais."""
    r = rng.uniform(size=X1.shape)
    beta = np.where(r <= 0.5,
                    (2 * r) ** (1 / (eta + 1)),
                    (1 / (2 * (1 - r))) ** (1 / (eta + 1)))
    C1 = 0.5 * ((1 + beta) * X1 + (1 - beta) * X2)
    C2 = 0.5 * ((1 - beta) * X1 + (1 + beta) * X2)
    return C1, C2


def mutacao_gaussiana(X, pm, sigma, rng):
    """Cada gene da prole sofre, com prob. pm, x_ij <- x_ij + sigma (x_u - x_l) n_ij."""
    m = rng.uniform(size=X.shape) < pm
    X = X + m * sigma * (XU - XL) * rng.standard_normal(X.shape)
    return X


def ga(N, rng, max_ger=2000, n_st=2, pc=0.9, eta=1.0, pm=0.01, sigma=0.05, Ne=2,
       guardar_hist=False):
    if pm is None:
        pm = 1.0 / n                         # ~1 gene mutado por indivíduo
    X = rng.uniform(XL, XU, size=(N, n))
    fx = f(X)
    aval = N
    hist = [fx.min()]
    for g in range(max_ger):
        # seleção por torneio
        cand = rng.integers(N, size=(N, n_st))
        pais = cand[np.arange(N), np.argmin(fx[cand], axis=1)]
        P1, P2 = X[pais[0::2]], X[pais[1::2]]
        m = min(len(P1), len(P2))
        P1, P2 = P1[:m], P2[:m]
        # recombinação SBX com probabilidade pc (por casal)
        C1, C2 = sbx(P1, P2, eta, rng)
        faz = rng.uniform(size=(m, 1)) <= pc
        C1 = np.where(faz, C1, P1)
        C2 = np.where(faz, C2, P2)
        prole = np.vstack([C1, C2])
        if len(prole) < N:                   # N ímpar
            prole = np.vstack([prole, X[pais[-1:]]])
        # mutação gaussiana + restrição em caixa
        prole = np.clip(mutacao_gaussiana(prole, pm, sigma, rng), XL, XU)
        fp = f(prole)
        aval += N
        # elitismo
        if Ne > 0:
            elite = np.argsort(fx)[:Ne]
            piores = np.argsort(fp)[-Ne:]
            prole[piores], fp[piores] = X[elite], fx[elite]
        X, fx = prole, fp
        if guardar_hist:
            hist.append(fx.min())
    ib = np.argmin(fx)
    return {"f": float(fx[ib]), "x": X[ib], "aval": aval, "hist": hist,
            "memoria_floats": int(2 * N * n)}   # população + prole


# ----------------------------------------------------------------------------
# Têmpera Simulada (contínua, Algoritmo 5 dos slides)
# ----------------------------------------------------------------------------
def tempera_simulada(rng, max_aval, sigma=0.1, T0=10.0, alpha=None, Tf=1e-4,
                     guardar_hist=False, passo_hist=100):
    if alpha is None:                        # decaimento geométrico T0 -> Tf
        alpha = (Tf / T0) ** (1 / max_aval)
    x = rng.uniform(XL, XU, size=n)
    fx = f(x)[0]
    T = T0
    hist = [fx]
    # vetoriza blocos de candidatos? Não: SA é sequencial por definição.
    for i in range(1, max_aval):
        xc = np.clip(x + sigma * rng.standard_normal(n), XL, XU)
        fc = 10 * n + np.sum(xc ** 2 - 10 * np.cos(np.pi * xc))
        if fc < fx or np.exp(-(fc - fx) / T) >= rng.uniform():
            x, fx = xc, fc
        T *= alpha
        if guardar_hist and i % passo_hist == 0:
            hist.append(fx)
    return {"f": float(fx), "x": x, "aval": max_aval, "hist": hist,
            "memoria_floats": int(2 * n)}


# ----------------------------------------------------------------------------
def main(seed=2026, R=10, max_ger=2000, Ns=(10, 20, 50, 100, 200, 400), N_escolhido=None):
    rng0 = np.random.default_rng(seed)
    resultados = {"pop": {}, "seed": seed, "R": R, "max_ger": max_ger}

    # ---- estudo do tamanho da população (mesmo número de gerações)
    for N in Ns:
        fs, ts = [], []
        for r in range(R):
            rng = np.random.default_rng(seed * 1000 + 17 * N + r)
            t0 = time.perf_counter()
            out = ga(N, rng, max_ger)
            ts.append(time.perf_counter() - t0)
            fs.append(out["f"])
        resultados["pop"][N] = {"f_media": float(np.mean(fs)), "f_dp": float(np.std(fs)),
                                "f_min": float(np.min(fs)), "f_max": float(np.max(fs)),
                                "tempo_medio_s": float(np.mean(ts)),
                                "avaliacoes": N * (max_ger + 1),
                                "memoria_floats": 2 * N * n}
        print(N, resultados["pop"][N])

    if N_escolhido is None:
        # joelho: menor N cujo f médio está a <= 10% do melhor f médio (em escala absoluta + 1)
        medias = {N: resultados["pop"][N]["f_media"] for N in Ns}
        melhor = min(medias.values())
        N_escolhido = min(N for N in Ns if medias[N] <= melhor * 1.10 + 1.0)
    resultados["N_escolhido"] = N_escolhido
    orcamento = N_escolhido * (max_ger + 1)
    resultados["orcamento_avaliacoes"] = orcamento
    print("N escolhido:", N_escolhido, "orçamento:", orcamento)

    # ---- comparação GA(N escolhido) x Têmpera Simulada com mesmo orçamento
    comp = {"GA": [], "TS": [], "GA_t": [], "TS_t": []}
    hist_ga, hist_ts = [], []
    for r in range(R):
        rng = np.random.default_rng(seed + 500 + r)
        t0 = time.perf_counter()
        g = ga(N_escolhido, rng, max_ger, guardar_hist=True)
        comp["GA_t"].append(time.perf_counter() - t0)
        rng = np.random.default_rng(seed + 900 + r)
        t0 = time.perf_counter()
        s = tempera_simulada(rng, orcamento, guardar_hist=True, passo_hist=N_escolhido)
        comp["TS_t"].append(time.perf_counter() - t0)
        comp["GA"].append(g["f"])
        comp["TS"].append(s["f"])
        hist_ga.append(g["hist"])
        hist_ts.append(s["hist"])
    resumo = {}
    for m in ("GA", "TS"):
        v = np.array(comp[m])
        resumo[m] = {"f_media": float(v.mean()), "f_dp": float(v.std()),
                     "f_min": float(v.min()), "f_max": float(v.max()),
                     "tempo_medio_s": float(np.mean(comp[m + "_t"]))}
    resumo["GA"]["memoria_floats"] = 2 * N_escolhido * n
    resumo["TS"]["memoria_floats"] = 2 * n
    resultados["comparacao"] = resumo
    print(json.dumps(resumo, indent=2))
    with open(os.path.join(RES, "comparacao_ga_sa.json"), "w", encoding="utf-8") as fp:
        json.dump(resultados, fp, indent=2, ensure_ascii=False)

    # ---- figuras
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    Nv = list(Ns)
    med = [resultados["pop"][N]["f_media"] for N in Nv]
    dp = [resultados["pop"][N]["f_dp"] for N in Nv]
    tm = [resultados["pop"][N]["tempo_medio_s"] for N in Nv]
    ax[0].errorbar(Nv, med, yerr=dp, marker="o", capsize=3)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("tamanho da população N")
    ax[0].set_ylabel("f(x) final (média ± dp)")
    ax[0].set_title(f"GA: {max_ger} gerações, R = {R}")
    a2 = ax[0].twinx()
    a2.plot(Nv, tm, "s--", color="tab:orange", ms=4)
    a2.set_ylabel("tempo médio (s)", color="tab:orange")
    hg = np.median(np.array(hist_ga), axis=0)
    hs = np.median(np.array([h[:len(hg)] for h in hist_ts]), axis=0)
    evals = np.arange(len(hg)) * N_escolhido
    ax[1].plot(evals, hg, label=f"GA (N={N_escolhido})")
    ax[1].plot(evals[:len(hs)], hs, label="Têmpera Simulada")
    ax[1].set_yscale("symlog", linthresh=1)
    ax[1].set_xlabel("avaliações de f")
    ax[1].set_ylabel("melhor f(x) (mediana)")
    ax[1].set_title("Convergência com mesmo orçamento")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "comparacao_ga_sa.png"), dpi=200)
    plt.close(fig)
    return resultados


if __name__ == "__main__":
    main()
