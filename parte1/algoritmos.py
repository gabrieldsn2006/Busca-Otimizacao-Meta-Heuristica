"""
Parte 1 - Algoritmos contínuos de busca/otimização meta-heurística.

Implementações próprias (apenas NumPy para operações numéricas e Matplotlib
para geração de figuras, sem bibliotecas de otimização prontas):
  - Hill Climbing (Subida de Encosta) com ponto inicial no limite inferior;
  - Local Random Search (LRS) com perturbação gaussiana (0 < sigma < 1);
  - Global Random Search (GRS) com amostragem uniforme no domínio.

Todos os métodos verificam/aplicam restrição de caixa e suportam parada por
número máximo de iterações ou parada antecipada por ausência de melhoria.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def restringe_caixa(x, lb, ub):
    """Verifica se x está nos limites [lb, ub] e projeta na caixa caso ultrapasse."""
    x_arr = np.asarray(x, dtype=float)
    if np.any(x_arr < lb) or np.any(x_arr > ub):
        return np.clip(x_arr, lb, ub)
    return x_arr


def melhor_que(fa, fb, tipo):
    """Retorna True se fa é estritamente melhor que fb segundo o tipo ('min' ou 'max')."""
    if tipo == "min":
        return fa < fb
    if tipo == "max":
        return fa > fb
    raise ValueError(f"Tipo de otimização inválido: {tipo}")


def _pad_hist(hist, max_it):
    """Preenche o histórico até comprimento max_it + 1 mantendo o último f_best."""
    if len(hist) < max_it + 1:
        hist.extend([hist[-1]] * (max_it + 1 - len(hist)))
    return hist


def hill_climbing(func, lb, ub, tipo, eps, max_it=1000, max_viz=20,
                  paciencia=50, rng=None, guardar_hist=False):
    """Hill Climbing contínuo com ponto inicial no limite inferior do domínio."""
    if rng is None:
        rng = np.random.default_rng()
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)

    x = lb.copy()
    fx = float(func(x))
    hist = [fx] if guardar_hist else None
    sem_melhoria = 0
    parada_ant = False
    it = 0

    for it in range(1, max_it + 1):
        melhorou = False
        for _ in range(max_viz):
            y = restringe_caixa(x + rng.uniform(-eps, eps, size=x.shape), lb, ub)
            fy = float(func(y))
            if melhor_que(fy, fx, tipo):
                x, fx = y, fy
                melhorou = True
                break
        if guardar_hist:
            hist.append(fx)
        if melhorou:
            sem_melhoria = 0
        else:
            sem_melhoria += 1
            if sem_melhoria >= paciencia:
                parada_ant = True
                break

    if guardar_hist:
        _pad_hist(hist, max_it)
    return {
        "x": x,
        "f": float(fx),
        "iteracoes": it,
        "parada_antecipada": parada_ant,
        "hist": hist,
    }


def _busca_aleatoria_iterativa(func, lb, ub, tipo, gerador_passo, max_it,
                              paciencia, rng, guardar_hist):
    """Núcleo compartilhado entre LRS e GRS com parada antecipada."""
    if rng is None:
        rng = np.random.default_rng()
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)

    x = rng.uniform(lb, ub)
    fx = float(func(x))
    hist = [fx] if guardar_hist else None
    sem_melhoria = 0
    parada_ant = False
    it = 0

    for it in range(1, max_it + 1):
        y = restringe_caixa(gerador_passo(x, lb, ub, rng), lb, ub)
        fy = float(func(y))
        if melhor_que(fy, fx, tipo):
            x, fx = y, fy
            sem_melhoria = 0
        else:
            sem_melhoria += 1
        if guardar_hist:
            hist.append(fx)
        if sem_melhoria >= paciencia:
            parada_ant = True
            break

    if guardar_hist:
        _pad_hist(hist, max_it)
    return {
        "x": x,
        "f": float(fx),
        "iteracoes": it,
        "parada_antecipada": parada_ant,
        "hist": hist,
    }


def local_random_search(func, lb, ub, tipo, sigma, max_it=1000,
                        paciencia=100, rng=None, guardar_hist=False):
    """Local Random Search (LRS) com perturbação gaussiana N(0, sigma^2 I)."""
    if not (0.0 < sigma < 1.0):
        raise ValueError(f"sigma deve satisfazer 0 < sigma < 1, recebido {sigma}")
    return _busca_aleatoria_iterativa(
        func, lb, ub, tipo,
        lambda x, _lb, _ub, r: x + r.normal(0.0, sigma, size=x.shape),
        max_it, paciencia, rng, guardar_hist,
    )


def global_random_search(func, lb, ub, tipo, max_it=1000,
                         paciencia=200, rng=None, guardar_hist=False):
    """Global Random Search (GRS) com candidatos uniformes nos limites do domínio."""
    return _busca_aleatoria_iterativa(
        func, lb, ub, tipo,
        lambda _x, lo, hi, r: r.uniform(lo, hi),
        max_it, paciencia, rng, guardar_hist,
    )


def moda_continua(valores, casas=2):
    """Calcula a moda após arredondamento e o intervalo modal em 10 classes."""
    arr = np.asarray(valores, dtype=float)
    arred = np.round(arr, casas)
    vals, counts = np.unique(arred, return_counts=True)
    idx = int(np.argmax(counts))
    moda_val = float(vals[idx])
    if moda_val == 0.0:
        moda_val = 0.0

    v_min, v_max = float(arr.min()), float(arr.max())
    if np.isclose(v_min, v_max):
        moda_classe = [v_min, v_max]
        freq_classe = int(len(arr))
    else:
        hist_c, edges = np.histogram(arr, bins=10)
        b = int(np.argmax(hist_c))
        moda_classe = [float(edges[b]), float(edges[b + 1])]
        freq_classe = int(hist_c[b])

    return {
        "moda": moda_val,
        "freq_moda": int(counts[idx]),
        "moda_classe": moda_classe,
        "freq_classe": freq_classe,
    }


def resumir_rodadas(rodadas, f_otimo, tol, tipo, casas_moda=2):
    """Consolida métricas estatísticas e a moda das R rodadas."""
    fs = np.array([r["f"] for r in rodadas], dtype=float)
    its = np.array([r["iteracoes"] for r in rodadas], dtype=float)
    paradas = np.array([r["parada_antecipada"] for r in rodadas], dtype=bool)
    sucessos = np.abs(fs - f_otimo) <= tol

    melhor = float(fs.min() if tipo == "min" else fs.max())
    pior = float(fs.max() if tipo == "min" else fs.min())
    info_moda = moda_continua(fs, casas=casas_moda)

    return {
        "R": int(len(rodadas)),
        **info_moda,
        "media": float(fs.mean()),
        "dp": float(fs.std()),
        "mediana": float(np.median(fs)),
        "melhor": melhor,
        "pior": pior,
        "it_media": float(its.mean()),
        "it_mediana": float(np.median(its)),
        "taxa_parada_antecipada": float(paradas.mean()),
        "taxa_sucesso": float(sucessos.mean()),
    }


def _selecionar_hiperparametro(resumos, grade, tipo):
    """Escolhe o menor hiperparâmetro com sucesso >= 50% (fallback: melhor mediana)."""
    candidatos = [v for v in grade if resumos[str(v)]["taxa_sucesso"] >= 0.50]
    if candidatos:
        escolhido = min(candidatos)
    else:
        chave = min if tipo == "min" else max
        escolhido = chave(grade, key=lambda v: resumos[str(v)]["mediana"])

    melhor_taxa = max(grade, key=lambda v: (resumos[str(v)]["taxa_sucesso"], -v))
    alta_cons = [v for v in grade if resumos[str(v)]["taxa_sucesso"] >= 0.90]
    return {
        "otimo": float(escolhido),
        "melhor_sucesso": float(melhor_taxa),
        "alta_consistencia": float(min(alta_cons)) if alta_cons else None,
    }


def executar_problema(prob, seed=42, R=100, max_it=1000, max_viz=20,
                      pac_hc=50, pac_lrs=100, pac_grs=200):
    """Executa o protocolo completo (HC, LRS, GRS) para um problema contínuo."""
    func = prob["func"]
    lb = np.asarray(prob["lb"], dtype=float)
    ub = np.asarray(prob["ub"], dtype=float)
    tipo = prob["tipo"]
    f_otimo = float(prob["f_otimo"])
    tol = float(prob["tol"])
    eps_grade = list(prob["eps_grade"])
    sigma_grade = list(prob["sigma_grade"])
    pid = int(prob["id"].lstrip("F"))

    # --- Hill Climbing: varredura de epsilon
    hc_resumos = {}
    for idx, eps in enumerate(eps_grade):
        rng = np.random.default_rng(seed * 10000 + pid * 1000 + 100 + idx)
        rodadas = [
            hill_climbing(func, lb, ub, tipo, eps, max_it=max_it,
                          max_viz=max_viz, paciencia=pac_hc, rng=rng)
            for _ in range(R)
        ]
        hc_resumos[str(eps)] = resumir_rodadas(rodadas, f_otimo, tol, tipo)
    sel_hc = _selecionar_hiperparametro(hc_resumos, eps_grade, tipo)

    # --- Local Random Search: varredura de sigma
    lrs_resumos = {}
    for idx, sigma in enumerate(sigma_grade):
        rng = np.random.default_rng(seed * 10000 + pid * 1000 + 200 + idx)
        rodadas = [
            local_random_search(func, lb, ub, tipo, sigma, max_it=max_it,
                                paciencia=pac_lrs, rng=rng)
            for _ in range(R)
        ]
        lrs_resumos[str(sigma)] = resumir_rodadas(rodadas, f_otimo, tol, tipo)
    sel_lrs = _selecionar_hiperparametro(lrs_resumos, sigma_grade, tipo)

    # --- Global Random Search
    rng_grs = np.random.default_rng(seed * 10000 + pid * 1000 + 300)
    rodadas_grs = [
        global_random_search(func, lb, ub, tipo, max_it=max_it,
                             paciencia=pac_grs, rng=rng_grs)
        for _ in range(R)
    ]
    grs_resumo = resumir_rodadas(rodadas_grs, f_otimo, tol, tipo)

    # --- Curvas medianas de convergência (R=100 com histórico completo)
    eps_opt = sel_hc["otimo"]
    sig_opt = sel_lrs["otimo"]

    rng_c_hc = np.random.default_rng(seed * 10000 + pid * 1000 + 401)
    h_hc = [
        hill_climbing(func, lb, ub, tipo, eps_opt, max_it=max_it,
                      max_viz=max_viz, paciencia=pac_hc, rng=rng_c_hc,
                      guardar_hist=True)["hist"]
        for _ in range(R)
    ]
    rng_c_lrs = np.random.default_rng(seed * 10000 + pid * 1000 + 402)
    h_lrs = [
        local_random_search(func, lb, ub, tipo, sig_opt, max_it=max_it,
                            paciencia=pac_lrs, rng=rng_c_lrs,
                            guardar_hist=True)["hist"]
        for _ in range(R)
    ]
    rng_c_grs = np.random.default_rng(seed * 10000 + pid * 1000 + 403)
    h_grs = [
        global_random_search(func, lb, ub, tipo, max_it=max_it,
                             paciencia=pac_grs, rng=rng_c_grs,
                             guardar_hist=True)["hist"]
        for _ in range(R)
    ]

    return {
        "id": prob["id"],
        "nome": prob["nome"],
        "tipo": tipo,
        "lb": lb.tolist(),
        "ub": ub.tolist(),
        "f_otimo": f_otimo,
        "tol": tol,
        "max_it": max_it,
        "R": R,
        "paciencia": {"HC": pac_hc, "LRS": pac_lrs, "GRS": pac_grs},
        "eps_grade": eps_grade,
        "sigma_grade": sigma_grade,
        "eps_otimo": sel_hc["otimo"],
        "eps_melhor_sucesso": sel_hc["melhor_sucesso"],
        "eps_alta_consistencia": sel_hc["alta_consistencia"],
        "sigma_otimo": sel_lrs["otimo"],
        "sigma_melhor_sucesso": sel_lrs["melhor_sucesso"],
        "sigma_alta_consistencia": sel_lrs["alta_consistencia"],
        "HC": hc_resumos,
        "LRS": lrs_resumos,
        "GRS": grs_resumo,
        "curvas_mediana": {
            "HC": np.median(np.array(h_hc), axis=0).tolist(),
            "LRS": np.median(np.array(h_lrs), axis=0).tolist(),
            "GRS": np.median(np.array(h_grs), axis=0).tolist(),
        },
    }


def _usar_symlog(valores, f_otimo):
    """Usa symlog quando a faixa de valores ultrapassa duas ordens de grandeza."""
    vmax = float(np.max(valores))
    vmin = float(np.min(valores))
    return vmin >= 0.0 and vmax > 100.0 and f_otimo >= 0.0


def _configurar_eixo_y(ax, valores, f_otimo):
    """Configura escala symlog com folga visual para exibir o ótimo e os extremos."""
    if _usar_symlog(valores, f_otimo):
        ax.set_yscale("symlog", linthresh=0.1)
        vmax = max(float(np.max(valores)), 1.0)
        top = vmax * 2.5
        ax.set_ylim(bottom=-0.04, top=top)
        ticks = [t for t in [0, 1e-1, 1e0, 1e1, 1e2, 1e3, 1e4] if t <= top]
        ax.set_yticks(ticks)


def _configurar_eixo_x_hiperparametros(ax, valores):
    """Usa escala log no eixo x quando a grade de epsilon é muito mais larga que a de sigma.

    Só é acionada para grades com valores acima de 5 (ex.: F5), em que os pontos
    do LRS (0 < sigma < 1) ficariam sobrepostos numa escala linear.
    """
    v_min, v_max = float(min(valores)), float(max(valores))
    if v_max <= 5.0:
        return
    ax.set_xscale("log")
    ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
             if v_min <= t <= v_max]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def _desenha_hiperparametros(ax, res, fontsize_leg=6.8, fontsize_lbl=8,
                             fontsize_tit=9, fontsize_tick=8):
    """Desenha sensibilidade de f(x) mediano a epsilon (HC) e sigma (LRS)."""
    eps_g = res["eps_grade"]
    sig_g = res["sigma_grade"]
    med_hc = [res["HC"][str(e)]["mediana"] for e in eps_g]
    med_lrs = [res["LRS"][str(s)]["mediana"] for s in sig_g]

    ax.plot(eps_g, med_hc, "o-", lw=1.2, ms=4, label=r"HC ($\varepsilon$)")
    ax.plot(sig_g, med_lrs, "s--", lw=1.2, ms=4, label=r"LRS ($\sigma$)")
    ax.axhline(res["f_otimo"], color="r", ls="--", lw=1.1, zorder=5, label="ótimo")

    _configurar_eixo_y(ax, med_hc + med_lrs, res["f_otimo"])
    _configurar_eixo_x_hiperparametros(ax, eps_g + sig_g)
    ax.set_xlabel(r"$\varepsilon$ (HC) ou $\sigma$ (LRS)", fontsize=fontsize_lbl)
    ax.tick_params(labelsize=fontsize_tick)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=fontsize_leg, loc="best")


def _desenha_convergencia(ax, res, fontsize_leg=6.5, fontsize_lbl=8,
                          fontsize_tit=9, fontsize_tick=8):
    """Desenha evolução mediana de f(x) ao longo das iterações."""
    c = res["curvas_mediana"]
    its = np.arange(len(c["HC"]))
    ax.plot(its, c["HC"], lw=1.2, label=rf"HC ($\varepsilon$={res['eps_otimo']:g})")
    ax.plot(its, c["LRS"], lw=1.2, label=rf"LRS ($\sigma$={res['sigma_otimo']:g})")
    ax.plot(its, c["GRS"], lw=1.2, label="GRS")
    ax.axhline(res["f_otimo"], color="r", ls="--", lw=1.1, zorder=5, label="ótimo")

    todos = c["HC"] + c["LRS"] + c["GRS"]
    _configurar_eixo_y(ax, todos, res["f_otimo"])
    ax.set_xlabel("iteração", fontsize=fontsize_lbl)
    ax.tick_params(labelsize=fontsize_tick)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=fontsize_leg, loc="best")


def plotar_funcao(res, arq_saida):
    """Plota figura 1x2 (sensibilidade + convergência) para uma função, em 1 coluna IEEE."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.85))
    _desenha_hiperparametros(
        axs[0], res, fontsize_leg=7.8, fontsize_lbl=9, fontsize_tit=10, fontsize_tick=8.5
    )
    axs[0].set_title("Sensibilidade", fontsize=10)
    axs[0].set_ylabel("f(x) final (mediana)", fontsize=9)

    _desenha_convergencia(
        axs[1], res, fontsize_leg=7.5, fontsize_lbl=9, fontsize_tit=10, fontsize_tick=8.5
    )
    axs[1].set_title("Convergência mediana", fontsize=10)
    axs[1].set_ylabel("melhor f(x) (mediana)", fontsize=9)

    fig.tight_layout()
    fig.savefig(arq_saida, dpi=200)
    plt.close(fig)


def _formatar_linha_log(nome_alg, h_str, r):
    """Formata uma linha de resumo estatístico para log em texto."""
    return (
        f"  {nome_alg:<4} {h_str:>8} | moda={r['moda']:8.2f} ({r['freq_moda']:3d}/{r['R']}) "
        f"| med={r['mediana']:9.4f} | melhor={r['melhor']:9.4f} "
        f"| suc={100 * r['taxa_sucesso']:5.1f}% | it_med={r['it_mediana']:6.1f} "
        f"| early={100 * r['taxa_parada_antecipada']:5.1f}%"
    )


def rodar_e_salvar(prob, pasta_parte1, seed=42, R=100, max_it=1000):
    """Executa o protocolo completo de uma função e salva JSON, log e figura PNG."""
    pasta_res = os.path.join(pasta_parte1, "resultados")
    pasta_fig = os.path.join(pasta_parte1, "figuras")
    os.makedirs(pasta_res, exist_ok=True)
    os.makedirs(pasta_fig, exist_ok=True)

    res = executar_problema(prob, seed=seed, R=R, max_it=max_it)
    slug = res["id"].lower()

    linhas = [
        f"Parte 1 - {res['id']} ({res['nome']}, {res['tipo']}, "
        f"f*={res['f_otimo']:.5f}, tol={res['tol']}, seed={seed}, R={R}, max_it={max_it})",
        f"  HC  eps_otimo = {res['eps_otimo']} "
        f"(melhor_sucesso={res['eps_melhor_sucesso']}, >=90%={res['eps_alta_consistencia']})",
    ]
    for eps in res["eps_grade"]:
        linhas.append(_formatar_linha_log("HC", f"eps={eps}", res["HC"][str(eps)]))

    linhas.append(
        f"  LRS sigma_otimo = {res['sigma_otimo']} "
        f"(melhor_sucesso={res['sigma_melhor_sucesso']}, >=90%={res['sigma_alta_consistencia']})"
    )
    for sig in res["sigma_grade"]:
        linhas.append(_formatar_linha_log("LRS", f"sig={sig}", res["LRS"][str(sig)]))

    linhas.append(_formatar_linha_log("GRS", "-", res["GRS"]))
    texto_log = "\n".join(linhas) + "\n"
    print(texto_log, end="")

    with open(os.path.join(pasta_res, f"{slug}_log.txt"), "w", encoding="utf-8") as fp:
        fp.write(texto_log)
    with open(os.path.join(pasta_res, f"{slug}.json"), "w", encoding="utf-8") as fp:
        json.dump(res, fp, indent=2, ensure_ascii=False)

    plotar_funcao(res, os.path.join(pasta_fig, f"parte1_{slug}.png"))
    return res
