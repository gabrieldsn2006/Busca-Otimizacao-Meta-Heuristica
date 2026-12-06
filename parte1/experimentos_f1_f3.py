"""
Parte 1 - Experimentos para as Funções 1, 2 e 3 (otimização contínua).

Executa Hill Climbing (HC), Local Random Search (LRS) e Global Random Search (GRS)
em R = 100 rodadas independentes com máximo de 1.000 iterações e parada antecipada,
identifica o menor epsilon (HC) e o menor sigma (LRS) que convergem ao ótimo,
compõe o resumo das modas e gera as figuras em parte1/figuras/.
"""
import json
import os
import sys
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

from algoritmos import (
    executar_problema,
    plotar_convergencia,
    plotar_hiperparametros,
)

FIG = os.path.join(AQUI, "figuras")
RES = os.path.join(AQUI, "resultados")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def f1(x):
    """Função 1 (minimizar): f(x1, x2) = x1^2 + x2^2, domínio [-100, 100]^2."""
    return float(x[0] ** 2 + x[1] ** 2)


def f2(x):
    """Função 2 (maximizar): soma de duas gaussianas, x1 in [-2, 4], x2 in [-2, 5]."""
    return float(
        np.exp(-(x[0] ** 2 + x[1] ** 2))
        + 2.0 * np.exp(-((x[0] - 1.7) ** 2 + (x[1] - 1.7) ** 2))
    )


def f3(x):
    """Função 3 (minimizar, Ackley 2D): domínio [-8, 8]^2."""
    r = np.sqrt(0.5 * (x[0] ** 2 + x[1] ** 2))
    c = 0.5 * (np.cos(2.0 * np.pi * x[0]) + np.cos(2.0 * np.pi * x[1]))
    return float(-20.0 * np.exp(-0.2 * r) - np.exp(c) + 20.0 + np.e)


PROBLEMAS = [
    {
        "id": "F1",
        "nome": "Esfera 2D",
        "func": f1,
        "lb": [-100.0, -100.0],
        "ub": [100.0, 100.0],
        "tipo": "min",
        "f_otimo": 0.0,
        "tol": 0.05,
        "eps_grade": [0.1, 0.2, 0.3, 0.4, 0.5, 1.0],
        "sigma_grade": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9],
    },
    {
        "id": "F2",
        "nome": "Duas Gaussianas",
        "func": f2,
        "lb": [-2.0, -2.0],
        "ub": [4.0, 5.0],
        "tipo": "max",
        "f_otimo": 2.00311675,
        "tol": 0.05,
        "eps_grade": [0.1, 0.5, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0],
        "sigma_grade": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
    },
    {
        "id": "F3",
        "nome": "Ackley 2D",
        "func": f3,
        "lb": [-8.0, -8.0],
        "ub": [8.0, 8.0],
        "tipo": "min",
        "f_otimo": 0.0,
        "tol": 0.50,
        "eps_grade": [0.1, 0.5, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5],
        "sigma_grade": [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9],
    },
]


def _formatar_linha(nome_alg, h_str, r):
    return (
        f"  {nome_alg:<4} {h_str:>8} | moda={r['moda']:8.2f} ({r['freq_moda']:3d}/{r['R']}) "
        f"| med={r['mediana']:9.4f} | melhor={r['melhor']:9.4f} "
        f"| suc={100 * r['taxa_sucesso']:5.1f}% | it_med={r['it_mediana']:6.1f} "
        f"| early={100 * r['taxa_parada_antecipada']:5.1f}%"
    )


def main(seed=42, R=100, max_it=1000):
    resultados = {}
    linhas_log = [f"Parte 1 - F1 a F3 (seed={seed}, R={R}, max_it={max_it})"]

    for prob in PROBLEMAS:
        res = executar_problema(prob, seed=seed, R=R, max_it=max_it)
        resultados[prob["id"]] = res

        linhas_log.append(
            f"\n=== {res['id']} ({res['nome']}, {res['tipo']}, f*={res['f_otimo']:.5f}, tol={res['tol']}) ==="
        )
        linhas_log.append(
            f"  HC  eps_otimo = {res['eps_otimo']} "
            f"(melhor_sucesso={res['eps_melhor_sucesso']}, >=90%={res['eps_alta_consistencia']})"
        )
        for eps in res["eps_grade"]:
            linhas_log.append(_formatar_linha("HC", f"eps={eps}", res["HC"][str(eps)]))

        linhas_log.append(
            f"  LRS sigma_otimo = {res['sigma_otimo']} "
            f"(melhor_sucesso={res['sigma_melhor_sucesso']}, >=90%={res['sigma_alta_consistencia']})"
        )
        for sig in res["sigma_grade"]:
            linhas_log.append(_formatar_linha("LRS", f"sig={sig}", res["LRS"][str(sig)]))

        linhas_log.append(_formatar_linha("GRS", "-", res["GRS"]))

    texto_log = "\n".join(linhas_log) + "\n"
    print(texto_log, end="")

    with open(os.path.join(RES, "f1_f3_log.txt"), "w", encoding="utf-8") as fp:
        fp.write(texto_log)
    with open(os.path.join(RES, "f1_f3.json"), "w", encoding="utf-8") as fp:
        json.dump(resultados, fp, indent=2, ensure_ascii=False)

    lista_res = [resultados["F1"], resultados["F2"], resultados["F3"]]
    plotar_hiperparametros(
        lista_res, os.path.join(FIG, "parte1_hiperparametros_f1_f3.png")
    )
    plotar_convergencia(
        lista_res, os.path.join(FIG, "parte1_convergencia_f1_f3.png")
    )
    return resultados


if __name__ == "__main__":
    main()
