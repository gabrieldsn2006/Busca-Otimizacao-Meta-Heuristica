"""Parte 1 - Função 5 (Cosseno-Gaussiana): maximização em [-10, 10]^2."""
import os
import sys
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

from algoritmos import rodar_e_salvar


def f5(x):
    """Função 5 (maximizar): x1*cos(x1)/20 + 2*exp(-x1^2 - (x2-1)^2) + 0.01*x1*x2."""
    return float(
        x[0] * np.cos(x[0]) / 20.0
        + 2.0 * np.exp(-x[0] ** 2 - (x[1] - 1.0) ** 2)
        + 0.01 * x[0] * x[1]
    )


# Ótimo global f5 ~ 2,00045 em (0,015; 1,000). O ponto inicial do HC, o limite
# inferior (-10, -10), fica junto a um máximo local de borda (f ~ 1,44); só um
# salto de abertura >= ~10,5 alcança o pico em (0, 1), por isso a grade de
# epsilon se estende até a largura do domínio.
PROBLEMA = {
    "id": "F5",
    "nome": "Cosseno-Gaussiana",
    "func": f5,
    "lb": [-10.0, -10.0],
    "ub": [10.0, 10.0],
    "tipo": "max",
    "f_otimo": 2.00044997,
    "tol": 0.05,
    "eps_grade": [0.1, 1.0, 5.0, 10.0, 10.5, 11.0, 11.5, 12.0, 15.0, 20.0],
    "sigma_grade": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
}


if __name__ == "__main__":
    rodar_e_salvar(PROBLEMA, AQUI)
