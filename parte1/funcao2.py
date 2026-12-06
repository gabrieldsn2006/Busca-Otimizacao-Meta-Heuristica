"""Parte 1 - Função 2 (Duas Gaussianas): maximização em [-2, 4] x [-2, 5]."""
import os
import sys
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

from algoritmos import rodar_e_salvar


def f2(x):
    """Função 2 (maximizar): soma de duas gaussianas, x1 in [-2, 4], x2 in [-2, 5]."""
    return float(
        np.exp(-(x[0] ** 2 + x[1] ** 2))
        + 2.0 * np.exp(-((x[0] - 1.7) ** 2 + (x[1] - 1.7) ** 2))
    )


PROBLEMA = {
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
}


if __name__ == "__main__":
    rodar_e_salvar(PROBLEMA, AQUI)
