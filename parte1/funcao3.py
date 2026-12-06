"""Parte 1 - Função 3 (Ackley 2D): minimização em [-8, 8]^2."""
import os
import sys
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

from algoritmos import rodar_e_salvar


def f3(x):
    """Função 3 (minimizar, Ackley 2D): domínio [-8, 8]^2."""
    r = np.sqrt(0.5 * (x[0] ** 2 + x[1] ** 2))
    c = 0.5 * (np.cos(2.0 * np.pi * x[0]) + np.cos(2.0 * np.pi * x[1]))
    return float(-20.0 * np.exp(-0.2 * r) - np.exp(c) + 20.0 + np.e)


PROBLEMA = {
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
}


if __name__ == "__main__":
    rodar_e_salvar(PROBLEMA, AQUI)
