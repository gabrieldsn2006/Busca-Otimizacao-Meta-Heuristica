"""Parte 1 - Função 1 (Esfera 2D): f(x1, x2) = x1^2 + x2^2 em [-100, 100]^2."""
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

from algoritmos import rodar_e_salvar


def f1(x):
    """Função 1 (minimizar): f(x1, x2) = x1^2 + x2^2, domínio [-100, 100]^2."""
    return float(x[0] ** 2 + x[1] ** 2)


PROBLEMA = {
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
}


if __name__ == "__main__":
    rodar_e_salvar(PROBLEMA, AQUI)
