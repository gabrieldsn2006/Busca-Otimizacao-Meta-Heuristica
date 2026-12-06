"""Parte 1 - Função 4 (Rastrigin 2D): minimização em [-5.12, 5.12]^2."""
import os
import sys
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

from algoritmos import rodar_e_salvar


def f4(x):
    """Função 4 (minimizar, Rastrigin 2D): domínio [-5.12, 5.12]^2."""
    return float(
        (x[0] ** 2 - 10.0 * np.cos(2.0 * np.pi * x[0]) + 10.0)
        + (x[1] ** 2 - 10.0 * np.cos(2.0 * np.pi * x[1]) + 10.0)
    )


# Ótimo global f4(0, 0) = 0. Os mínimos locais vizinhos (ex.: (1, 0)) valem
# aproximadamente 0,995, então tol = 0,5 separa a bacia global das demais.
PROBLEMA = {
    "id": "F4",
    "nome": "Rastrigin 2D",
    "func": f4,
    "lb": [-5.12, -5.12],
    "ub": [5.12, 5.12],
    "tipo": "min",
    "f_otimo": 0.0,
    "tol": 0.50,
    "eps_grade": [0.1, 0.5, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0],
    "sigma_grade": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
}


if __name__ == "__main__":
    rodar_e_salvar(PROBLEMA, AQUI)
