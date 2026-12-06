"""Parte 1 - Função 6 (Seno Ponderado): maximização em [-1, 3]^2."""
import os
import sys
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

from algoritmos import rodar_e_salvar


def f6(x):
    """Função 6 (maximizar): x1*sin(4*pi*x1) - x2*sin(4*pi*x2 + pi) + 1."""
    return float(
        x[0] * np.sin(4.0 * np.pi * x[0])
        - x[1] * np.sin(4.0 * np.pi * x[1] + np.pi)
        + 1.0
    )


# Ótimo global f6 ~ 6,25241 em (2,6274; 2,6274). O segundo melhor pico vale
# ~5,7523 (ex.: (2,627; 2,127)), então tol = 0,25 (metade dessa diferença)
# só considera sucesso quem atinge o pico global.
PROBLEMA = {
    "id": "F6",
    "nome": "Seno Ponderado",
    "func": f6,
    "lb": [-1.0, -1.0],
    "ub": [3.0, 3.0],
    "tipo": "max",
    "f_otimo": 6.25241038,
    "tol": 0.25,
    "eps_grade": [0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0],
    "sigma_grade": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
}


if __name__ == "__main__":
    rodar_e_salvar(PROBLEMA, AQUI)
