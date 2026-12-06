# Parte 1 — Otimização contínua (HC, LRS e GRS)

Implementações próprias (apenas `numpy` para álgebra e `matplotlib` para figuras;
nenhuma biblioteca com os algoritmos prontos).

| Arquivo | Função / Conteúdo | Saídas |
|---|---|---|
| `algoritmos.py` | Módulo reutilizável com Hill Climbing (`hill_climbing`), Local Random Search (`local_random_search`), Global Random Search (`global_random_search`), restrição de caixa (`restringe_caixa`), parada antecipada, cálculo da moda (`moda_continua`) e geração de gráficos (`plotar_funcao`) | — |
| `experimentos_f1_f3.py` | Executa HC, LRS e GRS (`R = 100` rodadas, máx. `1.000` iterações) nas Funções 1, 2 e 3, identificando o menor `ε` (HC) e o menor `σ` (LRS) | `resultados/f1_f3.json`, `resultados/f1_f3_log.txt`, `figuras/parte1_f1.png`, `figuras/parte1_f2.png`, `figuras/parte1_f3.png` |

## Parâmetros e protocolo adotados

- **Restrição de caixa:** todo candidato gerado tem seus limites verificados e é projetado no domínio `[lb, ub]` via `restringe_caixa`.
- **Critérios de parada:** máximo de `1.000` iterações por rodada ou parada antecipada após `t` iterações consecutivas sem melhoria em `x_best` (`t = 50` no HC, `t = 100` no LRS e `t = 200` no GRS).
- **Moda e convergência:** `R = 100` rodadas independentes com sementes fixas por função; a moda é calculada com arredondamento a 2 casas decimais (complementada por classe modal em 10 faixas).

## Execução

A partir da raiz do repositório:

```powershell
venv\Scripts\python parte1\experimentos_f1_f3.py
```

Todas as execuções usam sementes fixas (`seed=42`), garantindo reprodutibilidade dos resultados e figuras.
