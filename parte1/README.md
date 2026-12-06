# Parte 1 — Otimização contínua (HC, LRS e GRS)

Implementações próprias (apenas `numpy` para álgebra e `matplotlib` para figuras;
nenhuma biblioteca com os algoritmos prontos).

| Arquivo | Função / Conteúdo | Saídas |
|---|---|---|
| `algoritmos.py` | Módulo reutilizável com Hill Climbing (`hill_climbing`), Local Random Search (`local_random_search`), Global Random Search (`global_random_search`), restrição de caixa (`restringe_caixa`), parada antecipada, cálculo da moda (`moda_continua`), execução padronizada (`rodar_e_salvar`) e plotagem (`plotar_funcao`) | — |
| `funcao1.py` | Função 1 (Esfera 2D, min) — executa HC, LRS e GRS (`R = 100`, máx. `1.000` it.) e identifica o menor `ε` e o menor `σ` | `resultados/f1.json`, `resultados/f1_log.txt`, `figuras/parte1_f1.png` |
| `funcao2.py` | Função 2 (Duas Gaussianas, max) — executa HC, LRS e GRS (`R = 100`, máx. `1.000` it.) e identifica o menor `ε` e o menor `σ` | `resultados/f2.json`, `resultados/f2_log.txt`, `figuras/parte1_f2.png` |
| `funcao3.py` | Função 3 (Ackley 2D, min) — executa HC, LRS e GRS (`R = 100`, máx. `1.000` it.) e identifica o menor `ε` e o menor `σ` | `resultados/f3.json`, `resultados/f3_log.txt`, `figuras/parte1_f3.png` |
| `funcao4.py` | Função 4 (Rastrigin 2D, min) — executa HC, LRS e GRS (`R = 100`, máx. `1.000` it.) e identifica o menor `ε` e o menor `σ` | `resultados/f4.json`, `resultados/f4_log.txt`, `figuras/parte1_f4.png` |
| `funcao5.py` | Função 5 (Cosseno-Gaussiana, max) — executa HC, LRS e GRS (`R = 100`, máx. `1.000` it.) e identifica o menor `ε` e o menor `σ` | `resultados/f5.json`, `resultados/f5_log.txt`, `figuras/parte1_f5.png` |
| `funcao6.py` | Função 6 (Seno Ponderado, max) — executa HC, LRS e GRS (`R = 100`, máx. `1.000` it.) e identifica o menor `ε` e o menor `σ` | `resultados/f6.json`, `resultados/f6_log.txt`, `figuras/parte1_f6.png` |

## Parâmetros e protocolo adotados

- **Restrição de caixa:** todo candidato gerado tem seus limites verificados e é projetado no domínio `[lb, ub]` via `restringe_caixa`.
- **Critérios de parada:** máximo de `1.000` iterações por rodada ou parada antecipada após `t` iterações consecutivas sem melhoria em `x_best` (`t = 50` no HC, `t = 100` no LRS e `t = 200` no GRS).
- **Moda e convergência:** `R = 100` rodadas independentes com sementes fixas por função; a moda é calculada com arredondamento a 2 casas decimais (complementada por classe modal em 10 faixas).

## Execução

A partir da raiz do repositório:

```powershell
venv\Scripts\python parte1\funcao1.py
venv\Scripts\python parte1\funcao2.py
venv\Scripts\python parte1\funcao3.py
venv\Scripts\python parte1\funcao4.py
venv\Scripts\python parte1\funcao5.py
venv\Scripts\python parte1\funcao6.py
```

Todas as execuções usam sementes fixas (`seed=42`), garantindo reprodutibilidade dos resultados e figuras.
