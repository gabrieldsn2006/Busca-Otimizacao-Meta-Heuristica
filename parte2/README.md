# Parte 2 — Problemas discretos e comparação de métodos

Implementações próprias (apenas `numpy` para álgebra e `matplotlib` para figuras;
nenhuma biblioteca com os algoritmos prontos).

| Script | Item do enunciado | Saídas |
|---|---|---|
| `rainhas_sa.py` | 2.1 — 8 rainhas com Têmpera Simulada (executa até achar as 92 soluções) | `resultados/rainhas_sa.json`, `resultados/rainhas_92_solucoes.txt`, `figuras/rainhas_*.png` |
| `caixeiro_ga.py` | 2.2 — Caixeiro-viajante 3D (`CaixeiroGruposGA.csv`) com GA, torneio, recombinação de 2 pontos para permutação, mutação por troca e análise de elitismo | `resultados/caixeiro_ga_nst3.json`, `resultados/caixeiro_ga_nst5.json`, `figuras/caixeiro_*.png` |
| `comparacao_ga_sa.py` | 2.3 — GA não canônico (SBX η=1, mutação gaussiana) × Têmpera Simulada em f(x)=10n+Σ(x²−10cos(πx)), n=50 | `resultados/comparacao_ga_sa.json`, `figuras/comparacao_ga_sa.png` |

Execução (a partir da raiz do repositório):

```powershell
python -m venv venv
venv\Scripts\python -m pip install numpy matplotlib
venv\Scripts\python parte2\rainhas_sa.py
venv\Scripts\python parte2\caixeiro_ga.py
venv\Scripts\python parte2\comparacao_ga_sa.py
```

Todas as execuções usam sementes fixas, então os números do relatório são reproduzíveis
(os tempos variam com a máquina).
