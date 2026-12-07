# Busca e Otimização Meta-Heurística (Trabalho AV3)

**Universidade de Fortaleza (UNIFOR)** — Graduação em Ciência da Computação  
Disciplina: **T296 — Inteligência Artificial Computacional** (2026.1)  
Professor: Prof. Msc. Paulo Cirillo Souza Barbosa

**Equipe:**
- Gabriel de Sousa Nobre
- Lorenzo Barros Calheiros Pinheiro
- Victor Lins Gurgel do Amaral

**Repositório GitHub:** https://github.com/gabrieldsn2006/Busca-Otimizacao-Meta-Heuristica

---

## Sobre o projeto

Implementação e análise experimental de meta-heurísticas de busca e otimização para problemas contínuos e discretos.  
Todas as implementações foram desenvolvidas **do zero em Python**, utilizando apenas `numpy` para operações numéricas/vetoriais e `matplotlib` para geração de gráficos, sem o uso de bibliotecas com os algoritmos prontos.

---

## Estrutura do repositório

- `parte1/` — Otimização contínua em $\mathbb{R}^2$ (*Hill Climbing*, *Local Random Search* e *Global Random Search*):
  - `parte1/algoritmos.py`: núcleo compartilhado dos três algoritmos, restrição de caixa, parada antecipada, cálculo de moda, execução (`rodar_e_salvar`) e plotagem (`plotar_funcao`).
  - `parte1/funcao1.py` a `parte1/funcao6.py`: definição e execução individual dos experimentos das **Funções 1 a 6** (resultados em `parte1/resultados/` e gráficos em `parte1/figuras/`).
  - `parte1/README.md`: detalhes e instruções da Parte 1.
- `parte2/` — Otimização combinatória e comparação de métodos:
  - `parte2/rainhas_sa.py`: problema das **8 rainhas** com Têmpera Simulada até encontrar as 92 soluções distintas.
  - `parte2/caixeiro_ga.py`: **caixeiro-viajante 3D** (`CaixeiroGruposGA.csv`) com Algoritmo Genético, torneio, recombinação de dois pontos para permutação, mutação por troca e estudo de elitismo.
  - `parte2/comparacao_ga_sa.py`: comparação entre **GA não canônico** (SBX $\eta=1$ e mutação gaussiana) e **Têmpera Simulada** em função multimodal de 50 variáveis.
  - `parte2/README.md`: detalhes e saídas da Parte 2.
- `Overleaf/` — Código-fonte LaTeX (`main.tex`), figuras (`figuras/`) e relatório final compilado (`IA_AV3.pdf`).
- `CaixeiroGruposGA.csv`: conjunto de pontos tridimensionais (origem + 4 regiões) utilizado na Parte 2.2.
- `Trabalho_BuscaOtimização_Meta_Heurística__IA___2026_1 (1).pdf`: enunciado oficial do trabalho.

---

## Instalação e execução

A partir da raiz do repositório (PowerShell no Windows):

```powershell
python -m venv venv
venv\Scripts\python -m pip install numpy matplotlib
```

Executar os experimentos disponíveis:

```powershell
# Parte 1 (Funções 1 a 6)
venv\Scripts\python parte1\funcao1.py
venv\Scripts\python parte1\funcao2.py
venv\Scripts\python parte1\funcao3.py
venv\Scripts\python parte1\funcao4.py
venv\Scripts\python parte1\funcao5.py
venv\Scripts\python parte1\funcao6.py

# Parte 2
venv\Scripts\python parte2\rainhas_sa.py
venv\Scripts\python parte2\caixeiro_ga.py
venv\Scripts\python parte2\comparacao_ga_sa.py
```

Todas as execuções utilizam sementes fixas para garantir a reprodutibilidade das tabelas e figuras do relatório.
