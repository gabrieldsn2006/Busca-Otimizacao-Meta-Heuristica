# Pendências para Conclusão do Trabalho (AV3)

Este documento lista exclusivamente o que falta implementar, executar, redigir e revisar para finalizar o trabalho e deixá-lo pronto para entrega.

---

## 1. Estado atual do projeto

- **Parte 2 (100% concluída):** scripts em `parte2/` (`rainhas_sa.py`, `caixeiro_ga.py`, `comparacao_ga_sa.py`), resultados JSON/logs em `parte2/resultados/`, figuras em `parte2/figuras/` e `Overleaf/figuras/`, e seções completas no relatório (`Overleaf/main.tex`).
- **Parte 1 — Núcleo e Funções 1 a 3 (100% concluído):**
  - `parte1/algoritmos.py`: implementação própria de *Hill Climbing* (`hill_climbing`), *Local Random Search* (`local_random_search`) e *Global Random Search* (`global_random_search`), restrição de caixa (`restringe_caixa`), parada antecipada, cálculo da moda (`moda_continua`), executor padronizado (`rodar_e_salvar`) e geração de figuras 1×2 para coluna única IEEE (`plotar_funcao`).
  - `parte1/funcao1.py`, `parte1/funcao2.py`, `parte1/funcao3.py`: executados com `seed=42`, gerando `parte1/resultados/f1..f3.json`, `f1..f3_log.txt` e `parte1/figuras/parte1_f1..f3.png` (já copiadas para `Overleaf/figuras/`).
  - `Overleaf/main.tex`: Metodologia (algoritmos, protocolo e F1–F3) e Resultados (Tabela I e análise/figuras de F1–F3) já preenchidos.

> **Importante:** não alterar `parte1/funcao1.py`, `parte1/funcao2.py`, `parte1/funcao3.py`, seus resultados em `parte1/resultados/f1..f3.*`, `parte1/figuras/parte1_f1..f3.png`, nem os arquivos de código/resultados da `parte2/`.

---

## 2. Regras e restrições obrigatórias do enunciado

- **Proibido usar bibliotecas com os algoritmos prontos (Obs4):** utilizar apenas biblioteca padrão do Python, `numpy` e `matplotlib` (não importar `scipy`, `sklearn`, `deap`, etc.).
- **Protocolo da Parte 1:**
  - `R = 100` rodadas independentes com sementes fixas e máximo de `1.000` iterações por rodada.
  - Restrição de caixa verificada a cada candidato gerado.
  - Parada antecipada após `t` iterações consecutivas sem melhoria em $\mathbf{x}_{best}$ (já configurada em `algoritmos.py`: `t=50` no HC, `t=100` no LRS, `t=200` no GRS).
  - *Hill Climbing*: ponto inicial no limite inferior do domínio; buscar o **menor $\varepsilon$** que encontra a solução ótima.
  - *Local Random Search*: ponto inicial uniforme no domínio, desvio-padrão $0 < \sigma < 1$; buscar o **menor $\sigma$** que encontra a solução ótima.
  - *Global Random Search*: amostragem uniforme nos limites do domínio (não possui $\sigma$).

---

## 3. Implementação e experimentos das Funções 4, 5 e 6 (`parte1/`) — ✅ CONCLUÍDO

> `funcao4.py`, `funcao5.py` e `funcao6.py` criados e executados (`seed=42`); resultados em `parte1/resultados/f4..f6.*` e figuras em `parte1/figuras/parte1_f4..f6.png`. Tolerâncias adotadas: τ = 0,5 (F4), 0,05 (F5) e 0,25 (F6). PNGs já copiados para `Overleaf/figuras/`.

Criar três scripts individuais em `parte1/`, seguindo exatamente o padrão de `funcao1.py`–`funcao3.py` (chamando `rodar_e_salvar(PROBLEMA, AQUI)` de `parte1/algoritmos.py`):

- **`parte1/funcao4.py`** — Função 4 (**minimizar**, Rastrigin 2D, pág. 4 do enunciado):
  $$f_4(x_1, x_2) = (x_1^2 - 10\cos(2\pi x_1) + 10) + (x_2^2 - 10\cos(2\pi x_2) + 10)$$
  - Domínio: $x_1, x_2 \in [-5{,}12,\; 5{,}12]$ (`lb = [-5.12, -5.12]`, `ub = [5.12, 5.12]`).
  - Ótimo global: $f_4(0, 0) = 0$.

- **`parte1/funcao5.py`** — Função 5 (**maximizar**, pág. 4 do enunciado):
  $$f_5(x_1, x_2) = \frac{x_1\cos(x_1)}{20} + 2e^{-x_1^2 - (x_2 - 1)^2} + 0{,}01\,x_1 x_2$$
  - Domínio: $x_1, x_2 \in [-10, 10]$ (`lb = [-10.0, -10.0]`, `ub = [10.0, 10.0]`).
  - Ótimo global: $f_5 \approx 2{,}0004$ próximo a $(0{,}01,\; 1{,}00)$.

- **`parte1/funcao6.py`** — Função 6 (**maximizar**, pág. 5 do enunciado):
  $$f_6(x_1, x_2) = x_1\sin(4\pi x_1) - x_2\sin(4\pi x_2 + \pi) + 1$$
  - Domínio: $x_1, x_2 \in [-1, 3]$ (`lb = [-1.0, -1.0]`, `ub = [3.0, 3.0]`).
  - Ótimo global: $f_6 \approx 6{,}2523$ próximo a $(2{,}628,\; 2{,}628)$.

### Passos de execução
1. Calibrar `eps_grade`, `sigma_grade` (mantendo $0 < \sigma < 1$) e tolerância `tol` adequados para cada função, garantindo que as grades identifiquem claramente a transição até a convergência (critério padrão em `algoritmos.py`: $\ge 50\%$ das rodadas dentro de `tol` em torno de `f_otimo`).
2. Executar a partir da raiz do repositório:
   ```powershell
   venv\Scripts\python parte1\funcao4.py
   venv\Scripts\python parte1\funcao5.py
   venv\Scripts\python parte1\funcao6.py
   ```
3. Verificar os arquivos gerados:
   - `parte1/resultados/f4.json`, `f4_log.txt`, `f5.json`, `f5_log.txt`, `f6.json`, `f6_log.txt`
   - `parte1/figuras/parte1_f4.png`, `parte1_f5.png`, `parte1_f6.png`
4. Inspecionar visualmente os 3 PNGs (legendas sem sobreposição, linha vermelha do ótimo visível) e copiá-los para `Overleaf/figuras/`.

---

## 4. Completar o relatório LaTeX (`Overleaf/main.tex`) — ✅ CONCLUÍDO (falta só compilar no Overleaf, item 5.3)

Preencher os **4 blocos marcados em vermelho** (`\color{red}...\color{black}`) removendo as marcações de cor, além do resumo/palavras-chave:

1. **Metodologia — Parte 1 (`\subsection{Parte 1 -- Otimização contínua}`):**
   - Adicionar as equações de $f_4$, $f_5$ e $f_6$ (com quebra de linha quando necessário para evitar `Overfull \hbox` na coluna estreita do IEEE), seus domínios, valores ótimos e as tolerâncias $\tau$ adotadas para F4–F6.
   - Se forem adicionadas novas referências na bibliografia (ex.: Rastrigin), garantir que todas estejam citadas com `\cite{...}` no texto.
2. **Resultados — Parte 1 (`Tabela~\ref{tab:parte1_modas}`):**
   - Substituir a linha vermelha pelas 9 linhas de F4, F5 e F6 (HC, LRS e GRS), mantendo exatamente as mesmas 7 colunas (`Função & Alg. & Hiperp. & Moda (freq.) & Mediana & Suc. & It.`) e formatação decimal brasileira (`{,}`).
3. **Resultados — Parte 1 (discussão e figuras de F4–F6):**
   - Escrever os parágrafos de análise para **Função 4**, **Função 5** e **Função 6** (menor $\varepsilon$ e menor $\sigma$, moda das soluções, comportamento da parada antecipada e comparação HC × LRS × GRS).
   - Inserir `parte1_f4.png`, `parte1_f5.png` e `parte1_f6.png` imediatamente após seus respectivos parágrafos usando figuras de **1 coluna** (`\begin{figure}[htbp]`, `width=\columnwidth`), no mesmo padrão de F1–F3 (não usar `figure*`).
4. **Conclusões — Parte 1 (`\section{Conclusões}`):**
   - Redigir a conclusão geral da Parte 1 sintetizando os resultados de HC, LRS e GRS nas 6 funções contínuas.
5. **Resumo (`\begin{abstract}`) e Palavras-chave (`\begin{IEEEkeywords}`):**
   - Atualizar o resumo para contemplar também os principais resultados da Parte 1.
   - Incluir termos da Parte 1 nas palavras-chave (ex.: *hill climbing*, busca aleatória).

---

## 5. Atualizar documentação e preparar entrega final

1. ✅ Atualizar `parte1/README.md` adicionando `funcao4.py`, `funcao5.py` e `funcao6.py` na tabela e nos comandos de execução.
2. ✅ Atualizar o `README.md` da raiz do repositório listando `funcao4.py`–`funcao6.py` na estrutura e na seção de execução.
3. Compilar o relatório final no Overleaf conferindo:
   - 0 erros de compilação e 0 `Overfull \hbox`;
   - nenhum texto em vermelho restante;
   - todas as figuras e tabelas referenciadas no texto e posicionadas nas colunas corretas.
4. **Antes da entrega final no AVA:** remover este arquivo (`PENDENCIAS.md`) do pacote/repositório enviado, entregando o PDF compilado do relatório junto às implementações limpas (`parte1/`, `parte2/`, `CaixeiroGruposGA.csv` e `README.md`).
