# Lista 04 – Detecção de Anomalias com Isolation Forest

**Disciplina:** Inteligência Artificial  
**Curso:** Análise e Desenvolvimento de Sistemas  
**Aluno:** Diogenes Lucas Souza Cassimiro  
**Data:** Maio / 2026

---

## Introdução

O objetivo dessa atividade foi usar o algoritmo **Isolation Forest** para encontrar acessos fora do padrão em logs de sistema, sem precisar de rótulos (aprendizado não supervisionado).

## Dataset

O arquivo `acessos_sistema.csv` tem 80 registros com 5 variáveis: `hora_acesso`, `duracao_sessao_min`, `numero_tentativas_login`, `ip_diferente_habitual` e `quantidade_paginas_acessadas`. Não há valores nulos.

> O enunciado menciona 100 registros, mas o dataset tem 80. Não afetou a análise.

## Pré-processamento

Usei todas as 5 colunas e apliquei `StandardScaler` para padronizar os dados (média 0, desvio 1). Isso evita que colunas com escala maior, como `duracao_sessao_min` (1 a 300), dominem os cortes do modelo em relação a variáveis binárias.

## Modelo

O Isolation Forest cria árvores de decisão aleatórias e tenta isolar cada ponto. Anomalias são isoladas mais rápido (precisam de menos cortes) e ficam com score mais negativo.

```python
modelo = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
```

- `n_estimators=100` → 100 árvores
- `contamination=0.1` → espero que ~10% dos dados sejam anomalias
- `random_state=42` → reprodutibilidade

## Resultados

O modelo classificou **8 registros como anomalia** (10%) e **72 como normais** (90%).

| Variável | Normal | Anômalo |
|---|---|---|
| `hora_acesso` | 10,4h | 9,9h |
| `duracao_sessao_min` | 43 min | 192 min |
| `numero_tentativas_login` | 3,3 | 2,0 |
| `ip_diferente_habitual` | 0,44 | 1,0 |
| `quantidade_paginas_acessadas` | 16,8 | 79,8 |

Os anômalos se destacam por sessões muito longas e muitas páginas acessadas, sempre com IP diferente do habitual.

## Visualizações

### Hora vs Páginas Acessadas
![g1](graficos/g1_hora_vs_paginas.png)

### Hora vs Duração da Sessão
![g2](graficos/g2_hora_vs_duracao.png)

### Hora vs Tentativas de Login
![g3](graficos/g3_hora_vs_tentativas.png)

### Hora vs IP Diferente
![g4](graficos/g4_hora_vs_ip.png)

### Anomaly Score
![g5](graficos/g5_score.png)

### Boxplot Comparativo
![g6](graficos/g6_boxplot.png)


### Contagem Normal vs Anomalia
![g7](graficos/g7_contagem.png)

## Questões de Reflexão

**1. Quais padrões foram considerados normais?**  
Acessos entre 9h e 16h, 1 tentativa de login, sessão entre 24 e 60 minutos, mesmo IP e até ~20 páginas. Perfil de usuário comum no expediente.

**2. Quais características aparecem mais nos anômalos?**  
IP diferente do habitual em 100% dos casos, horário de madrugada, sessões muito longas (120–300 min) com muitas páginas. Um caso com 9 tentativas de login e sessão de 6 min parece varredura automatizada.

**3. Todas as anomalias são problemas de segurança?**  
Não. Um admin fazendo manutenção de madrugada ou um funcionário viajando também cairiam como anomalia. O modelo serve pra triagem, não pra decisão final.

**4. Que tipos de falso positivo podem ocorrer?**  
Admin em plantão, funcionário viajando com IP diferente, home office pela primeira vez, usuário que esqueceu a senha, backup automatizado com sessão longa.

**5. Como usar isso num sistema real?**  
Coletando logs continuamente, retreinando o modelo periodicamente, gerando alertas por níveis de risco e tendo analistas validando os casos suspeitos.

## Conclusão

O Isolation Forest identificou 8 registros anômalos com IP diferente, sessões longas e muitas páginas acessadas. Funcionou bem como ferramenta de triagem, mas nem toda anomalia é uma ameaça real — a análise humana é sempre necessária pra fazer essa distinção.

---

*Código: `lista04_ia_ads_isolationforest.py` | Dataset: `acessos_sistema.csv` | Gráficos: `graficos/`*
