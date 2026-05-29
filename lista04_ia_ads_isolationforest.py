import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

os.makedirs("graficos", exist_ok=True)  # cria a pasta graficos se não existir

pd.set_option('display.max_columns', None)   # mostra todas as colunas
pd.set_option('display.width', 200)          # nao quebra linha no meio
pd.set_option('display.float_format', '{:.2f}'.format)

# 1. Carregando o dataset
df = pd.read_csv('acessos_sistema.csv')

print(f"Registros: {len(df)} | Colunas: {len(df.columns)}")
print(df.describe().round(2))
print("\nValores nulos:", df.isnull().sum().sum())

# 2. Pre processamento
colunas = [
    "hora_acesso",
    "duracao_sessao_min",
    "numero_tentativas_login",
    "ip_diferente_habitual",
    "quantidade_paginas_acessadas",
]

X_scaled = StandardScaler().fit_transform(df[colunas])

# 3. Treinamento
# contamination=0.1 -> espero que ~10% dos registros sejam anomalias
modelo = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
modelo.fit(X_scaled)

df["classificacao"] = modelo.predict(X_scaled)           # -1 = anomalia, 1 = normal
df["score"]         = modelo.decision_function(X_scaled) # quanto menor, mais anomalo
df["legenda"]       = df["classificacao"].map({1: "Normal", -1: "Anomalia"})

# 4. Resultados
print("\n--- Distribuicao ---")
print(df["legenda"].value_counts())

print("\n--- Registros anomalos ---")
anomalos = df[df["classificacao"] == -1][colunas + ["score"]].sort_values("score")
print(anomalos.to_string())

print("\n--- Media: normais vs anomalos ---")
print(df.groupby("legenda")[colunas].mean().round(2))

# 5. Graficos
cores = {"Normal": "#4CAF50", "Anomalia": "#F44336"}

def salvar(nome):
    plt.tight_layout()
    plt.savefig(f"graficos/{nome}", dpi=150)
    plt.close()
    print(f"  salvo: graficos/{nome}")

# Grafico 1 - hora vs paginas
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x="hora_acesso", y="quantidade_paginas_acessadas",
                hue="legenda", palette=cores, s=80, edgecolors="black", linewidth=0.4)
plt.title("Hora de Acesso vs Paginas Acessadas")
plt.xlabel("Hora"); plt.ylabel("Paginas Acessadas")
salvar("g1_hora_vs_paginas.png")

# Grafico 2 - hora vs duracao
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x="hora_acesso", y="duracao_sessao_min",
                hue="legenda", palette=cores, s=80, edgecolors="black", linewidth=0.4)
plt.title("Hora de Acesso vs Duracao da Sessao")
plt.xlabel("Hora"); plt.ylabel("Duracao (min)")
salvar("g2_hora_vs_duracao.png")

# Grafico 3 - hora vs tentativas
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x="hora_acesso", y="numero_tentativas_login",
                hue="legenda", palette=cores, s=80, edgecolors="black", linewidth=0.4)
plt.title("Hora de Acesso vs Tentativas de Login")
plt.xlabel("Hora"); plt.ylabel("Tentativas de Login")
salvar("g3_hora_vs_tentativas.png")

# Grafico 4 - hora vs ip diferente
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x="hora_acesso", y="ip_diferente_habitual",
                hue="legenda", palette=cores, s=80, edgecolors="black", linewidth=0.4)
plt.title("Hora de Acesso vs IP Diferente do Habitual")
plt.xlabel("Hora"); plt.ylabel("IP Diferente (0=Nao / 1=Sim)")
plt.yticks([0, 1])
salvar("g4_hora_vs_ip.png")

# Grafico 5 - distribuicao do anomaly score
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="score", hue="legenda", palette=cores,
             bins=20, kde=True, element="step")
plt.axvline(0, color="gray", linestyle="--", linewidth=1.2)
plt.title("Distribuicao do Anomaly Score")
plt.xlabel("Score"); plt.ylabel("Frequencia")
salvar("g5_score.png")

# Grafico 6 - boxplot das variaveis
fig, axes = plt.subplots(1, 5, figsize=(18, 5))
for i, col in enumerate(colunas):
    sns.boxplot(data=df, x="legenda", y=col, hue="legenda",
                palette=cores, legend=False, ax=axes[i])
    axes[i].set_title(col.replace("_", "\n"), fontsize=9)
    axes[i].set_xlabel("")
fig.suptitle("Normal vs Anomalia - Comparacao das Variaveis")
salvar("g6_boxplot.png")

# Grafico 7 - contagem
plt.figure(figsize=(6, 4))
contagem = df["legenda"].value_counts()
plt.bar(contagem.index, contagem.values,
        color=[cores[k] for k in contagem.index], edgecolor="black")
for i, v in enumerate(contagem.values):
    plt.text(i, v + 0.3, str(v), ha="center", fontweight="bold")
plt.title("Normal vs Anomalia")
plt.ylabel("Quantidade")
salvar("g7_contagem.png")

print("\nConcluido! Todos os graficos foram salvos em 'graficos/'.")