import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

# 1️⃣ Charger les données
df = pd.read_csv("data_pretraitee.csv")

# 2️⃣ Séparer X et y
X = df.drop("Exited", axis=1)
y = df["Exited"]

# 3️⃣ Train/Test Split stratifié
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4️⃣ Standardisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 📊 DIAGRAMME AVANT / APRÈS STANDARDISATION
# ==========================================

variables = ['Age', 'Balance', 'CreditScore']

X_train_df = pd.DataFrame(X_train, columns=X.columns)
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
fig.suptitle(
    "Distribution des variables : Avant et Après Standardisation",
    fontsize=14,
    fontweight='bold'
)

# Ligne 1 : Avant standardisation
for i, col in enumerate(variables):
    axes[0, i].hist(
        X_train_df[col],
        bins=30,
        color='steelblue',
        edgecolor='white'
    )
    axes[0, i].set_title(f'{col}', fontsize=12)
    axes[0, i].set_xlabel('Valeur originale', fontsize=10)

axes[0, 0].set_ylabel('Avant\nFréquence', fontsize=11)

# Ligne 2 : Après standardisation
for i, col in enumerate(variables):
    axes[1, i].hist(
        X_train_scaled_df[col],
        bins=30,
        color='orange',
        edgecolor='white'
    )
    axes[1, i].set_title(f'{col}', fontsize=12)
    axes[1, i].set_xlabel('Valeur standardisée', fontsize=10)

axes[1, 0].set_ylabel('Après\nFréquence', fontsize=11)

plt.tight_layout()
plt.savefig(
    "standardisation_avant_apres.png",
    dpi=300,
    bbox_inches='tight'
)
plt.show()

# ==========================================
# 🧠 MODÈLE RÉGRESSION LOGISTIQUE
# ==========================================

# 5️⃣ Modèle
model_lr = LogisticRegression(
    class_weight="balanced",
    random_state=42,
    max_iter=1000
)

# 6️⃣ Entraînement
model_lr.fit(X_train_scaled, y_train)

# 7️⃣ Prédictions
y_pred = model_lr.predict(X_test_scaled)
y_proba = model_lr.predict_proba(X_test_scaled)[:, 1]

# 8️⃣ Affichage des métriques
print("===== Régression Logistique =====")
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1-score  : {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC   : {roc_auc_score(y_test, y_proba):.4f}")

# ==========================================
# 📊 MATRICE DE CONFUSION
# ==========================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Reste (0)', 'Quitte (1)'],
    yticklabels=['Reste (0)', 'Quitte (1)'],
    annot_kws={"size": 14}
)
plt.title(
    'Matrice de Confusion : Régression Logistique',
    fontsize=13,
    fontweight='bold',
    pad=15
)
plt.xlabel('Prédiction du Modèle', fontsize=12)
plt.ylabel('Réalité (Vraies Valeurs)', fontsize=12)
plt.tight_layout()
plt.savefig(
    "matrice_regression_logistique.png",
    dpi=300,
    bbox_inches='tight'
)
plt.show()

# ==========================================
# 📈 COURBE ROC
# ==========================================

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = roc_auc_score(y_test, y_proba)

plt.figure(figsize=(8, 6))
plt.plot(
    fpr, tpr,
    color='blue',
    linewidth=2,
    label=f'Régression Logistique (AUC = {roc_auc:.3f})'
)
plt.plot(
    [0, 1], [0, 1],
    color='red',
    linewidth=1.5,
    linestyle='--',
    label='Aléatoire (AUC = 0.500)'
)
plt.title(
    'Courbe ROC : Régression Logistique',
    fontsize=14,
    fontweight='bold'
)
plt.xlabel('Taux de Faux Positifs (FPR)', fontsize=12)
plt.ylabel('Taux de Vrais Positifs (TPR)', fontsize=12)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    "roc_regression_logistique.png",
    dpi=300,
    bbox_inches='tight'
)
plt.show()

print(f"ROC AUC Régression Logistique : {roc_auc:.3f}")