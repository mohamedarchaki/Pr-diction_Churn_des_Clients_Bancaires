import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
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

# 4️⃣ Modèle Forêt Aléatoire optimisé
model_rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# 5️⃣ Entraînement
model_rf.fit(X_train, y_train)

# 6️⃣ Prédictions avec seuil optimisé 0.35
y_proba = model_rf.predict_proba(X_test)[:, 1]
threshold = 0.35
y_pred = (y_proba > threshold).astype(int)

# 7️⃣ Affichage des métriques
print("===== Forêt Aléatoire (Seuil : 0.35) =====")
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
    cmap='Oranges',
    xticklabels=['Reste (0)', 'Quitte (1)'],
    yticklabels=['Reste (0)', 'Quitte (1)'],
    annot_kws={"size": 14}
)
plt.title(
    f'Matrice de Confusion : Forêt Aléatoire (Seuil {threshold})',
    fontsize=13,
    fontweight='bold',
    pad=15
)
plt.xlabel('Prédiction du Modèle', fontsize=12)
plt.ylabel('Réalité (Vraies Valeurs)', fontsize=12)
plt.tight_layout()
plt.savefig("matrice_foret_aleatoire.png", dpi=300, bbox_inches='tight')
plt.show()

# ==========================================
# 📈 COURBE ROC
# ==========================================

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = roc_auc_score(y_test, y_proba)

plt.figure(figsize=(8, 6))
plt.plot(
    fpr, tpr,
    color='orange',
    linewidth=2,
    label=f'Forêt Aléatoire (AUC = {roc_auc:.3f})'
)
plt.plot(
    [0, 1], [0, 1],
    color='red',
    linewidth=1.5,
    linestyle='--',
    label='Aléatoire (AUC = 0.500)'
)
plt.title(
    'Courbe ROC : Forêt Aléatoire',
    fontsize=14,
    fontweight='bold'
)
plt.xlabel('Taux de Faux Positifs (FPR)', fontsize=12)
plt.ylabel('Taux de Vrais Positifs (TPR)', fontsize=12)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("roc_foret_aleatoire.png", dpi=300, bbox_inches='tight')
plt.show()

print(f"ROC AUC Forêt Aléatoire : {roc_auc:.3f}")