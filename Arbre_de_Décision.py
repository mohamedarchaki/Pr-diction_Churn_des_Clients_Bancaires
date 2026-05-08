import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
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

X = df.drop("Exited", axis=1)
y = df["Exited"]

# 2️⃣ Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3️⃣ Modèle Arbre de Décision
model_dt = DecisionTreeClassifier(
    max_depth=5,
    class_weight="balanced",
    random_state=42
)

model_dt.fit(X_train, y_train)

# 4️⃣ Prédictions
y_pred = model_dt.predict(X_test)
y_proba = model_dt.predict_proba(X_test)[:, 1]

# 5️⃣ Affichage métriques
print("===== Arbre de Décision =====")
print("Accuracy  :", accuracy_score(y_test, y_pred))
print("Precision :", precision_score(y_test, y_pred))
print("Recall    :", recall_score(y_test, y_pred))
print("F1-score  :", f1_score(y_test, y_pred))
print("ROC AUC   :", roc_auc_score(y_test, y_proba))

# ======================
# 📊 Matrice de confusion
# ======================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Reste (0)', 'Quitte (1)'],
            yticklabels=['Reste (0)', 'Quitte (1)'])

plt.title('Matrice de Confusion : Arbre de Décision')
plt.xlabel('Prédiction')
plt.ylabel('Réalité')
plt.savefig("matrice_arbre_decision.png", dpi=300)
plt.show()

# ======================
# 📈 Courbe ROC
# ======================

fpr, tpr, _ = roc_curve(y_test, y_proba)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, color='green', label=f'AUC = {roc_auc_score(y_test, y_proba):.3f}')
plt.plot([0,1], [0,1], 'r--')
plt.title('Courbe ROC : Arbre de Décision')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.legend()
plt.savefig("roc_arbre_decision.png", dpi=300)
plt.show()