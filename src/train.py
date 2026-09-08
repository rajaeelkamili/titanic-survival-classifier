"""
Projet 1 — Titanic Survival Classifier
Objectif : prédire si un passager a survécu, à partir de données réelles
(avec valeurs manquantes et variables catégorielles à traiter).
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# 1. CHARGER LES DONNEES REELLES
data = pd.read_csv("../data/titanic.csv")
print(f"Dataset : {data.shape[0]} passagers, {data.shape[1]} colonnes\n")
print("Valeurs manquantes par colonne :")
print(data.isnull().sum()[data.isnull().sum() > 0], "\n")

# 2. NETTOYAGE & PREPROCESSING
# Age manquant -> on remplit avec la médiane (technique simple mais standard)
data["Age"] = data["Age"].fillna(data["Age"].median())

# Embarked manquant (2 lignes seulement) -> on remplit avec la valeur la plus fréquente
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

# Cabin a trop de valeurs manquantes (~77%) -> on la laisse de côté pour ce premier modèle
# Sex et Embarked sont du texte -> il faut les encoder en nombres pour le modèle
data["Sex"] = data["Sex"].map({"male": 0, "female": 1})
data = pd.get_dummies(data, columns=["Embarked"], drop_first=True)

# 3. FEATURES & LABEL
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked_Q", "Embarked_S"]
X = data[features]
y = data["Survived"]

# 4. TRAIN/TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. ENTRAINEMENT
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 6. PREDICTION & EVALUATION
predictions = model.predict(X_test)

acc = accuracy_score(y_test, predictions)
prec = precision_score(y_test, predictions)
rec = recall_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions)

print(f"Accuracy  : {acc:.3f}  (% de prédictions correctes)")
print(f"Precision : {prec:.3f}  (parmi les 'survécu' prédits, combien le sont vraiment)")
print(f"Recall    : {rec:.3f}  (parmi les vrais survivants, combien sont détectés)")
print(f"\nMatrice de confusion :\n{cm}")

# Quels facteurs comptent le plus ?
importance = pd.Series(model.coef_[0], index=features).sort_values(key=abs, ascending=False)
print(f"\nFacteurs les plus influents :\n{importance}")
