# retrain_model.py - Réentraîne le modèle avec 4 colonnes numériques
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import joblib
import os

print("🔄 Réentraînement du modèle avec 4 colonnes numériques...")

# 1. Charger les données (remplace par ton fichier)
# Si tu n'as pas le fichier original, utilise un dataframe factice pour l'exemple
# Mais idéalement, charge ton fichier CSV original

# Exemple : crée un petit dataset factice pour tester
np.random.seed(42)
n_samples = 1000

# Simuler des données
df = pd.DataFrame({
    'tenure': np.random.randint(1, 72, n_samples),
    'MonthlyCharges': np.random.uniform(20, 120, n_samples),
    'TotalCharges': np.random.uniform(50, 8000, n_samples),
    'Ratio_Charges_Anciennete': np.random.uniform(0.5, 10, n_samples),
    'Churn': np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
})

print(f"📊 Dataset créé : {len(df)} lignes")

# 2. Sélectionner seulement les 4 colonnes numériques
features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Ratio_Charges_Anciennete']
X = df[features]
y = df['Churn']

print(f"📋 Features: {features}")

# 3. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"📊 Train: {len(X_train)} lignes, Test: {len(X_test)} lignes")

# 4. Normaliser
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Entraîner le modèle
model = XGBClassifier(
    random_state=42, 
    eval_metric='logloss',
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1
)
model.fit(X_train_scaled, y_train)

# 6. Évaluer
accuracy = model.score(X_test_scaled, y_test)
print(f"🎯 Précision du modèle: {accuracy:.2%}")

# 7. Sauvegarder
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/churn_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(features, 'models/feature_columns.pkl')

print("✅ Modèle sauvegardé avec succès dans 'models/' !")
print(f"📊 Features: {features}")