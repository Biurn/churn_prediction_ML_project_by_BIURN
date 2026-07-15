# Prédiction de Churn Client

## Problématique
Une entreprise de télécommunications souhaite identifier les clients susceptibles de résilier leur contrat afin de mettre en place des actions de fidélisation ciblées.

## Jeu de données
- Source : Telco Customer Churn (Kaggle)
- 7 043 clients
- 21 features (démographie, services souscrits, contrat, charges)

## Approche méthodologique
1. **Analyse exploratoire** : Visualisation des tendances de churn
2. **Feature engineering** : Création de features pertinentes
3. **Modélisation** : Comparaison de 3 algorithmes (Régression Logistique, Random Forest, XGBoost)
4. **Optimisation** : Grid Search sur XGBoost
5. **Interprétabilité** : SHAP pour expliquer les prédictions

## Résultats
- **ROC-AUC** : 0.85 (sur test)
- **Accuracy** : 81%
- **Precision** : 65% pour la classe "churn"
- **Recall** : 58% pour la classe "churn"

## Features les plus importantes
1. Tenure (ancienneté)
2. Contract (type de contrat)
3. TotalCharges
4. MonthlyCharges
5. PaymentMethod

## Insights business
- Les clients avec un contrat mensuel sont **3x plus susceptibles** de partir
- La première année est critique : 40% des churn se produisent dans les 12 premiers mois
- Le paiement par chèque électronique est associé à un risque de churn plus élevé

## Technologies
- Python (Pandas, Scikit-learn, XGBoost)
- SHAP pour l'interprétabilité
- Joblib pour la sauvegarde du modèle

## Prochaine étape
Déploiement du modèle via une API (Projet #3)
