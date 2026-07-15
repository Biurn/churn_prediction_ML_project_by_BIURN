# app.py - Application Flask complète avec gestion des colonnes catégorielles
# app.py - Application Flask complète
from flask import Flask, request, render_template, jsonify, send_file
import joblib
import pandas as pd
import numpy as np
import os
from datetime import datetime
import io

# Initialisation de l'application
app = Flask(__name__)
app.config['SECRET_KEY'] = 'votre-cle-secrete-ici'

# Chargement des modèles
print("📦 Chargement des modèles...")

# Chemin vers les modèles
MODEL_PATH = 'models/'
model = joblib.load(os.path.join(MODEL_PATH, 'churn_model.pkl'))
scaler = joblib.load(os.path.join(MODEL_PATH, 'scaler.pkl'))
feature_columns = joblib.load(os.path.join(MODEL_PATH, 'feature_columns.pkl'))

print(f"✅ Modèle chargé avec succès!")
print(f"📊 Features attendues: {feature_columns}")

# Route d'accueil
@app.route('/')
def home():
    """Page d'accueil avec le formulaire"""
    return render_template('index.html')

# Route de prédiction
@app.route('/predict', methods=['POST'])
def predict():
    """Fait une prédiction à partir des données du formulaire"""
    try:
        # Récupérer les données du formulaire
        data = {
            'tenure': float(request.form['tenure']),
            'MonthlyCharges': float(request.form['MonthlyCharges']),
            'TotalCharges': float(request.form['TotalCharges']),
            'Ratio_Charges_Anciennete': float(request.form['Ratio_Charges_Anciennete'])
        }
        
        # Mettre dans le bon ordre des colonnes
        X_input = [[data[col] for col in feature_columns]]
        
        # Normaliser
        X_scaled = scaler.transform(X_input)
        
        # Prédire
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0][1]
        
        # Retourner le résultat
        return render_template('result.html', 
                             prediction=prediction,
                             probability=probability,
                             data=data)
    
    except Exception as e:
        error_msg = f"Erreur lors de la prédiction: {str(e)}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return render_template('index.html', error=error_msg)

# Route API (pour les développeurs)
@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API REST pour les prédictions"""
    try:
        # Récupérer les données JSON
        data = request.get_json()
        
        # Vérifier que toutes les colonnes sont présentes
        for col in feature_columns:
            if col not in data:
                return jsonify({'error': f'Colonne manquante: {col}'}), 400
        
        # Mettre dans le bon ordre
        X_input = [[data[col] for col in feature_columns]]
        
        # Normaliser
        X_scaled = scaler.transform(X_input)
        
        # Prédire
        prediction = int(model.predict(X_scaled)[0])
        probability = float(model.predict_proba(X_scaled)[0][1])
        
        # Retourner le résultat
        return jsonify({
            'prediction': prediction,
            'churn_risk': probability,
            'risk_level': 'high' if prediction == 1 else 'low',
            'message': 'Client à risque' if prediction == 1 else 'Client fidèle',
            'confidence': round(probability * 100, 2)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Route pour exporter le rapport
@app.route('/export')
def export_report():
    """Exporte le rapport en CSV"""
    try:
        # Récupérer les données depuis les paramètres
        data = {
            'tenure': float(request.args.get('tenure', 0)),
            'MonthlyCharges': float(request.args.get('MonthlyCharges', 0)),
            'TotalCharges': float(request.args.get('TotalCharges', 0)),
            'Ratio_Charges_Anciennete': float(request.args.get('Ratio_Charges_Anciennete', 0))
        }
        
        # Prédire
        X_input = [[data[col] for col in feature_columns]]
        X_scaled = scaler.transform(X_input)
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0][1]
        
        # Créer le rapport
        report_data = {
            'Date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'Tenure (mois)': data['tenure'],
            'Facture mensuelle (€)': data['MonthlyCharges'],
            'Facture totale (€)': data['TotalCharges'],
            'Ratio charges/ancienneté': data['Ratio_Charges_Anciennete'],
            'Prédiction (0=OK,1=Risque)': prediction,
            'Risque de churn (%)': round(probability * 100, 2),
            'Recommandation': 'Contacter client' if prediction == 1 else 'Suivi normal'
        }
        
        # Créer DataFrame
        df_report = pd.DataFrame([report_data])
        
        # Exporter en CSV
        output = io.BytesIO()
        df_report.to_csv(output, index=False)
        output.seek(0)
        
        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'report_churn_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        )
    
    except Exception as e:
        return f"Erreur lors de l'export: {str(e)}"

# Route santé (pour monitoring)
@app.route('/health')
def health():
    """Vérifie que l'application fonctionne"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'features': feature_columns,
        'timestamp': datetime.now().isoformat()
    })

# Lancement de l'application
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("🚀 Lancement de l'application...")
    print(f"📍 Accède à l'application sur: http://127.0.0.1:{port}")
    print(f"📡 API disponible sur: http://127.0.0.1:{port}/api/predict")
    app.run(debug=True, host='0.0.0.0', port=port)