# app.py
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr
import os

# 1️⃣ Charger le modèle, le scaler et les features
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

# Créer le dossier plots si inexistant
os.makedirs("plots", exist_ok=True)

# 2️⃣ Fonctions de visualisation
def plot_feature_importance():
    importances = model.feature_importances_
    plt.figure(figsize=(8,6))
    sns.barplot(x=features, y=importances)
    plt.title("Importance des features")
    plt.xticks(rotation=45)
    plt.tight_layout()
    filepath = "plots/feature_importance.png"
    plt.savefig(filepath)
    plt.close()
    return filepath

def summarize_inputs(inputs):
    df = pd.DataFrame([inputs], columns=features)
    plt.figure(figsize=(8,6))
    sns.heatmap(df.T, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Résumé des inputs")
    plt.tight_layout()
    filepath = "plots/input_summary.png"
    plt.savefig(filepath)
    plt.close()
    return filepath

def predict_price(inputs):
    X_input = np.array(inputs).reshape(1, -1)
    X_scaled = scaler.transform(X_input)
    
    # Prédiction de tous les arbres pour calculer l'intervalle
    preds = np.array([tree.predict(X_scaled)[0] for tree in model.estimators_])
    mean_pred = preds.mean()
    std_pred = preds.std()
    ci_low = mean_pred - 1.96*std_pred
    ci_high = mean_pred + 1.96*std_pred
    
    return f"{mean_pred:,.0f} DH", f"{ci_low:,.0f} DH", f"{ci_high:,.0f} DH"

# 3️⃣ Interface Gradio
with gr.Blocks() as demo:
    gr.Markdown("# Prédiction des prix immobiliers")
    
    with gr.Row():
        with gr.Column():
            sliders = [gr.Slider(minimum=0, maximum=5000, step=1, label=feat) for feat in features]
            predict_btn = gr.Button("Prédire le prix")
        
        with gr.Column():
            output_price = gr.Textbox(label="Prix prédit")
            output_ci_low = gr.Textbox(label="Borne inférieure 95%")
            output_ci_high = gr.Textbox(label="Borne supérieure 95%")
            fig1 = gr.Image(label="Importance des features")
            fig2 = gr.Image(label="Résumé des inputs")
    
    def on_predict(*inputs):
        price, low, high = predict_price(inputs)
        fig1_path = plot_feature_importance()
        fig2_path = summarize_inputs(inputs)
        return price, low, high, fig1_path, fig2_path
    
    predict_btn.click(on_predict, inputs=sliders, outputs=[output_price, output_ci_low, output_ci_high, fig1, fig2])

# Lancer le serveur local
demo.launch(server_name="0.0.0.0", server_port=7860)
