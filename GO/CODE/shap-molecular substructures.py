import pandas as pd
import numpy as np
from PIL.ImageDraw2 import Draw
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def process_smiles(smiles, radius=2, n_bits=2048):

    if pd.isna(smiles):
        return np.zeros(n_bits)
    try:
        mol = Chem.MolFromSmiles(smiles)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        return np.array(fp)
    except:
        return np.zeros(n_bits)


def generate_features(df):
    n_bits = 2048
    features = []

    for _, row in df.iterrows():
        fp1 = process_smiles(row['Smile1'])
        fp2 = process_smiles(row['Smile2'])


        combined = np.clip(fp1 + fp2, 0, 1)
        features.append(combined)

    return pd.DataFrame(features, columns=[f"{i}" for i in range(n_bits)])



def visualize_shap(shap_values, feature_names, n_top=10):




    fig, ax = plt.subplots(figsize=(10, 6))


    shap.summary_plot(
        shap_values,
        X,
        max_display=n_top,
        plot_type='dot',
        show=False
    )

    for collection in ax.collections:
        collection.set_alpha(0.5)

    ax.tick_params(axis='both', labelsize=15)
    ax.set_xlabel(ax.get_xlabel(), fontsize=15)
    ax.set_ylabel(ax.get_ylabel(), fontsize=15)


    global_importance = np.abs(shap_values).mean(0)
    sorted_idx = np.argsort(global_importance)[-n_top:][::-1]

    ax2 = ax.twiny()
    ax2.barh(range(n_top), global_importance[sorted_idx][::-1], color='gray', alpha=0.3)
    ax2.set_yticks(range(n_top))
    ax2.set_yticklabels([feature_names[i] for i in sorted_idx][::-1])
    ax2.set_xlabel("Mean |SHAP value|")
    ax2.xaxis.tick_top()
    ax2.xaxis.set_label_position('top')

    plt.tight_layout()
    plt.show()



if __name__ == "__main__":

    plt.rcParams["font.family"] = ["Times New Roman", "serif"]
    plt.rcParams["font.size"] = 14
    df = pd.read_excel("../data/T4.xlsx").dropna(subset=['Smile1', 'Smile2'], how='all')


    X = generate_features(df[['Smile1', 'Smile2']])
    y = df['d']


    for idx, row in df.iterrows():
        fp1 = process_smiles(row['Smile1'])
        fp2 = process_smiles(row['Smile2'])

        combined_fp = np.clip(fp1 + fp2, 0, 1)

        activated_bits = np.where(combined_fp == 1)[0].tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = xgb.XGBRegressor(
        n_estimators=50, learning_rate=0.1, max_depth=9, random_state=42
    )
    model.fit(X_train, y_train)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)


    visualize_shap(shap_values, X.columns.tolist())


    global_importance = np.abs(shap_values).mean(0)
    top_indices = np.argsort(global_importance)[-20:][::-1]
    top_features = [X.columns[i] for i in top_indices]

    mean_shap_values = shap_values.mean(axis=0)

    top_10_indices = top_indices[:10]




