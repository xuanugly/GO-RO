import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from xgboost import XGBRegressor
import shap
import matplotlib.pyplot as plt



df = pd.read_excel("../data/T4.xlsx")
df = df[~(df['Smile1'].isnull() & df['Smile2'].isnull())].reset_index(drop=True)

def merge_smiles(s1, s2):
    if pd.isna(s1): return s2
    if pd.isna(s2): return s1
    m1 = Chem.MolFromSmiles(s1)
    m2 = Chem.MolFromSmiles(s2)
    if m1 and m2:
        combo = Chem.CombineMols(m1, m2)
        return Chem.MolToSmiles(combo)
    return None

df['Combined_SMILES'] = df.apply(lambda row: merge_smiles(row['Smile1'], row['Smile2']), axis=1)


plt.rcParams["font.family"] = ["Times New Roman", "serif"]
plt.rcParams["font.size"] = 12

def compute_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return [func(mol) for _, func in Descriptors.descList]
    else:
        return [np.nan] * len(Descriptors.descList)

descriptor_names = [name for name, _ in Descriptors.descList]
desc_data = df['Combined_SMILES'].apply(compute_descriptors)
desc_df = pd.DataFrame(desc_data.tolist(), columns=descriptor_names)


desc_df = desc_df.dropna(axis=1)
descriptor_names = desc_df.columns.tolist()


scaler_std = StandardScaler()
X_std = scaler_std.fit_transform(desc_df)

scaler_norm = MinMaxScaler()
X = scaler_norm.fit_transform(X_std)
X = pd.DataFrame(X, columns=descriptor_names)

y = df['d'].values

model = XGBRegressor(
    n_estimators=50,
    learning_rate=0.1,
    max_depth=9,
    subsample=0.5,
    colsample_bytree=0.8,
    reg_lambda=0.1,
    reg_alpha=0.1,
    random_state=42
)
model.fit(X, y)


explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)


print(f"：{shap_values.shape}")


fig, ax = plt.subplots(figsize=(10, 6))


shap.summary_plot(shap_values, X, max_display=10, show=False)

for collection in ax.collections:
    collection.set_alpha(0.5)



mean_abs_shap = np.abs(shap_values).mean(axis=0)
top10_idx = np.argsort(mean_abs_shap)[-10:][::-1]
top10_names = X.columns[top10_idx]
top10_values = mean_abs_shap[top10_idx]


ax2 = ax.twiny()
ax2.barh(top10_names[::-1], top10_values[::-1], color='gray', alpha=0.3)
ax2.set_xlabel("Mean |SHAP value|")
ax2.xaxis.tick_top()
ax2.xaxis.set_label_position('top')

plt.tight_layout()
plt.show()


mean_shap_values = shap_values.mean(axis=0)


