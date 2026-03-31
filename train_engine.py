import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import shap
print("Loading historical performance data...")
df = pd.read_csv('loan_data.csv')
X = df.drop('loan_status', axis=1)
y = df['loan_status']
joblib.dump(X.columns.tolist(), 'feature_names.pkl')
joblib.dump(X.median(), 'feature_medians.pkl')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
print("Training quantitative risk engine...")
model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, n_jobs=-1, random_state=42)
model.fit(X_train_scaled, y_train)
explainer = shap.TreeExplainer(model)
joblib.dump(model, 'lendguard_model.pkl')
joblib.dump(scaler, 'lendguard_scaler.pkl')
joblib.dump(explainer, 'shap_explainer.pkl')
print("Success: Decision assets exported to project directory.")