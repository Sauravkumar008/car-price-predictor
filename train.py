import pandas as pd
import numpy as np
import joblib
import pickle
import os
import json
import sys
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

print("=== 🔄 ITERATIVE BATCH-TRAINING ENGINE INITIALIZED ===")

# 1. Dataset Auto-Download & Robust Checking

url = "https://raw.githubusercontent.com/chandanverma07/DataSets/master/Car%20details%20v3.csv"
print("⏳ Master dataset status check ho raha hai...")

if os.path.exists('car_data.csv'):
    print("✅ Local dataset 'car_data.csv' mil gaya. Loading locally...")
    df = pd.read_csv('car_data.csv')
else:
    print("⏳ Local file nahi mili. Internet se 8,128 rows ka data fetch kar rahe hain...")
    try:
        df = pd.read_csv(url)
        df.to_csv('car_data.csv', index=False)
        print("✅ Data download complete aur locally save ho gaya!")
    except Exception as e:
        print(f"🚨 Network Error! Data fetch nahi ho paya. Error: {e}")
        sys.exit()

# Data Formatting
df.columns = df.columns.str.strip().str.lower()
df['brand'] = df['name'].apply(lambda x: " ".join(str(x).split()[:2]).strip().title())
if df['selling_price'].max() > 100000:
    df['selling_price'] = df['selling_price'] / 100000.0

CURRENT_YEAR = 2026
df['age'] = CURRENT_YEAR - df['year']
owner_dict = {'First Owner': 0, 'Second Owner': 1, 'Third Owner': 2, 'Fourth & Above Owner': 3, 'Test Drive Car': 0}
df['owner_num'] = df['owner'].map(owner_dict).fillna(0).astype(int)

X = df[['brand', 'fuel', 'seller_type', 'transmission', 'km_driven', 'owner_num', 'age']]
y = df['selling_price']

brands = sorted(X['brand'].unique().tolist())
fuel_types = sorted(X['fuel'].unique().tolist())
seller_types = sorted(X['seller_type'].unique().tolist())
transmissions = sorted(X['transmission'].unique().tolist())

X_encoded = pd.get_dummies(X, columns=['brand', 'fuel', 'seller_type', 'transmission'], drop_first=True)
final_columns = X_encoded.columns.tolist()

# 2. JSON Initialization for Local Tracking
json_log_file = "model_error_logs.json"
if os.path.exists(json_log_file):
    os.remove(json_log_file) # Purana log saaf karne ke liye

# Gradient Boosting base initializer
model = GradientBoostingRegressor(learning_rate=0.1, max_depth=6, random_state=42)

# 3. Batch Splitting (200 rows per batch loop)
BATCH_SIZE = 200
total_rows = X_encoded.shape[0]
history_logs = []

print(f"📦 Total Data Space: {total_rows} rows. Initiating steps of {BATCH_SIZE} rows...")

# Pura loop jo har 200 rows par fit aur evaluate karega
for i in range(0, total_rows, BATCH_SIZE):
    X_batch = X_encoded.iloc[i : i + BATCH_SIZE]
    y_batch = y.iloc[i : i + BATCH_SIZE]
    
    # Agar data chunks bohot chote bache hon toh bypass karein
    if len(X_batch) < 10:
        continue
        
    # Batch learning and training override
    model.n_estimators = max(10, (i // BATCH_SIZE) * 10 + 10)
    model.fit(X_encoded.iloc[0 : i + BATCH_SIZE], y.iloc[0 : i + BATCH_SIZE])
    
    # Batch Prediction
    y_pred = model.predict(X_batch)
    
    # Error Calculation and JSON log creation
    batch_logs = []
    for actual, pred in zip(y_batch, y_pred):
        mistake = abs(actual - pred)
        batch_logs.append({
            "actual_value_lakhs": round(float(actual), 2),
            "predicted_value_lakhs": round(float(pred), 2),
            "error_variance": round(float(mistake), 2)
        })
    
    history_logs.append({
        "batch_index": i // BATCH_SIZE,
        "rows_processed": f"{i} to {i+len(X_batch)}",
        "batch_mae_error": round(float(mean_absolute_error(y_batch, y_pred)), 2),
        "predictions": batch_logs
    })
    print(f"⚙️ Batch {(i // BATCH_SIZE) + 1} Succeeded | Target Rows: {i+len(X_batch)} | Local Error Monitored.")

# Local Directory me JSON file write karna
with open(json_log_file, 'w') as f:
    json.dump(history_logs, f, indent=4)
print(f"📝 Local Evaluation Logs written successfully to '{json_log_file}'")

# Final accuracy assessment on total data
final_pred = model.predict(X_encoded)
print("\n================ 📈 BATCH-TUNED PERFORMANCE ================")
print(f"▶️ Final Global R² Score: {r2_score(y, final_pred)*100:.2f}%")
print(f"▶️ Overall MAE: ₹ {mean_absolute_error(y, final_pred):.2f} Lakhs")
print("======================================================")

# Saving Artifacts
joblib.dump(model, 'indian_car_model.joblib')
app_data = {
    'brands': brands, 'fuel_types': fuel_types, 'seller_types': seller_types,
    'transmissions': transmissions, 'final_columns': final_columns
}
with open('indian_app_data.pkl', 'wb') as f:
    pickle.dump(app_data, f)

print("✅ [SUCCESS] Progressive Batch Trained Model saved offline!")