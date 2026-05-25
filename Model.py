#['Aashwadi Wari' 'Dahihandi' 'Ganesh Chaturthi' 'Navratri - Dasara' 'Deeksha Bhoomi Event' 'Diwali Amavasya (Laxmi Pujan)' 'Kartiki Wari' 'Koregaon Bheema' 'Yedeshwari Yatra' 
#'Maha-Aarogya Shibir' 'Mahaparinirvan din' 'Chaitra Wari' 'Goroba Kaka Yatra']

import sys
import platform
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.cluster import DBSCAN
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score, recall_score, balanced_accuracy_score,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
import urllib.parse
from sqlalchemy import create_engine
from difflib import get_close_matches
import warnings
warnings.filterwarnings('ignore')

# === VERSION CHECK (for debugging) ===
# print("Python:", platform.python_version())
# print("Pandas:", pd.__version__)

# print("Scikit-learn:", sklearn.__version__)
# print("XGBoost:", xgboost.__version__)

# === DATABASE CONNECTION ===
# host = "122.176.232.35"
host = "192.168.1.133"
database = "hadoop_2025"
user = "postgres"
password = "spero@123#2025$"
port = "5432"

encoded_user = urllib.parse.quote_plus(user)
encoded_password = urllib.parse.quote_plus(password)

engine = create_engine(
    f"postgresql+psycopg2://{encoded_user}:{encoded_password}@{host}:{port}/{database}",
    future=True
)

# === LOAD DATA ===
query = "SELECT * FROM mh_app_erc_inc_festival_data;"
df = pd.read_sql_query(query, engine)

# === PREPROCESSING ===
df['Event_Festival'] = df['Event_Festival'].fillna('').str.strip().replace('', 'None')
df['festival_day_norm'] = df['Event_Festival'].str.lower()

df['Call_Type'] = df['Call_Type'].fillna('').str.lower().str.strip()
df = df[df['Call_Type'].isin([
    'emergency call',
    'mci call/disaster',
    'on scene care',
    'hospital to hospital transfer call'
])]

df['Chief_Complaint'] = df['Chief_Complaint'].fillna('').str.lower().str.strip()

df['inc_datetime'] = pd.to_datetime(df['inc_datetime'], dayfirst=True, errors='coerce')
df = df.dropna(subset=['inc_datetime'])

df['hour'] = df['inc_datetime'].dt.hour
df['dayofweek'] = df['inc_datetime'].dt.dayofweek

df['Lat'] = pd.to_numeric(df['Lat'], errors='coerce')
df['Long'] = pd.to_numeric(df['Long'], errors='coerce')
df = df.dropna(subset=['Lat', 'Long'])
df = df[df['Lat'].between(-90, 90) & df['Long'].between(-180, 180)]

# === CLUSTERING ===
festival_df = df[df['festival_day_norm'] != 'none'].copy()
coords = festival_df[['Lat', 'Long']].to_numpy()
kms_per_radian = 6371.0088
epsilon = 1.0 / kms_per_radian

clusterer = DBSCAN(eps=epsilon, min_samples=3, metric='haversine')
festival_df['cluster'] = clusterer.fit_predict(np.radians(coords))
festival_df = festival_df[festival_df['cluster'] != -1]
#print("Clustering rows:", festival_df.shape)

# === ENCODING & GROUPING ===
complaint_encoder = LabelEncoder()
festival_df['complaint_encoded'] = complaint_encoder.fit_transform(festival_df['Chief_Complaint'])

grouped = (
    festival_df.groupby(['festival_day_norm', 'cluster', 'hour', 'dayofweek', 'complaint_encoded'])
    .size().reset_index(name='incident_count')
)
grouped['incident_label'] = (grouped['incident_count'] >= 3).astype(int)
grouped['is_weekend'] = grouped['dayofweek'].isin([5, 6]).astype(int)
grouped['hour_group'] = pd.cut(
    grouped['hour'], [-1, 6, 17, 23], labels=[0, 1, 2]
).astype(int)

features = ['cluster', 'hour', 'dayofweek', 'is_weekend', 'hour_group', 'complaint_encoded']
X = grouped[features]
y = grouped['incident_label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=42
)

neg, pos = np.bincount(y_train)
scale_weight = neg / pos if pos != 0 else 1

# === MODEL TRAINING (XGBoost 2.1.4 syntax) ===
model = XGBClassifier(
    scale_pos_weight=scale_weight,
    eval_metric='logloss',   # ✅ still valid
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    enable_categorical=False  # ✅ avoids warnings in 2.x
)
model.fit(X_train, y_train)

# === RISK CLASSIFICATION FUNCTION ===
def classify_risk(prob):
    if prob >= 0.8:
        return "High"
    elif prob >= 0.6:
        return "Medium"
    else:
        return "Low"

# === PREDICTION FUNCTION ===
# def predict_festival_hotspots(festival_input):
#     festival_input = festival_input.strip().lower()
#     festival_clusters = grouped[grouped['festival_day_norm'].str.contains(festival_input, case=False)].copy()
#     festival_geo = festival_df[festival_df['festival_day_norm'].str.contains(festival_input, case=False)].copy()

#     if festival_clusters.empty:
#         matches = get_close_matches(festival_input, grouped['festival_day_norm'].unique(), n=3, cutoff=0.6)
#         # print(f"\nNo data found for festival '{festival_input}'.")
#         if matches:
#             print("Did you mean:", ", ".join(matches))
#         return None

#     festival_clusters['is_weekend'] = festival_clusters['dayofweek'].isin([5, 6]).astype(int)
#     festival_clusters['hour_group'] = pd.cut(
#         festival_clusters['hour'], [-1, 6, 17, 23], labels=[0, 1, 2]
#     ).astype(int)

#     X_future = festival_clusters[features]
#     festival_clusters['incident_probability'] = model.predict_proba(X_future)[:, 1]
#     festival_clusters['risk_level'] = festival_clusters['incident_probability'].apply(classify_risk)

#     cluster_centers = (
#         festival_geo.groupby('cluster')[['Lat', 'Long']].mean().reset_index()
#         .rename(columns={'Lat': 'center_lat', 'Long': 'center_long'})
#     )

#     festival_clusters = festival_clusters.merge(cluster_centers, on='cluster', how='left')
#     festival_clusters['Chief_Complaint'] = complaint_encoder.inverse_transform(
#         festival_clusters['complaint_encoded']
#     )

#     top_high = festival_clusters[festival_clusters['risk_level'] == 'high'].sort_values(by='incident_probability', ascending=False)
#     # print("top_high--", top_high.shape)
#     top_medium = festival_clusters[festival_clusters['risk_level'] == 'medium'].sort_values(by='incident_probability', ascending=False)
#     # print("top_medium--", top_medium.shape)
#     top_low = festival_clusters[festival_clusters['risk_level'] == 'low'].sort_values(by='incident_probability', ascending=False)
#     # print("top_low--", top_low.shape)

#     top_all = pd.concat([top_high, top_medium, top_low])
    

#     output = {
#         "festival": festival_input.title() + " (All predicted hotspots by complaint & risk level)",
#         "predicted_hotspots": []
#     }

#     for row in top_all.itertuples():
#         output["predicted_hotspots"].append({
#             "cluster_id": int(row.cluster),
#             "center_lat": round(row.center_lat, 4),
#             "center_long": round(row.center_long, 4),
#             "hour": int(row.hour),
#             "dayofweek": int(row.dayofweek),
#             "chief_complaint": row.Chief_Complaint.title(),
#             "incident_count": int(row.incident_count),
#             "risk_probability": round(row.incident_probability, 2),
#             "risk_level": row.risk_level
#         })

#     return output
#---------------------------------------------top 50 incidennce Print-----------------------------
# def predict_festival_hotspots(festival_input):
#     festival_input = festival_input.strip().lower()
#     festival_clusters = grouped[grouped['festival_day_norm'].str.contains(festival_input, case=False)].copy()
#     festival_geo = festival_df[festival_df['festival_day_norm'].str.contains(festival_input, case=False)].copy()

#     if festival_clusters.empty:
#         matches = get_close_matches(festival_input, grouped['festival_day_norm'].unique(), n=3, cutoff=0.6)
#         if matches:
#             print("Did you mean:", ", ".join(matches))
#         return None

#     # Add features
#     festival_clusters['is_weekend'] = festival_clusters['dayofweek'].isin([5, 6]).astype(int)
#     festival_clusters['hour_group'] = pd.cut(
#         festival_clusters['hour'], [-1, 6, 17, 23], labels=[0, 1, 2]
#     ).astype(int)

#     # Predict incident probabilities
#     X_future = festival_clusters[features]
#     festival_clusters['incident_probability'] = model.predict_proba(X_future)[:, 1]
#     festival_clusters['risk_level'] = festival_clusters['incident_probability'].apply(classify_risk)

#     # Cluster centers
#     cluster_centers = (
#         festival_geo.groupby('cluster')[['Lat', 'Long']].mean().reset_index()
#         .rename(columns={'Lat': 'center_lat', 'Long': 'center_long'})
#     )
#     festival_clusters = festival_clusters.merge(cluster_centers, on='cluster', how='left')
#     festival_clusters['Chief_Complaint'] = complaint_encoder.inverse_transform(
#         festival_clusters['complaint_encoded']
#     )

#     # Take top N from each risk category
#     top_high = festival_clusters[festival_clusters['risk_level'] == 'high'].sort_values(
#         by='incident_probability', ascending=False
#     ).head(20)

#     top_medium = festival_clusters[festival_clusters['risk_level'] == 'medium'].sort_values(
#         by='incident_probability', ascending=False
#     ).head(15)

#     top_low = festival_clusters[festival_clusters['risk_level'] == 'low'].sort_values(
#         by='incident_probability', ascending=False
#     ).head(15)

#     # Merge into one DataFrame (50 rows total)
#     top_all = pd.concat([top_high, top_medium, top_low])

#     output = {
#         "festival": festival_input.title() + " (Top 50 predicted hotspots by complaint & risk level)",
#         "predicted_hotspots": []
#     }

#     for row in top_all.itertuples():
#         output["predicted_hotspots"].append({
#             "cluster_id": int(row.cluster),
#             "center_lat": round(row.center_lat, 4),
#             "center_long": round(row.center_long, 4),
#             "hour": int(row.hour),
#             "dayofweek": int(row.dayofweek),
#             "chief_complaint": row.Chief_Complaint.title(),
#             "incident_count": int(row.incident_count),
#             "risk_probability": round(row.incident_probability, 2),
#             "risk_level": row.risk_level
#         })

#     return output

#----------------------------remove zero probability------------------------

def predict_festival_hotspots(festival_input):
    festival_input = festival_input.strip().lower()
    
    # Filter festival data
    festival_clusters = grouped[grouped['festival_day_norm'].str.contains(festival_input, case=False)].copy()
    festival_geo = festival_df[festival_df['festival_day_norm'].str.contains(festival_input, case=False)].copy()

    if festival_clusters.empty:
        matches = get_close_matches(festival_input, grouped['festival_day_norm'].unique(), n=3, cutoff=0.6)
        if matches:
            print("Did you mean:", ", ".join(matches))
        return None

    # Feature engineering
    festival_clusters['is_weekend'] = festival_clusters['dayofweek'].isin([5, 6]).astype(int)
    festival_clusters['hour_group'] = pd.cut(
        festival_clusters['hour'], [-1, 6, 17, 23], labels=[0, 1, 2]
    ).astype(int)

    # Model prediction
    X_future = festival_clusters[features]
    festival_clusters['incident_probability'] = model.predict_proba(X_future)[:, 1]

    # ✅ Remove rows with very low probability
    min_prob_threshold = 0.01
    festival_clusters = festival_clusters[festival_clusters['incident_probability'] >= min_prob_threshold]

    if festival_clusters.empty:
        print("No incidents above the probability threshold.")
        return None

    # Classify risk levels
    festival_clusters['risk_level'] = festival_clusters['incident_probability'].apply(classify_risk)

    # Get cluster centers
    cluster_centers = (
        festival_geo.groupby('cluster')[['Lat', 'Long']].mean().reset_index()
        .rename(columns={'Lat': 'center_lat', 'Long': 'center_long'})
    )
    festival_clusters = festival_clusters.merge(cluster_centers, on='cluster', how='left')

    # Decode complaints
    festival_clusters['Chief_Complaint'] = complaint_encoder.inverse_transform(
        festival_clusters['complaint_encoded']
    )

    # Separate by risk level and take top 50
    top_high = festival_clusters[festival_clusters['risk_level'] == 'High'].sort_values(
        by='incident_probability', ascending=False
    )
    top_medium = festival_clusters[festival_clusters['risk_level'] == 'Medium'].sort_values(
        by='incident_probability', ascending=False
    )
    top_low = festival_clusters[festival_clusters['risk_level'] == 'Low'].sort_values(
        by='incident_probability', ascending=False
    )

    top_all = pd.concat([top_high, top_medium, top_low])

    # Final output
    output = {
        "festival": festival_input.title() + " (All predicted hotspots by complaint & risk level)",
        "predicted_hotspots": []
    }

    for row in top_all.itertuples():
        output["predicted_hotspots"].append({
            "cluster_id": int(row.cluster),
            "center_lat": round(row.center_lat, 4),
            "center_long": round(row.center_long, 4),
            "hour": int(row.hour),
            "dayofweek": int(row.dayofweek),
            "chief_complaint": row.Chief_Complaint.title(),
            "incident_count": int(row.incident_count),
            "risk_probability": round(row.incident_probability, 5),  # more decimals
            "risk_level": row.risk_level
        })

    return output

# === TO RUN ===
if __name__ == "__main__":
    user_input = input("Enter festival name: ")
    result = predict_festival_hotspots(user_input)
    if result:
        print(json.dumps(result, indent=2))

