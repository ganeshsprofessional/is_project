import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Scikit-learn for ML and EL models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA

# Models
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from xgboost import XGBClassifier

# Deep Learning (TensorFlow/Keras)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, SimpleRNN, GRU, Dropout

# ---------------------------------------------------------
# 1. DATA LOADING AND PREPROCESSING
# ---------------------------------------------------------
def load_and_preprocess_data(filepath):
    """
    Loads data, handles basic preprocessing, and splits into 80/20.
    """
    try:
        # Load dataset
        df = pd.read_csv(filepath)
        print(f"Dataset loaded successfully: {df.shape}")
    except FileNotFoundError:
        print("Error: 'dataset.csv' not found. Please download it from Kaggle.")
        return None, None, None, None

    # The dataset typically has a 'Result' column where 1 is phishing/legit
    # Check for the target column name (usually 'Result' or similar in this dataset)
    target_col = 'Result' 
    if target_col not in df.columns:
        # Fallback if column name differs
        target_col = df.columns[-1]
    
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    # Map target to 0 and 1 if it is -1 and 1 (common in this dataset)
    # The paper mentions classes: 1 (Phishing), 0 (Suspicious), -1 (Legitimate).
    # However, standard binary classification usually maps to 0 and 1.
    # We will ensure y is encoded properly for Deep Learning models.
    if y.min() < 0:
        y = y.map({-1: 0, 1: 1}) 
    
    # Split: 80% Training, 20% Testing [cite: 260]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test

# ---------------------------------------------------------
# 2. FEATURE SELECTION (IG & PCA) [cite: 461]
# ---------------------------------------------------------
def analyze_features(X_train, y_train):
    print("\n--- Feature Analysis ---")
    
    # Information Gain (Mutual Information)
    importances = mutual_info_classif(X_train, y_train)
    feat_importances = pd.Series(importances, df.columns[0:len(df.columns)-1])
    print("Top 10 Features by Information Gain:")
    print(feat_importances.nlargest(10))
    
    # PCA Analysis
    pca = PCA(n_components=10)
    pca.fit(X_train)
    print(f"\nPCA Explained Variance Ratio (Top 10 components): {pca.explained_variance_ratio_}")
    
    return feat_importances.nlargest(10).index.tolist()

# ---------------------------------------------------------
# 3. MODEL DEFINITIONS
# ---------------------------------------------------------

def get_ml_models():
    """Returns dictionary of Shallow ML & Ensemble models"""
    return {
        # Shallow ML [cite: 268]
        "SVM": SVC(kernel='rbf', random_state=42),
        "Decision Tree": DecisionTreeClassifier(criterion='gini', random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        
        # Ensemble Learning [cite: 396]
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

def build_dl_model(model_type, input_shape):
    """
    Builds DL models (LSTM, RNN, GRU) with 200 units.
    Paper Config: 300 iterations, 200 hidden units.
    """
    model = Sequential()
    
    # Input layer requires 3D shape for RNNs: (Samples, Timesteps, Features)
    if model_type == 'LSTM':
        model.add(LSTM(200, input_shape=input_shape, activation='tanh'))
    elif model_type == 'RNN':
        model.add(SimpleRNN(200, input_shape=input_shape, activation='tanh'))
    elif model_type == 'GRU':
        model.add(GRU(200, input_shape=input_shape, activation='tanh'))
        
    model.add(Dropout(0.2)) # Prevent overfitting
    model.add(Dense(1, activation='sigmoid')) # Binary classification
    
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# ---------------------------------------------------------
# 4. TRAINING AND EVALUATION LOOP
# ---------------------------------------------------------
def evaluate_models(X_train, X_test, y_train, y_test):
    results = []
    
    # --- A. Machine Learning & Ensemble Learning ---
    ml_models = get_ml_models()
    
    for name, model in ml_models.items():
        print(f"Training {name}...")
        start_time = time.time()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1
        })
    
    # --- B. Deep Learning Models ---
    # DL models require reshaping X to (samples, time_steps, features)
    # Here time_steps = 1
    X_train_dl = np.array(X_train).reshape((X_train.shape[0], 1, X_train.shape[1]))
    X_test_dl = np.array(X_test).reshape((X_test.shape[0], 1, X_test.shape[1]))
    input_shape = (1, X_train.shape[1])
    
    dl_types = ['LSTM', 'RNN', 'GRU']
    
    for name in dl_types:
        print(f"Training {name}...")
        model = build_dl_model(name, input_shape)
        
        # Paper specifies 300 iterations (epochs) 
        # We use EarlyStopping to prevent wasting time if it converges early, 
        # but max_epochs is set to 300 to match paper.
        callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10)
        
        model.fit(X_train_dl, y_train, epochs=300, batch_size=64, 
                  validation_split=0.2, verbose=0, callbacks=[callback])
        
        preds_prob = model.predict(X_test_dl, verbose=0)
        preds = (preds_prob > 0.5).astype(int).flatten()
        
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1
        })

    return pd.DataFrame(results)

# ---------------------------------------------------------
# 5. MAIN EXECUTION
# ---------------------------------------------------------
if __name__ == "__main__":
    # Ensure you have 'dataset.csv' in the same directory
    # If using Google Colab, upload the file first
    DATA_PATH = 'dataset.csv' 
    
    X_train, X_test, y_train, y_test = load_and_preprocess_data(DATA_PATH)
    
    if X_train is not None:
        # Standard Scaling (Important for DL and some ML models)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Optional: Run Feature Analysis
        # top_features = analyze_features(X_train, y_train)
        
        # Run Evaluation
        results_df = evaluate_models(X_train_scaled, X_test_scaled, y_train, y_test)
        
        # Display Results
        print("\n--- Final Performance Evaluation [cite: 272, 824] ---")
        # Sort by Accuracy to see if Random Forest is top (approx 99%)
        results_df = results_df.sort_values(by="Accuracy", ascending=False)
        print(results_df)
        
        # Plotting comparison similar to Figure 12 [cite: 867]
        results_df.set_index("Model")[["Accuracy", "F1-Score"]].plot(kind="bar", figsize=(12, 6))
        plt.title("Model Performance Comparison")
        plt.ylabel("Score")
        plt.ylim(0.8, 1.0)
        plt.show()