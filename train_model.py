import pandas as pd
import numpy as np
import joblib
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from lightgbm import LGBMRegressor

# File paths
MODEL_PATH = 'lightgbm_model.pkl'
RAW_DATA_PATH = 'property_prices.csv'
CLEANED_DATA_PATH = 'cleaned_property_prices.csv'
ENCODERS_DIR = 'encoders'


# =============================================================================
# DATA PREPROCESSING
# =============================================================================

def load_raw_data(filepath=RAW_DATA_PATH):
    """Load raw data from CSV file"""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows from {filepath}")
    print(f"Columns: {df.columns.tolist()}")
    return df


def clean_missing_values(df):
    """Handle missing values by replacing -1.0 with median"""
    df = df.copy()
    columns_to_clean = ['room_count', 'bathroom_count', 'size']
    
    # Replace -1.0 with NaN
    df[columns_to_clean] = df[columns_to_clean].replace(-1.0, pd.NA)
    
    # Impute with median
    for col in columns_to_clean:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"  {col}: imputed missing values with median = {median_val}")
    
    return df


def remove_duplicates(df):
    """Remove duplicate rows"""
    initial_count = len(df)
    df = df.drop_duplicates()
    removed = initial_count - len(df)
    print(f"  Removed {removed} duplicate rows")
    return df


def encode_categorical_features(df, save_encoders=True):
    """Encode categorical columns using LabelEncoder"""
    df = df.copy()
    
    categorical_columns = {
        'category': 'Property_type',
        'type': 'Type', 
        'city': 'City',
        'region': 'Region'
    }
    
    encoders = {}
    
    for original_col, new_col in categorical_columns.items():
        if original_col in df.columns:
            encoder = LabelEncoder()
            df[new_col] = encoder.fit_transform(df[original_col])
            encoders[original_col] = encoder
            print(f"  Encoded '{original_col}' -> '{new_col}' ({len(encoder.classes_)} unique values)")
    
    # Save encoders for later use in predictions
    if save_encoders:
        os.makedirs(ENCODERS_DIR, exist_ok=True)
        for col, encoder in encoders.items():
            encoder_path = os.path.join(ENCODERS_DIR, f'{col}_encoder.pkl')
            with open(encoder_path, 'wb') as f:
                pickle.dump(encoder, f)
        print(f"  Encoders saved to '{ENCODERS_DIR}/'")
    
    # Drop original categorical columns
    df = df.drop(columns=list(categorical_columns.keys()), errors='ignore')
    
    return df, encoders


def remove_outliers(df, columns=None):
    """Remove outliers using IQR method"""
    df = df.copy()
    initial_count = len(df)
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    Q1 = df[columns].quantile(0.25)
    Q3 = df[columns].quantile(0.75)
    IQR = Q3 - Q1
    
    # Filter out outliers (outside 1.5 * IQR)
    mask = ~((df[columns] < (Q1 - 1.5 * IQR)) | (df[columns] > (Q3 + 1.5 * IQR))).any(axis=1)
    df = df[mask]
    
    removed = initial_count - len(df)
    print(f"  Removed {removed} outlier rows ({removed/initial_count*100:.1f}%)")
    
    return df


def preprocess_data(raw_filepath=RAW_DATA_PATH, save_cleaned=True):
    """
    Complete preprocessing pipeline:
    1. Load raw data
    2. Clean missing values
    3. Remove duplicates
    4. Encode categorical features
    5. Remove outliers
    6. Save cleaned data
    """
    print("\n" + "="*50)
    print("DATA PREPROCESSING")
    print("="*50)
    
    # Load raw data
    print("\n[1/5] Loading raw data...")
    df = load_raw_data(raw_filepath)
    
    # Clean missing values
    print("\n[2/5] Cleaning missing values...")
    df = clean_missing_values(df)
    
    # Remove duplicates
    print("\n[3/5] Removing duplicates...")
    df = remove_duplicates(df)
    
    # Drop log_price if exists (will be recalculated)
    if 'log_price' in df.columns:
        df = df.drop('log_price', axis=1)
        print("  Dropped 'log_price' column")
    
    # Encode categorical features
    print("\n[4/5] Encoding categorical features...")
    df, encoders = encode_categorical_features(df)
    
    # Remove outliers
    print("\n[5/5] Removing outliers...")
    df = remove_outliers(df)
    
    # Save cleaned data
    if save_cleaned:
        df.to_csv(CLEANED_DATA_PATH, index=False)
        print(f"\nCleaned data saved to '{CLEANED_DATA_PATH}'")
        print(f"Final dataset: {len(df)} rows, {len(df.columns)} columns")
    
    return df, encoders


def load_encoders():
    """Load saved label encoders from disk"""
    encoders = {}
    encoder_files = ['category', 'type', 'city', 'region']
    
    for col in encoder_files:
        encoder_path = os.path.join(ENCODERS_DIR, f'{col}_encoder.pkl')
        if os.path.exists(encoder_path):
            with open(encoder_path, 'rb') as f:
                encoders[col] = pickle.load(f)
    
    return encoders


# =============================================================================
# DATA PREPARATION FOR TRAINING
# =============================================================================

def load_and_prepare_data(save_splits=False):
    """Load cleaned data and prepare for training"""
    df = pd.read_csv(CLEANED_DATA_PATH)
    print("Columns available:", df.columns.tolist())
    
    # Log transform the target variable
    df['price'] = np.log1p(df['price'])
    
    X = df.drop(['price'], axis=1) 
    y = df['price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    if save_splits:
        X_train.to_csv('X_train.csv', index=False)
        X_test.to_csv('X_test.csv', index=False)
        y_train.to_csv('y_train.csv', index=False)
        y_test.to_csv('y_test.csv', index=False)
        print("Data splits saved to CSV files")
    
    return X_train, X_test, y_train, y_test


# =============================================================================
# MODEL TRAINING & EVALUATION
# =============================================================================

def train_model(X_train, y_train):
    """Train the LightGBM model"""
    params = {
        'n_estimators': 1000,
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.7, 
        'min_data_in_leaf': 20,
        'random_state': 42,
        'importance_type': 'gain',
        'verbosity': -1
    }
    
    model = LGBMRegressor(**params)
    model.fit(X_train, y_train)
    return model


def test_model(model, X_test, y_test):
    """Test the model and print evaluation metrics"""
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R2:   {r2:.4f} ({r2*100:.2f}%)")
    print("="*50)
    
    return y_pred, {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}


def show_feature_importance(model, feature_names):
    """Display feature importance"""
    feature_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\nFeature Importance:")
    print(feature_imp)
    return feature_imp


# =============================================================================
# PREDICTION
# =============================================================================

def load_model():
    """Load a trained model from disk"""
    return joblib.load(MODEL_PATH)


def predict(room_count, bathroom_count, size, property_type, type_, city, region, model=None):
    """
    Predict property price given features.
    
    Parameters:
    - room_count: Number of rooms
    - bathroom_count: Number of bathrooms
    - size: Property size in sqm
    - property_type: Encoded property type (0, 1, ...)
    - type_: Encoded type (0=sale, 1=rent, etc.)
    - city: Encoded city
    - region: Encoded region
    - model: Optional pre-loaded model, otherwise loads from disk
    
    Returns:
    - Predicted price
    """
    if model is None:
        model = load_model()
    
    data = {
        'room_count': [room_count],
        'bathroom_count': [bathroom_count],
        'size': [size],
        'Property_type': [property_type],
        'Type': [type_],
        'City': [city],
        'Region': [region]
    }
    
    df = pd.DataFrame(data)
    predicted_log_price = model.predict(df)
    predicted_price = np.expm1(predicted_log_price)
    
    return predicted_price[0]


def predict_from_text(room_count, bathroom_count, size, category, type_, city, region, model=None):
    """
    Predict property price using text labels (automatically encodes them).
    
    Parameters:
    - room_count: Number of rooms
    - bathroom_count: Number of bathrooms
    - size: Property size in sqm
    - category: Property category as text (e.g., 'apartment', 'villa')
    - type_: Type as text (e.g., 'sale', 'rent')
    - city: City name as text
    - region: Region name as text
    - model: Optional pre-loaded model
    
    Returns:
    - Predicted price
    """
    encoders = load_encoders()
    
    # Encode categorical values
    property_type_enc = encoders['category'].transform([category])[0] if category in encoders['category'].classes_ else 0
    type_enc = encoders['type'].transform([type_])[0] if type_ in encoders['type'].classes_ else 0
    city_enc = encoders['city'].transform([city])[0] if city in encoders['city'].classes_ else 0
    region_enc = encoders['region'].transform([region])[0] if region in encoders['region'].classes_ else 0
    
    return predict(room_count, bathroom_count, size, property_type_enc, type_enc, city_enc, region_enc, model)


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main(preprocess=True):
    """
    Complete pipeline: preprocess -> train -> test -> save model
    
    Parameters:
    - preprocess: If True, runs preprocessing on raw data first
    """
    # Step 1: Preprocess data (optional)
    if preprocess:
        preprocess_data()
    
    # Step 2: Load and split data
    print("\n" + "="*50)
    print("LOADING DATA")
    print("="*50)
    X_train, X_test, y_train, y_test = load_and_prepare_data(save_splits=True)
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Step 3: Train model
    print("\n" + "="*50)
    print("TRAINING MODEL")
    print("="*50)
    print("Training LightGBM model...")
    model = train_model(X_train, y_train)
    print("Training complete!")
    
    # Step 4: Evaluate model
    y_pred, metrics = test_model(model, X_test, y_test)
    
    # Step 5: Show feature importance
    show_feature_importance(model, X_train.columns)
    
    # Step 6: Save model
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to '{MODEL_PATH}'")
    
    # Step 7: Example prediction
    print("\n" + "="*50)
    print("EXAMPLE PREDICTION")
    print("="*50)
    example_price = predict(
        room_count=3.0,
        bathroom_count=1.0,
        size=120.0,
        property_type=0,
        type_=0,
        city=0,
        region=0,
        model=model
    )
    print(f"Predicted price for example property: {example_price:,.2f}")
    
    return model, metrics
    
    return model, metrics


if __name__ == '__main__':
    main()