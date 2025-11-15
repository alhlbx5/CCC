import csv
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

# Dictionary to convert text numbers to integers
TEXT_TO_NUMBER = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20
}

def parse_temperature(temp_str):
    """Convert temperature string to integer, handling text numbers."""
    temp_str = str(temp_str).strip().lower()
    
    # Try to convert directly to float first
    try:
        temp = float(temp_str)
        return temp
    except ValueError:
        # If it fails, try to convert from text
        if temp_str in TEXT_TO_NUMBER:
            return float(TEXT_TO_NUMBER[temp_str])
        else:
            raise ValueError(f"Unable to parse temperature: {temp_str}")

def fahrenheit_to_celsius(temp):
    """Convert Fahrenheit to Celsius."""
    return (temp - 32) * 5 / 9

def clean_temperature(temp):
    """
    Clean temperature data by:
    1. Converting text to numbers
    2. Converting Fahrenheit to Celsius if value seems too high
    """
    temp = parse_temperature(temp)
    
    # Heuristic: if temperature is above 50, assume it's in Fahrenheit
    if temp > 50:
        temp = fahrenheit_to_celsius(temp)
    
    return temp

def load_and_clean_level1_data(level1_file):
    """Load and clean Level 1 data (BOP, Temperature, Humidity)."""
    data = []
    with open(level1_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            bop_id = int(row['BOP'])
            temperature = clean_temperature(row['Temperature [°C]'])
            humidity = int(row['Humidity [%]'])
            
            data.append({
                'BOP': bop_id,
                'Temperature': temperature,
                'Humidity': humidity
            })
    
    return pd.DataFrame(data)

def load_level2_data(level2_file):
    """Load Level 2 data (BOP, Vegetation, Insects, Urban Light, Bird Love Score)."""
    data = []
    with open(level2_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            bop_id = int(row['BOP'])
            vegetation = float(row['Vegetation [%]'])
            insects = float(row['Insects [g/m²]'])
            urban_light = float(row['Urban Light [%]'])
            bird_love = row['Bird Love Score [<3]']
            
            # Check if Bird Love Score is missing
            if bird_love.lower() == 'missing':
                bird_love = None
            else:
                bird_love = float(bird_love)
            
            data.append({
                'BOP': bop_id,
                'Vegetation': vegetation,
                'Insects': insects,
                'Urban_Light': urban_light,
                'Bird_Love_Score': bird_love
            })
    
    return pd.DataFrame(data)

def process_level2(level1_file, level2_file, output_file, external_training_data=None):
    """
    Main function to process Level 2 challenge:
    1. Load and clean data
    2. Merge datasets
    3. Train ML model
    4. Predict missing values
    5. Generate output file
    """
    print(f"Processing {level2_file}...")
    
    # Step 1: Load and clean Level 1 data
    df_level1 = load_and_clean_level1_data(level1_file)
    print(f"Loaded {len(df_level1)} rows from Level 1 data")
    
    # Step 2: Load Level 2 data
    df_level2 = load_level2_data(level2_file)
    print(f"Loaded {len(df_level2)} rows from Level 2 data")
    
    # Step 3: Merge datasets on BOP ID
    df_merged = pd.merge(df_level2, df_level1, on='BOP', how='left')
    print(f"Merged dataset has {len(df_merged)} rows")
    
    # Step 4: Separate training and prediction sets
    df_train = df_merged[df_merged['Bird_Love_Score'].notna()].copy()
    df_predict = df_merged[df_merged['Bird_Love_Score'].isna()].copy()
    
    print(f"Training set: {len(df_train)} rows")
    print(f"Prediction set: {len(df_predict)} rows")
    
    if len(df_predict) == 0:
        print("No missing values to predict!")
        return
    
    # If no training data in this file, use external training data
    if len(df_train) == 0 and external_training_data is not None:
        print("No training data in this file, using external training data")
        df_train = external_training_data
    
    # Step 5: Define features and target
    features = ['Temperature', 'Humidity', 'Vegetation', 'Insects', 'Urban_Light']
    X_train = df_train[features]
    y_train = df_train['Bird_Love_Score']
    X_predict = df_predict[features]
    
    # Step 6: Train Random Forest model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("Model trained successfully")
    
    # Optional: Print cross-validation score (only if we have enough samples)
    if len(X_train) >= 5:
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        print(f"Cross-validation R² score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    else:
        print(f"Training set too small for cross-validation ({len(X_train)} samples)")
    
    # Step 7: Predict missing Bird Love Scores
    predictions = model.predict(X_predict)
    df_predict['Bird_Love_Score'] = predictions
    
    # Step 8: Generate output file
    output_df = df_predict[['BOP', 'Bird_Love_Score']].copy()
    output_df.columns = ['BOP', 'Bird Love Score [<3]']
    
    # Sort by BOP ID for consistent output
    output_df = output_df.sort_values('BOP')
    
    # Write to CSV with proper formatting
    output_df.to_csv(output_file, index=False, float_format='%.2f')
    print(f"Output written to {output_file}")
    print(f"Predicted {len(output_df)} Bird Love Scores\n")
    
    return df_train

# Process all level 2 files
level1_file = 'all_data_from_level_1.in'

# Process files a and b first to collect training data
print("=" * 60)
combined_training_data = []

for letter in ['a', 'b']:
    input_file = f'level_2_{letter}.in'
    output_file = f'level_2_{letter}.out.csv'
    training_data = process_level2(level1_file, input_file, output_file)
    if training_data is not None and len(training_data) > 0:
        combined_training_data.append(training_data)

# Combine all training data for file c
if combined_training_data:
    all_training_data = pd.concat(combined_training_data, ignore_index=True)
    print(f"\nCombined training data from files a and b: {len(all_training_data)} rows")
else:
    all_training_data = None

# Process file c with combined training data
print("=" * 60)
process_level2(level1_file, 'level_2_c.in', 'level_2_c.out.csv', external_training_data=all_training_data)
