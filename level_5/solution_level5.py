#!/usr/bin/env python3
"""
Cloudflight Coding Challenge - Level 5: The Bird Hotel
Hybrid ranking and forecasting task:
- Days 1-730: Rank by actual Arrivals
- Days 731-760: Predict Arrivals using ML, then rank
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

print("Step 1: Loading and preparing data...")

# Load the data
df = pd.read_csv("level_5.in")

print(f"Loaded {len(df)} rows")

# Clean: Convert to numeric (handles 'missing' strings -> NaN)
df['Arrivals'] = pd.to_numeric(df['Arrivals'], errors='coerce')
df['Occupancy'] = pd.to_numeric(df['Occupancy'], errors='coerce')
df['Wind X [m/s]'] = pd.to_numeric(df['Wind X [m/s]'], errors='coerce')
df['Wind Y [m/s]'] = pd.to_numeric(df['Wind Y [m/s]'], errors='coerce')
df['Insects Delta [g/m²]'] = pd.to_numeric(df['Insects Delta [g/m²]'], errors='coerce')

# Split data
known_data = df[df['Arrivals'].notna()].copy()
missing_data = df[df['Arrivals'].isna()].copy()

print(f"Known data (with Arrivals): {len(known_data)} rows")
print(f"Missing data (without Arrivals): {len(missing_data)} rows")

# Step 2: Part A - Rank the Known Days (1-730)
print("\nStep 2: Ranking known days (1-730)...")

known_sorted = known_data.sort_values(['Day', 'Arrivals'], ascending=[True, False])
known_top_50 = known_sorted.groupby('Day').head(50)

part_a_results = []
for day in sorted(known_top_50['Day'].unique()):
    day_bops = known_top_50[known_top_50['Day'] == day]['BOP'].tolist()
    bops_str = ' '.join(map(str, day_bops))
    part_a_results.append({'Day': day, 'Top 50 Arrivals BOPs': bops_str})

print(f"Ranked {len(part_a_results)} known days")

# Step 3: Part B - Predict and Rank Missing Days (731-760)
print("\nStep 3: Predicting arrivals for missing days (731-760)...")

# Define features and target
features = ['Day', 'BOP', 'Occupancy', 'Wind X [m/s]', 'Wind Y [m/s]', 'Insects Delta [g/m²]']

# Prepare training data (remove any rows with NaN in features)
train_data = known_data[features + ['Arrivals']].dropna()
X_train = train_data[features]
y_train = train_data['Arrivals']

print(f"Training on {len(X_train)} samples...")

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

print("Model trained. Making predictions...")

# Prepare prediction data
predict_data = missing_data[features].dropna()
X_predict = predict_data[features]

# Predict
predicted_arrivals = model.predict(X_predict)

# Add predictions back to missing_data
missing_data_ranked = missing_data.copy()
missing_data_ranked.loc[predict_data.index, 'Arrivals'] = predicted_arrivals

# Rank the missing days
missing_sorted = missing_data_ranked.sort_values(['Day', 'Arrivals'], ascending=[True, False])
missing_top_50 = missing_sorted.groupby('Day').head(50)

part_b_results = []
for day in sorted(missing_top_50['Day'].unique()):
    day_bops = missing_top_50[missing_top_50['Day'] == day]['BOP'].tolist()
    bops_str = ' '.join(map(str, day_bops))
    part_b_results.append({'Day': day, 'Top 50 Arrivals BOPs': bops_str})

print(f"Ranked {len(part_b_results)} predicted days")

# Step 4: Combine and Save
print("\nStep 4: Combining results and saving...")

all_results = part_a_results + part_b_results
final_df = pd.DataFrame(all_results)
final_df = final_df.sort_values('Day')

# Save to file
final_df.to_csv("level_5.out.csv", index=False)

print(f"\n✓ Processed {len(final_df)} days total")
print(f"✓ Output saved to level_5.out.csv")
