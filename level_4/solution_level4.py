import csv
from collections import defaultdict
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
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
    """Convert temperature string to float, handling text numbers."""
    temp_str = str(temp_str).strip().lower()
    
    try:
        temp = float(temp_str)
        return temp
    except ValueError:
        if temp_str in TEXT_TO_NUMBER:
            return float(TEXT_TO_NUMBER[temp_str])
        else:
            raise ValueError(f"Unable to parse temperature: {temp_str}")

def fahrenheit_to_celsius(temp):
    """Convert Fahrenheit to Celsius."""
    return (temp - 32) * 5 / 9

def clean_temperature(temp):
    """Clean temperature data by converting text and Fahrenheit to Celsius."""
    temp = parse_temperature(temp)
    
    # Heuristic: if temperature is above 50, assume it's in Fahrenheit
    if temp > 50:
        temp = fahrenheit_to_celsius(temp)
    
    return temp

def load_level1_data(level1_file):
    """Load and clean Level 1 data into a dictionary {BOP_ID: temperature}."""
    bop_to_temp_map = {}
    with open(level1_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            bop_id = int(row['BOP'])
            temperature = clean_temperature(row['Temperature [°C]'])
            bop_to_temp_map[bop_id] = temperature
    
    return bop_to_temp_map

def load_level4_data(level4_file):
    """Load Level 4 data and separate into training and prediction flocks."""
    training_flocks = defaultdict(list)
    training_labels = {}
    prediction_flocks = defaultdict(list)
    
    with open(level4_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            flock_id = int(row['Flock ID'])
            path = row['BOP Path'].strip()
            species = row['Species'].strip()
            
            if species.lower() == 'missing':
                prediction_flocks[flock_id].append(path)
            else:
                training_flocks[flock_id].append(path)
                training_labels[flock_id] = species
    
    return dict(training_flocks), training_labels, dict(prediction_flocks)

def is_palindrome(path):
    """Check if a path is a palindrome."""
    bops = path.split()
    return bops == bops[::-1]

def is_cyclical(path):
    """Check if a path starts and ends at the same BOP."""
    bops = path.split()
    return len(bops) > 0 and bops[0] == bops[-1]

def extract_features(paths, bop_to_temp_map):
    """
    Extract features for a flock based on its paths.
    Returns a feature dictionary.
    """
    if not paths:
        return None
    
    # Get all unique BOPs visited by this flock
    unique_bops_set = set()
    for path in paths:
        unique_bops_set.update(path.split())
    
    # Calculate temperatures for each path
    path_temps = []
    all_temps = []
    for path in paths:
        bops = [int(bop) for bop in path.split()]
        temps = [bop_to_temp_map.get(bop, 0) for bop in bops]
        if temps:
            path_temps.append(np.mean(temps))
            all_temps.extend(temps)
    
    avg_temperature = np.mean(all_temps) if all_temps else 0.0
    
    # Feature 2: ALL paths are palindromes (boolean, not percent)
    all_palindromes = 1 if all(is_palindrome(path) for path in paths) else 0
    
    # Feature 3: ALL paths are cyclical (boolean)
    all_cyclical = 1 if all(is_cyclical(path) for path in paths) else 0
    
    # Feature 4: All paths identical
    all_paths_identical = 1 if len(set(paths)) == 1 else 0
    
    # Feature 5: Average path length
    path_lengths = [len(path.split()) for path in paths]
    avg_path_length = np.mean(path_lengths)
    max_path_length = np.max(path_lengths)
    min_path_length = np.min(path_lengths)
    
    # Feature 6: Average unique BOPs per path
    unique_bops_per_path = [len(set(path.split())) for path in paths]
    avg_unique_bops = np.mean(unique_bops_per_path)
    
    # Feature 7: Total unique BOPs across all paths (for Sticky Wolfthroat subset detection)
    total_unique_bops = len(unique_bops_set)
    
    # Feature 8: Number of paths
    num_paths = len(paths)
    
    # Feature 9: Temperature variance
    temp_variance = np.var(all_temps) if len(all_temps) > 1 else 0.0
    temp_std = np.std(all_temps) if len(all_temps) > 1 else 0.0
    
    # Feature 10: Min/Max temperature
    min_temperature = np.min(all_temps) if all_temps else 0.0
    max_temperature = np.max(all_temps) if all_temps else 0.0
    temp_range = max_temperature - min_temperature
    
    # Feature 11: Standard deviation of path lengths
    path_length_std = np.std(path_lengths) if len(path_lengths) > 1 else 0.0
    
    # Feature 12: Ratio of unique BOPs to path length
    unique_to_length_ratio = avg_unique_bops / avg_path_length if avg_path_length > 0 else 0.0
    
    # Feature 13: Cyclical AND identical (Flanking Blackfinch signature)
    cyclical_and_identical = 1 if (all_cyclical and all_paths_identical) else 0
    
    # Feature 14: Cyclical but NOT identical (Red Firefinch signature)
    cyclical_not_identical = 1 if (all_cyclical and not all_paths_identical) else 0
    
    # Feature 15: Palindrome AND identical (Medieval Bluetit signature)
    palindrome_and_identical = 1 if (all_palindromes and all_paths_identical) else 0
    
    # Feature 16: Variance in path temperatures
    path_temp_variance = np.var(path_temps) if len(path_temps) > 1 else 0.0
    
    # Feature 17: Ratio of total unique BOPs to average path length
    unique_bops_to_path_ratio = total_unique_bops / avg_path_length if avg_path_length > 0 else 0.0
    
    # Feature 18: Number of distinct paths
    num_distinct_paths = len(set(paths))
    
    # Feature 19: Distinct path ratio
    distinct_path_ratio = num_distinct_paths / num_paths if num_paths > 0 else 0.0
    
    features = {
        'avg_temperature': avg_temperature,
        'all_palindromes': all_palindromes,
        'all_cyclical': all_cyclical,
        'all_paths_identical': all_paths_identical,
        'avg_path_length': avg_path_length,
        'max_path_length': max_path_length,
        'min_path_length': min_path_length,
        'avg_unique_bops': avg_unique_bops,
        'total_unique_bops': total_unique_bops,
        'num_paths': num_paths,
        'temp_variance': temp_variance,
        'temp_std': temp_std,
        'min_temperature': min_temperature,
        'max_temperature': max_temperature,
        'temp_range': temp_range,
        'path_length_std': path_length_std,
        'unique_to_length_ratio': unique_to_length_ratio,
        'cyclical_and_identical': cyclical_and_identical,
        'cyclical_not_identical': cyclical_not_identical,
        'palindrome_and_identical': palindrome_and_identical,
        'path_temp_variance': path_temp_variance,
        'unique_bops_to_path_ratio': unique_bops_to_path_ratio,
        'num_distinct_paths': num_distinct_paths,
        'distinct_path_ratio': distinct_path_ratio
    }
    
    return features

def prepare_training_data(training_flocks, training_labels, bop_to_temp_map):
    """Prepare X_train and y_train."""
    X_train = []
    y_train = []
    flock_ids_train = []
    
    for flock_id, paths in training_flocks.items():
        features = extract_features(paths, bop_to_temp_map)
        if features:
            X_train.append(list(features.values()))
            y_train.append(training_labels[flock_id])
            flock_ids_train.append(flock_id)
    
    return np.array(X_train), np.array(y_train), flock_ids_train

def prepare_prediction_data(prediction_flocks, bop_to_temp_map):
    """Prepare X_predict."""
    X_predict = []
    flock_ids_predict = []
    
    for flock_id, paths in sorted(prediction_flocks.items()):
        features = extract_features(paths, bop_to_temp_map)
        if features:
            X_predict.append(list(features.values()))
            flock_ids_predict.append(flock_id)
    
    return np.array(X_predict), flock_ids_predict

def process_level4(level1_file, level4_file, output_file):
    """Main function to process Level 4 challenge."""
    print(f"\nProcessing {level4_file}...")
    print("=" * 60)
    
    # Step 1: Load Level 1 data
    bop_to_temp_map = load_level1_data(level1_file)
    print(f"Loaded {len(bop_to_temp_map)} BOPs with temperature data")
    
    # Step 2: Load Level 4 data
    training_flocks, training_labels, prediction_flocks = load_level4_data(level4_file)
    print(f"Training flocks: {len(training_flocks)}")
    print(f"Prediction flocks: {len(prediction_flocks)}")
    
    # Check distribution of training labels
    species_counts = {}
    for species in training_labels.values():
        species_counts[species] = species_counts.get(species, 0) + 1
    print("\nTraining data distribution:")
    for species, count in sorted(species_counts.items()):
        print(f"  {species}: {count} flocks")
    
    # Step 3 & 4: Prepare training and prediction data
    X_train, y_train, flock_ids_train = prepare_training_data(
        training_flocks, training_labels, bop_to_temp_map
    )
    print(f"\nTraining feature matrix shape: {X_train.shape}")
    
    X_predict, flock_ids_predict = prepare_prediction_data(
        prediction_flocks, bop_to_temp_map
    )
    print(f"Prediction feature matrix shape: {X_predict.shape}")
    
    if len(flock_ids_predict) == 0:
        print("No flocks to predict!")
        return
    
    # Step 5: Train ensemble model
    rf_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    
    gb_model = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.1,
        random_state=42
    )
    
    # Use voting classifier to combine both models
    model = VotingClassifier(
        estimators=[('rf', rf_model), ('gb', gb_model)],
        voting='soft',
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("\nEnsemble model trained successfully")
    
    # Cross-validation score
    if len(X_train) >= 5:
        cv_scores = cross_val_score(model, X_train, y_train, cv=min(5, len(X_train)), scoring='accuracy')
        print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    # Feature importance (from Random Forest estimator)
    feature_names = ['avg_temp', 'all_palindromes', 'all_cyclical', 'all_identical', 
                     'avg_path_len', 'max_path_len', 'min_path_len', 'avg_unique_bops',
                     'total_unique_bops', 'num_paths', 'temp_variance', 'temp_std',
                     'min_temp', 'max_temp', 'temp_range', 'path_len_std',
                     'unique_to_len_ratio', 'cycl_and_ident', 'cycl_not_ident',
                     'palin_and_ident', 'path_temp_var', 'unique_to_path_ratio',
                     'num_distinct', 'distinct_ratio']
    
    # Get feature importance from the Random Forest component
    rf_importances = model.named_estimators_['rf'].feature_importances_
    print("\nFeature importances (Random Forest):")
    for name, importance in sorted(zip(feature_names, rf_importances), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {name}: {importance:.4f}")
    
    # Predict
    predictions = model.predict(X_predict)
    print(f"\nPredicted species for {len(predictions)} flocks")
    
    # Show prediction distribution
    pred_counts = {}
    for species in predictions:
        pred_counts[species] = pred_counts.get(species, 0) + 1
    print("\nPrediction distribution:")
    for species, count in sorted(pred_counts.items()):
        print(f"  {species}: {count} flocks")
    
    # Step 6: Write output
    with open(output_file, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Flock ID', 'Species'])
        for flock_id, species in zip(flock_ids_predict, predictions):
            writer.writerow([flock_id, species])
    
    print(f"\nOutput written to {output_file}")
    print("=" * 60)

# Process Level 4
level1_file = 'all_data_from_level_1.in'
level4_file = 'level_4.in'
output_file = 'level_4.out.csv'

process_level4(level1_file, level4_file, output_file)

print("\n" + "=" * 60)
print("Level 4 processing complete!")
print("=" * 60)
