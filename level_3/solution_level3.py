import csv
from collections import defaultdict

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
    """Clean temperature data by converting text and Fahrenheit to Celsius."""
    temp = parse_temperature(temp)
    
    # Heuristic: if temperature is above 50, assume it's in Fahrenheit
    if temp > 50:
        temp = fahrenheit_to_celsius(temp)
    
    return temp

def load_level1_data(level1_file):
    """Load and clean Level 1 data into a dictionary {BOP_ID: temperature}."""
    bop_data = {}
    with open(level1_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            bop_id = int(row['BOP'])
            temperature = clean_temperature(row['Temperature [°C]'])
            bop_data[bop_id] = temperature
    
    return bop_data

def load_level3_data(level3_file):
    """Load Level 3 flock data into a dictionary {Flock_ID: [list_of_paths]}."""
    flock_data = defaultdict(list)
    with open(level3_file, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            flock_id = int(row['Flock ID'])
            path = row['BOP Path'].strip()
            flock_data[flock_id].append(path)
    
    return dict(flock_data)

def is_palindrome(path):
    """Check if a path is a palindrome."""
    bops = path.split()
    return bops == bops[::-1]

def is_cyclical(path):
    """Check if a path starts and ends at the same BOP."""
    bops = path.split()
    return len(bops) > 0 and bops[0] == bops[-1]

def is_subpath(small_path, large_path):
    """Check if small_path is a substring/sub-path of large_path."""
    # Convert paths to lists for comparison
    small_bops = small_path.split()
    large_bops = large_path.split()
    
    # Check if small_bops appears as a contiguous sequence in large_bops
    small_len = len(small_bops)
    large_len = len(large_bops)
    
    if small_len > large_len:
        return False
    
    for i in range(large_len - small_len + 1):
        if large_bops[i:i + small_len] == small_bops:
            return True
    
    return False

def calculate_path_avg_temp(path, bop_data):
    """Calculate the average temperature for a path."""
    bops = [int(bop) for bop in path.split()]
    temps = [bop_data.get(bop, 0) for bop in bops]
    return sum(temps) / len(temps) if temps else 0

def calculate_flock_avg_temp(paths, bop_data):
    """Calculate the average temperature for a flock."""
    path_avgs = [calculate_path_avg_temp(path, bop_data) for path in paths]
    return sum(path_avgs) / len(path_avgs) if path_avgs else 0

def analyze_flock(flock_id, paths, bop_data):
    """Analyze a flock and return its features."""
    all_paths_palindrome = all(is_palindrome(path) for path in paths)
    all_paths_cyclical = all(is_cyclical(path) for path in paths)
    all_paths_identical = len(set(paths)) == 1
    flock_avg_temp = calculate_flock_avg_temp(paths, bop_data)
    
    # Create unique BOP set for this flock
    unique_bops = set()
    for path in paths:
        bops = path.split()
        unique_bops.update(bops)
    
    return {
        'flock_id': flock_id,
        'paths': paths,
        'all_paths_palindrome': all_paths_palindrome,
        'all_paths_cyclical': all_paths_cyclical,
        'all_paths_identical': all_paths_identical,
        'flock_avg_temp': flock_avg_temp,
        'unique_bop_set': unique_bops
    }

def identify_species(flock_features):
    """
    Identify species for all flocks using process of elimination.
    Returns a dictionary: {flock_id: species_name}
    """
    assignments = {}
    remaining_flocks = list(flock_features.keys())
    
    # Step 1: Find all palindrome candidates
    bluetit_candidates = [flock_id for flock_id in remaining_flocks 
                          if flock_features[flock_id]['all_paths_palindrome']]
    
    # Step 2: Find the unique pair where wolfthroat's BOP set is subset of bluetit's BOP set
    # The wolfthroat can be ANY flock (including other palindromes)
    bluetit_flock = None
    wolfthroat_flock = None
    
    for potential_bluetit in bluetit_candidates:
        bluetit_bop_set = flock_features[potential_bluetit]['unique_bop_set']
        
        # Check ALL other flocks (not just non-palindromes)
        for potential_wolfthroat in remaining_flocks:
            if potential_wolfthroat == potential_bluetit:
                continue
                
            wolf_bop_set = flock_features[potential_wolfthroat]['unique_bop_set']
            
            # Check if wolfthroat's BOPs are a subset of bluetit's BOPs
            if wolf_bop_set.issubset(bluetit_bop_set) and wolf_bop_set != bluetit_bop_set:
                bluetit_flock = potential_bluetit
                wolfthroat_flock = potential_wolfthroat
                print(f"Found pair: Bluetit {bluetit_flock} (BOPs: {len(bluetit_bop_set)}) contains Wolfthroat {wolfthroat_flock} (BOPs: {len(wolf_bop_set)})")
                break
        
        if bluetit_flock:
            break
    
    # Assign the pair
    if bluetit_flock:
        assignments[bluetit_flock] = "Medieval Bluetit"
        remaining_flocks.remove(bluetit_flock)
        print(f"Flock {bluetit_flock}: Medieval Bluetit (palindrome with paired wolfthroat)")
    
    if wolfthroat_flock:
        assignments[wolfthroat_flock] = "Sticky Wolfthroat"
        remaining_flocks.remove(wolfthroat_flock)
        print(f"Flock {wolfthroat_flock}: Sticky Wolfthroat (BOP set subset of bluetit)")
    
    # Step 3: Identify "Flanking Blackfinch" (all cyclical AND all identical)
    # Find ALL cyclical+identical flocks first
    cyclical_identical_flocks = [fid for fid in remaining_flocks 
                                  if flock_features[fid]['all_paths_cyclical'] 
                                  and flock_features[fid]['all_paths_identical']]
    
    if cyclical_identical_flocks:
        # Pick the first one (or could use another criterion)
        flock_id = cyclical_identical_flocks[0]
        assignments[flock_id] = "Flanking Blackfinch"
        remaining_flocks.remove(flock_id)
        print(f"Flock {flock_id}: Flanking Blackfinch (cyclical + identical)")
    
    # Step 4: Identify "Red Firefinch" (all cyclical BUT NOT all identical)
    # Find ALL cyclical but not identical flocks
    cyclical_not_identical_flocks = [fid for fid in remaining_flocks 
                                     if flock_features[fid]['all_paths_cyclical'] 
                                     and not flock_features[fid]['all_paths_identical']]
    
    if cyclical_not_identical_flocks:
        # Pick the one with the LOWEST average temperature
        # (Hurracurra likes warm, so Red Firefinch should be cooler)
        flock_id = min(cyclical_not_identical_flocks, 
                      key=lambda fid: flock_features[fid]['flock_avg_temp'])
        assignments[flock_id] = "Red Firefinch"
        remaining_flocks.remove(flock_id)
        print(f"Flock {flock_id}: Red Firefinch (cyclical but not identical, lowest temp)")
    
    # Step 5: Identify "Hurracurra Bird" and "Rusty Goldhammer" by temperature
    if len(remaining_flocks) == 2:
        flock1_id = remaining_flocks[0]
        flock2_id = remaining_flocks[1]
        temp1 = flock_features[flock1_id]['flock_avg_temp']
        temp2 = flock_features[flock2_id]['flock_avg_temp']
        
        if temp1 > temp2:
            assignments[flock1_id] = "Hurracurra Bird"
            assignments[flock2_id] = "Rusty Goldhammer"
            print(f"Flock {flock1_id}: Hurracurra Bird (higher avg temp: {temp1:.2f}°C)")
            print(f"Flock {flock2_id}: Rusty Goldhammer (lower avg temp: {temp2:.2f}°C)")
        else:
            assignments[flock2_id] = "Hurracurra Bird"
            assignments[flock1_id] = "Rusty Goldhammer"
            print(f"Flock {flock2_id}: Hurracurra Bird (higher avg temp: {temp2:.2f}°C)")
            print(f"Flock {flock1_id}: Rusty Goldhammer (lower avg temp: {temp1:.2f}°C)")
    
    return assignments

def process_level3(level1_file, level3_file, output_file):
    """Main function to process Level 3 challenge."""
    print(f"\nProcessing {level3_file}...")
    print("=" * 60)
    
    # Load data
    bop_data = load_level1_data(level1_file)
    print(f"Loaded {len(bop_data)} BOPs from Level 1 data")
    
    flock_data = load_level3_data(level3_file)
    print(f"Loaded {len(flock_data)} flocks from Level 3 data")
    
    # Analyze each flock
    flock_features = {}
    for flock_id, paths in flock_data.items():
        flock_features[flock_id] = analyze_flock(flock_id, paths, bop_data)
        print(f"\nFlock {flock_id}: {len(paths)} paths")
        print(f"  - Palindrome: {flock_features[flock_id]['all_paths_palindrome']}")
        print(f"  - Cyclical: {flock_features[flock_id]['all_paths_cyclical']}")
        print(f"  - Identical: {flock_features[flock_id]['all_paths_identical']}")
        print(f"  - Avg Temp: {flock_features[flock_id]['flock_avg_temp']:.2f}°C")
    
    # Identify species
    print("\n" + "=" * 60)
    print("Identifying species...")
    print("=" * 60)
    assignments = identify_species(flock_features)
    
    # Write output
    with open(output_file, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Flock ID', 'Species'])
        for flock_id in sorted(assignments.keys()):
            writer.writerow([flock_id, assignments[flock_id]])
    
    print(f"\nOutput written to {output_file}")
    print("=" * 60)

# Process all level 3 files
level1_file = 'all_data_from_level_1.in'

for letter in ['a', 'b', 'c']:
    input_file = f'level_3_{letter}.in'
    output_file = f'level_3_{letter}.out.csv'
    process_level3(level1_file, input_file, output_file)

print("\n" + "=" * 60)
print("All Level 3 files processed successfully!")
print("=" * 60)
