import csv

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
    temp_str = temp_str.strip().lower()
    
    # Try to convert directly to int
    try:
        return int(temp_str)
    except ValueError:
        # If it fails, try to convert from text
        if temp_str in TEXT_TO_NUMBER:
            return TEXT_TO_NUMBER[temp_str]
        else:
            raise ValueError(f"Unable to parse temperature: {temp_str}")

def process_file(input_filename, output_filename):
    """Process a single input file and generate the output file."""
    bops = []
    
    # Read and parse the CSV file
    with open(input_filename, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            bop_id = int(row['BOP'])
            temperature = parse_temperature(row['Temperature [°C]'])
            humidity = int(row['Humidity [%]'])
            
            bops.append({
                'id': bop_id,
                'temperature': temperature,
                'humidity': humidity
            })
    
    # Sort according to the three-tier priority:
    # 1. Temperature descending (highest first) - use negative for descending
    # 2. Humidity ascending (lowest first)
    # 3. BOP ID ascending (lowest first)
    bops.sort(key=lambda x: (-x['temperature'], x['humidity'], x['id']))
    
    # Create output string with BOP IDs separated by spaces
    output_str = ' '.join(str(bop['id']) for bop in bops)
    
    # Write to output file
    with open(output_filename, 'w') as file:
        file.write(output_str + '\n')
    
    print(f"Processed {input_filename} -> {output_filename}")
    print(f"Output: {output_str}")

# Process all level_1 files from b to e
for letter in ['b', 'c', 'd', 'e']:
    input_file = f'level_1_{letter}.in'
    output_file = f'level_1_{letter}.out.txt'
    process_file(input_file, output_file)
