import sys
sys.path.insert(0, '.')
from solution_level4 import process_level4

level1_file = 'all_data_from_level_1.in'
process_level4(level1_file, 'level_4_sample.in', 'level_4_sample_test.out.csv')

# Compare with expected
with open('level_4_sample.out', 'r') as f:
    expected = f.read()
with open('level_4_sample_test.out.csv', 'r') as f:
    actual = f.read()

print("\nExpected output:")
print(expected)
print("\nActual output:")
print(actual)
print("\nMatch:", expected.strip() == actual.strip())
