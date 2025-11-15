import sys
sys.path.insert(0, '.')
from solution_level3 import process_level3

level1_file = 'all_data_from_level_1.in'
process_level3(level1_file, 'level_3_sample.in', 'level_3_sample_test.out.csv')

# Compare with expected
with open('level_3_sample.out', 'r') as f:
    expected = f.read()
with open('level_3_sample_test.out.csv', 'r') as f:
    actual = f.read()

print("\nExpected output:")
print(expected)
print("\nActual output:")
print(actual)
print("\nMatch:", expected.strip() == actual.strip())
