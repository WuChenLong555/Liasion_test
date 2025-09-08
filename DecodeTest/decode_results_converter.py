import json
import pandas as pd
import os

# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Read the JSON file from the same directory as the script
json_file_path = os.path.join(script_dir, "decode_results.json")
with open(json_file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Prepare lists to store the data
rows = []

# Extract data from each entry
for wav_file, info in data.items():
    # Handle possible liaisons
    if 'possible_liaisons' in info and info['possible_liaisons']:
        for liaison in info['possible_liaisons']:
            row = {
                'wav_file': wav_file,
                'original_text': info.get('original_text', ''),
                'original_phones': info.get('original_phones', ''),
                'decoded_text': info.get('decoded_text', ''),
                'IS_LINKING': info.get('IS_LINKING', None),
                'with_j': info.get('with_j', None),
                'word1': liaison.get('word1', ''),
                'word2': liaison.get('word2', ''),
                'phoneme1': liaison.get('phoneme1', ''),
                'phoneme2': liaison.get('phoneme2', ''),
                'liaison_type': liaison.get('liaison_type', '')
            }
            rows.append(row)
    else:
        # If no liaisons, still add basic info
        row = {
            'wav_file': wav_file,
            'original_text': info.get('original_text', ''),
            'original_phones': info.get('original_phones', ''),
            'decoded_text': info.get('decoded_text', ''),
            'IS_LINKING': info.get('IS_LINKING', None),
            'with_j': info.get('with_j', None),
            'word1': '',
            'word2': '',
            'phoneme1': '',
            'phoneme2': '',
            'liaison_type': ''
        }
        rows.append(row)

# Create DataFrame
df = pd.DataFrame(rows)

# Save to Excel file in the same directory as the script
output_file = os.path.join(script_dir, "decode_results.xlsx")
df.to_excel(output_file, index=False)

print(f"Converted {json_file_path} to {output_file}")

# Also save as CSV for backup in the same directory
csv_file = os.path.join(script_dir, "decode_results.csv")
df.to_csv(csv_file, index=False, encoding='utf-8')
print(f"Also saved as {csv_file}") 