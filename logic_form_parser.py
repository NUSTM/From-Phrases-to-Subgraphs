import re
import os
try:
    from . import config
    from .utils import read_json, save_json
except ImportError:
    import config
    from utils import read_json, save_json

def split_custom_sentences(input_str):
    """
    Split the SPARQL query string into sentences based on specific patterns.
    
    Args:
        input_str (str): The SPARQL query string.
        
    Returns:
        list: A list of split sentences.
    """
    pattern = r'(?:(?:(?:\?c|ns:m\.[\w\d]+|(?:\?x))\s+.*?(?:\?x|ns:m\.[\w\d]+|(?:\?c))|(?:\?x|ns:m\.[\w\d]+)\s+.*?(?:\?c|ns:m\.[\w\d]+|(?:\?x)))\s*\.\s*)'
    matches = re.findall(pattern, input_str)
    return [match.strip() for match in matches]

def main():
    """
    Main function to parse logic forms from training data.
    """
    # Load training data
    # Ensure the input file exists or is handled
    if not os.path.exists(config.COMPLEX_WEB_QUESTIONS_TRAIN):
        print(f"Warning: Input file not found at {config.COMPLEX_WEB_QUESTIONS_TRAIN}")
        return

    train_data = read_json(config.COMPLEX_WEB_QUESTIONS_TRAIN)

    # Process each QA pair
    for qa in train_data:
        if 'sparql' not in qa:
            continue
            
        # Filter and process SPARQL lines
        # Criteria: Length is 4 parts, contains 'ns', does not contain '!='
        sparql_lines = [
            item.strip() 
            for item in qa['sparql'].split('\n') 
            if len(item.strip().split(' ')) == 4 and 'ns' in item and '!=' not in item
        ]
        qa['inference_chain'] = split_custom_sentences(' '.join(sparql_lines))

    # Save processed data
    output_file = os.path.join(config.CWQ_TRAIN_DIR, 'train.json')
    print(f"Saving processed data to {output_file}...")
    save_json(output_file, train_data)

if __name__ == "__main__":
    main()
