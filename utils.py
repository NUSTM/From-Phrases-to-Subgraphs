try:
    import ujson as json
except ImportError:
    import json
import os

def read_json(path):
    """
    Read a JSON file.
    
    Args:
        path (str): The path to the JSON file.
        
    Returns:
        dict/list: The content of the JSON file.
    """
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(path, data):
    """
    Save data to a JSON file.
    
    Args:
        path (str): The path to save the JSON file.
        data (dict/list): The data to save.
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def read_jsonl(path):
    """
    Read a JSONL file.
    
    Args:
        path (str): The path to the JSONL file.
        
    Returns:
        list: A list of entries from the JSONL file.
    """
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data
