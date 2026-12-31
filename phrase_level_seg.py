import re
import json
import os
try:
    from . import config
    from . import prompt
    from .utils import read_json, read_jsonl, save_json
except ImportError:
    import config
    import prompt
    from utils import read_json, read_jsonl, save_json
from tqdm import tqdm

# Regex patterns
NS_RELATION_PATTERN = r'ns:[\w.]*?\.\w+\.\w+'
NS_MID_PATTERN = r'ns:m\.[\w\d]+'

def construct_input(qa):
    """
    Construct the input text for LLM based on demos and QA data.
    
    Args:
        qa (dict): The QA data item.
        
    Returns:
        str: The constructed prompt string.
    """
    demos_input = ''
    for k, v in list(prompt.demos.items()):
        demos_input += v
        
    inference_chain = ''
    if 'inference_chain' in qa:
        for i, item in enumerate(qa['inference_chain']):
            inference_chain += f"{i+1}. {item}\n"
            
    input_text = ""
    if 'topic_entity' in qa:
        input_text = prompt.phrase_level_segmentation_prompt.format(
            demos_input, 
            qa['question'], 
            qa.get('sparql', '').strip(), 
            qa['topic_entity'], 
            inference_chain
        ) 
    return input_text

def is_2d_list(lst):
    """Check if list is 2D."""
    return all(isinstance(i, list) and all(not isinstance(j, list) for j in i) for i in lst)

def contains_patterns(s):
    """Check if string contains specific patterns."""
    pattern1 = r'ns:m\.[\w\d]+'
    pattern2 = r'\?c'
    if re.search(pattern1, s) or re.search(pattern2, s):
        return True
    return False

def starts_with_y_ends_with_x(s): 
    """Check relation direction."""
    split_s = s.split(' ')
    if len(split_s) < 3:
        return True 
        
    if (split_s[0]=="?y" and split_s[2] == "?x") or (len(split_s)== 4 and split_s[2] =='?y'):
        return False
    return True

def main():
    """
    Main function to process segmentation.
    """
    # Load training data
    input_file = os.path.join(config.CWQ_TRAIN_DIR, 'cleaned_train_data_mini.json')
    if not os.path.exists(input_file):
         print(f"Warning: {input_file} does not exist. Please run the cleaning step first.")
         return

    train_data = read_json(input_file)

    segment_input_list = []
    for i, qa in enumerate(train_data):
        segment_input_list.append(
            {
                'index': i,
                'input_text': construct_input(qa)
            }
        )
    print(f"Prepared {len(segment_input_list)} inputs.")

    # Load segmentation results
    segment_results_path = config.SEGMENT_RESULTS_FILE
    if not os.path.exists(segment_results_path):
        print(f"Warning: Results file {segment_results_path} not found.")
        return

    segment_results = read_jsonl(segment_results_path)

    # Load mid_entity mapping
    if os.path.exists(config.MID2ENTITY_FILE):
        mid_entity = read_json(config.MID2ENTITY_FILE)
    else:
        mid_entity = {}
        print("Warning: mid2entity file not found.")

    results = {}
    request_error = []
    
    print("Processing segmentation results...")
    for index, result in enumerate(tqdm(segment_results)):
        try:
            # Expected format: [?, response, task_info]
            if len(result) > 2 and isinstance(result[1], dict) and 'choices' in result[1]:
                idx = result[2]['index']
                content = result[1]['choices'][0]['message']['content']
                results[idx] = content
            else:
                idx = result[2]['index']
                request_error.append(
                    {
                        'index': idx,
                        'input_text': construct_input(train_data[idx]) if idx < len(train_data) else ""
                    }
                )
        except Exception:
            pass

    sorted_dict = dict(sorted(results.items(), key=lambda item: item[0]))

    overall_pair_list = []
    error_index_list = []
    
    # Process the LLM outputs
    for k, v in list(sorted_dict.items()):
        try:
            # Clean up the code block markdown
            cleaned_v = v.strip().replace('```python', '').replace('```', '').replace('json', '').replace('Pairs:', '').replace('plaintext', '').strip()
            
            pair_list = []
            try:
                pair_list = json.loads(cleaned_v)
            except json.JSONDecodeError:
                 # Fallback parsing strategy
                 lines = cleaned_v.split('\n')
                 for line in lines:
                     line = line.strip()
                     if line.endswith(','): line = line[:-1]
                     try:
                         p = json.loads(line)
                         if is_2d_list(p): p = p[0]
                         if isinstance(p, list): pair_list.append(p)
                     except: pass
            
            for pair in pair_list:
                if not isinstance(pair, list) or len(pair) < 2: continue
                
                if starts_with_y_ends_with_x(pair[1]):
                    mid_list = re.findall(NS_MID_PATTERN, pair[1])
                    mid_list_ids = [item.split(':')[1] for item in mid_list]
                    
                    if mid_list_ids:
                        entity_list = [mid_entity[mid] for mid in mid_list_ids if mid in mid_entity]
                        # Append metadata
                        overall_pair_list.append([k] + pair + [mid_list_ids, entity_list])
                    else:
                        overall_pair_list.append([k] + pair)
                else:
                    error_index_list.append(k)

        except Exception as e:
            pass

    # Save results
    output_path = os.path.join(config.CWQ_TRAIN_DIR, 'overall_pair_mini.json')
    print(f"Saving {len(overall_pair_list)} pairs to {output_path}...")
    save_json(output_path, overall_pair_list)

if __name__ == "__main__":
    main()
