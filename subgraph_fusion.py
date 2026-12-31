import re
import os
import random
import copy
import json
import numpy as np
from tqdm import tqdm
from itertools import permutations
try:
    from SPARQLWrapper import SPARQLWrapper, JSON
except ImportError:
    print("Warning: SPARQLWrapper not installed.")
    SPARQLWrapper = None
    JSON = None

try:
    from . import config
    from .utils import read_json, save_json
except ImportError:
    import config
    from utils import read_json, save_json

# Patterns
NS_RELATION_PATTERN = r'ns:[\w.]*?\.\w+\.\w+'
NS_MID_PATTERN = r'ns:m\.[\w\d]+'

SPARQL_QUERY_FORMAT = '''PREFIX ns: <http://rdf.freebase.com/ns/>
SELECT DISTINCT ?x
WHERE {{
FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))
{sparql_text}
}}'''

# Global map (loaded in main or init)
MID_ENTITY = {}

def load_resources():
    global MID_ENTITY
    if os.path.exists(config.MID2ENTITY_FILE):
        MID_ENTITY = read_json(config.MID2ENTITY_FILE)
    else:
        print("Warning: mid2entity file not found.")

def sparql_one_query(sparql_txt, eval_flag=False):
    """
    Execute a single SPARQL query.
    
    Args:
        sparql_txt (str): The query string.
        eval_flag (bool): Whether to print errors.
        
    Returns:
        dict: The query result.
    """
    if not SPARQLWrapper:
        return {}
    try:
        sparql = SPARQLWrapper(config.SPARQL_ENDPOINT)
        sparql.setQuery(sparql_txt)
        sparql.setReturnFormat(JSON)
        results = sparql.query().convert()
        return results
    except Exception as e:
        if eval_flag:
            print(f"SPARQL Error: {e}")
        return {}

def extract_mid(url):
    """Extract MID from URL."""
    mid_pattern = r'm\.\w+'
    match = re.search(mid_pattern, url)
    if match:
        return match.group()
    else:
        return url

def query2results(sparql_query, results):
    """Convert SPARQL query results to meaningful entities (mapped by MID_ENTITY)."""
    query_results = sparql_one_query(sparql_query)
    if query_results:
        if query_results['results']['bindings']:
            for binding in query_results['results']['bindings']:
                if binding:
                    if 'x' in binding:
                        result = extract_mid(binding['x']['value'])
                        if result and result in MID_ENTITY:
                            results.append(MID_ENTITY[result])
                        else:
                            results.append(result)
    return results

def swap_variables(query, var1, var2):
    """Swap two variables/strings in a query."""
    pattern = rf'({re.escape(var1)}|{re.escape(var2)})'
    matches = re.findall(pattern, query)

    # Check if exactly two occurrences found
    if len(matches) == 2:
        swapped_query = query.replace(matches[0], 'TEMP').replace(matches[1], matches[0]).replace('TEMP', matches[1])
        return swapped_query
    else:
        return None

def swap_mid_x(query):
    """Swap ?x and mid."""
    pattern = r'(\?x|ns:m\.[\w\d]+)'
    matches = re.findall(pattern, query)
    if len(matches) == 2:
        return query.replace(matches[0], 'TEMP').replace(matches[1], matches[0]).replace('TEMP', matches[1])
    return None

def construct_query_with_mid(sparql_clauses, mid):
    """Construct queries by replacing entities with MID."""
    sparql_clauses_list = []
    sparql_mid = re.findall(NS_MID_PATTERN, sparql_clauses)
    if sparql_mid:
        sparql_clauses = sparql_clauses.replace(sparql_mid[0], 'ns:'+mid)
    elif '?c' in sparql_clauses:
        sparql_clauses = sparql_clauses.replace('?c', 'ns:'+mid)
    
    sparql_clauses = sparql_clauses.replace('?c', '?x')
    
    if '?x' in sparql_clauses and mid in sparql_clauses:
        sparql_clauses_list.append(sparql_clauses)
        # Swap logic
        swapped = swap_mid_x(sparql_clauses)
        if swapped:
            sparql_clauses_list.append(swapped)
            
    return sparql_clauses_list

def construct_query_with_replaced_word(sparql_clauses, replaced_word):
    sparql_clauses_list = []
    sparql_mid = re.findall(NS_MID_PATTERN, sparql_clauses)
    
    if sparql_mid and '?c' in sparql_clauses:
        sparql_clauses = sparql_clauses.replace('?c', '?x')
        sparql_clauses = sparql_clauses.replace(sparql_mid[0], replaced_word)
    elif not sparql_mid and '?c' in sparql_clauses:
        sparql_clauses = sparql_clauses.replace('?c', replaced_word)
    elif sparql_mid and '?c' not in sparql_clauses:
        sparql_clauses = sparql_clauses.replace(sparql_mid[0], replaced_word)
        
    if '?x' in sparql_clauses and replaced_word in sparql_clauses:
        sparql_clauses_list.append(sparql_clauses)
        swapped = swap_variables(sparql_clauses, '?x', replaced_word)
        if swapped:
            sparql_clauses_list.append(swapped)
            
    return sparql_clauses_list

def execute_sparql_clause(sparql_clause):
    """Execute a SPARQL clause and return the list of result entities."""
    sparql_query = SPARQL_QUERY_FORMAT.format(sparql_text=sparql_clause)
    return query2results(sparql_query, [])

def sparqlQueryHasResults(sparql_clause):
    return bool(execute_sparql_clause(sparql_clause))

def get_F1(predicted, ground_truth):
    """Calculate F1 score, Precision, and Recall."""
    predicted_set = set(predicted)
    ground_truth_set = set(ground_truth)
    true_positive = len(predicted_set & ground_truth_set)
    precision = true_positive / len(predicted_set) if len(predicted_set) > 0 else 0
    recall = true_positive / len(ground_truth_set) if len(ground_truth_set) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }

def is_answer_hit(predicted, ground_truth):
    """Check whether predicted results match any ground-truth answer."""
    if not predicted or not ground_truth:
        return False
    query_results_str = ' '.join(predicted)
    for answer in ground_truth:
        if answer in query_results_str or query_results_str in answer or query_results_str == answer:
            return True
    return False

def evaluate_prediction(predicted, ground_truth):
    """Evaluate final predicted results against ground-truth answers."""
    if is_answer_hit(predicted, ground_truth):
        score = get_F1(predicted, ground_truth)
        return score["F1"], score["Precision"], score["Recall"], True
    return 0, 0, 0, False

def splice_sparql(pre_sparql_clause, pre_rank, all_mention_mid, all_decomposed_pairs, used_mid, used_index, k, best_rank_sum=None):
    """Fusion logic to splice SPARQL clauses and select the earliest valid query with minimum rank sum."""
    best_candidate = None
    
    mention_mid_copy = copy.deepcopy(all_mention_mid)
    decomposed_pairs_copy = copy.deepcopy(all_decomposed_pairs)
    
    if used_mid in mention_mid_copy:
        try:
            mention_mid_copy.remove(used_mid)
        except ValueError:
            pass
    if 0 <= used_index < len(decomposed_pairs_copy):
        del decomposed_pairs_copy[used_index]
        
    replaced_words = ['?c'] + (mention_mid_copy if mention_mid_copy else [])
    
    for decompose_pair in decomposed_pairs_copy:
        for j, related_pair in enumerate(decompose_pair[:k]):
            rank_sum = pre_rank + j
            if best_rank_sum is not None and rank_sum >= best_rank_sum:
                break

            sparql_clause = related_pair[0][2]
            found = False
            for replaced_word in replaced_words:
                replaced_word_prefix = ('ns:' if replaced_word != '?c' else '') + replaced_word
                
                if replaced_word == '?c':
                    modified_sparql_clause = pre_sparql_clause.replace('?x', '?c')
                else:
                    modified_sparql_clause = pre_sparql_clause
                    
                new_sparql_clauses = construct_query_with_replaced_word(sparql_clause, replaced_word_prefix)
                for new_sparql_clause in new_sparql_clauses:
                    full_query = modified_sparql_clause + ' ' + new_sparql_clause
                    query_results = execute_sparql_clause(full_query)
                    if query_results:
                        best_candidate = (rank_sum, full_query, query_results)
                        best_rank_sum = rank_sum
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if best_rank_sum is not None and best_rank_sum <= pre_rank:
            break
            
    return best_candidate

def SPARQLComposer(qa, k=10, retrieval='decompose_filter_pairs'):
    """Compose and select the final executable SPARQL query."""
    if retrieval not in qa:
        return None, []

    best_fused = None   # (rank_sum, sparql_clause, results)
    best_single = None  # (rank, sparql_clause, results)
    mention_mid_entity = qa.get('topic_entity', {})
    mention_mids = list(mention_mid_entity.keys())

    for i, decompose_pair in enumerate(qa[retrieval]):
        for j, related_pair in enumerate(decompose_pair[:k]):  # Only take top k related pairs
            if best_fused is not None and j >= best_fused[0]:
                break

            sparql_clause = related_pair[0][2]
            reached_optimal_for_j = False
            
            for mention_mid in mention_mids:
                new_sparql_clauses = construct_query_with_mid(sparql_clause, mention_mid)
                
                for new_sparql_clause in new_sparql_clauses:
                    single_results = execute_sparql_clause(new_sparql_clause)
                    if single_results:
                        if best_single is None or j < best_single[0]:
                            best_single = (j, new_sparql_clause, single_results)

                        candidate = splice_sparql(
                            new_sparql_clause,
                            j,
                            mention_mids,
                            qa[retrieval],
                            mention_mid,
                            i,
                            k,
                            best_rank_sum=best_fused[0] if best_fused is not None else None
                        )
                        if candidate is not None:
                            best_fused = candidate
                            if best_fused[0] == 0:
                                return best_fused[1], best_fused[2]
                            if j >= best_fused[0]:
                                reached_optimal_for_j = True
                                break
                if reached_optimal_for_j:
                    break

    if best_fused is not None:
        return best_fused[1], best_fused[2]
    if best_single is not None:
        return best_single[1], best_single[2]
    return None, []

def main():
    load_resources()
    
    test_file = config.CWQ_TEST_MINI_PAIRS
    if not os.path.exists(test_file):
        print(f"Test data {test_file} not found.")
        return
        
    test_data = read_json(test_file)
    
    num = [0] * 4 # Count, F1, Pre, Rec
    error_index_list = []

    shuffled_indices = list(range(len(test_data)))
    random.shuffle(shuffled_indices)

    print("Starting evaluation...")
    loop = tqdm(enumerate(shuffled_indices), total=len(test_data))
    
    for i, index in loop:
        qa = test_data[index]
        # retrieval key might need adjustment based on data content
        # Original: 'mini_deco_related_pairs'
        retrieval_key = 'mini_deco_related_pairs' 
        
        pred_sparql, pred_results = SPARQLComposer(
            qa, k=10, retrieval=retrieval_key
        )
        F1_score, Pre_score, Recall_score, final_flag = evaluate_prediction(
            pred_results, qa.get('sparql_answer', [])
        )
        
        if final_flag:
            num[0] += 1
        else:
            error_index_list.append(index)
            
        num[1] += F1_score
        num[2] += Pre_score
        num[3] += Recall_score
        
        loop.set_postfix(
            ACC=num[0]/(i+1)*100, 
            F1=num[1]/(i+1)*100, 
            Pre=num[2]/(i+1)*100, 
            Recall=num[3]/(i+1)*100
        )
        
    print("Final Results (ACC, F1, Pre, Recall in %):")
    for item in num:
        print(f"{item/len(test_data)*100:.1f}")

if __name__ == "__main__":
    main()
