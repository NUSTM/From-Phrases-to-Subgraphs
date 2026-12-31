import re
import os
import random
import numpy as np
try:
    import faiss
    from FlagEmbedding import BGEM3FlagModel
except ImportError:
    print("Warning: faiss or FlagEmbedding not installed.")
    faiss = None
    BGEM3FlagModel = None

try:
    from . import config
    from .utils import read_json, save_json
except ImportError:
    import config
    from utils import read_json, save_json

# Patterns
NS_RELATION_PATTERN = r'ns:[\w.]*?\.\w+\.\w+'

class RetrievalSystem:
    """
    System for retrieving SPARQL patterns using FAISS and BGE embeddings.
    """
    def __init__(self):
        self.model = None
        self.gpu_overall_index = None
        self.overall_pair_list = []
        self.overall_constraint_embeddings = None
        
    def load_model(self):
        """Load the BGE model."""
        if not BGEM3FlagModel:
            raise ImportError("FlagEmbedding not installed")
        print(f"Loading BGE model from {config.BAAI_BGE_M3_MODEL}...")
        self.model = BGEM3FlagModel(config.BAAI_BGE_M3_MODEL, use_fp16=True)

    def build_index(self, overall_constraint_list):
        """Build FAISS index from constraints."""
        if not self.model:
            self.load_model()
            
        print("Encoding constraints...")
        self.overall_constraint_embeddings = self.model.encode(
            overall_constraint_list, 
            batch_size=1000
        )['dense_vecs']

        print("Building FAISS index...")
        overall_index = faiss.IndexFlatL2(1024)
        overall_index.add(self.overall_constraint_embeddings)
        
        # Move to GPU if available
        try:
            ngpus = faiss.get_num_gpus()
            print(f"Number of GPUs: {ngpus}")
            if ngpus > 0:
                gpu_resources = [faiss.StandardGpuResources() for i in range(ngpus)]
                co = faiss.GpuMultipleClonerOptions()
                co.shard = True
                self.gpu_overall_index = faiss.index_cpu_to_all_gpus(overall_index, co)
            else:
                self.gpu_overall_index = overall_index
        except Exception as e:
            print(f"GPU index creation failed, using CPU: {e}")
            self.gpu_overall_index = overall_index

    def search_in_faiss(self, vector, top_k):
        """Search in FAISS index."""
        D, I = self.gpu_overall_index.search(vector, top_k)
        return D, I

    def filter_and_deduplicate_list(self, data, k=3):
        """Filter and deduplicate reasoning paths based on relation patterns."""
        filtered_list = []
        reasoning_paths = {}
        for item in data:
            if len(item) < 3: continue
            sparql_clause = item[2]
            clause_relation = re.findall(NS_RELATION_PATTERN, sparql_clause)
            relation_str = ' '.join(clause_relation)
            if relation_str in reasoning_paths and len(reasoning_paths[relation_str]) < k:
                reasoning_paths[relation_str].append(item[:3])
            elif relation_str not in reasoning_paths:
                reasoning_paths[relation_str] = [item[:3]]
        
        for value in list(reasoning_paths.values()):
            filtered_list.append(value)
        return filtered_list

    def retrieve(self, question, k=5):
        """Retrieve relevant pairs for a question."""
        if not self.model or not self.gpu_overall_index:
            raise RuntimeError("Index not built.")
            
        q_embeddings = self.model.encode(question)['dense_vecs']
        initial_value = 400
        step_length = 100
        filtered_data = []
        
        current_k = initial_value
        # Safety break at 2000 or logic max
        while len(filtered_data) < k and current_k < 5000: 
            D, I = self.search_in_faiss(np.expand_dims(q_embeddings, axis=0), current_k)
            d, topk_indices = D[0], I[0]
            
            # Retrieve items
            results = [self.overall_pair_list[i] for i in topk_indices if i < len(self.overall_pair_list)]
            
            filtered_data = self.filter_and_deduplicate_list(results, k=1)
            current_k += step_length
            
        return filtered_data[:k]

def main():
    # Load data needed for index
    overall_pair_path = os.path.join(config.CWQ_TRAIN_DIR, 'overall_pair_mini.json')
    if not os.path.exists(overall_pair_path):
        print(f"Data file {overall_pair_path} not found.")
        return

    cwq_overall_pairs = read_json(overall_pair_path)
    
    # Deduplicate pairs
    print("Deduplicating pairs...")
    seen = set()
    filtered_cwq_overall_pairs = []
    for item in cwq_overall_pairs:
        if len(item) < 3: continue
        key = (item[1], item[2])
        if key not in seen:
            filtered_cwq_overall_pairs.append(item)
            seen.add(key)
            
    print(f"Filtered pairs count: {len(filtered_cwq_overall_pairs)}")
    
    overall_constraint_list = [item[1] for item in filtered_cwq_overall_pairs]
    
    # Initialize system
    system = RetrievalSystem()
    system.overall_pair_list = filtered_cwq_overall_pairs
    system.build_index(overall_constraint_list)
    
    # Example retrieval
    test_file = config.CWQ_TEST_MINI_PAIRS
    if os.path.exists(test_file):
        test_data = read_json(test_file)
        if test_data:
            qa = random.choice(test_data)
            print(f"Question: {qa.get('question', 'No question')}")
            if 'question' in qa:
                results = system.retrieve(qa['question'])
                print("Retrieved Results:", results)

if __name__ == "__main__":
    main()
