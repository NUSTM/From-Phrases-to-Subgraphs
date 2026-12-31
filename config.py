import os

# Base paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# Assumes datasets are located relative to the project or in a standard location
DATA_DIR = os.path.join(PROJECT_ROOT, "datasets")

# External Data Paths (Consider using environment variables or updating these)
# These were originally hardcoded absolute paths.
COMPLEX_WEB_QUESTIONS_TRAIN = os.getenv(
    "COMPLEX_WEB_QUESTIONS_TRAIN", 
    ""
)
BAAI_BGE_M3_MODEL = os.getenv(
    "BAAI_BGE_M3_MODEL", 
    ""
)
QWEN_MODEL_PATH = os.getenv(
    "QWEN_MODEL_PATH", 
    ""
)

# Project Data Paths
CWQ_TRAIN_DIR = os.path.join(DATA_DIR, "cwq", "train")
CWQ_TEST_DIR = os.path.join(DATA_DIR, "cwq", "test")

# Specific File Paths
SEGMENT_INPUT_TEXT = os.path.join(CWQ_TRAIN_DIR, "")
# Note: This path seemed to point to another project in the original code. 
# Updated to use local project structure if applicable, otherwise keep absolute or config.
SEGMENT_RESULTS_FILE = os.getenv(
    "SEGMENT_RESULTS_FILE",
    ""
)
MID2ENTITY_FILE = os.path.join(DATA_DIR, "")
CWQ_TEST_MINI_PAIRS = os.getenv(
    "CWQ_TEST_MINI_PAIRS",
    os.path.join(CWQ_TEST_DIR, "")
)

# Service Configuration
SPARQL_ENDPOINT = os.getenv("SPARQL_ENDPOINT", "http://localhost:8890/sparql")

# Output Paths
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CWQ_RESULTS_DIR = os.path.join(RESULTS_DIR, "cwq", "train")
