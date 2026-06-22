import os
import sys

# Make the src/ package importable in tests.
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
MODEL_REPOSITORY = os.path.join(REPO_ROOT, "model_repository")
CONFIG_PATH = os.path.join(MODEL_REPOSITORY, "add_sub", "config.pbtxt")
