from ingestion_fix import load_and_split
from vectorstore import create_vector_store

docs = load_and_split("data/jpm_10k.txt")

for d in docs:
    if not hasattr(d, "metadata"):
        d.metadata = {}

create_vector_store(docs)