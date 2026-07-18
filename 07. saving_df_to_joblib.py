import requests
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "qwen3-embedding:4b",
        "input": text_list
    })
    embedding = r.json()['embeddings']
    # this gives embeddings as list of list for multiple strings
    return embedding

jsons = os.listdir("newjsons")
my_dicts = [] # stores all chunks of all files
chunk_id = 0

for json_file in jsons:
    with open(f"newjsons/{json_file}") as f:
        content = json.load(f)
    print(f"creating embeddings for {json_file}")
    # c will represent one chunk ie one dictionary of the list , of that file
    embeddings = create_embeddings([c['text'] for c in content['chunks']])
    # we get input as list of texts of that file

    for i, chunk in enumerate(content['chunks']): # enumerates creates indexes
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk)

df = pd.DataFrame.from_records(my_dicts)

# save this data frame
joblib.dump(df, "embeddings.joblib")