import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests

df = joblib.load("embeddings.joblib")

def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "qwen3-embedding:4b",
        "input": text_list
    })
    embedding = r.json()['embeddings']
    # this gives embeddings as list of list for multiple strings
    return embedding

incoming_query = input("ask a question")
question_embedding = create_embeddings([incoming_query])[0]

# finding similarities of quesiton and other embeddings
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# np vstack convert a list into 2d vector which is accepted in cosine
top_result = 30
max_indx = similarities.argsort()[::-1][0:top_result]
new_df = df.loc[max_indx]
# print(new_df[['title', 'number', 'text']])

for index, item in new_df.iterrows():
    # iterrow help you to iterate as index and series
    print(index, item["title"], item["number"], item["text"], item["start"], item["end"])

