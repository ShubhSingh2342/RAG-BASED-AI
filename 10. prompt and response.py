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

def inference(prompt):
    print("thinking...")
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False
    })
    response = r.json()
    # print(response)
    return response




incoming_query = input("ask a question ")
question_embedding = create_embeddings([incoming_query])[0]

# finding similarities of quesiton and other embeddings
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# np vstack convert a list into 2d vector which is accepted in cosine
top_result = 5
max_indx = similarities.argsort()[::-1][0:top_result]
new_df = df.loc[max_indx]
# print(new_df[['title', 'number', 'text']])

prompt = f'''I am teaching web development course in sigma web development course. here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time

{new_df[['title', "number", "start", "end", "text"]].to_json(orient="records")}
----------------------
"{incoming_query}"
user asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its only for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. if user asks unrelated question, tell him that you can only answer question related to the course
'''
# orient = records, gives list of dictionaries 

with open("prompt.txt", "w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)
with open("response.txt", "w") as f:
    f.write(response)
# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])