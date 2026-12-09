---
title: "Chapter 4: Query Expansion"
description: "Improve retrieval with query expansion: expansion with generated answers and expansion with multiple queries."
---

# Chapter 4: Query Expansion

## Contents
- [4.1 - Expansion with generator answers](#41-expansion-with-generator-answers)
- [4.2 - Expansion with multiple queries](#42-expansion-with-multiple-queries)
- [4.3 - Summary](#43-summary)

We will use the two examples "Expansion with generator answers" and "Expansion with multiple queries" to learn query augmentation. This helps us improve the quality of the query and provides more precise and richer information.

## 4.1  Expansion with generator answers

![Expansion with generated answers.png](/images/elective-9/Expansion%20with%20generated%20answers.png)

Let us understand how "Expansion with generator answers" works from the figure:

Step one: we first raise a query.

Step two: use an LLM to generate an answer to the question, to provide relevant context.

Step three: use a vector database (VectorDB) to retrieve several results for the original query, with the added context.

Step four: use the LLM again to get the final answer.

Let us start the practice.

First, import the data we need.

```python
from helper_utils import load_chroma, word_wrap, project_embeddings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

embedding_function = SentenceTransformerEmbeddingFunction()

chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', \
                                collection_name='beijing_annual_report_2024', \
                                embedding_function=embedding_function,
                                langcode='zh')  # note: for Chinese documents change langcode to 'zh'
chroma_collection.count()
```

Configure `OPENAI_API_KEY` (set it in the `.env` file).

```python
import os
import openai
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API Key from an environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"

openai_client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)
```

Use `umap` to project the data.

```python
import umap.umap_ as umap
import warnings

# Ignore FutureWarning type warnings
warnings.filterwarnings("ignore", category=FutureWarning)

embeddings = chroma_collection.get(include=['embeddings'])['embeddings']
umap_transform = umap.UMAP(random_state=0, transform_seed=0, n_jobs=1).fit(embeddings)
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)
```

Reference paper: https://arxiv.org/abs/2305.03653

We create a function named `augment` that generates a query. Pass in a query, and pass in the model parameter (by default it uses `gpt-3.5-turbo`).

```python
def augment_query_generated(query, model="Qwen/Qwen3-8B"):

    extra_body = {}
    if "Qwen3" in model:
        extra_body={
            "enable_thinking": False
        }
    
    messages = [
        {
            "role": "system",
            # Set a dialogue scene. The model is told to act as a professional financial research assistant.
            "content": "You are a helpful expert financial research assistant. Provide an example answer to the given question, that might be found in a document like an annual report. " # system prompt
        },
        {"role": "user", "content": query} # pass the query as the content
    ] 
    
    # Define how to prompt the model
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
        extra_body=extra_body
    )
    content = response.choices[0].message.content
    return content
```

Make the first query.

```python
original_query = "推动北京财政收入增长的因素是什么?"  # "What factors drive the growth of Beijing's fiscal revenue?"
# Generate a hypothetical answer
hypothetical_answer = augment_query_generated(original_query)
# Joint query
joint_query = f"{original_query} {hypothetical_answer}"
print(word_wrap(joint_query))
```

Send a query plus the hypothesis as a query to our retrieval system.

Next we use Chroma to query.

```python
results = chroma_collection.query(query_texts=joint_query, n_results=5, include=['documents', 'embeddings'])
retrieved_documents = results['documents'][0]

for doc in retrieved_documents:
    print(word_wrap(doc))
    print('')
```

Project the embeddings of the result set, the embeddings of the original retrieval, and the embeddings of the joint query.

```python
retrieved_embeddings = results['embeddings'][0]
original_query_embedding = embedding_function([original_query])
augmented_query_embedding = embedding_function([joint_query])

projected_original_query_embedding = project_embeddings(original_query_embedding, umap_transform)
projected_augmented_query_embedding = project_embeddings(augmented_query_embedding, umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)
```

Do the visualization.

```python
import matplotlib.pyplot as plt

plt.figure()
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # set the global font to Microsoft YaHei, to display Chinese
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray')
plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=100, facecolors='none', edgecolors='g')
plt.scatter(projected_original_query_embedding[:, 0], projected_original_query_embedding[:, 1], s=150, marker='X', color='r')
plt.scatter(projected_augmented_query_embedding[:, 0], projected_augmented_query_embedding[:, 1], s=150, marker='X', color='orange')

plt.gca().set_aspect('equal', 'datalim')
plt.title(f'{original_query}')
plt.axis('off')
```

You can see the red `X` is our original query and the orange `X` is our query with the hypothetical answer. The green circles are the queries we retrieved. You can see the joint query improved our results.

## 4.2 Expansion with multiple queries

![Expansion with multiple queries.png](/images/elective-9/Expansion%20with%20multiple%20queries.png)

Let us understand how "Expansion with multiple queries" works from the figure:

Step one: we raise a query.

Step two: use a large language model (LLM) to generate extra queries.

Step three: send these newly generated queries to a vector database (VectorDB).

Step four: the vector database retrieves results relevant to both the original query and the new queries.

Step five: send all query results back to the LLM.

Step six: the LLM provides the final answer based on all the retrieved information.

Same as the previous method (with more system prompt).

```python
def augment_multiple_query(query, model="Qwen/Qwen3-8B"):

    extra_body = {}
    if "Qwen3" in model:
        extra_body={
            "enable_thinking": False
        }
    
    messages = [
        {
            "role": "system",
            # Give the model instructions. Tell it to act as a helpful financial research assistant.
            # The instructions include generating up to five relevant extra questions based on the provided query.
            # Tell the model the generated questions should be short, without compound sentences, and cover different aspects of the topic.
            # Make sure the questions are complete and related to the original query.
            # Output format: one question per line, do not number the questions.
            "content": "You are a helpful expert financial research assistant. Your users are asking questions about an annual report. "
            "Suggest up to five additional related questions to help them find the information they need, for the provided question. "
            "Suggest only short questions without compound sentences. Suggest a variety of questions that cover different aspects of the topic."
            "Make sure they are complete questions, and that they are related to the original question."
            "Output one question per line. Do not number the questions."
        },
        {"role": "user", "content": query}
    ]

    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
        extra_body=extra_body
    )
    content = response.choices[0].message.content
    content = content.split("\n")
    return content
```

The first query.

```python
original_query = "推动北京财政收入增长的因素是什么?"  # "What factors drive the growth of Beijing's fiscal revenue?"
augmented_queries = augment_multiple_query(original_query)

for query in augmented_queries:
    print(query)
```

You can see the other augmented queries the LLM generated.

Next, we build the query set. We use Chroma to process multiple queries in parallel (the original query plus the augmented queries) and print each query and its retrieved documents.

```python
queries = [original_query] + augmented_queries
results = chroma_collection.query(query_texts=queries, n_results=5, include=['documents', 'embeddings'])

retrieved_documents = results['documents']

# Deduplicate the retrieved documents
unique_documents = set()
for documents in retrieved_documents:
    for document in documents:
        unique_documents.add(document)

for i, documents in enumerate(retrieved_documents):
    print(f"Query: {queries[i]}")
    print('')
    print("Results:")
    for doc in documents:
        print(word_wrap(doc))
        print('')
    print('-'*100)
```

Compute the embeddings of the original query and the augmented queries. Then use `umap` to project these embeddings.

```python
original_query_embedding = embedding_function([original_query])
augmented_query_embeddings = embedding_function(augmented_queries)

project_original_query = project_embeddings(original_query_embedding, umap_transform)
project_augmented_queries = project_embeddings(augmented_query_embeddings, umap_transform)
```

Extract the embedding vectors from the query results. Then use `umap` to project these embeddings.

```python
result_embeddings = results['embeddings']
result_embeddings = [item for sublist in result_embeddings for item in sublist]
projected_result_embeddings = project_embeddings(result_embeddings, umap_transform)
```

Do the data visualization.

```python
import matplotlib.pyplot as plt

plt.figure()
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # set the global font to Microsoft YaHei, to display Chinese
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray')
plt.scatter(project_augmented_queries[:, 0], project_augmented_queries[:, 1], s=150, marker='X', color='orange')
plt.scatter(projected_result_embeddings[:, 0], projected_result_embeddings[:, 1], s=100, facecolors='none', edgecolors='g')
plt.scatter(project_original_query[:, 0], project_original_query[:, 1], s=150, marker='X', color='r')

plt.gca().set_aspect('equal', 'datalim')
plt.title(f'{original_query}')
plt.axis('off')
```

You can see the red `X` is our original query, the orange `X` markers are the new queries the LLM generated from the embedding augmentation, and the green circles are the results we actually returned.

## 4.3 Summary

In this experiment we used the two examples "Expansion with generator answers" and "Expansion with multiple queries" to augment retrieval with Chroma. This works very well for finding useful information.
