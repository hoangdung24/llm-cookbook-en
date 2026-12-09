---
title: "Chapter 5: Cross-encoder re-ranking"
description: "Score and reorder retrieval results by relevance with a cross-encoder, including long-tail and query-expansion cases."
---

# Chapter 5: Cross-encoder re-ranking

In this lesson, we use cross-encoder re-ranking to analyze the relevance of retrieved results. Re-ranking is a method that orders and scores results by their relevance to a specific query.

## 1. Underlying principles

### 1.1 Re-ranking

After you get the retrieval results for a specific query, you pass the results into a re-ranking model together with the query. This gives the most relevant result the highest rank. In other words, the re-ranking model scores each result for the query, and the top-ranked result is the result most relevant to that query.

![a4e6ab4f945e166e344eb6f026d1976.png](/images/elective-9/重排序原理图.png)

### 1.2 Cross-encoder

A BERT cross-encoder is a kind of sentence transformer. It takes the query and the document at the same time, passes them through a classifier that scores the query and each retrieved document, and finally outputs a score.

![88aacf73702f305803f13d199a5bf58.png](/images/elective-9/交叉编码器运行原理图.png)

## 2. Implementation

### 2.1 Import helper functions

```python
from helper_utils import load_chroma, word_wrap, project_embeddings
import chromadb.utils.embedding_functions as embedding_functions
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import numpy as np
import warnings

# Ignore FutureWarning type warnings
warnings.filterwarnings("ignore", category=FutureWarning)
```

```python
# Using a proxy may cause network problems. Replace the port number 1080 below with your own vpn port number.
import os
# os.environ['HTTPS_PROXY']='http://127.0.0.1:1080'
# os.environ["HTTP_PROXY"]='http://127.0.0.1:1080'
import openai
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API Key from an environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
```

```python
# chromadb supports many embedding functions. Here are some common ones:
# Reference: https://docs.trychroma.com/embeddings
# Method 1: the default embedding function, needs a model download and local compute. Good for English text, average for Chinese text
# embedding_function = SentenceTransformerEmbeddingFunction()

# Method 2: the OpenAI embedding function, calls the OpenAI interface directly, no model download (recommended)
embedding_function = embedding_functions.OpenAIEmbeddingFunction(
        api_key=API_KEY,
        api_base=BASE_URL,
        model_name="BAAI/bge-m3",
        dimensions=1024
    )

# Method 3: the HuggingFace embedding function, needs a model download and local compute, high network demands
# embedding_function = embedding_functions.HuggingFaceEmbeddingFunction(
#     api_key="hf_",  # fill in your huggingface Access Token
#     model_name="jinaai/jina-embeddings-v2-base-zh"  # specify the model
# )
## Chinese alternative models
# jinaai/jina-embeddings-v2-base-zh
# GanymedeNil/text2vec-large-chinese
# BAAI/bge-large-zh-v1.5
# BAAI/bge-small-zh-v1.5
```

```python
chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', 
                                collection_name='beijing_annual_report_2024', 
                                embedding_function=embedding_function,langcode='zh')
chroma_collection.count()
```

### 2.2 Re-ranking the long tail

```python
# Before, we usually set 5 results. Now we ask for 10 results, which adds some possibly useful long-tail results
query = "地区生产总值是多少？"  # "What is the regional GDP?"
results = chroma_collection.query(query_texts=query, n_results=10, include=['documents', 'embeddings'])

retrieved_documents = results['documents'][0]

for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

```python
# The BERT cross-encoder takes the query and the document at the same time, passes them through a classifier, and gets a score.
# Use this score as the relevance or ranking score of the retrieval result
from sentence_transformers import CrossEncoder
cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
```

```python
pairs = [[query, doc] for doc in retrieved_documents]
scores = cross_encoder.predict(pairs)

print("分数和相应的文本:")  # "Scores and the corresponding text:"

# Print the score and the content of each document
for score, (query, document) in zip(scores, pairs):
    print(f"分数: {score}")  # "Score:"
    print("文本:")  # "Text:"
    print(word_wrap(document))
    print('')  # add a blank line between documents to separate them
```

```python
print("新排名:")  # "New ranking:"
for o in np.argsort(scores)[::-1]:
    print(o+1)
print("分数和相应的文本:")  # "Scores and the corresponding text:"
sorted_indices = np.argsort(scores)[::-1]

for rank, index in enumerate(sorted_indices, start=1):
    # Print the rank and the corresponding score
    print(f"排名 {rank}, 分数: {scores[index]}")  # "Rank {rank}, score:"
    # Print the corresponding document content. Here we assume pairs[index][1] is the document content
    print("文本:")  # "Text:"
    print(pairs[index][1])
    print('')  # add a blank line between documents to separate them
```

### 2.3 Re-ranking combined with query expansion

```python
# Next, pass the top 5 results from earlier to the LLM
original_query = "推动北京财政收入增长因素是什么"  # "What factors drive the growth of Beijing's fiscal revenue"
generated_queries = [
    "什么推动了北京市的财政收入增长？",
    "什么对北京市的财政收入增长作出贡献？",
    "北京市财政收入增长依赖于什么？",
    "什么有助于北京市的财政收入增长？",
    "北京市财政收入增长受到哪些方面的影响？",
]
```

```python
queries = [original_query] + generated_queries

results = chroma_collection.query(query_texts=queries, n_results=10, include=['documents', 'embeddings'])
retrieved_documents = results['documents']
```

```python
# Remove duplicate data from the retrieved documents
unique_documents = set()
for documents in retrieved_documents:
    for document in documents:
        unique_documents.add(document)

unique_documents = list(unique_documents)
```

```python
# Create pairs again. This can strengthen the relevance between the retrieval results of the augmented queries and the original query.
# Select the best 5 results from them and pass them to the LLM
pairs = []
for doc in unique_documents:
    pairs.append([original_query, doc])
```

```python
scores = cross_encoder.predict(pairs)
```

```python
print("分数和对应的文本:")  # "Scores and the corresponding text:"

# Print the score and the content of each document
for score, (query, document) in zip(scores, pairs):
    print(f"分数: {score}")  # "Score:"
    print("文本:")  # "Text:"
    print(word_wrap(document))
    print('')  # add a blank line between documents to separate them
```

```python
# Print the new ranking and the corresponding results
print("新排名:")  # "New ranking:"
for o in np.argsort(scores)[::-1]:
    print(o+1)
print("\n")
sorted_indices = np.argsort(scores)[::-1]
for rank, index in enumerate(sorted_indices, start=1):
    # Print the rank and the corresponding score
    print(f"排名 {rank}, 分数: {scores[index]}")  # "Rank {rank}, score:"
    # Print the corresponding document content. Here we assume pairs[index][1] is the document content
    print("文本:")  # "Text:"
    print(pairs[index][1])
    print('')  # add a blank line between documents to separate them
```
