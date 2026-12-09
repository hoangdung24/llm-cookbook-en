---
title: "Chapter 3: Pitfalls of retrieval"
description: "Why simple vector retrieval sometimes fails, shown with UMAP visualizations of distractors and irrelevant results."
---

# Chapter 3: Pitfalls of retrieval

## Contents
- [ 3.1 - Visualization techniques](#31)
- [ 3.2 - Similarity and distractors](#32)
- [ 3.3 - Summary](#33)

With simple vector retrieval over documents, we may hit some problems or pitfalls:

- **Distractors**: simple vector retrieval may return text on a similar topic to the query, but the text does not contain the answer. These results then interfere with the LLM reply.
- **Irrelevant results**: if you retrieve documents with a query that has no relation to the document topic, the embedding model still returns results. The LLM may then be misled by these results, and the reply does not match the question at all.

In these cases, simple vector retrieval fails and cannot provide accurate, useful results.

Next, we use visualization methods to better observe and explain why simple vector retrieval sometimes fails.

## 3.1 Visualization techniques

First, import the libraries and data we need:

```python
import os
import chromadb.utils.embedding_functions as embedding_functions
from helper_utils import load_chroma, word_wrap
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

## If you get an error: SSLError:(MaxRetryEror("SOCKSHTTPSomectionpool(host='huggingface.co', port-443), connect a proxy and add the following code:
# os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890' # change 7890 to your own proxy port
# os.environ["HTTP_PROXY"]  = 'http://127.0.0.1:7890'

# Read the OpenAI api key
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

# Method 2: the OpenAI embedding function, calls the OpenAI interface directly, no model download, recommended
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
# Initialize chroma, English documents
# chroma_collection = load_chroma(filename='./data/microsoft_annual_report_2022.pdf', \
#                                 collection_name='microsoft_annual_report_2022', \
#                                 embedding_function=embedding_function,
#                                 langcode='en')

# Initialize chroma, Chinese documents
chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', 
                                collection_name='beijing_annual_report_2024',
                                embedding_function=embedding_function,
                                langcode='zh')  # note: for Chinese documents change langcode to 'zh'
chroma_collection.count()
```

Next we use UMAP to visualize the embedding matrix. This helps us observe the relations between the elements of the embedding matrix.

UMAP (Uniform Manifold Approximation and Projection) is an algorithm for dimensionality reduction and data visualization. It is similar to dimensionality reduction methods such as PCA and t-SNE (t-distributed Stochastic Neighbor Embedding). It improves on t-SNE in some ways, so it is more efficient in some cases and can keep the global structure of the data.

Install method: `pip install umap-learn`. Note that you install `umap-learn`, not `umap`.

```python
import umap
import numpy as np
from tqdm import tqdm
import warnings

# Ignore FutureWarning type warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Get the embeddings of the whole dataset
embeddings = chroma_collection.get(include=['embeddings'])['embeddings']
# Define the UMAP model
umap_transform = umap.UMAP(random_state=0, transform_seed=0,  n_jobs=1).fit(embeddings)
```

```python
def project_embeddings(embeddings, umap_transform):
    """
    Use UMAP to project high-dimensional embedding vectors into a two-dimensional vector space.
    
    Args:
        embeddings (list): high-dimensional embedding vectors.
        umap_transform (umap.UMAP): the UMAP model.

    Returns:
        umap_embeddings (np.ndarray): a two-dimensional embedding vector matrix.
    """
    
    umap_embeddings = np.empty((len(embeddings),2))
    # To keep the result reproducible, transform one item at a time with umap
    for i, embedding in enumerate(tqdm(embeddings)): 
        umap_embeddings[i] = umap_transform.transform([embedding])

    return umap_embeddings
```

```python
len(embeddings), len(embeddings[0])
```

You can see the `embeddings` matrix has a dimension as high as 1536. This is a typical high-dimensional space, very complex and hard to observe.

So we use the `UMAP` method to project it onto a two-dimensional plane for easier visualization.

```python
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)
print(f'Before UMAP: {np.array(embeddings).shape}')
print(f'After UMAP: {projected_dataset_embeddings.shape}')
```

After projection onto the two-dimensional plane, we can observe the relations between different points with a scatter plot.

```python
# Draw the scatter plot
import matplotlib.pyplot as plt

plt.figure()
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=5)
plt.gca().set_aspect('equal', 'datalim')
plt.title('Projected Embeddings')
plt.axis('off')
```

In general, the closer two points are, the higher their semantic similarity. The farther apart, the lower.

## 3.2 Similarity and distractors

In this section we explore cases where simple vector retrieval fails, with a few simple examples.

First, let us ask what the regional GDP (Gross Domestic Product) of Beijing is.

```python
query = "地区生产总值是多少？"  # "What is the regional GDP?"

# Enter the query, return the n_results most relevant results. results is a dict with the documents and the embedding matrix (for later visualization)
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# Retrieval results
retrieved_documents = results['documents'][0]

# View the retrieval results
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

You can see one retrieval result is the answer we want, but the other results are not.

Next we use UMAP to project the query, the retrieval results, and the original data onto the two-dimensional plane, and draw a scatter plot.

```python
query_embedding = embedding_function([query])[0]  # the embedding of the query
retrieved_embeddings = results['embeddings'][0]   # the embeddings of the retrieved items

# UMAP dimensionality reduction (project onto the two-dimensional plane)
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)
```

```python
def plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings):
    """
    Draw a scatter plot of the projected dataset, the query, and the retrieval results.
    
    Args:
        query (str): the query text.
        projected_dataset_embeddings (np.ndarray): the two-dimensional embeddings of the whole dataset.
        projected_query_embedding (np.ndarray): the two-dimensional embedding of the query.
        projected_retrieved_embeddings (np.ndarray): the two-dimensional embeddings of the retrieved items.
    
    Returns:
        None

    """
    plt.figure()
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # set the global font to Microsoft YaHei, to display Chinese
    plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray') # scatter plot of the whole dataset
    plt.scatter(projected_query_embedding[:, 0], projected_query_embedding[:, 1], s=150, marker='X', color='r') # scatter plot of the query
    plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=80, facecolors='none', edgecolors='g') # scatter plot of the retrieved items

    plt.gca().set_aspect('equal', 'datalim')
    plt.title(f'{query}')
    plt.axis('off')
    plt.show()

plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

In the figure above, the red "x" is our query, and the points inside the green circles are the retrieval results.

Note: here we compressed the high-dimensional space into a two-dimensional space. This visualization is not always perfect.

You can see some retrieval results cluster around the query, but some points are farther away.

These far points are the problem. They do not hit the point.

This happens because **our question is very general and gives little background. The embedding model has trouble understanding our intent and has trouble completing the specific task we have in mind**.

Let us try a different question: what is the general public budget revenue?

```python
query   = "一般公共预算收入是多少？"  # "What is the general public budget revenue?"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# Retrieval results
retrieved_documents = results['documents'][0]

# View the retrieval results
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

You can see the first 2 results are fairly relevant to the question, and the relevance of the next 3 results weakens gradually.

Next, do the visualization.

```python
query_embedding = embedding_function([query])[0]  # the embedding of the query
retrieved_embeddings = results['embeddings'][0]   # the embeddings of the retrieved items

# UMAP dimensionality reduction (project onto the two-dimensional plane)
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# Draw the scatter plot
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

You can see some retrieval results are very close to our query, but some results are very far away.

Let us try another question.

```python
query   = "城镇新增就业人数多少？"  # "How many new urban jobs were created?"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# Retrieval results
retrieved_documents = results['documents'][0]

# View the retrieval results
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

From the retrieval results, the first result gives the specific number of new urban jobs. But the later results hold many **distractors**.

A distractor is text on a topic similar to the query that does not contain the answer. **If you pass this information to a large language model for a RAG task, the model is often distracted by it, which leads to a weaker output**.

Bad model behavior from distractors is hard for both users and developers to diagnose and debug.

So it is very important to make the retrieval system more robust, and return relevant results without distractors.

Next we visualize the results.

```python
query_embedding = embedding_function([query])[0]  # the embedding of the query
retrieved_embeddings = results['embeddings'][0]   # the embeddings of the retrieved items

# UMAP dimensionality reduction (project onto the two-dimensional plane)
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# Draw the scatter plot
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

Finally, let us try a topic unrelated to the document: what has Jordan been doing?

```python
query = "迈克尔·乔丹最近做了什么？"  # "What has Michael Jordan done recently?"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# Retrieval results
retrieved_documents = results['documents'][0]

# View the retrieval results
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

Clearly, Jordan has no relation to the Beijing government annual report, and the retrieval results do not mention him.

But if we use the retrieval results as part of a RAG task, the LLM answer is based entirely on these **irrelevant results**. This easily leads to an answer that does not match the question.

Let us look at the projection result again:

```python
query_embedding = embedding_function([query])[0]  # the embedding of the query
retrieved_embeddings = results['embeddings'][0]   # the embeddings of the retrieved items

# UMAP dimensionality reduction (project onto the two-dimensional plane)
projected_query_embedding = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# Draw the scatter plot
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

You can see the results about Michael Jordan are scattered everywhere, because the query has no relation to any data in our dataset.

This is geometric data, so imagine all the data as a point cloud in a high-dimensional space.

**A query that falls inside the point cloud may find nearest neighbors that sit densely and tightly together inside the point cloud. But a query that falls outside the point cloud may find nearest neighbors from many different parts of the point cloud, so they are more spread out.**

Jordan has no relation to our document topic, so this query falls outside the point cloud. That is why its results scatter around the point cloud.

You can also try a different query and visualize the retrieval results yourself. This helps you better understand how simple vector retrieval works and its weaknesses.

<a name='33'></a>
## 3.3 Summary

In this experiment, we learned:

- How to use `UMAP` to project high-dimensional embedding vectors onto a two-dimensional plane and visualize them.
- **Simple vector retrieval may return some irrelevant answers and cause interference.**

In the next experiment, we will show you a technique called query expansion that improves the quality of LLM queries.
