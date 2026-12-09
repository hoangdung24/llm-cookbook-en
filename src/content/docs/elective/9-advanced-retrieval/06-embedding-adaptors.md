---
title: "Chapter 6: Embedding Adaptors"
description: "Train an embedding adaptor that transforms query embeddings so retrieval results match the query better."
---

# Chapter 6: Embedding Adaptors

## Contents
- [ 6.1 - Embedding Adaptors principles and preparation](#61-embedding-adaptors-principles-and-preparation)
- [ 6.2 - Creating a dataset](#62-creating-a-dataset)
- [ 6.3 - Setting up the model](#6-3-setting-up-the-model)
- [ 6.4 - Summary](#64-summary)

In this chapter, we learn to use Embedding Adaptors to improve query results.

## 6.1  Embedding Adaptors principles and preparation

![Embedding Adapter.png](/images/elective-9/Embedding%20Adapter.png)

Let us understand how Embedding Adaptors work from the figure:

In a system, a user submits a query through an application (App), for example "Revenue Growth". The query goes to a large language model (LLM). In the retrieval part, the embedding model generates an embedding vector from the query, and the embedding adaptor further processes or transforms that embedding. Finally, the system retrieves relevant documents based on the embedding vector, for example "Annual Income...", and at the end the LLM uses this information to generate an answer.

An Embedding Adaptor changes the embedding of a query with the direct goal of producing better retrieval results.

We insert an extra stage into the retrieval system, called the embedding adaptor. This happens after the embedding model, but before we get the most relevant results.

First, load the helper functions we need. To train the model effectively, this time we need `torch`.

```python
from helper_utils import load_chroma, word_wrap, project_embeddings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import numpy as np
import umap
from tqdm import tqdm
import torch
import warnings

# Ignore FutureWarning type warnings
warnings.filterwarnings("ignore", category=FutureWarning)
```

Generate our embedding function and load everything into the `chroma_collection` collection.

```python
embedding_function = SentenceTransformerEmbeddingFunction()

chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', 
                                collection_name='beijing_annual_report_2024', 
                                embedding_function=embedding_function,
                                langcode='zh')  # note: for Chinese documents change langcode to 'zh'
chroma_collection.count()
```

Project our embedding data.

```python
embeddings = chroma_collection.get(include=['embeddings'])['embeddings']
umap_transform = umap.UMAP(random_state=0, transform_seed=0, n_jobs=1).fit(embeddings)
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)
```

As before, configure `OPENAI_API_KEY`.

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

openai_client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)
```

## 6.2 Creating a dataset

Same as before (with different system instructions).

```python
def generate_queries(model="Qwen/Qwen3-8B"):

    extra_body = {}
    if "Qwen3" in model:
        extra_body={
            "enable_thinking": False
        }
    
    messages = [
        {
            "role": "system",
            # System role message. It tells the model to play a helpful, professional government annual report research assistant.
            # The content provides a clear task description. It asks the model to propose 10 to 15 short questions,
            # which are very important when analyzing an annual report.
            # The instruction also asks the model not to output compound questions, that is, questions with several sentences or conjunctions.
            # It also asks for one question per line, separated by a newline character.
            "content": "You are a helpful and expert financial research assistant. You help users analyze government work reports to better understand the government. "
            "Suggest 10 to 15 short questions that are important to ask when analyzing an annual report. "
            "Do not output any compound questions (questions with multiple sentences or conjunctions)."
            "Output each question on a separate line divided by a newline."
            "Use Chinese"
        },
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

Use the LLM to generate our 15 questions.

```python
generated_queries = generate_queries()
for query in generated_queries:
    print(query)
```

Specify that we want the top 10 results for each query, and that the results include the relevant documents and the embedding vectors.

```python
results = chroma_collection.query(query_texts=generated_queries, n_results=10, include=['documents', 'embeddings'])
retrieved_documents = results['documents']
```

After this code runs, `retrieved_documents` holds the list of retrieved documents for each query question.

Prompt the model system (whether the given statement is relevant to the given query).

```python
def evaluate_results(query, statement, model="Qwen/Qwen3-8B"):

    extra_body = {}
    if "Qwen3" in model:
        extra_body={
            "enable_thinking": False
        }
    
    messages = [
    {
        "role": "system",
        # Tell the model to play a helpful financial research assistant role,
        # and ask the model to evaluate the relevance between the given query and the statement, and output only "yes" or "no".
        "content": "You are a helpful expert financial research assistant. You help users analyze financial statements to better understand companies. "
        "For the given query, evaluate whether the following satement is relevant."
        "Output only 'yes' or 'no'."
    },
    {
        "role": "user",
        "content": f"Query: {query}, Statement: {statement}"
    }
    ]
    # Send the request with the OpenAI chat API. Pass the model name, the message list, and the max token count.
    # The max token count is 1, because the expected output is only "yes" or "no".
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=1,
        extra_body=extra_body
    )
    # Extract the content from the response, that is, the model output.
    content = response.choices[0].message.content
    # If the content is "yes", return 1, which means the statement is relevant to the query.
    # Otherwise return -1, which means the statement is not relevant to the query.
    if content == "yes":
        return 1
    return -1
```

Extract the embedding vectors from the retrieval results, then compute embedding vectors for the generated queries.

```python
retrieved_embeddings = results['embeddings']
query_embeddings = embedding_function(generated_queries)
```

The three empty lists `adapter_query_embeddings`, `adapter_doc_embeddings`, and `adapter_labels` will store the adaptor query embeddings, the document embeddings, and the corresponding labels.

```python
adapter_query_embeddings = []
adapter_doc_embeddings = []
adapter_labels = []
```

Loop over the generated queries and the documents retrieved for each query. Compute the query and document embedding vectors, and evaluate the relevance of each query and document pair with the `evaluate_results` function. For each query and document combination, add the query embedding vector, the document embedding vector, and the evaluation result (as a label) to the `adapter_query_embeddings`, `adapter_doc_embeddings`, and `adapter_labels` lists.

A free OpenAI API has call limits and so on, so here we use `time.sleep()` to slow the request speed and avoid rate limiting from the API service.

You can also use an API service other than the OpenAI API here.

```python
import time
from tqdm import tqdm

for q, query in enumerate(tqdm(generated_queries)):
    for d, document in enumerate(retrieved_documents[q]):
        adapter_query_embeddings.append(query_embeddings[q])
        adapter_doc_embeddings.append(retrieved_embeddings[q][d])
        adapter_labels.append(evaluate_results(query, document))

        time.sleep(1)
```

Check the length of the new dataset.

```python
len(adapter_labels)
```

We get 150. This is 15 queries times 10 results, and every one is labeled for relevance.

Use our `torch` to train our embedding adaptor.

Turn our dataset into a `torch tensor` type dataset, and load it all into `torch`.

We use these `Tensor` type data to train a classification model. The model predicts whether a given query and document pair is relevant (that is, label $1$ means relevant, $-1$ means not relevant).

```python
adapter_query_embeddings = torch.Tensor(np.array(adapter_query_embeddings))
adapter_doc_embeddings = torch.Tensor(np.array(adapter_doc_embeddings))
adapter_labels = torch.Tensor(np.expand_dims(np.array(adapter_labels),1))
```

We created a dataset. The dataset wraps the tensors for the query embedding vectors, the document embedding vectors, and the labels.

```python
dataset = torch.utils.data.TensorDataset(adapter_query_embeddings, adapter_doc_embeddings, adapter_labels)
```

## 6.3 Setting up the model

Set up our embedding adaptor model.

Use the adaptor matrix to update the query embedding vector, and compute the cosine similarity between the updated query embedding vector and the document embedding vector.

```python
def model(query_embedding, document_embedding, adaptor_matrix):
    updated_query_embedding = torch.matmul(adaptor_matrix, query_embedding)
    return torch.cosine_similarity(updated_query_embedding, document_embedding, dim=0)
```

Use mean squared error loss to measure the difference between the model output and the true label.

```python
def mse_loss(query_embedding, document_embedding, adaptor_matrix, label):
    return torch.nn.MSELoss()(model(query_embedding, document_embedding, adaptor_matrix), label)
```

Initialize an adaptor matrix. This matrix will update the query embedding vector, or run other transformation tasks in the model.

```python
mat_size = len(adapter_query_embeddings[0])
adapter_matrix = torch.randn(mat_size, mat_size, requires_grad=True)
```

Build the training loop. Optimize the adaptor matrix by minimizing the loss function.

```python
min_loss = float('inf')
best_matrix = None

for epoch in tqdm(range(100)):
    for query_embedding, document_embedding, label in dataset:
        loss = mse_loss(query_embedding, document_embedding, adapter_matrix, label)

        if loss < min_loss:
            min_loss = loss
            best_matrix = adapter_matrix.clone().detach().numpy()

        loss.backward()
        with torch.no_grad():
            adapter_matrix -= 0.01 * adapter_matrix.grad
            adapter_matrix.grad.zero_()
```

Print the best loss value.

```python
print(f"Best loss: {min_loss.detach().numpy()}")
```

If the model uses Qwen3, the best loss value is about 0.50. If it uses GPT, the best loss value is about 0.30.

Next, let us look at how the adaptor matrix affects our query vectors.

Use the `NumPy` matrix multiplication function to compute the matrix multiplication between `best_matrix` (a `NumPy` array) and `test_vector` (a `PyTorch` tensor), and convert the result into a `NumPy` array.

```python
test_vector = torch.ones((mat_size,1))
scaled_vector = np.matmul(best_matrix, test_vector).numpy()
```

Draw a bar chart of the array saved in `scaled_vector` in the previous step.

```python
import matplotlib.pyplot as plt
plt.bar(range(len(scaled_vector)), scaled_vector.flatten())
plt.show()
```

Here you can see our test vector, where every dimension is only 1, is stretched and squeezed. Some dimensions are stretched a lot, and others are nearly zero.

So this means our embedding adaptor has basically determined the relevance of these dimensions.

Use the `embedding_function` function to compute embedding vectors for the generated queries.

Use the best adaptor matrix we got earlier (`best_matrix`) to adjust the query embedding vectors, which produces `adapted_query_embeddings`.

Use `umap` with the `project_embeddings` function to project the original query embedding vectors and the adjusted query embedding vectors.

```python
query_embeddings = embedding_function(generated_queries)
adapted_query_embeddings = np.matmul(best_matrix, np.array(query_embeddings).T).T

projected_query_embeddings = project_embeddings(query_embeddings, umap_transform)
projected_adapted_query_embeddings = project_embeddings(adapted_query_embeddings, umap_transform)
```

Draw a distribution plot of the original query embedding vectors, the adjusted query embedding vectors, and the dataset embedding vectors.

```python
import matplotlib.pyplot as plt

plt.figure()
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # set the global font to Microsoft YaHei, to display Chinese
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray')
plt.scatter(projected_query_embeddings[:, 0], projected_query_embeddings[:, 1], s=150, marker='X', color='r', label="original")
plt.scatter(projected_adapted_query_embeddings[:, 0], projected_adapted_query_embeddings[:, 1], s=150, marker='X', color='green', label="adapted")

plt.gca().set_aspect('equal', 'datalim')
plt.title("Adapted Queries")
plt.axis('off')
plt.legend();
```

The red `X` markers show the distribution of the original query embedding vectors, and the green `X` markers show the distribution of the adjusted query embedding vectors.

You can get a direct sense of the adaptor matrix adjustment effect. Our original queries are very spread out, but our adjusted queries are closer to certain specific document embedding vectors.

## 6.4 Summary

In this experiment we used Embedding Adaptors to process custom query embedding vectors, which achieves the effect of query result augmentation.
