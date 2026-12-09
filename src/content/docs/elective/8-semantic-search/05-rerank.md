---
title: "Chapter 5: Rerank"
description: "Use a rerank model to improve keyword and dense retrieval, and learn how to evaluate search systems."
---

 - [1. Set up the environment](#one)
 - [2. Dense retrieval](#two)
     - [2.1 The limits of dense retrieval](#two-one)
     - [2.2 How the rerank model is trained](#two-two)
 - [3. Use rerank to improve keyword search](#three)
 - [4. Use rerank to improve dense retrieval](#four)
     - [4.1 Understand rerank further](#four-one)
     - [4.2 Evaluate the search system](#four-two)

The main task of keyword retrieval and dense retrieval is to find relevant results. The scores they return are only relevant results found by some measure. They do not fully reflect the true relevance between a result and a query.

Rerank is a way to improve the results of keyword retrieval and dense retrieval. It is an important part of semantic retrieval, in addition to dense retrieval. Rerank lets a large language model rank the search results by their relevance to the query, from high to low. This method can use semantic information to judge the relevance between a document and a query more accurately, and it improves the quality of the search results.

## 1. Set up the environment

Let us first prepare some Python libraries and APIs that we need:

```python
!pip install cohere 
!pip install weaviate-client
```

```python
import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # 读取本地 .env 文件
```

```python
import cohere
co = cohere.Client(os.environ['COHERE_API_KEY'])
```

Create a client that connects to the database that stores all the Wikipedia entries.

```python
import weaviate

# 连接到包含 10M 维基百科的用于网络演示的向量数据库
# 使用一个公共的拥有只读权限的API键
auth_config = weaviate.auth.AuthApiKey(
    api_key=os.environ['WEAVIATE_API_KEY']) # "76320a90-53d8-42bc-b41d-678647c6672e"
```

```python
client = weaviate.Client(
    url=os.environ['WEAVIATE_API_URL'],
    auth_client_secret=auth_config,
    additional_headers={
        "X-Cohere-Api-Key": os.environ['COHERE_API_KEY'],
    }
)
```

## 2. Dense retrieval

### 2.1 The limits of dense retrieval

First we call the `dense_retrieval` function from the previous lesson and look at the dense retrieval results.

```python
from utils import dense_retrieval
```

```python
from utils import print_result
```

```python
query_1 = "What is the capital of Canada?"
```

```python
dense_retrieval_results = dense_retrieval(query_1, client)
```

```python
print_result(dense_retrieval_results)
```

Note: After testing, we found that the current database has few Chinese samples, so Chinese retrieval is simple. For this reason we simplified the query (for example, we kept only the keywords, like the subject).

```python
query_1 = "加拿大首都"
```

```python
dense_retrieval_results = dense_retrieval(query_1, client, 'zh')
```

```python
print_result(dense_retrieval_results)
```

Let us look at the retrieval results:

The second result is correct. It is Ottawa. Some other results are no longer correct answers. Toronto is not the capital of Canada. Then we have Quebec City, which is a wrong answer. Why does this happen?

Let us use a small example to help understand this idea. It is a little different from the current search results, but it helps us understand the situation.

Suppose the query question is "What is the capital of Canada?", and the possible answers are these five:

- The capital of Canada is Ottawa: this is correct.

- Toronto is in Canada: this is also correct, but it is not related to the question.

- The capital of France is Paris: this is also correct, but it is not the answer to the question.

- The capital of Canada is Sydney: this is incorrect.

- The capital of Ontario is Toronto: this is correct, but it also fails to answer the question.

![Dense Retrieval is also not perfect](/images/elective-8/5-1.webp)

What happens during dense retrieval?

Suppose the distribution of the five sentences in the embedding space is as the figure shows. Dense retrieval generates an embedding for the query, then returns the content closest to it, that is, "The capital of Ontario is Toronto". Dense retrieval values **semantic similarity**, so it returns the content most similar to the question. But this may not be the correct answer. It may not even be a true statement. It is only a sentence close in meaning to the question. So dense retrieval can return something that is not the answer. How do we fix this? This is where rerank helps.

![rerank](/images/elective-8/5-2.webp)

Suppose the query is "What is the capital of Canada". At this time we have 10 possible answers, and some are related to the question while others are not. So when we use dense retrieval, it gives us the five answers most similar to the query, that is, the five pieces of content most similar to the query. Suppose the returned content is the green sentences. Now we have five sentences very close to the query, but we do not know which one is the correct answer. This is where Rerank helps.

The rerank model gives each query-result pair a relevance score. It tells you how relevant the answer is to the query. The highest relevance of these 5 sentences is 0.9, and it matches "The capital of Canada is Ottawa", which is the correct answer. That is what rerank does.

### 2.2 How the rerank model is trained

![rerank_training](/images/elective-8/5-3.webp)

Training a rerank model needs a large number of high-quality samples. These samples include responses or documents that are highly relevant to the query. The training goal is to make the model give a high relevance score. At the same time, we also provide some wrong query responses as samples. These responses may not fully match the query. They may be close but not correct, or they may be a document that does not match the query. We train the model to give a high score to a good query response and a low score to a poor query response. In this way we get a rerank model that assigns relevance. When the query and the response are highly relevant, the model gives a high score.

## 3. Use rerank to improve keyword search

We will import the keyword search function we used in the first lesson. Again we ask it, "What is the capital of Canada".

```python
from utils import keyword_search
```

```python
query_1 = "What is the capital of Canada?"
results = keyword_search(query_1,
                         client,
                         properties=["text", "title", "url", "views", "lang", "_additional {distance}"],
                         num_results=3
                        )

for i, result in enumerate(results):
    print(f"i:{i}")
    print(result.get('title'))
    print(result.get('text'))
```

```python
query_2_zh = "加拿大 首都"
results_zh = keyword_search(query_2_zh,
                         client,
                         results_lang='zh',
                         properties=["text", "title", "url", "views", "lang", "_additional {distance}"],
                         num_results=3
                        )

for i, result in enumerate(results_zh):
    print(f"i:{i}")
    print(result.get('title'))
    print(result.get('text'))
```

- The first three English answers are not good. They are about the monarchy of Canada, the early modern period, and the flag of Canada.
- The first three Chinese answers are even less relevant. They consider only the capital, and they have no information about Canada.

Why do they come out this way? Because keyword search only looks for documents that share many words with the query. It cannot really judge whether these documents answer the question. All these articles share many words with the query, but they are not the answer.

Let us expand the retrieval size and ask it to return 500 results. For easier observation, we do not print the text here, only the titles.

```python
query_1 = "What is the capital of Canada?"
results = keyword_search(query_1,
                         client,
                         properties=["text", "title", "url", "views", "lang", "_additional {distance}"],
                         num_results=500
                        )

for i, result in enumerate(results[:10]): # 您可以自行调整输出的标题数量
    print(f"i:{i}")
    print(result.get('title'))
    #print(result.get('text'))
```

```python
query_1_zh = "加拿大 首都"
results_zh = keyword_search(query_1_zh,
                         client,
                         results_lang='zh',
                         properties=["text", "title", "url", "views", "lang", "_additional {distance}"],
                         num_results=500
                        )

for i, result in enumerate(results_zh[:10]): # 您可以自行调整输出的标题数量
    print(f"i:{i}")
    print(result.get('title'))
    #print(result.get('text'))
```

Here are the top 500 results by score. How do we know whether these results contain the answer? This is where rerank helps. The function below reranks the responses and outputs the top 10 by score.

```python
import cohere
def rerank_responses(query, responses, num_responses=10, results_lang='en'):
    """
    根据给定的查询，使用指定的模型对响应列表进行重排序。

    Args:
        query (str): 查询。
        responses (list): 响应的列表。
        num_responses (int, optional): 返回的响应数量，默认为10。
        results_lang (str, optional): 指定的语言模型版本，默认为英文（官方只提供英文和多语言两个版本）。

    Returns:
        list: 重排序后的响应列表。
    """
    
    model_name = 'rerank-english-v2.0' if results_lang=='en' else 'rerank-multilingual-v2.0'
    
    reranked_responses = co.rerank(
        model=model_name,
        query=query,
        documents=responses,
        top_n=num_responses,
    )
    return reranked_responses
```

Now let us rerank on the answer text.

```python
texts = [result.get('text') for result in results] # 只提取结果中的文本
reranked_text = rerank_responses(query_1, texts)
```

```python
for i, rerank_result in enumerate(reranked_text):
    print(f"i:{i}")
    print(f"{rerank_result}")
    print()
```

```python
texts_zh = [result.get('text') for result in results_zh]
reranked_text_zh = rerank_responses_zh(query_1_zh, texts_zh)
```

```python
for i, rerank_result in enumerate(reranked_text_zh):
    print(f"i:{i}")
    print(f"{rerank_result}")
    print()
```

After we enter the query and the results, let us print the top 10 reranked results.

Note that the correct answer appears. It identifies Ottawa as the capital of Canada, and the relevance score is very high, close to 1, at 0.98. It is worth noting that the second article is also quite good. It is about different capitals in the history of Canada, and its relevance score is 0.97. The third is also excellent. Rerank picks the 10 most relevant answers out of the 10 keyword search answers.

## 4. Use rerank to improve dense retrieval

### 4.1 Understand rerank further

I will use the dense retrieval function again to try a slightly harder problem. We ask: "Who is the tallest person in history?" For keyword search, this is a hard question, because keyword search focuses on articles that contain "history" or "person", and it cannot capture the true meaning of the question. We hope dense retrieval does better. So we will call the dense retrieval function to get more accurate results.

```python
from utils import dense_retrieval
```

```python
query_2 = "Who is the tallest person in history?"
```

```python
results = dense_retrieval(query_2, client)
```

```python
for i, result in enumerate(results):
    print(f"i:{i}")
    print(result.get('title'))
    print(result.get('text'))
    print()
```

```python
query_2_zh = "历史上最高的人?"
```

```python
for i, result in enumerate(results_zh):
    print(f"i:{i}")
    print(result.get('title'))
    print(result.get('text'))
    print()
```

We find that we already got the correct answer here: the tallest person in history is Robert Wadlow. It also found other documents.

Still, we can use rerank to help us.

What happens when we apply rerank to these results? Let us call the rerank function again. It gives the relevance to the query text and reranks the results.

```python
texts = [result.get('text') for result in results]
reranked_text = rerank_responses(query_2, texts)
```

```python
for i, rerank_result in enumerate(reranked_text):
    print(f"i:{i}")
    print(f"{rerank_result}")
    print()
```

```python
results_zh = dense_retrieval(query_2_zh, client, results_lang="zh")
```

```python
texts_zh = [result.get('text') for result in results_zh]
reranked_text_zh = rerank_responses_zh(query_2_zh, texts_zh)
```

```python
for i, rerank_result in enumerate(reranked_text_zh):
    print(f"i:{i}")
    print(f"{rerank_result}")
    print()
```

We find that the result of rerank is indeed the one most relevant to Robert Wadlow, at 0.97. For the other articles, it gives low relevance.
- PS: Chinese support is really not good.

Rerank helps us decide which of the answers that appear in dense retrieval is the correct answer. Now we encourage you to pause here and try your own example. Use your own query, find the search results, and then use rerank to find the correct answer.

### 4.2 Evaluate the search system

![Search system evaluation results](/images/elective-8/5-4.webp)

Now that we have all these search systems, you may wonder how to evaluate them. There are several [evaluation methods](https://zhuanlan.zhihu.com/p/351986117), such as:

- Mean average precision (MAP)
- Mean reciprocal rank (MRR)
- Normalized discounted cumulative gain (NDCG)

So, how do you create a test set to evaluate these models? A good test set must contain queries and the correct responses. Then you can compare these correct responses with the responses the model gives, just as you evaluate the accuracy, precision, or recall of a classification model. If you want to learn more about evaluating search systems, we will provide some article links in the resources for you.

Now you have learned to use search and rerank to retrieve the documents that contain the answer to a specific question. In the next lesson, you will learn something more interesting. You will learn how to combine a search system with a generative model, so that it outputs the answer to a query in a human way.
