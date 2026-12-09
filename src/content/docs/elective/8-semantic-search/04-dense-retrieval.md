---
title: "Chapter 4: Dense retrieval"
description: "Use a vector database for semantic search, and build a semantic vector store from scratch."
---

# Chapter 4: Dense retrieval

 - [1. Environment setup](#one)
 - [2. A vector database for semantic retrieval](#two)
     - [2.1 Basic queries](#two-one)
     - [2.2 Medium queries](#two-two)
     - [2.3 More complex queries](#two-three)
 - [3. Build a semantic vector store from scratch](#three)
     - [3.1 Text preprocessing](#three-one)
     - [3.2 Chunking](#three-two)
     - [3.3 Generate embeddings](#three-three)
     - [3.4 Create the search index](#three-four)

## 1. Environment setup
Install the Python libraries you need, and prepare the API keys for the later content.

* Install Cohere to get embeddings.
* Use Annoy for approximate nearest neighbor search.
* The dotenv library checks environment variables.
* You must register to get 'COHERE_API_KEY' at https://dashboard.cohere.com/api-keys

```python
# !pip install cohere
# !pip install weaviate-client
# !pip install python-dotenv
# !pip install Annoy
```

```python
import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # 读取本地的 .env 文件
```

```python
import cohere
co = cohere.Client(os.environ['COHERE_API_KEY']) #获取 cohere 服务
```

```python
import weaviate
auth_config = weaviate.auth.AuthApiKey(
    api_key=os.environ['WEAVIATE_API_KEY'])
```

```python
client = weaviate.Client(
    url=os.environ['WEAVIATE_API_URL'],
    auth_client_secret=auth_config,
    additional_headers={
        "X-Cohere-Api-Key": os.environ['COHERE_API_KEY'],
    }
)
print(client.is_ready()) #检查服务是否已经连接
```

## 2. A vector database for semantic retrieval
![4-1.png](/images/elective-8/4-1.png)

As the figure shows, we query: "What is the capital of Canada?" (in Chinese: "加拿大的首都是什么？"). Suppose we have five possible answers or sentences. We can plot them as we did in the embeddings section. In the figure, sentences with similar meaning are close to each other. So if we plot these five sentences, we see that the sentences about the capitals of Canada and France are close to each other, and the sentences about colors are grouped in the upper right.

If we use an embeddings model that is optimized for search to project the query into the same space, the query is closest to the answer it asks about. When we ask "What is the capital of Canada", it is closest to the sentence "The capital of Canada is Ottawa".

That is how we apply the similarity and distance properties we learned from embeddings to search.

```python
def dense_retrieval(query,
                    results_lang='en',
                    properties = ["text", "title", "url", "views", "lang", "_additional {distance}"],
                    num_results=5):
    """
    执行基于给定查询的稠密检索。

    参数：
    - query (str): 用作判断距离和相似性标准的查询。
    - results_lang (str): 过滤结果的语言（默认为英语，'en'）。
    - properties (list): 每个结果要检索的属性列表（默认包括"text"、"title"、"url"、"views"、"lang"和"_additional {distance}"）。
    - num_results (int): 要检索的结果数量。

    返回：
    - result (list): 基于稠密检索的检索到的文章列表。
    """
    nearText = {"concepts": [query]} #这里使用 query 作为评判距离和相似性的标准

    where_filter = {
    "path": ["lang"],
    "operator": "Equal",
    "valueString": results_lang
    }
    response = (
        client.query
        .get("Articles", properties)
        .with_near_text(nearText)
        .with_where(where_filter)
        .with_limit(num_results)
        .do()
    )

    result = response['data']['Get']['Articles']

    return result
```

```python
from utils import print_result #这个函数对结果进行排版，使展示出来的结果更易读
```

### 2.1 Basic queries

Here we explain part of the output: _additional:{'distance': -154.75615}. The distance in the result is the distance between the query and the result.

```python
query = "Who wrote Hamlet?"
dense_retrieval_results = dense_retrieval(query)
print_result(dense_retrieval_results)
```

```python
query = "谁写了哈姆雷特？"
dense_retrieval_results = dense_retrieval(query,results_lang='zh')
print_result(dense_retrieval_results)
```

### 2.2 Medium queries

Below we compare the methods from chapter one and from this chapter. From the run results, you can see the difference between the two methods. The results that dense_retrieval finds are more accurate.

```python
query = "What is the capital of Canada?"
dense_retrieval_results = dense_retrieval(query)
print_result(dense_retrieval_results)
```

```python
query = "山西在哪里？"
dense_retrieval_results = dense_retrieval(query,results_lang='zh')
print_result(dense_retrieval_results)
```

```python
from utils import keyword_search

query = "What is the capital of Canada?"
keyword_search_results = keyword_search(query, client)
print_result(keyword_search_results)
```

```python
from utils import keyword_search

query = "山西"
keyword_search_results = keyword_search(query, client,results_lang='zh')
print_result(keyword_search_results)
```

### 2.3 More complex queries

We ask some harder questions and look at the difference between the two retrieval algorithms.

```python
from utils import keyword_search

query = "Tallest person in history?"
keyword_search_results = keyword_search(query, client)
print_result(keyword_search_results)
```

```python
query = "Tallest person in history"
dense_retrieval_results = dense_retrieval(query)
print_result(dense_retrieval_results)
```

```python
from utils import keyword_search

query = "历史 最高 人"
keyword_search_results = keyword_search(query, client,results_lang='zh')
print_result(keyword_search_results)
```

```python
query = "历史上最高的人是谁？"
dense_retrieval_results = dense_retrieval(query, results_lang='zh')
print_result(dense_retrieval_results)
```

Next, we ask the same question in different languages, and we answer in English each time.

In theory, after embeddings map different languages, they should land in a nearby space, and the results should be similar.

Let us see if dense_retrieval can do this.

```python
query = "أطول رجل في التاريخ" #历史上最高的人是谁？
dense_retrieval_results = dense_retrieval(query)
print_result(dense_retrieval_results)
```

Ask in Japanese, answer in Chinese.

```python
query = "歴史上、最も背が高かった人物は誰ですか？"
dense_retrieval_results = dense_retrieval(query,  results_lang='zh')
print_result(dense_retrieval_results)
```

## 3. Build a semantic vector store from scratch

To build a semantic vector store, you must first preprocess the data. Then we map the processed text into embeddings, and we build an index for the embeddings with the Annoy library. In this way we build a complete semantic vector store.

### 3.1 Text preprocessing

```python
from annoy import AnnoyIndex
import numpy as np
import pandas as pd
import re
```

```python
text = """
Interstellar is a 2014 epic science fiction film co-written, directed, and produced by Christopher Nolan.
It stars Matthew McConaughey, Anne Hathaway, Jessica Chastain, Bill Irwin, Ellen Burstyn, Matt Damon, and Michael Caine.
Set in a dystopian future where humanity is struggling to survive, the film follows a group of astronauts who travel through a wormhole near Saturn in search of a new home for mankind.

Brothers Christopher and Jonathan Nolan wrote the screenplay, which had its origins in a script Jonathan developed in 2007.
Caltech theoretical physicist and 2017 Nobel laureate in Physics[4] Kip Thorne was an executive producer, acted as a scientific consultant, and wrote a tie-in book, The Science of Interstellar.
Cinematographer Hoyte van Hoytema shot it on 35 mm movie film in the Panavision anamorphic format and IMAX 70 mm.
Principal photography began in late 2013 and took place in Alberta, Iceland, and Los Angeles.
Interstellar uses extensive practical and miniature effects and the company Double Negative created additional digital effects.

Interstellar premiered on October 26, 2014, in Los Angeles.
In the United States, it was first released on film stock, expanding to venues using digital projectors.
The film had a worldwide gross over $677 million (and $773 million with subsequent re-releases), making it the tenth-highest grossing film of 2014.
It received acclaim for its performances, direction, screenplay, musical score, visual effects, ambition, themes, and emotional weight.
It has also received praise from many astronomers for its scientific accuracy and portrayal of theoretical astrophysics. Since its premiere, Interstellar gained a cult following,[5] and now is regarded by many sci-fi experts as one of the best science-fiction films of all time.
Interstellar was nominated for five awards at the 87th Academy Awards, winning Best Visual Effects, and received numerous other accolades"""
```

```python
text_zh = """

大革命时期(1919年—1927年).1919年爆发的五四运动成为新民主主义革命的开端,并直接促成1921年7月23日中国共产党第一次全国代表大会召开,宣告中国共产党的成立.此后,中国共产党不断发起工人暴动,反抗北洋政府统治.1924年国民党“一大”后,国民党与共产党实现第一次合作,促成1926年开始的北伐战争的胜利进行.1927年,国民党右派接连发动“四一二”反革命政变和“七一五”反革命政变,第一次国共合作破裂,国民大革命宣告失败.

土地革命战争时期(1927年—1937年).1927年8月1日,中国共产党领导南昌起义,开始武装反抗国民党的反动统治.1927年9月秋收起义后,确定了“农村包围城市,武装夺取政权”的革命道路,开辟了以井冈山为代表的无数农村革命根据地,并成功粉碎国民党的四次“围剿”.1933年—1934年,由于王明"左倾"错误路线影响,第五次反围剿失败.1934年10月开始中国工农红军被迫进行长征.1936年10月三大主力会师甘肃会宁,标志着长征的胜利结束.其间,日本侵占中国东北并不断向南推进.中共主张停止内战,一致抗日；而国民党采取“攘外必先安内”的不抵抗政策,导致国土沦丧.1936年西安事变和平解决后,国共第二次合作初步形成.

抗日战争时期(1931年—1945年).以1931年“九一八”事变为起点,中国人民进入了艰苦卓绝的14年抗战时期.以国共第二次合作为标志,抗日民族统一战线形成,全国人民团结一心,最终打败了日本侵略者,维护了国家的主权独立,极大地提高了国际地位.中国在此后成为联合国安理会五大常任理事国之一.

解放战争时期(1945年—1949年).1945年抗战胜利后,国共进行重庆谈判,签订关于和平建国问题的协定(即《双十协定》).1946年,蒋介石撕毁《双十协定》,发动内战.在中共的英明领导和人民群众的大力支持下,解放战争最终获得胜利.1949年10月1日,中华人民共和国中央人民政府成立,标志着新民主主义革命的基本结束和社会主义革命的开始.

"""
```

### 3.2 Chunking

**Why do we chunk?**
1. GPT models mostly have billions, or even tens of billions, of parameters. One forward pass needs a lot of compute power and memory. However, most hardware devices (such as a GPU) have memory limits. Document chunking lets the model work within these limits.
2. A GPT model has a fixed maximum sequence length, for example 1024 tokens. This means the model can process only this many tokens at one time. For a document longer than this, you must chunk it before the model can process it.
3. By training on many document chunks, the model learns better and generalizes to many different text styles and structures.
4. Chunking a document gives more samples for the training data. For example, you can chunk one long document into several parts, and use each part as a separate training sample.

**This section uses two ways to chunk:**
1. Chunk by sentence. The embeddings generated this way focus on sentence-level information, and they almost never exceed the model context length. But the generated vectors center on the specific meaning of the sentence, so they lose much context information. This also means that retrieval may miss the wider context found in the paragraph or the document.

2. Chunk by paragraph. When you generate the embedding of a complete paragraph or document, it considers the whole context, and it can also consider the relations between the sentences and phrases in the text. This can produce a fuller vector representation, and it captures the wider meaning and theme of the text. But a larger input text size can bring in noise or weaken the importance of a single sentence or phrase, so it is hard to find an exact match at query time. Also, a long paragraph can still exceed the context limit.

![4-2.png](/images/elective-8/4-2.png)

As the figure shows, after chunking we map the query and the search content into the embedding space. We compare the similarity and the distance between the query and the search content, and we find the best answer.

```python
# 对句子进行拆分
texts = text.split('.')

# 清除回车和分行
texts = np.array([t.strip(' \n') for t in texts])

print(texts)
```

```python
# 对句子进行拆分
texts_zh = text_zh.split('.')

# 清除回车和分行
texts_zh = np.array([t.strip(' \n') for t in texts_zh])

print(texts_zh)
```

```python
# 对段落进行拆分
texts = text.split('\n\n')

# 删除空格和新行
texts = np.array([t.strip(' \n') for t in texts])

print(texts)
```

```python
# 对段落进行拆分
texts_zh = text_zh.split('\n\n')

# 删除空格和新行
texts_zh = np.array([t.strip(' \n') for t in texts_zh])

print(texts_zh)
```

```python
# 对句子进行拆分
texts = text.split('.')

# 清楚空格和分行
texts = np.array([t.strip(' \n') for t in texts])
```

```python
# 对句子进行拆分
texts_zh = text_zh.split('.')

# 清楚空格和分行
texts_zh = np.array([t.strip(' \n') for t in texts_zh])
```

To make each sentence easier for the model to read, we add the topic of the whole text before each sentence.

```python
title = 'Interstellar (film)'

texts = np.array([f"{title} {t}" for t in texts])
```

```python
print(texts)
```

```python
title_zh = '新民主主义革命4个发展阶段'

texts_zh = np.array([f"{title_zh} {t}" for t in texts_zh])
```

```python
print(texts_zh)
```

### 3.3 Generate embeddings

We pass the processed texts to the Cohere embed function to generate embeddings.

```python
response = co.embed(
    texts=texts.tolist()
).embeddings #用 text 生成 Embeddings
```

Let us look at the shape of the generated embeds. You can see that sentences of different lengths are all mapped to embeddings of the same dimension.

```python
embeds = np.array(response)
print(embeds.shape)
```

```python
response_zh = co.embed(
    texts=texts_zh.tolist(),
    model="embed-multilingual-v2.0"
).embeddings #用 text 生成 Embeddings
```

```python
embeds_zh = np.array(response_zh)
print(embeds_zh.shape)
```

The models are different, so the embedding dimension is different.

### 3.4 Create the search index

In this section we use the Annoy library to build the index. Here is a short introduction to Annoy:
* The goal of the Annoy algorithm is to build a data structure that finds the nearest point to any query point in a short time. It trades accuracy for a search speed much faster than brute force search, as long as the accuracy is acceptable.
* The goal of Annoy is to build a data structure where the time complexity of finding the nearest neighbor of a point is sublinear.
* Annoy builds a binary tree, so the search time complexity for each point is O(log n).

```python
search_index = AnnoyIndex(embeds.shape[1], 'angular')# 这里我们使用 Annoy 算法构建与 embeds 相同个数的索引。

# 将所有的向量添加到搜索索引中
for i in range(len(embeds)):
    search_index.add_item(i, embeds[i])

search_index.build(10) # 10 棵树
search_index.save('test.ann')
```

```python
search_index_zh = AnnoyIndex(embeds_zh.shape[1], 'angular')# 这里我们使用 Annoy 算法构建与 embeds 相同个数的索引。

# 将所有的向量添加到搜索索引中
for i in range(len(embeds_zh)):
    search_index_zh.add_item(i, embeds_zh[i])

search_index_zh.build(10) # 10 棵树
search_index_zh.save('test_zh.ann')
```

The main steps to build the search function are:
1. Map the query into the embedding space.
2. Use a nearest neighbor algorithm to find the vector in search_index with the smallest distance to the query.
3. Generate the results.

```python
pd.set_option('display.max_colwidth', None)

def search(query):

  # 先把 query 映射到 Embeddings 空间
  query_embed = co.embed(texts=[query]).embeddings

  # 找到映射空间内与 query_embed 最邻近的 text
  similar_item_ids = search_index.get_nns_by_vector(query_embed[0],
                                                    3,
                                                  include_distances=True)
  # 生成结果
  results = pd.DataFrame(data={'texts': texts[similar_item_ids[0]],
                              'distance': similar_item_ids[1]})

  print(texts[similar_item_ids[0]])

  return results
```

```python
query = "How much did the film make?"
search(query)
```

```python
def search_zh(query):

  # 先把 query 映射到 Embeddings 空间
  query_embed = co.embed(texts=[query], model="embed-multilingual-v2.0").embeddings

  # 找到映射空间内与 query_embed 最邻近的 text
  similar_item_ids = search_index_zh.get_nns_by_vector(query_embed[0],
                                                    3,
                                                  include_distances=True)
  # 生成结果
  results = pd.DataFrame(data={'texts': texts_zh[similar_item_ids[0]],
                              'distance': similar_item_ids[1]})

  print(texts_zh[similar_item_ids[0]])

  return results
```

```python
query = "大革命时期是哪几年？"
search_zh(query)
```

Storing the results in a pandas Dataframe format lets us analyze the results better.
