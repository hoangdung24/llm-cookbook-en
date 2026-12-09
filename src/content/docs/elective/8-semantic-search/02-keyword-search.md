---
title: "Chapter 2: Keyword search"
description: "Learn keyword retrieval with Weaviate and the BM25 algorithm, and see its limits for question answering."
---

# Chapter 2: Keyword search

In this chapter, you will learn how to use keyword search and how to use a database to answer questions. Search is common in our daily life. It includes search engines, and it also includes search inside applications, such as Spotify, YouTube, or Google Maps. Companies and organizations also use keyword search or other search methods to search their internal files. Keyword search is the most common way to build a search system. Next, let us look at how a keyword search system works, and then at how language models improve these systems.

In this chapter, we need the Weaviate and Cohere API keys.

## Table of contents

- [1. Environment setup](#one)

- [2. The Weaviate database](#two)

  - [2.1 Set up authentication](#two-one)

  - [2.2 Connect to the database](#two-two)

- [3. Keyword search](#three)

  - [3.1 Build a keyword search function](#three-one)

  - [3.2 The BM25 algorithm](#three-two)

  - [3.3 Use the keyword search function](#three-three)

- [4. A deeper look at keyword search](#four)

- [5. The limits of keyword search](#five)

## 1. Environment setup  <a id="one"></a>

Let us first prepare some Python libraries and APIs that we need:

```python
!pip install cohere
!pip install weaviate-client
!pip install python-dotenv
```

Before we start, we need to get a Weaviate API key and a Cohere API key. Then we import the keys into the local environment variables as shown below.

1. Open the .env file in the directory of this file. It has this template:

WEAVIATE_API_KEY="your_weaviate_api_key"

WEAVIATE_API_URL="your_weaviate_api_url"

COHERE_API_KEY="your_cohere_api_key"

2. Replace "your_weaviate_api_key", "your_weaviate_api_url", and "your_cohere_api_key" with your own API keys.

```python
import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # 读取本地 .env 文件
```

## 2. The Weaviate database  <a id="two"></a>

Weaviate is an open-source database. It has a keyword search function, and it also has a vector search function that uses a language model.

### 2.1 Set up authentication  <a id="two-one"></a>

```python
import weaviate
auth_config = weaviate.auth.AuthApiKey(
    api_key=os.environ['WEAVIATE_API_KEY'])  # 获取环境变量中的 Weaviate API 密钥，进行身份验证。
```

We have set up the authentication configuration. Now let us see how to connect the client to the real database.

### 2.2 Connect to the database  <a id="two-two"></a>

+ weaviate.Client() : the Weaviate client object.

+ url : the URL property of the Weaviate client. This URL sets the location for communication with the Weaviate service.

+ auth_client_secret : the authentication key property of the Weaviate client.

+ additional_headers : extra request header information.

```python
client = weaviate.Client(
    url=os.environ['WEAVIATE_API_URL'],  
    auth_client_secret=auth_config,
    additional_headers={
        "X-Cohere-Api-Key": os.environ['COHERE_API_KEY'],  # 这里添加了一个名为 X-Cohere-Api-Key 的请求头，其值为环境变量中的 Cohere API 密钥。
    }
)
```

This database is a public database with 10 million records. The records come from Wikipedia. Each cell, each record, and each row is one paragraph from Wikipedia.
The 10 million records come from 10 different languages. One million of them are English, and the other 9 million are in other languages. We can select and filter the languages we want to query. We will learn this later.

After we run the line below, we make sure the client is ready and connected. If it returns True, then our local Weaviate client can connect to the remote Weaviate database. Then we can do keyword search on this dataset.

```python
print(client.is_ready())
```

## 3. Keyword search  <a id="three"></a>

Let us first look at keyword search in a simple way.

Suppose you have a query: "What color is the grass?" (in Chinese: "草是什么颜色？"). Suppose you search in a very small document set with these five sentences: "Tomorrow is Saturday", "The grass is green", "The capital of Canada is Ottawa", "The sky is blue", and "Whales are mammals".

This is a simple search example. Keyword search works by comparing how many words the **query** and the **document** share. If we compare the query with the first sentence, we can see that they share only one word: "is".
We can count the words for each sentence in this document set. Then we can see that the second sentence shares the most words with the query, so keyword search may return it as the answer.

Now let us learn how to use keyword search.

### 3.1 Build a keyword search function  <a id="three-one"></a>

In the earlier code, we connected to the database. Now let us build a function that queries the database. We will call it "keyword_search".

```python
def keyword_search(query,
                   results_lang='en',
                   properties=["title", "url", "text"],
                   num_results=3):
    """
    关键词搜索函数

    参数：
    query：要搜索的关键词
    results_lang：搜索结果的语言，默认为英文（'en'）
    properties：要返回的属性列表，默认为 title（标题）、url 和 text（文本）
    num_results：要返回的结果数量，默认为 3 个

    返回：
    搜索结果列表
    """

    # 构建过滤器，限制搜索结果的语言
    where_filter = {
        "path": ["lang"],
        "operator": "Equal",
        "valueString": results_lang
    }

    # 发送查询请求，获取搜索结果
    response = (
        client.query.get("Articles", properties)
        .with_bm25(
            query=query
        )
        .with_where(where_filter)
        .with_limit(num_results)
        .do()
    )

    # 提取搜索结果
    result = response['data']['Get']['Articles']
    return result
```

This function takes four parameters: query (the keyword to search), results_lang (the language of the search results, English by default), properties (the list of properties to return, by default title, URL, and text), and num_results (the number of results to return, 3 by default).

Let us understand this code step by step:

(1) Build the filter:
Inside the function, we first build a filter, where_filter, to limit the language of the search results. Here we limit the language of the search results to the same value as the results_lang parameter.

(2) Send the query request and get the search results:
We use the Weaviate client object, client, to query the "Articles" data type in the dataset. The query result is stored in the response variable.

    The query operation has these parts:
    - Use the property list given by the properties parameter to set what our search results must contain.
    - Call .with_bm25(query=query) to add the keyword query to the query request. It uses the BM25 algorithm to weight the relevance between the query and the article content, to improve the relevance of the search results.
    - Call .with_where(where_filter) to add the language filter to the query request, to limit the language of the search results.
    - Call .with_limit(num_results) to add the result count limit to the query request, to set the number of search results to return.
    - Finally, call .do() to run the query operation.

(3) Extract the search results and return them:
We extract the search results from response, specifically the response['data']['Get']['Articles'] part, and store them in the result variable.

### 3.2 The BM25 algorithm  <a id="three-two"></a>

In the earlier code, we connected to the database. Now let us build a function that queries the database. We will call it "keyword_search".

From the introduction above, we can see that the keyword search function uses the **BM25 algorithm** to compute the relevance score between the query and a document.

First let us introduce the TF-IDF algorithm. It is a common text analysis technique. It measures the importance of a word in a document by multiplying the term frequency (TF) by the inverse document frequency (IDF). The term frequency is the number of times each term appears in that document. The inverse document frequency is a measure of the importance of a term. However, the TF-IDF algorithm has some weaknesses when it computes the relevance between a document and a query. For example, it does not consider the effect of document length and document frequency on the weight.

The BM25 algorithm is a classic search algorithm. It is an improvement on the traditional TF-IDF algorithm. BM25 computes the relevance score between a document and a query by considering term frequency, document length, and the inverse document frequency of the term. In this way, it judges the relevance of a document more accurately. This improvement makes BM25 perform better in information retrieval tasks, and it meets the needs of real applications better.

Here are the key points of the BM25 algorithm:

(1) **Relevance between a document and the query:**

The BM25 algorithm measures the relevance of a document by computing a relevance score between each term in the document and the terms in the query. This relevance score is computed from the frequency of each term in the document (TF) and its inverse document frequency in the whole document set (IDF).

(2) **The TF (term frequency) factor**:

BM25 considers the effect of term frequency, but unlike TF-IDF, it uses a smoother way to handle term frequency. Specifically, BM25 uses this term frequency formula:

$$ \text{TF}(t, d) = \frac{f(t, d) \times (k_1 + 1)}{f(t, d) + k_1 \times (1 - b + b \times \frac{|d|}{\text{avgdl}})}$$

Here:
- ${f}(t,d)$ is the term.
- $d$ is the length of document d.
- avgdl is the average document length.
- $k_1$ and b are tuning parameters. They balance the effect of TF and document length.

(3) **The IDF (inverse document frequency) factor**:

Like TF-IDF, BM25 also considers the inverse document frequency of the term. The IDF can be computed with the traditional formula $\log(\frac{N - n + 0.5}{n + 0.5})$, or with other variants.
N is the total number of documents in the document set.
- N is the total number of documents in the document set.
- n is the number of documents that contain the term t.

(4) The tuning parameters $k_1$ and b are the two tuning parameters in BM25. They balance the effect of TF and document length. Usually, their values depend on the specific application and dataset.

(5) Final score computation:

The final BM25 score is a weighted sum of the TF and IDF of each query term. Then we add the scores of all query terms to get the total score of the document.

### 3.3 Use the keyword search function  <a id="three-three"></a>

Now let us use this keyword search function and pass a query to it.
Suppose we want to search for "What is the most viewed televised event?" (in Chinese: "收视率最高的电视节目是什么？").

We pass the query to the function, then print it, to see what it returns.

Look at the search results we get. It is a large block of text, so it is not easy to read. But we can see that it is a list of dictionaries. So let us define a function that goes through the key-value pairs and prints them in a better way.

```python
def print_result(result):
    """
    打印搜索结果。

    参数:
    result: 搜索结果列表，每个元素是一个字典，包含要打印的键值对。

    返回:
    无返回值，仅打印结果。

    """
    for i, item in enumerate(result):
        print(f'item {i}')  # 打印索引
        for key in item.keys():
            print(f"{key}:{item.get(key)}")  # 打印键值对
            print()  # 打印空行，增加可读性
        print()  # 打印空行，用于分隔不同的字典
```

Call this function to see the search results in a clearer form.

```python
print_result(keyword_search_results)
```

item 0
text:The most active Gamergate supporters or "Gamergaters" said that Gamergate was a movement for ethics in games journalism, for protecting the "gamer" identity, and for opposing "political correctness" in video games and that any harassment of women was done by others not affiliated with Gamergate. They argued that the close relationships between journalists and developers demonstrated a conspiracy among reviewers to focus on progressive social issues. Some supporters pointed to what they considered disproportionate praise for games such as "Depression Quest" and "Gone Home", which feature unconventional gameplay and stories with social implications, while they viewed traditional AAA games as downplayed. False claims of the "ethics in game journalism" had started as early as 2012, when Geoff Keighley was accused of such unethical behavior when he was presenting information about "Halo 4" among advertisements for Mountain Dew and Doritos, an event called "Doritosgate" in the gamer culture.

title:Gamergate (harassment campaign)

url:https://en.wikipedia.org/wiki?curid=43758363

item 1
text:"Rolling Stone" stated Jackson's Super Bowl performance "is far and away the most famous moment in the history of the Super Bowl halftime show". "PopCrush" called the performance "one of the most shocking moments in pop culture" as well as a "totally unexpected and unforgettable moment". "Gawker" ranked the performance among the most recent of the "10 Shows that Advanced Sex on Television", commenting the set "had all the elements of a huge story" and "within seconds the world searched furtively for pictures", concluding "it remains so ubiquitous, it's impossible to look at a starburst nipple shield without thinking "Janet Jackson"". "E! Online" ranked it among the top ten most shocking celebrity moments of the prior two decades. A study of television's most impactful moments of the last 50 years conducted by Sony Electronics and the Nielsen Television Research Company ranked Jackson's Super Bowl performance at #26. The incident was the only Super Bowl event on the list and the highest music and entertainment event aside from the death of Whitney Houston. TV Guide Network ranked it at #2 in a 2010 special listing the "25 Biggest TV Blunders". "Complex" stated "It's the Citizen Kane of televised nip-slips—so unexpected, and on such a large stage, that nothing else will ever come close. If Beyoncé were to whip out both breasts and put on a puppet show with them when she performs this year in New Orleans, it would rate as just the second most shocking Super Boob display. Janet's strangely ornamented right nipple is a living legend, and so is Justin Timberlake's terrified reaction." Music channel Fuse listed it as the most controversial Super Bowl halftime show, saying the "revealing performance remains (and will forever remain) the craziest thing to ever happen at a halftime show. Almost immediately after the incident, the FCC received a flood of complaints from parents who just wanted their children to enjoy a nice, wholesome three hours of grown men inflicting damaging and long-lasting pain on each other for sport. Halftime shows would never be the same." Patrick Gipson of "Bleacher Report" ranked it as #1 in its list of the most "Jaw Dropping Moments of the Last Decade", stating Janet "changed the landscape of live television forever". Gipson explained "It prompted a million mothers to cover their eyes, fathers and sons to jump out of their seats in shock and numerous sanctions by the Federal Communications Commission, including a US$550,000 fine against CBS. Talk about a halftime show that will be hard to top." The incident was also declared "the most memorable Super Bowl halftime show in history", as well as "the most controversial", adding "you can't talk about this halftime show, or any subsequent halftime show from here to eternity, without mentioning the wardrobe malfunction".

title:Super Bowl XXXVIII halftime show controversy

url:https://en.wikipedia.org/wiki?curid=498971

item 2
text:West Germany (established in May 1949) was not eligible for the 1950 World Cup (the first after the war), and so all preparations were made with a view toward the 1954 matches in Bern, Switzerland. By that time Adidas's football boots were considerably lighter than the ones made before the war, based on English designs. At the World Cup Adi had a secret weapon, which he revealed when West Germany made the finals against the overwhelmingly favored Hungarian team, which was undefeated since May 1950 and had defeated West Germany 8–3 in group play. Despite this defeat, West Germany made the knock-out rounds by twice defeating Turkey handily. The team defeated Yugoslavia and Austria to reach the final (a remarkable achievement), where the hope of many German fans was simply that the team "avoid another humiliating defeat" at the hands of the Hungarians. The day of the final began with light rain, which brightened the prospects of the West German team who called it ""Fritz Walter-Wetter"" because the team's best player excelled in muddy conditions. Dassler informed Herberger before the match of his latest innovation—"screw in studs." Unlike the traditional boot which had fixed leather spike studs, Dassler's shoe allowed spikes of various lengths to be affixed depending on the state of the pitch. As the playing field at Wankdorf Stadium drastically deteriorated, Herberger famously announced, "Adi, screw them on." The longer spikes improved the footing of West German players compared to the Hungarians whose mud-caked boots were also much heavier. The West Germans staged a come from behind upset, winning 3-2, in what became known as the "Miracle in Bern." Herberger publicly praised Dassler as a key contributor to the win, and Adidas's fame rose both in West Germany, where the win was considered a key post-war event in restoring German self-esteem and abroad, where in the first televised World Cup final viewers were introduced to "the ultimate breakthrough."

title:Adolf Dassler

url:https://en.wikipedia.org/wiki?curid=2373164

The first result we get is a block of text. It has the body text (text), the title (title), and the address (url). We want to find the most viewed televised event. This result does not look fully correct, but it contains many keywords.
The second result is an article about the "Super Bowl". It may be a very highly viewed televised event.
Then there is a third result, and it mentions the "World Cup".
We can see the URL of each article. Click it, and it takes us to the Wikipedia page of the article.

Let us take a Chinese example too. Suppose we want to search for "中国" (in English: "China").

```python
query = "中国"
keyword_search_results = keyword_search(query，results_lang='zh')  # 中文用“zh”
print_result(keyword_search_results)
```

item 0
text:古时“中国”含义不一：或指天子所在的京师为“中国”。《》：“惠此中国，以绥四方。”毛传：“中国，京师也。”《》：“夫而后之中国，践天子位焉。”《集解》：“刘熙曰；‘帝王所都为中，故曰中国’。”或指华夏族、汉族地区为中国（以其在四夷之中）。《》：“《小雅》尽废，则四夷交侵，中国微矣。”又《》：“是以声名洋溢乎中国，施及蛮貊。”而华夏族多建都于黄河南、北，因称其地为“中国”，与“中土”、“中原”、“中州”、“中夏”、“中华”含义相同，初时本指今河南省北部、山西省南部和陕西省南部及附近地区，后来中原王朝的活动范围扩大，黄河中下游一带，也被称为“中国”。或指统辖中原之国，《》：“盂达于是连吴固蜀，潜图中国。”，也把所统辖的地区，包括不属于黄河流域的地方，也全部称为“中国”。《》：“其后秦遂以兵灭六国，并中国。”在统一的情况下，中央王朝常自称为“中国”；而分裂时期，“中国”也能指稱黄河中下游地区（即中原）或延續正統的王朝。《晉書·載記第十四》苻堅對其弟苻融言“劉禪可非漢之遺祚；然終為中國之所並”。此處「中国」指三國時期于華北地區的魏国，原因是魏繼承漢的正統。此外，古時「中國」一詞也具有單獨代指漢民族的用法。<br>

title:中國的稱號

url:https://zh.wikipedia.org/wiki?curid=527278

item 1
text:瑞士银行（中国）有限公司为瑞银子公司，其前身是2004年成立的瑞士银行有限公司北京分行。2012年3月，中国银监会发布《中国银监会关于由瑞士银行有限公司在中国境内分支机构改制的瑞士银行（中国）有限公司开业的批复》，批准瑞士银行（中国）有限公司，英文名为UBS (China) Limited 作为由瑞银单独出资的外商独资银行开业，北京市西城区金融大街7号英蓝国际金融中心1217－1230单元为注册营业地址；注册资本为20亿元人民币，近85%由瑞士银行有限公司拨付，其余部分由原瑞士银行有限公司在中国境内分行的营运资金划转；核准PETER ERIC WALSHE瑞士银行（中国）有限公司董事长的任职资格、金纪湘（SIMON JIXIANG JIN）瑞士银行（中国）有限公司行长的任职资格。允许其经营对各类客户的外汇业务及对除中国境内公民以外客户的人民币业务。 2012年7月，位于北京西城区的瑞士银行（中国）有限公司正式开业。

title:瑞银集团

url:https://zh.wikipedia.org/wiki?curid=556866

item 2
text:独特的外型更引起了时尚界的注意，使得她在Puma的Suede 50活动，Levi’s的新年TVC，以及路易威登2018年的展览和活动中悉数登场；并出现在多个亚洲尖端时尚生活杂志的版面，包括Vogue me（中国）、时尚芭莎（中国）、Nylon（中国/日本）、Ellemen睿士、大都市Numéro（中国）、红秀GRAZIA。（凤凰网音乐）

title:刘柏辛

url:https://zh.wikipedia.org/wiki?curid=6070776

We get three results in total, and each result is a block of text. It has the body text (text), the title (title), and the address (url). We want to find information about China. We can see that the keyword "中国" (in English: "China") appears many times in all three results. We can also see the URL of each article. Click it, and it goes to the Wikipedia page of the article.

You can try to change the query to see what else is in the dataset.
Here you can also try to look at the properties. Below is the list of properties used to build this dataset. All of these properties are stored in the database.

```python
properties = ["text", "title", "url", "views", "lang"]
# 其他可以尝试的语言：en, de, fr, es, it, ja, ar, zh, ko, hi
```

You can look at the views property to see the number of views a Wikipedia page received, and use it to filter or sort.

You can also filter with other languages. Other languages you can try include English, German, French, Spanish, Italian, Japanese, Arabic, Chinese, Korean, and Hindi. Just type one of them and pass it to the keyword search, and it gives results in that language. However, when you choose a language, make sure that the documents in that language and the query share keywords. Only then do you get relevant results.

BM25 only needs one shared keyword to give a document a score that counts as somewhat relevant. The more words the query and the document share, and the more times they repeat in the document, the higher the score.

The examples above are advanced. They show the process of querying the database with a query, and then looking at the results.

## 4. A deeper look at keyword search  <a id="four"></a>

Next let us look at **search** from a higher level.

As the figure below shows, the main parts of search are the **Query**, the **Search System**, and the **Document Archive** that the search system can access. The search system returns a series of search results as a response, ordered by the relevance of the data in the archive to the query, from high to low.

![Alt text](/images/elective-8/2-1.png)

If we look more closely, we can see the **Search System** as having two stages. The first stage is usually the **Retrieval** stage, and after it there is a stage called **Reranking**. Retrieval produces an initial ranking with some ranking algorithm, such as TF-IDF or BM25, but the order may not always fit the user intent best. Reranking is the process of ranking the results further, after Retrieval returns the initial ranking. Reranking can use many factors, such as semantic relevance, user preference, and domain-specific information. Reranking is usually necessary, because we want to include or bring in information beyond text relevance.

In addition, the first stage, Retrieval, usually needs an **Inverted Index**. The Inverted Index is a common data structure in information retrieval. It finds the documents that contain a specific term quickly. Its basic idea is to link each term in the document set to the list of documents that contain the term. In this way, it can locate the documents that contain the term quickly through the term.

In the figure below, we can see that the Inverted Index has two columns. One column is the keyword, and the other column is the ID of the documents that contain the keyword. This structure lets a search engine locate the documents that contain the user query word quickly, and it supports efficient information retrieval. In real applications, the Inverted Index also records the position information and the frequency of the term in the document.

![Alt text](/images/elective-8/2-2.png)

When we enter query = "What color is the sky?", we can see in the Inverted Index that the word "color" matches document 804, and the word "sky" also matches document 804. So document 804 gets a high score in the first stage of retrieval.

## 5. The limits of keyword search  <a id="five"></a>

As the figure below shows, suppose we query "Strong pain in the side of the head" (in Chinese: "头部侧面非常痛"). Suppose we search the Document Archive and find a document with a sentence that answers it exactly, such as "Sharp temple headache" (in Chinese: "太阳穴剧烈疼痛"). But because this answer uses different keywords, keyword search cannot find this document.

A language model (Language Model) can solve this problem. A language model can focus on keywords, and it can also consider the meaning of the sentences in the document. So it can find a document like this for the query.

![Alt text](/images/elective-8/2-3.png)

A Language Model can improve both stages of search (Retrieval and Reranking). In the next lessons, we will learn how a language model improves search with Embedding.

![Alt text](/images/elective-8/2-4.png)

Embedding is the topic of the next lesson. Then we will look at how Reranking works and how a Language Model improves it. At the end of this course, we will also look at how an LLM (large language model) generates a response from the earlier search steps.
