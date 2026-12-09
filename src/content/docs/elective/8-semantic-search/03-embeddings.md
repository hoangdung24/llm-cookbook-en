---
title: "Chapter 3: Embeddings"
description: "Learn word, sentence, and article embeddings, and how they map similar meanings to nearby points."
---

# Chapter 3: Embeddings

In this chapter, we will learn embeddings. You can think of embeddings as a vector representation of text that a computer handles more easily. They usually turn a discrete, high-dimensional data representation (such as a word, a sentence, or a document) into a continuous, low-dimensional vector representation.

The purpose of embeddings is to capture the semantic and grammatical relations between data points, so that similar data points are closer in the embedding space. For example, in natural language processing, you can use Word Embeddings to map words into a continuous vector space, so that words with similar meaning are closer in the embedding space. This property also makes them one of the most important parts of an LLM (large language model).

In this chapter, we need the Cohere API key.

## Table of contents

- [1. Environment setup](#one)

- [2. Word embeddings](#two)

  - [2.1 Understand the concept of embeddings](#two-one)

  - [2.2 Build word embeddings](#two-two)

- [3. Sentence embeddings](#three)

  - [3.1 Understand the concept of sentence embeddings](#three-one)

  - [3.2 Build sentence embeddings](#three-two)

- [4. Article embeddings](#four)

## 1. Environment setup  <a id="one"></a>

Let us first prepare some Python libraries and APIs that we need.

```python
!pip install cohere umap-learn altair datasets
```

```python
# 下面的代码可以帮助我们加载需要用到的 API
import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # 读取本地 .env 文件
```

We need to import the Cohere library and create a Cohere client with the API key.

The Cohere library contains functions that call a large language model. You can call these functions through the API.

```python
import cohere
co = cohere.Client(os.environ['COHERE_API_KEY'])
```

We also need to import the Pandas library. You can use it for data analysis and data processing.

```python
import pandas as pd
```

## 2. Word embeddings <a id="two"></a>

### 2.1 Understand the concept of embeddings  <a id="two-one"></a>

Let us first learn what embeddings are.

Here we have a grid with a horizontal axis, a vertical axis, and coordinate values. We can see a group of words on this grid.
If you want to put words in the right place, where do you put the word "apple" (in Chinese: "苹果")?

![Alt text](/images/elective-8/3-1.png)

As you can see in this grid, similar words are grouped together.
So in the upper left there is soccer, basketball, and table tennis. In the lower left there is house, building, and castle. In the lower right there is vehicle, such as bicycle and car. In the upper right there is fruit.
So "apple" is grouped with the fruit in the upper right.
Then we link each word in the table to the axes. Here the coordinates of "apple" are (5, 5).

This is one kind of embeddings. It maps each word to a vector of two numbers.

In general, embeddings map a word to more numbers. We have as many words as possible. To represent each word, real embeddings can map one word to hundreds of numbers, or even thousands.

### 2.2 Build word embeddings  <a id="two-two"></a>

We will use a very small data table. It contains three words: joy, happiness, and potato. We create it with Pandas as shown below:

```python
three_words = pd.DataFrame({'text':
  [
      'joy',
      'happiness',
      'potato'
  ]})

three_words
```

```python
# 中文版本
three_words = pd.DataFrame({'text':
  [
      '欢乐',
      '快乐',
      '马铃薯'
  ]})

three_words
```

Next, we create embeddings for these three words.
We use the embed function in the Cohere library to create these embeddings.
The embed function takes some inputs. The first input is the dataset we want to embed, "three_words". We also need to set the column to use as "text", and the model to use.

```python
three_words_emb = co.embed(texts=list(three_words['text']),
                           model='embed-english-v2.0').embeddings  # 英文版本用英文嵌入模型 embed-english-v2.0
```

```python
# 中文版本
three_words_emb = co.embed(texts=list(three_words['text']),
                           model='embed-multilingual-v2.0').embeddings  # 中文版本用多语言嵌入模型 embed-multilingual-v2.0
```

Now let us look at the embeddings linked to each word. We call the embeddings linked to the word "joy" "word_1". You can get them by looking at the first row of "three_words_emb". We do the same for "word_2" and "word_3". They are the embeddings for the words "happiness" and "potato".

We can print the first 10 numbers of the embeddings linked to the word "joy", that is, the first ten numbers in "word_1".

```python
word_1 = three_words_emb[0]
word_2 = three_words_emb[1]
word_3 = three_words_emb[2]

print(word_1[:10])
# 注：下面输出的结果是英文版本的结果，如果是中文版本，会有所不同。
```

[2.3203125,
 -0.18334961,
 -0.578125,
 -0.7314453,
 -2.2050781,
 -2.59375,
 0.35205078,
 -1.6220703,
 0.27954102,
 0.3083496]

## 3. Sentence embeddings <a id="three"></a>

### 3.1 Understand the concept of sentence embeddings  <a id="three-one"></a>

You can use embeddings not only for words, but also for longer text pieces. In fact, they can be very long text pieces.

![Alt text](/images/elective-8/3-2.png)

In this example, we have embeddings for some sentences.
Now these sentences are turned into a vector, or a list of numbers.
Note that the first sentence is "hello, how are you?" and the last sentence is "Hi, how's it going?".
They do not share the same words, but their sentence meaning is very similar, so embeddings map them to some very close numbers.

### 3.2 Build sentence embeddings  <a id="three-two"></a>

Prepare a small dataset with several sentences. As you can see, this dataset has eight sentences, and they appear in pairs. Each sentence is the answer to the sentence before it. For example, the answer to "What color is the sky?" is "The sky is blue", and the answer to "What is an apple?" is "An apple is a fruit".

```python
# 创建一个包含八个句子的 DataFrame
sentences = pd.DataFrame({'text':
  [
   'Where is the world cup?',  # 句子1: 世界杯在哪里？
   'The world cup is in Qatar',  # 句子2: 世界杯在卡塔尔。
   'What color is the sky?',  # 句子3: 天空是什么颜色的？
   'The sky is blue',  # 句子4: 天空是蓝色的。
   'Where does the bear live?',  # 句子5: 熊住在哪里？
   'The bear lives in the woods',  # 句子6: 熊住在森林里。
   'What is an apple?',  # 句子7: 苹果是什么？
   'An apple is a fruit',  # 句子8: 苹果是一种水果。
  ]})
```

```python
# 中文版本
sentences = pd.DataFrame({'text':
  [
   '世界杯在哪里？',
   '世界杯在卡塔尔', 
   '天空是什么颜色的?', 
   '天空是蓝色的', 
   '熊住在哪里？',  
   '熊住在森林里', 
   '苹果是什么?',  
   '苹果是一种水果',  
  ]})
```

Now we again use the embed function in the Cohere library to turn all these sentences into embeddings, and we look at which sentences are close to each other or far from each other.

```python
emb = co.embed(texts=list(sentences['text']),
               model='embed-english-v2.0').embeddings  # 英文版本用英文嵌入模型 embed-english-v2.0
```

```python
# 中文版本
emb = co.embed(texts=list(sentences['text']),
               model='embed-multilingual-v2.0').embeddings  # 中文版本用多语言嵌入模型 embed-multilingual-v2.0
```

Let us look at the first 3 numbers of the embedding of each sentence.

```python
for e in emb:
    print(e[:3])
# 注：下面输出的结果是英文版本的结果，如果是中文版本，会有所不同。
```

[0.27319336, -0.37768555, -1.0273438]

[0.49804688, 1.2236328, 0.4074707]

[-0.23571777, -0.9375, 0.9614258]

[0.08300781, -0.32080078, 0.9272461]

[0.49780273, -0.35058594, -1.6171875]

[1.2294922, -1.3779297, -1.8378906]

[0.15686035, -0.92041016, 1.5996094]

[1.0761719, -0.7211914, 0.9296875]

Now let us look at how many numbers the embeddings of each sentence have.

```python
print(len(emb[0]))
```

In this example, the answer is 4096, but different embeddings have different lengths.

Let us visualize the embeddings of this dataset.
We call a function named umap_plot in the utils library. It calls the umap and altair packages and produces the figure below.

```python
from utils import umap_plot
# 使用 umap_plot 函数生成图表
chart = umap_plot(sentences, emb)
# 调用 interactive 方法以显示交互式图表
chart.interactive()
```

![Alt text](/images/elective-8/3-3.png)

This figure gives eight points, and each point represents one sentence in our dataset. If you put the mouse on a point, it shows which sentence the point represents.

We observe that two sentences with similar meaning are very close to each other, such as 'Where does the bear live?' and 'The bear lives in the the woods'.

So we can reach a conclusion: embeddings put points with similar sentence meaning at close positions, and points with very different sentence meaning at far positions.
Usually, the sentence most similar in meaning to a question is its specific answer.
So we can find the answer to a question by searching for the sentence closest to the question position.

## 4. Article embeddings <a id="four"></a>

Now you know how to embed a small dataset with eight sentences. Next let us work with a large dataset.

We will use a large dataset with Wikipedia articles.
It has 2000 articles with a title, the text of the first paragraph, and the embeddings of the first paragraph.
Let us load this dataset with the code below.

```python
import pandas as pd
wiki_articles = pd.read_pickle('wikipedia.pkl')
wiki_articles[['title','text','emb']]
```

![Alt text](/images/elective-8/3-4.png)

We will import the Numpy library and a function that helps us visualize this figure, which is very similar to the earlier figure.
We reduce it to two dimensions so that we can observe it.

```python
import numpy as np
from utils import umap_plot_big

# 从 wiki_articles 中获取 'title' 和 'text' 列的数据
articles = wiki_articles[['title', 'text']]

# 从 wiki_articles 中获取 'emb' 列的数据，并转换为 numpy 数组
embeds = np.array([d for d in wiki_articles['emb']])

# 使用 umap_plot_big 函数生成图表
chart = umap_plot_big(articles, embeds)

# 调用 interactive 方法以显示交互式图表
chart.interactive()
```

If you put the mouse on a point in the figure, it shows the content of the article. You can observe that similar articles are in similar positions.

![Alt text](/images/elective-8/3-5.png)

That is the content about embeddings.
