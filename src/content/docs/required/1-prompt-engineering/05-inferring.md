---
title: "Chapter 5: Inferring"
description: "How to infer sentiment, extract information, and find topics in product reviews and news articles."
---

# Chapter 5: Inferring

In this chapter, we use a story to show you how to infer sentiment and topics from product reviews and news articles.

First, imagine you are a data analyst at a startup. Your task is to extract the key sentiment and topics from many product reviews and news articles. These tasks include label extraction, entity extraction, and understanding the sentiment of a text. In a traditional machine learning workflow, you must collect a labeled dataset, train a model, and decide how to deploy the model to the cloud and run inference. This way may give a good result, but the full process takes a lot of time and effort. Also, each task, such as sentiment analysis or entity extraction, needs its own trained and deployed model.

But just when you are ready to start this heavy work, you find large language models (LLMs). One clear strong point of an LLM is that for many of these tasks, you only write one prompt and you can start generating results. This greatly lowers your work. This discovery is like finding a magic key, and it speeds up application development a lot. The most exciting part is that you can use only one model and one API to do many different tasks. You no longer struggle with how to train and deploy many different models.

Let us start this chapter and explore how to use an LLM to speed up our work and improve our efficiency.

## 1. Sentiment inference

### 1.1 Sentiment analysis

Let us use a lamp review on an e-commerce platform as an example. Through this example, we learn how to do a two-class sentiment classification of a review (positive or negative).


```python
lamp_review = """
我需要一盏漂亮的卧室灯，这款灯具有额外的储物功能，价格也不算太高。\
我很快就收到了它。在运输过程中，我们的灯绳断了，但是公司很乐意寄送了一个新的。\
几天后就收到了。这款灯很容易组装。我发现少了一个零件，于是联系了他们的客服，他们很快就给我寄来了缺失的零件！\
在我看来，Lumina 是一家非常关心顾客和产品的优秀公司！
"""
```

Next, we try to write a prompt to classify the sentiment of this product review. If we want the system to parse the sentiment of this review, we only write a prompt such as "What is the sentiment of the following product review?" and add some standard delimiters and the review text.

Then we run this program. The result shows that the sentiment of this product review is positive. This seems very accurate. The lamp is not perfect, but the customer seems quite happy with it. The company seems to care a lot about customer experience and product quality, so a positive sentiment decision seems correct.


```python
from tool import get_completion

prompt = f"""
以下用三个反引号分隔的产品评论的情感是什么？

评论文本: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    情感是积极的。


If you want a shorter answer that is easier to process later, you can add another instruction to the prompt above: *Answer with one word: "正面" (positive) or "负面" (negative)*. Then it prints only the word "正面" (positive). This makes the output more uniform and easy to process later.


```python
prompt = f"""
以下用三个反引号分隔的产品评论的情感是什么？

用一个单词回答：「正面」或「负面」。

评论文本: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    正面


### 1.2 Identify the emotion types

Next, we keep using the lamp review, but this time we try a new prompt. We want the model to identify the emotions that the writer of the review expresses, and to organize them into a list of at most five items.


```python
# Chinese
prompt = f"""
识别以下评论的作者表达的情感。包含不超过五个项目。将答案格式化为以逗号分隔的单词列表。

评论文本: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    满意,感激,赞赏,信任,满足


A large language model is very good at extracting specific things from a passage of text. In the example above, the emotions in the review help us see how customers think about a specific product.

### 1.3 Identify anger

For many companies, it is very important to see the anger of a customer. This leads to a classification problem: does the writer of the review below show anger? If a person is truly upset, this may mean the case needs extra attention. Each angry customer is a chance to improve service, and a chance to improve the reputation of the company. At this point the customer support or service team must step in, contact the customer, learn the details, and solve their problem.


```python
# Chinese
prompt = f"""
以下评论的作者是否表达了愤怒？评论用三个反引号分隔。给出是或否的答案。

评论文本: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    否


In the example above, the customer is not angry. Note that with regular supervised learning, you cannot build all these classifiers in a few minutes. We encourage you to try changing some of these prompts. For example, ask whether the customer shows joy, or ask whether any part is missing. Then see whether you can make the prompt infer different things from this lamp review.

## 2. Information extraction

### 2.1 Extract product information

Information extraction is an important part of natural language processing (NLP). It helps us pull specific information that we care about from a text. We dig deep into the rich information in customer reviews. In the example below, we ask the model to identify two key elements: the item purchased and the maker of the item.

Imagine you are trying to analyze many reviews on an online shop. Knowing the item named in the review, who made it, and the related positive or negative sentiment will greatly help you track the sentiment trend for a specific item or maker.

In the example below, we ask the model to give the reply as a JSON object. The keys are the item and the brand.


```python
# Chinese
prompt = f"""
从评论文本中识别以下项目：
- 评论者购买的物品
- 制造该物品的公司

评论文本用三个反引号分隔。将你的响应格式化为以 “物品” 和 “品牌” 为键的 JSON 对象。
如果信息不存在，请使用 “未知” 作为值。
让你的回应尽可能简短。

评论文本: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    {
      "物品": "卧室灯",
      "品牌": "Lumina"
    }


As shown above, it says the item is a bedroom lamp and the brand is Luminar. You can load this into a Python dictionary easily and do other processing on the output.

### 2.2 Combine sentiment inference and information extraction

In the section above, we used three or four prompts to extract "sentiment", "anger", "item type", and "brand" from the review. In fact, we can design a single prompt to extract all this information at the same time.


```python
# Chinese
prompt = f"""
从评论文本中识别以下项目：
- 情绪（正面或负面）
- 审稿人是否表达了愤怒？（是或否）
- 评论者购买的物品
- 制造该物品的公司

评论用三个反引号分隔。将你的响应格式化为 JSON 对象，以 “情感倾向”、“是否生气”、“物品类型” 和 “品牌” 作为键。
如果信息不存在，请使用 “未知” 作为值。
让你的回应尽可能简短。
将 “是否生气” 值格式化为布尔值。

评论文本: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    {
      "情感倾向": "正面",
      "是否生气": false,
      "物品类型": "卧室灯",
      "品牌": "Lumina"
    }


In this example, we tell the LLM to format the "anger" case as a boolean value, and to output JSON format. You can try many changes to the format, or try a completely different review, and see whether the LLM still extracts this content accurately.

## 3. Topic inference

Another cool use of a large language model is topic inference. Suppose we have a long text. How do we decide the main idea of this text? Which topics does it cover? Let us learn about this through a fictional newspaper report.


```python
# Chinese
story = """
在政府最近进行的一项调查中，要求公共部门的员工对他们所在部门的满意度进行评分。
调查结果显示，NASA 是最受欢迎的部门，满意度为 95％。

一位 NASA 员工 John Smith 对这一发现发表了评论，他表示：
“我对 NASA 排名第一并不感到惊讶。这是一个与了不起的人们和令人难以置信的机会共事的好地方。我为成为这样一个创新组织的一员感到自豪。”

NASA 的管理团队也对这一结果表示欢迎，主管 Tom Johnson 表示：
“我们很高兴听到我们的员工对 NASA 的工作感到满意。
我们拥有一支才华横溢、忠诚敬业的团队，他们为实现我们的目标不懈努力，看到他们的辛勤工作得到回报是太棒了。”

调查还显示，社会保障管理局的满意度最低，只有 45％的员工表示他们对工作满意。
政府承诺解决调查中员工提出的问题，并努力提高所有部门的工作满意度。
"""
```

### 3.1 Infer the discussion topics

The text above is a fictional newspaper article about how government employees feel about their workplace. We can ask the large language model to find the five topics in it and to summarize each topic in one or two words. The output comes as a Python list separated by commas.


```python
# Chinese
prompt = f"""
确定以下给定文本中讨论的五个主题。

每个主题用1-2个词概括。

请输出一个可解析的Python列表，每个元素是一个字符串，展示了一个主题。

给定文本: ```{story}```
"""
response = get_completion(prompt)
print(response)
```

    ['NASA', '满意度', '评论', '管理团队', '社会保障管理局']


### 3.2 Make a news alert for a specific topic

Suppose we have a news website or a similar platform. These are the topics we care about: NASA, local government, engineering, employee satisfaction, and the federal government. We want to analyze a news article and understand which topics it has. We can use a prompt such as: decide whether each item in the topic list below is a topic in the text. Give the answer list as 0 or 1.


```python
# Chinese
prompt = f"""
判断主题列表中的每一项是否是给定文本中的一个话题，

以列表的形式给出答案，每个元素是一个Json对象，键为对应主题，值为对应的 0 或 1。

主题列表：美国航空航天局、当地政府、工程、员工满意度、联邦政府

给定文本: ```{story}```
"""
response = get_completion(prompt)
print(response)
```

    [
      {"美国航空航天局": 1},
      {"当地政府": 1},
      {"工程": 0},
      {"员工满意度": 1},
      {"联邦政府": 1}
    ]


From the output, this `story` relates to "NASA" (American Aeronautics and Space Administration), "employee satisfaction", "the federal government", and "local government". It does not relate to "engineering". In the machine learning field, this ability is called zero-shot learning. This is because we do not provide any labeled training data. The model decides which topics are in the news article from the prompt alone.

If we want to make a news alert, we can use this same process for news. Suppose I am very interested in the work of "NASA". Then you can build a system that gives an alert each time news related to "NASA" appears.


```python
result_lst = eval(response)
topic_dict = {list(i.keys())[0] : list(i.values())[0] for i in result_lst}
print(topic_dict)
if topic_dict['美国航空航天局'] == 1:
    print("提醒: 关于美国航空航天局的新消息")
```

    {'美国航空航天局': 1, '当地政府': 1, '工程': 0, '员工满意度': 1, '联邦政府': 1}
    提醒: 关于美国航空航天局的新消息


This is our full introduction to inference. In only a few minutes, we built many systems for text inference. This work used to need days or even weeks from a machine learning expert. This change is exciting, because both an experienced machine learning developer and a beginner can use an input prompt to start a complex natural language processing task quickly.

## English version

**1.1 Sentiment analysis**


```python
lamp_review = """
Needed a nice lamp for my bedroom, and this one had \
additional storage and not too high of a price point. \
Got it fast.  The string to our lamp broke during the \
transit and the company happily sent over a new one. \
Came within a few days as well. It was easy to put \
together.  I had a missing part, so I contacted their \
support and they very quickly got me the missing piece! \
Lumina seems to me to be a great company that cares \
about their customers and products!!
"""
```


```python
prompt = f"""
What is the sentiment of the following product review, 
which is delimited with triple backticks?

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    The sentiment of the product review is positive.



```python
prompt = f"""
What is the sentiment of the following product review, 
which is delimited with triple backticks?

Give your answer as a single word, either "positive" \
or "negative".

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    positive


**1.2 Identify the emotion types**


```python
prompt = f"""
Identify a list of emotions that the writer of the \
following review is expressing. Include no more than \
five items in the list. Format your answer as a list of \
lower-case words separated by commas.

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    satisfied, pleased, grateful, impressed, happy


**1.3 Identify anger**


```python
prompt = f"""
Is the writer of the following review expressing anger?\
The review is delimited with triple backticks. \
Give your answer as either yes or no.

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    No


**2.1 Extract product information**


```python
prompt = f"""
Identify the following items from the review text: 
- Item purchased by reviewer
- Company that made the item

The review is delimited with triple backticks. \
Format your response as a JSON object with \
"Item" and "Brand" as the keys. 
If the information isn't present, use "unknown" \
as the value.
Make your response as short as possible.
  
Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    {
      "Item": "lamp",
      "Brand": "Lumina"
    }


**2.2 Combine sentiment inference and information extraction**


```python
prompt = f"""
Identify the following items from the review text: 
- Sentiment (positive or negative)
- Is the reviewer expressing anger? (true or false)
- Item purchased by reviewer
- Company that made the item

The review is delimited with triple backticks. \
Format your response as a JSON object with \
"Sentiment", "Anger", "Item" and "Brand" as the keys.
If the information isn't present, use "unknown" \
as the value.
Make your response as short as possible.
Format the Anger value as a boolean.

Review text: ```{lamp_review}```
"""
response = get_completion(prompt)
print(response)
```

    {
      "Sentiment": "positive",
      "Anger": false,
      "Item": "lamp",
      "Brand": "Lumina"
    }


**3.1 Infer the discussion topics**


```python
story = """
In a recent survey conducted by the government, 
public sector employees were asked to rate their level 
of satisfaction with the department they work at. 
The results revealed that NASA was the most popular 
department with a satisfaction rating of 95%.

One NASA employee, John Smith, commented on the findings, 
stating, "I'm not surprised that NASA came out on top. 
It's a great place to work with amazing people and 
incredible opportunities. I'm proud to be a part of 
such an innovative organization."

The results were also welcomed by NASA's management team, 
with Director Tom Johnson stating, "We are thrilled to 
hear that our employees are satisfied with their work at NASA. 
We have a talented and dedicated team who work tirelessly 
to achieve our goals, and it's fantastic to see that their 
hard work is paying off."

The survey also revealed that the 
Social Security Administration had the lowest satisfaction 
rating, with only 45% of employees indicating they were 
satisfied with their job. The government has pledged to 
address the concerns raised by employees in the survey and 
work towards improving job satisfaction across all departments.
"""
```


```python
prompt = f"""
Determine five topics that are being discussed in the \
following text, which is delimited by triple backticks.

Make each item one or two words long. 

Format your response as a list of items separated by commas.
Give me a list which can be read in Python.

Text sample: ```{story}```
"""
response = get_completion(prompt)
print(response)
```

    survey, satisfaction rating, NASA, Social Security Administration, job satisfaction



```python
response.split(sep=',')
```

    ['survey',
     ' satisfaction rating',
     ' NASA',
     ' Social Security Administration',
     ' job satisfaction']


**3.2 Make a news alert for a specific topic**


```python
topic_list = [
    "nasa", "local government", "engineering", 
    "employee satisfaction", "federal government"
]
```


```python
prompt = f"""
Determine whether each item in the following list of \
topics is a topic in the text below, which
is delimited with triple backticks.

Give your answer as list with 0 or 1 for each topic.\

List of topics: {", ".join(topic_list)}

Text sample: ```{story}```
"""
response = get_completion(prompt)
print(response)
```

    [1, 0, 0, 1, 1]



```python
topic_dict = {topic_list[i] : eval(response)[i] for i in range(len(eval(response)))}
print(topic_dict)
if topic_dict['nasa'] == 1:
    print("ALERT: New NASA story!")
```

    {'nasa': 1, 'local government': 0, 'engineering': 0, 'employee satisfaction': 1, 'federal government': 1}
    ALERT: New NASA story!
