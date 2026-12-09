---
title: "Chapter 4: Summarizing"
description: "How to use a large language model to summarize one product review or many reviews at once."
---

# Chapter 4: Summarizing

In this busy information age, Xiaoming is an eager developer who faces the challenge of a huge amount of text. He must study countless documents and papers to find the key information for his project, but the time is far too short. At his most stressed point, he finds the text summary feature of the large language model (LLM).

This feature is like a lighthouse to Xiaoming. It lights the path through an ocean of information. The strong ability of the LLM is that it simplifies complex text and extracts the key points. This is a great help to him. He no longer spends a lot of time reading every document. He only asks the LLM to summarize them, and he gets the information he needs quickly.

Through a program that calls an API interface, Xiaoming builds this text summary feature. He says: "This is like magic. It turns an endless ocean of information into a clear source of information." Xiaoming's story shows the great strong points of the LLM text summary feature: it **saves time**, **improves efficiency**, and **gets exact information**. This is the topic of this chapter. Let us explore together how to use programming and API calls to master this strong tool.

## 1. Summarize a single text

We use the example of summarizing product reviews. For an e-commerce platform, the website usually has a huge number of product reviews. These reviews show what all the customers think. If we have a tool that summarizes these many long reviews, we can browse more reviews quickly, see customer preferences, and guide the platform and the sellers to give better service.

Next we give a passage of an online product review as an example. It may come from an online shopping platform such as Amazon, Taobao, or JD. The reviewer wrote a review of a panda plush toy. The review covers factors such as product quality, size, price, and shipping speed, and how much his daughter likes the product.


```python
prod_review = """
这个熊猫公仔是我给女儿的生日礼物，她很喜欢，去哪都带着。
公仔很软，超级可爱，面部表情也很和善。但是相比于价钱来说，
它有点小，我感觉在别的地方用同样的价钱能买到更大的。
快递比预期提前了一天到货，所以在送给女儿之前，我自己玩了会。
"""
```

### 1.1 Limit the output text length

First we try to limit the text length to at most 30 characters.


```python
from tool import get_completion

prompt = f"""
您的任务是从电子商务网站上生成一个产品评论的简短摘要。

请对三个反引号之间的评论文本进行概括，最多30个字。

评论: ```{prod_review}```
"""

response = get_completion(prompt)
print(response)
```

    熊猫公仔软可爱，女儿喜欢，但有点小。快递提前一天到货。


We can see that the language model gives us a result that meets the request.

Note: in the last section we mentioned that a language model depends on a tokenizer when it calculates and judges text length, and a tokenizer does not have perfect precision for character counts.

### 1.2 Set a key focus

In some cases, we focus the text differently for different business cases. For example, in a product review, the shipping department may focus more on delivery speed, the seller focuses more on price and product quality, and the platform cares more about the overall user experience.

We can strengthen the input prompt to emphasize our interest in one specific point of view.

#### 1.2.1 Focus on the shipping service


```python
prompt = f"""
您的任务是从电子商务网站上生成一个产品评论的简短摘要。

请对三个反引号之间的评论文本进行概括，最多30个字，并且侧重在快递服务上。

评论: ```{prod_review}```
"""

response = get_completion(prompt)
print(response)
```

    快递提前到货，公仔可爱但有点小。


From the output, we can see that the text starts with "快递提前到货" (the delivery arrived early). This shows the focus on shipping speed.

#### 1.2.2 Focus on price and quality


```python
prompt = f"""
您的任务是从电子商务网站上生成一个产品评论的简短摘要。

请对三个反引号之间的评论文本进行概括，最多30个词汇，并且侧重在产品价格和质量上。

评论: ```{prod_review}```
"""

response = get_completion(prompt)
print(response)
```

    可爱的熊猫公仔，质量好但有点小，价格稍高。快递提前到货。


From the output, we can see that the text starts with "可爱的熊猫公仔，质量好但有点小，价格稍高" (cute panda plush toy, good quality but a bit small, price a little high). This shows the focus on product price and quality.

### 1.3 Extract key information

In section 1.2, we add a key focus to the prompt, and the text summary does focus more on one specific area. But you can see that the result also keeps some other information. For example, the summary that focuses on price and quality still keeps the information "快递提前到货" (the delivery arrived early). If we want to extract only the information for one area and filter out everything else, we can ask the LLM to **extract** text rather than summarize it.

Now let us extract information from the text together.


```python
prompt = f"""
您的任务是从电子商务网站上的产品评论中提取相关信息。

请从以下三个反引号之间的评论文本中提取产品运输相关的信息，最多30个词汇。

评论: ```{prod_review}```
"""

response = get_completion(prompt)
print(response)
```

    产品运输相关的信息：快递提前一天到货。


## 2. Summarize many texts at the same time

In a real workflow, we often must process a large number of review texts. The example below puts several user reviews in one list. It uses a `for` loop and a summarize prompt to shorten each review to less than 20 words, and it prints them in order. In real production, for review texts of different sizes, besides a `for` loop, you may also need methods such as merging reviews or distribution to improve computing efficiency. You can build a main control panel to summarize many user reviews. This lets you or other people browse them quickly, and you can also click to see the original review. Then you can learn all the customer opinions efficiently.


```python
review_1 = prod_review

# Review of a floor lamp
review_2 = """
我需要一盏漂亮的卧室灯，这款灯不仅具备额外的储物功能，价格也并不算太高。
收货速度非常快，仅用了两天的时间就送到了。
不过，在运输过程中，灯的拉线出了问题，幸好，公司很乐意寄送了一根全新的灯线。
新的灯线也很快就送到手了，只用了几天的时间。
装配非常容易。然而，之后我发现有一个零件丢失了，于是我联系了客服，他们迅速地给我寄来了缺失的零件！
对我来说，这是一家非常关心客户和产品的优秀公司。
"""

# Review of an electric toothbrush
review_3 = """
我的牙科卫生员推荐了电动牙刷，所以我就买了这款。
到目前为止，电池续航表现相当不错。
初次充电后，我在第一周一直将充电器插着，为的是对电池进行条件养护。
过去的3周里，我每天早晚都使用它刷牙，但电池依然维持着原来的充电状态。
不过，牙刷头太小了。我见过比这个牙刷头还大的婴儿牙刷。
我希望牙刷头更大一些，带有不同长度的刷毛，
这样可以更好地清洁牙齿间的空隙，但这款牙刷做不到。
总的来说，如果你能以50美元左右的价格购买到这款牙刷，那是一个不错的交易。
制造商的替换刷头相当昂贵，但你可以购买价格更为合理的通用刷头。
这款牙刷让我感觉就像每天都去了一次牙医，我的牙齿感觉非常干净！
"""

# Review of a blender
review_4 = """
在11月份期间，这个17件套装还在季节性促销中，售价约为49美元，打了五折左右。
可是由于某种原因（我们可以称之为价格上涨），到了12月的第二周，所有的价格都上涨了，
同样的套装价格涨到了70-89美元不等。而11件套装的价格也从之前的29美元上涨了约10美元。
看起来还算不错，但是如果你仔细看底座，刀片锁定的部分看起来没有前几年版本的那么漂亮。
然而，我打算非常小心地使用它
（例如，我会先在搅拌机中研磨豆类、冰块、大米等坚硬的食物，然后再将它们研磨成所需的粒度，
接着切换到打蛋器刀片以获得更细的面粉，如果我需要制作更细腻/少果肉的食物）。
在制作冰沙时，我会将要使用的水果和蔬菜切成细小块并冷冻
（如果使用菠菜，我会先轻微煮熟菠菜，然后冷冻，直到使用时准备食用。
如果要制作冰糕，我会使用一个小到中号的食物加工器），这样你就可以避免添加过多的冰块。
大约一年后，电机开始发出奇怪的声音。我打电话给客户服务，但保修期已经过期了，
所以我只好购买了另一台。值得注意的是，这类产品的整体质量在过去几年里有所下降
，所以他们在一定程度上依靠品牌认知和消费者忠诚来维持销售。在大约两天内，我收到了新的搅拌机。
"""

reviews = [review_1, review_2, review_3, review_4]

```


```python
for i in range(len(reviews)):
    prompt = f"""
    你的任务是从电子商务网站上的产品评论中提取相关信息。

    请对三个反引号之间的评论文本进行概括，最多20个词汇。

    评论文本: ```{reviews[i]}```
    """
    response = get_completion(prompt)
    print(f"评论{i+1}: ", response, "\n")

```

    评论1:  熊猫公仔是生日礼物，女儿喜欢，软可爱，面部表情和善。价钱有点小，快递提前一天到货。 
    
    评论2:  漂亮卧室灯，储物功能，快速送达，灯线问题，快速解决，容易装配，关心客户和产品。 
    
    评论3:  这款电动牙刷电池续航好，但牙刷头太小，价格合理，清洁效果好。 
    
    评论4:  该评论提到了一个17件套装的产品，在11月份有折扣销售，但在12月份价格上涨。评论者提到了产品的外观和使用方法，并提到了产品质量下降的问题。最后，评论者提到他们购买了另一台搅拌机。 
    

## 3. English version

**1.1 Summarize a single text**


```python
prod_review = """
Got this panda plush toy for my daughter's birthday, \
who loves it and takes it everywhere. It's soft and \ 
super cute, and its face has a friendly look. It's \ 
a bit small for what I paid though. I think there \ 
might be other options that are bigger for the \ 
same price. It arrived a day earlier than expected, \ 
so I got to play with it myself before I gave it \ 
to her.
"""
```


```python
prompt = f"""
Your task is to generate a short summary of a product \
review from an ecommerce site. 

Summarize the review below, delimited by triple 
backticks, in at most 30 words. 

Review: ```{prod_review}```
"""

response = get_completion(prompt)
print(response)
```

    This panda plush toy is loved by the reviewer's daughter, but they feel it is a bit small for the price.


**1.2 Set a key focus**

1.2.1 Focus on the shipping service


```python
prompt = f"""
Your task is to generate a short summary of a product \
review from an ecommerce site to give feedback to the \
Shipping deparmtment. 

Summarize the review below, delimited by triple 
backticks, in at most 30 words, and focusing on any aspects \
that mention shipping and delivery of the product. 

Review: ```{prod_review}```
"""

response = get_completion(prompt)
print(response)
```

    The customer is happy with the product but suggests offering larger options for the same price. They were pleased with the early delivery.


1.2.2 Focus on price and quality


```python
prompt = f"""
Your task is to generate a short summary of a product \
review from an ecommerce site to give feedback to the \
pricing deparmtment, responsible for determining the \
price of the product.  

Summarize the review below, delimited by triple 
backticks, in at most 30 words, and focusing on any aspects \
that are relevant to the price and perceived value. 

Review: ```{prod_review}```
"""

response = get_completion(prompt)
print(response)
```

    The customer loves the panda plush toy for its softness and cuteness, but feels it is overpriced compared to other options available.


**1.3 Extract key information**


```python
prompt = f"""
Your task is to extract relevant information from \ 
a product review from an ecommerce site to give \
feedback to the Shipping department. 

From the review below, delimited by triple quotes \
extract the information relevant to shipping and \ 
delivery. Limit to 30 words. 

Review: ```{prod_review}```
"""

response = get_completion(prompt)
print(response)
```

    The shipping department should take note that the product arrived a day earlier than expected.


**2.1 Summarize many texts at the same time**


```python
review_1 = prod_review 

# review for a standing lamp
review_2 = """
Needed a nice lamp for my bedroom, and this one \
had additional storage and not too high of a price \
point. Got it fast - arrived in 2 days. The string \
to the lamp broke during the transit and the company \
happily sent over a new one. Came within a few days \
as well. It was easy to put together. Then I had a \
missing part, so I contacted their support and they \
very quickly got me the missing piece! Seems to me \
to be a great company that cares about their customers \
and products. 
"""

# review for an electric toothbrush
review_3 = """
My dental hygienist recommended an electric toothbrush, \
which is why I got this. The battery life seems to be \
pretty impressive so far. After initial charging and \
leaving the charger plugged in for the first week to \
condition the battery, I've unplugged the charger and \
been using it for twice daily brushing for the last \
3 weeks all on the same charge. But the toothbrush head \
is too small. I’ve seen baby toothbrushes bigger than \
this one. I wish the head was bigger with different \
length bristles to get between teeth better because \
this one doesn’t.  Overall if you can get this one \
around the $50 mark, it's a good deal. The manufactuer's \
replacements heads are pretty expensive, but you can \
get generic ones that're more reasonably priced. This \
toothbrush makes me feel like I've been to the dentist \
every day. My teeth feel sparkly clean! 
"""

# review for a blender
review_4 = """
So, they still had the 17 piece system on seasonal \
sale for around $49 in the month of November, about \
half off, but for some reason (call it price gouging) \
around the second week of December the prices all went \
up to about anywhere from between $70-$89 for the same \
system. And the 11 piece system went up around $10 or \
so in price also from the earlier sale price of $29. \
So it looks okay, but if you look at the base, the part \
where the blade locks into place doesn’t look as good \
as in previous editions from a few years ago, but I \
plan to be very gentle with it (example, I crush \
very hard items like beans, ice, rice, etc. in the \
blender first then pulverize them in the serving size \
I want in the blender then switch to the whipping \
blade for a finer flour, and use the cross cutting blade \
first when making smoothies, then use the flat blade \
if I need them finer/less pulpy). Special tip when making \
smoothies, finely cut and freeze the fruits and \
vegetables (if using spinach-lightly stew soften the \
spinach then freeze until ready for use-and if making \
sorbet, use a small to medium sized food processor) \
that you plan to use that way you can avoid adding so \
much ice if at all-when making your smoothie. \
After about a year, the motor was making a funny noise. \
I called customer service but the warranty expired \
already, so I had to buy another one. FYI: The overall \
quality has gone done in these types of products, so \
they are kind of counting on brand recognition and \
consumer loyalty to maintain sales. Got it in about \
two days.
"""

reviews = [review_1, review_2, review_3, review_4]
```


```python
for i in range(len(reviews)):
    prompt = f"""
    Your task is to generate a short summary of a product \
    review from an ecommerce site. 

    Summarize the review below, delimited by triple \
    backticks in at most 20 words. 

    Review: ```{reviews[i]}```
    """
    response = get_completion(prompt)
    print(i, response, "\n")
```

    0 Soft and cute panda plush toy loved by daughter, but small for the price. Arrived early. 
    
    1 Great lamp with storage, fast delivery, excellent customer service, and easy assembly. Highly recommended. 
    
    2 Impressive battery life, but toothbrush head is too small. Good deal if bought around $50. 
    
    3 The reviewer found the price increase after the sale disappointing and noticed a decrease in quality over time. 
    
