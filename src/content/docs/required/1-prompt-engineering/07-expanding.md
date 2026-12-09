---
title: "Chapter 7: Expanding"
description: "How to generate a custom customer email with a large language model, and how the temperature parameter controls variety."
---

# Chapter 7: Expanding

**Text expanding** is an important use of a large language model. It takes a short text as input and generates a richer long text. This is a strong support for creation, but it can also be misused. So a developer must always remember their social duty and avoid harmful content.

In this chapter, we learn **an example of automatic customer email generation with the OpenAI API**, used to **improve a customer service email from customer feedback**. We also introduce the "temperature" hyperparameter, which can **control the variety of the generated text**.

Note that the expanding feature must only help a human create, not generate content at a large scale automatically. A developer must use it with care and avoid negative effects. Only when you use a language model in a responsible and helpful way does it reach its full value. We believe a developer who practices social responsibility can use the expanding feature of a language model to build new applications that truly help people.


## 1. Customize a customer email

In this example of automatic customer email generation, we **use a large language model to generate a reply email that fits a customer's review and its sentiment**.

To be specific, we first input the customer's review text and the matching sentiment analysis result (positive or negative). Then we build a prompt that asks the large language model to generate a custom reply email from this information.

Below is an example that includes one customer review and the sentiment that the review expresses. This gives the key input information for the language model to generate the reply email. Through the exact content of the customer feedback and the sentiment, the language model can generate a personalized reply for this specific customer that considers the specific sentiment. This **email generation that fits the traits of an individual customer greatly improves customer satisfaction**.


```python
# We can learn how to judge the sentiment of a review in the inference chapter
sentiment = "消极的"

# A product review
review = f"""
他们在11月份的季节性销售期间以约49美元的价格出售17件套装，折扣约为一半。\
但由于某些原因（可能是价格欺诈），到了12月第二周，同样的套装价格全都涨到了70美元到89美元不等。\
11件套装的价格也上涨了大约10美元左右。\
虽然外观看起来还可以，但基座上锁定刀片的部分看起来不如几年前的早期版本那么好。\
不过我打算非常温柔地使用它，例如，\
我会先在搅拌机中将像豆子、冰、米饭等硬物研磨，然后再制成所需的份量，\
切换到打蛋器制作更细的面粉，或者在制作冰沙时先使用交叉切割刀片，然后使用平面刀片制作更细/不粘的效果。\
制作冰沙时，特别提示：\
将水果和蔬菜切碎并冷冻（如果使用菠菜，则轻轻煮软菠菜，然后冷冻直到使用；\
如果制作果酱，则使用小到中号的食品处理器），这样可以避免在制作冰沙时添加太多冰块。\
大约一年后，电机发出奇怪的噪音，我打电话给客服，但保修已经过期了，所以我不得不再买一个。\
总的来说，这些产品的总体质量已经下降，因此它们依靠品牌认可和消费者忠诚度来维持销售。\
货物在两天内到达。
"""
```

In this example, we use the method from the earlier chapters to extract the sentiment from a customer review. Here is a review of a blender. Now we use the sentiment in this review and a large language model to generate a reply email automatically.

Take the prompt below as an example. First we state that the large language model is a customer service AI assistant. Its task is to send an email reply to a customer. Then we give the specific customer review between triple backticks. Last we ask the language model to generate a reply from this feedback email to thank the customer for the review.


```python
from tool import get_completion

prompt = f"""
你是一位客户服务的AI助手。
你的任务是给一位重要客户发送邮件回复。
根据客户通过“```”分隔的评价，生成回复以感谢客户的评价。提醒模型使用评价中的具体细节
用简明而专业的语气写信。
作为“AI客户代理”签署电子邮件。
客户评论：
```{review}```
评论情感：{sentiment}
"""
response = get_completion(prompt)
print(response)
```

    尊敬的客户，
    
    非常感谢您对我们产品的评价。我们非常抱歉您在购买过程中遇到了价格上涨的问题。我们一直致力于为客户提供最优惠的价格，但由于市场波动，价格可能会有所变化。我们深表歉意，如果您需要任何帮助，请随时联系我们的客户服务团队。
    
    我们非常感谢您对我们产品的详细评价和使用技巧。我们将会把您的反馈传达给我们的产品团队，以便改进我们的产品质量和性能。
    
    再次感谢您对我们的支持和反馈。如果您需要任何帮助或有任何疑问，请随时联系我们的客户服务团队。
    
    祝您一切顺利！
    
    AI客户代理


With this prompt, we link the specific customer review content and the customer service assistant tone we need to the reply email to generate. The language model understands the customer feedback well, and it writes a fitting reply on its own.

This method of a personalized reply from a specific customer review greatly improves the customer experience and satisfaction.


## 2. Introduce the temperature parameter

The "temperature" parameter in a large language model controls the randomness and variety of the generated text. A larger temperature value gives more variety in the output of the language model. A smaller temperature value makes the output lean toward high-probability text.

For example, in a certain context, the language model may think "pizza" is the most likely next word, then "sushi" and "taco". If temperature is 0, it generates "pizza" every time. As temperature gets closer to 1, the chance of "sushi" or "taco" gets larger, and the text is more varied.

![1](/images/docs/C1/Temperature.jpg)

<div align=center>Figure 1.7 The temperature parameter </div>

In general, if you need a predictable and reliable output, set temperature to 0. In all the course chapters, we always set temperature to zero. If you need more creative and varied text, a higher temperature helps. Adjusting this parameter controls the output traits of the language model flexibly.

In the example below, for the same letter, we remind the language model to use the details in the user letter, and we set a high temperature. We run it twice and compare the difference between the results.


```python
# First run
prompt = f"""
你是一名客户服务的AI助手。
你的任务是给一位重要的客户发送邮件回复。
根据通过“```”分隔的客户电子邮件生成回复，以感谢客户的评价。
如果情感是积极的或中性的，感谢他们的评价。
如果情感是消极的，道歉并建议他们联系客户服务。
请确保使用评论中的具体细节。
以简明和专业的语气写信。
以“AI客户代理”的名义签署电子邮件。
客户评价：```{review}```
评论情感：{sentiment}
"""
response = get_completion(prompt, temperature=0.7)
print(response)
```

    尊敬的客户，
    
    感谢您对我们产品的评价。我们非常重视您的意见，并对您在使用过程中遇到的问题表示诚挚的道歉。
    
    我们对价格的变动深感抱歉。根据您的描述，我们了解到在12月第二周，套装的价格出现了不同程度的上涨。我们会进一步调查此事，并确保我们的定价策略更加透明和一致。
    
    您提到了产品部分的质量下降，特别是锁定刀片的部分。我们对此感到非常遗憾，并将反馈给我们的研发团队，以便改进产品的设计和质量控制。我们始终致力于提供优质的产品，以满足客户的需求和期望。
    
    此外，我们将非常感谢您分享了您对产品的使用方式和相关提示。您的经验和建议对我们来说非常宝贵，我们将考虑将其纳入我们的产品改进计划中。
    
    如果您需要进一步帮助或有其他问题，请随时联系我们的客户服务团队。我们将竭诚为您提供支持和解决方案。
    
    再次感谢您的反馈和对我们的支持。我们将继续努力提供更好的产品和服务。
    
    祝您一切顺利！
    
    AI客户代理


The output of the second run changes:


```python
# Second run
prompt = f"""
你是一名客户服务的AI助手。
你的任务是给一位重要的客户发送邮件回复。
根据通过“```”分隔的客户电子邮件生成回复，以感谢客户的评价。
如果情感是积极的或中性的，感谢他们的评价。
如果情感是消极的，道歉并建议他们联系客户服务。
请确保使用评论中的具体细节。
以简明和专业的语气写信。
以“AI客户代理”的名义签署电子邮件。
客户评价：```{review}```
评论情感：{sentiment}
"""
response = get_completion(prompt, temperature=0.7)
print(response)
```

    亲爱的客户，
    
    非常感谢您对我们产品的评价和反馈。我们非常重视您的意见，并感谢您对我们产品的支持。
    
    首先，我们对价格的变动感到非常抱歉给您带来了困扰。我们会认真考虑您提到的情况，并采取适当的措施来改进我们的价格策略，以避免类似情况再次发生。
    
    关于产品质量的问题，我们深感抱歉。我们一直致力于提供高质量的产品，并且我们会将您提到的问题反馈给我们的研发团队，以便改进产品的设计和制造过程。
    
    如果您需要更多关于产品保修的信息，或者对我们的其他产品有任何疑问或需求，请随时联系我们的客户服务团队。我们将竭诚为您提供帮助和支持。
    
    再次感谢您对我们产品的评价和支持。我们将继续努力提供优质的产品和出色的客户服务，以满足您的需求。
    
    祝您度过愉快的一天！
    
    AI客户代理


**The temperature parameter controls the randomness of the text that the language model generates**. At temperature 0, the same prompt gives the same result every time. In the sample above, when temperature is 0.7, each run generates different text.

So this result is not the same as the email we got before. If you run the same prompt again, the email content changes again. So I suggest you try different temperature values yourself and watch the output. In general, a higher temperature gives more randomness in the text generation of the language model. You can imagine that at a high temperature, the language model is more active, but it can also be more creative.

A fitting adjustment of this hyperparameter makes the generation of the language model more varied and more surprising. We hope this experience helps you find the best temperature setting for different cases.


## 3. English version

**1.1 Customize a customer email**


```python
# given the sentiment from the lesson on "inferring",
# and the original customer message, customize the email
sentiment = "negative"

# review for a blender
review = f"""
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
```


```python
prompt = f"""
You are a customer service AI assistant.
Your task is to send an email reply to a valued customer.
Given the customer email delimited by ```, \
Generate a reply to thank the customer for their review.
If the sentiment is positive or neutral, thank them for \
their review.
If the sentiment is negative, apologize and suggest that \
they can reach out to customer service. 
Make sure to use specific details from the review.
Write in a concise and professional tone.
Sign the email as `AI customer agent`.
Customer review: ```{review}```
Review sentiment: {sentiment}
"""
response = get_completion(prompt)
print(response)
```

    Dear Valued Customer,
    
    Thank you for taking the time to share your review with us. We appreciate your feedback and apologize for any inconvenience you may have experienced.
    
    We are sorry to hear about the price increase you noticed in December. We strive to provide competitive pricing for our products, and we understand your frustration. If you have any further concerns regarding pricing or any other issues, we encourage you to reach out to our customer service team. They will be more than happy to assist you.
    
    We also appreciate your feedback regarding the base of the system. We continuously work to improve the quality of our products, and your comments will be taken into consideration for future enhancements.
    
    We apologize for any inconvenience caused by the motor issue you encountered. Our customer service team is always available to assist with any warranty-related concerns. We understand that the warranty had expired, but we would still like to address this matter further. Please feel free to contact our customer service team, and they will do their best to assist you.
    
    Thank you once again for your review. We value your feedback and appreciate your loyalty to our brand. If you have any further questions or concerns, please do not hesitate to contact us.
    
    Best regards,
    
    AI customer agent


**2.1 Introduce the temperature parameter**


```python
prompt = f"""
You are a customer service AI assistant.
Your task is to send an email reply to a valued customer.
Given the customer email delimited by ```, \
Generate a reply to thank the customer for their review.
If the sentiment is positive or neutral, thank them for \
their review.
If the sentiment is negative, apologize and suggest that \
they can reach out to customer service. 
Make sure to use specific details from the review.
Write in a concise and professional tone.
Sign the email as `AI customer agent`.
Customer review: ```{review}```
Review sentiment: {sentiment}
"""
response = get_completion(prompt, temperature=0.7)
print(response)
```

    Dear Valued Customer,
    
    Thank you for taking the time to share your feedback with us. We sincerely apologize for any inconvenience you experienced with our pricing and the quality of our product.
    
    We understand your frustration regarding the price increase of our 17 piece system in December. We assure you that price gouging is not our intention, and we apologize for any confusion caused. We appreciate your loyalty and we value your feedback, as it helps us to improve our products and services.
    
    Regarding the issue with the blade lock and the decrease in overall quality, we apologize for any disappointment caused. We strive to provide our customers with the best possible products, and we regret that we did not meet your expectations. We will make sure to take your feedback into consideration for future improvements.
    
    If you require further assistance or if you have any other concerns, please do not hesitate to reach out to our customer service team. They will be more than happy to assist you in resolving any issues you may have.
    
    Once again, we apologize for any inconvenience caused and we appreciate your understanding. We value your business and we hope to have the opportunity to serve you better in the future.
    
    Best regards,
    
    AI customer agent
