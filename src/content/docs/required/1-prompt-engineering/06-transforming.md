---
title: "Chapter 6: Transforming"
description: "How to use a large language model to translate, change tone, convert formats, and fix spelling and grammar."
---

# Chapter 6: Transforming

A large language model has a strong text transforming ability. It can do many types of text transformation, such as multi-language translation, spelling correction, grammar adjustment, and format conversion. Using a language model for these transformations is one of its typical uses.

In this chapter, we show how to call an API interface from code and use a language model for text transformation. Through the code examples, you learn the exact methods to convert input text into the output format you need.

Learning to call a large language model interface for text transformation is an important step in building many language applications. The use of text transformation is also very broad. We believe you can use this chapter as a base and build programs with strong transformation features easily with a large language model.


## 1. Text translation

Text translation is one of the typical uses of a large language model. Compared to a traditional statistical machine translation system, a large language model translates more smoothly and naturally, with a higher level of fidelity. Through fine-tuning on a large amount of high-quality parallel text, a large language model learns the correspondence between languages at the level of words, grammar, and meaning. It copies the switching thought of a bilingual speaker and transfers meaning accurately, instead of a simple word-by-word replacement.

Take English to Chinese translation as an example. Traditional statistical machine translation often replaces English words directly, and it keeps the English word order. This produces unnatural Chinese word choices and awkward word order. But a large language model can learn the grammar differences between English and Chinese and do a dynamic structural conversion. At the same time, it can understand the intent of the original sentence from the context and choose fitting Chinese words, instead of a rigid literal translation.

These strong points of large language model translation make the Chinese text more natural and smooth, with accurate meaning. With a large language model for translation, we can break down the barriers between languages and do higher-quality cross-language communication.

### 1.1 Translate into Spanish


```python
from tool import get_completion

prompt = f"""
将以下中文翻译成西班牙语: \ 
```您好，我想订购一个搅拌机。```
"""
response = get_completion(prompt)
print(response)
```

    Hola, me gustaría ordenar una batidora.


### 1.2 Identify the language


```python
prompt = f"""
请告诉我以下文本是什么语种: 
```Combien coûte le lampadaire?```
"""
response = get_completion(prompt)
print(response)
```

    这段文本是法语。


### 1.3 Translate between many languages


```python
prompt = f"""
请将以下文本分别翻译成中文、英文、法语和西班牙语: 
```I want to order a basketball.```
"""
response = get_completion(prompt)
print(response)
```

    中文：我想订购一个篮球。
    英文：I want to order a basketball.
    法语：Je veux commander un ballon de basket.
    西班牙语：Quiero pedir una pelota de baloncesto.


### 1.4 Change the tone at the same time


```python
prompt = f"""
请将以下文本翻译成中文，分别展示成正式与非正式两种语气: 
```Would you like to order a pillow?```
"""
response = get_completion(prompt)
print(response)
```

    正式语气：您是否需要订购一个枕头？
    非正式语气：你想要订购一个枕头吗？


### 1.5 A universal translator

In today's global setting, users in different countries must often communicate across languages. But language differences often make communication hard. To break down language barriers and make international business and communication easier, we need a smart **universal translation tool**. This tool must identify the language of a text on its own, with no manual setting. Then it can translate texts in different languages into the native language of the target user. This way, users around the world can get content in their own language easily.

A tool that identifies the language and translates between many languages will greatly lower the communication cost that language barriers create. It helps build a global world where language does not matter, and it connects the world more tightly.



```python
user_messages = [
  "La performance du système est plus lente que d'habitude.",  # System performance is slower than normal         
  "Mi monitor tiene píxeles que no se iluminan.",              # My monitor has pixels that are not lighting
  "Il mio mouse non funziona",                                 # My mouse is not working
  "Mój klawisz Ctrl jest zepsuty",                             # My keyboard has a broken control key
  "我的屏幕在闪烁"                                             # My screen is flashing
]
```


```python
import time
for issue in user_messages:
    time.sleep(20)
    prompt = f"告诉我以下文本是什么语种，直接输出语种，如法语，无需输出标点符号: ```{issue}```"
    lang = get_completion(prompt)
    print(f"原始消息 ({lang}): {issue}\n")

    prompt = f"""
    将以下消息分别翻译成英文和中文，并写成
    中文翻译：xxx
    英文翻译：yyy
    的格式：
    ```{issue}```
    """
    response = get_completion(prompt)
    print(response, "\n=========================================")
```

    原始消息 (法语): La performance du système est plus lente que d'habitude.
    
    中文翻译：系统性能比平时慢。
    英文翻译：The system performance is slower than usual. 
    =========================================
    原始消息 (西班牙语): Mi monitor tiene píxeles que no se iluminan.
    
    中文翻译：我的显示器有一些像素点不亮。
    英文翻译：My monitor has pixels that do not light up. 
    =========================================
    原始消息 (意大利语): Il mio mouse non funziona
    
    中文翻译：我的鼠标不工作
    英文翻译：My mouse is not working 
    =========================================
    原始消息 (这段文本是波兰语。): Mój klawisz Ctrl jest zepsuty
    
    中文翻译：我的Ctrl键坏了
    英文翻译：My Ctrl key is broken 
    =========================================
    原始消息 (中文): 我的屏幕在闪烁
    
    中文翻译：我的屏幕在闪烁
    英文翻译：My screen is flickering. 
    =========================================


## 2. Adjust the tone and writing style

In writing, the choice of tone relates closely to the audience. For example, a work email needs a formal and polite tone with written words. A chat with a friend can use a relaxed and spoken tone.

Choosing a fitting language style so the content is easier for a specific audience to accept and understand is a skill that a skilled writer must have. Adjusting the tone as the audience changes is also an important way that a large language model shows its intelligence in different cases.


```python
prompt = f"""
将以下文本翻译成商务信函的格式: 
```小老弟，我小羊，上回你说咱部门要采购的显示器是多少寸来着？```
"""
response = get_completion(prompt)
print(response)
```

    尊敬的先生/女士，
    
    我是小羊，我希望能够向您确认一下我们部门需要采购的显示器尺寸是多少寸。上次我们交谈时，您提到了这个问题。
    
    期待您的回复。
    
    谢谢！
    
    此致，
    
    小羊


## 3. File format conversion

A large language model such as ChatGPT is very good at converting between different data formats. It can change JSON to HTML, XML, Markdown, and other formats easily. Here is an example that shows how to use a large language model to **convert JSON data into HTML format**:

Suppose we have JSON data with the name and email of restaurant employees. Now we need to convert this JSON into an HTML table so we can show it on a web page. In this case, we can use a large language model, give the JSON data as input, and state the request to convert it into an HTML table. The language model parses the JSON structure on its own and outputs an HTML table, so it completes the format conversion task.

With the strong format conversion ability of a large language model, we can convert between many structured data formats quickly, and this greatly simplifies the development flow. This skill helps you **process structured data more efficiently**.



```python
data_json = { "resturant employees" :[ 
    {"name":"Shyam", "email":"shyamjaiswal@gmail.com"},
    {"name":"Bob", "email":"bob32@gmail.com"},
    {"name":"Jai", "email":"jai87@gmail.com"}
]}
```


```python
prompt = f"""
将以下Python字典从JSON转换为HTML表格，保留表格标题和列名：{data_json}
"""
response = get_completion(prompt)
print(response)
```

    <table>
      <caption>resturant employees</caption>
      <thead>
        <tr>
          <th>name</th>
          <th>email</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Shyam</td>
          <td>shyamjaiswal@gmail.com</td>
        </tr>
        <tr>
          <td>Bob</td>
          <td>bob32@gmail.com</td>
        </tr>
        <tr>
          <td>Jai</td>
          <td>jai87@gmail.com</td>
        </tr>
      </tbody>
    </table>


We show the HTML code above as follows:


```python
from IPython.display import display, Markdown, Latex, HTML, JSON
display(HTML(response))
```


<table>
  <caption>resturant employees</caption>
  <thead>
    <tr>
      <th>name</th>
      <th>email</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Shyam</td>
      <td>shyamjaiswal@gmail.com</td>
    </tr>
    <tr>
      <td>Bob</td>
      <td>bob32@gmail.com</td>
    </tr>
    <tr>
      <td>Jai</td>
      <td>jai87@gmail.com</td>
    </tr>
  </tbody>
</table>

## 4. Spelling and grammar correction

When you write in a language that is not your native language, spelling and grammar errors are common, so proofreading is very important. For example, when you post on a forum or write an English paper, proofreading the text greatly improves the content quality.

**Using a large language model for automatic proofreading greatly lowers the work of manual proofreading**. Here is an example that shows how to use a large language model to check the spelling and grammar errors of a sentence.

Suppose we have a series of English sentences, and some of them have errors. We can loop over each sentence and ask the language model to check it. If the sentence is correct, it outputs "no errors found". If there is an error, it outputs the corrected version.

This way, a large language model proofs a large amount of text quickly and automatically, and it finds the spelling and grammar problems. This greatly lowers the burden of manual proofreading, and it also makes sure of the text quality. Using the proofreading feature of a language model to improve writing efficiency is a good method for every writer who is not a native speaker.



```python
text = [ 
  "The girl with the black and white puppies have a ball.",  # The girl has a ball.
  "Yolanda has her notebook.", # ok
  "Its going to be a long day. Does the car need it’s oil changed?",  # Homonyms
  "Their goes my freedom. There going to bring they’re suitcases.",  # Homonyms
  "Your going to need you’re notebook.",  # Homonyms
  "That medicine effects my ability to sleep. Have you heard of the butterfly affect?", # Homonyms
  "This phrase is to cherck chatGPT for spelling abilitty"  # spelling
]
```


```python
for i in range(len(text)):
    time.sleep(20)
    prompt = f"""请校对并更正以下文本，注意纠正文本保持原始语种，无需输出原始文本。
    如果您没有发现任何错误，请说“未发现错误”。
    
    例如：
    输入：I are happy.
    输出：I am happy.
    ```{text[i]}```"""
    response = get_completion(prompt)
    print(i, response)
```

    0 The girl with the black and white puppies has a ball.
    1 Yolanda has her notebook.
    2 It's going to be a long day. Does the car need its oil changed?
    3 Their goes my freedom. There going to bring their suitcases.
    4 You're going to need your notebook.
    5 That medicine affects my ability to sleep. Have you heard of the butterfly effect?
    6 This phrase is to check chatGPT for spelling ability.


Here is a simple example of grammar correction with a large language model, similar to the features of Grammarly (a grammar correction and proofreading tool).

We input a review of a panda plush toy, and the language model corrects the grammar errors on its own and outputs the corrected version. The prompt here is simple and direct, and it only asks for grammar correction. We can also extend the prompt to ask the language model to adjust the tone and writing style at the same time.



```python
text = f"""
Got this for my daughter for her birthday cuz she keeps taking \
mine from my room.  Yes, adults also like pandas too.  She takes \
it everywhere with her, and it's super soft and cute.  One of the \
ears is a bit lower than the other, and I don't think that was \
designed to be asymmetrical. It's a bit small for what I paid for it \
though. I think there might be other options that are bigger for \
the same price.  It arrived a day earlier than expected, so I got \
to play with it myself before I gave it to my daughter.
"""
```


```python
prompt = f"校对并更正以下商品评论：```{text}```"
response = get_completion(prompt)
print(response)
```

    I got this for my daughter's birthday because she keeps taking mine from my room. Yes, adults also like pandas too. She takes it everywhere with her, and it's super soft and cute. However, one of the ears is a bit lower than the other, and I don't think that was designed to be asymmetrical. It's also a bit smaller than I expected for the price. I think there might be other options that are bigger for the same price. On the bright side, it arrived a day earlier than expected, so I got to play with it myself before giving it to my daughter.


We import the `Redlines` package to show and compare the correction process in detail:


```python
# If redlines is not installed, install it first
!pip3.8 install redlines
```


```python
from redlines import Redlines
from IPython.display import display, Markdown

diff = Redlines(text,response)
display(Markdown(diff.output_markdown))
```


<span style="color:red;font-weight:700;text-decoration:line-through;">Got </span><span style="color:red;font-weight:700;">I got </span>this for my <span style="color:red;font-weight:700;text-decoration:line-through;">daughter for her </span><span style="color:red;font-weight:700;">daughter's </span>birthday <span style="color:red;font-weight:700;text-decoration:line-through;">cuz </span><span style="color:red;font-weight:700;">because </span>she keeps taking mine from my <span style="color:red;font-weight:700;text-decoration:line-through;">room.  </span><span style="color:red;font-weight:700;">room. </span>Yes, adults also like pandas <span style="color:red;font-weight:700;text-decoration:line-through;">too.  </span><span style="color:red;font-weight:700;">too. </span>She takes it everywhere with her, and it's super soft and <span style="color:red;font-weight:700;text-decoration:line-through;">cute.  One </span><span style="color:red;font-weight:700;">cute. However, one </span>of the ears is a bit lower than the other, and I don't think that was designed to be asymmetrical. It's <span style="color:red;font-weight:700;">also </span>a bit <span style="color:red;font-weight:700;text-decoration:line-through;">small </span><span style="color:red;font-weight:700;">smaller than I expected </span>for <span style="color:red;font-weight:700;text-decoration:line-through;">what I paid for it though. </span><span style="color:red;font-weight:700;">the price. </span>I think there might be other options that are bigger for the same <span style="color:red;font-weight:700;text-decoration:line-through;">price.  It </span><span style="color:red;font-weight:700;">price. On the bright side, it </span>arrived a day earlier than expected, so I got to play with it myself before <span style="color:red;font-weight:700;text-decoration:line-through;">I gave </span><span style="color:red;font-weight:700;">giving </span>it to my daughter.


This example shows how to use the strong language processing ability of a language model for automatic grammar correction. Similar methods work for proofreading many types of text content. They greatly lower the work of manual proofreading, and they make sure the text grammar is correct. Learning to use a language model for grammar correction makes our writing more efficient and accurate.

## 5. Combined example
A language model has a strong combined transformation ability. One prompt can do many transformations at the same time, and this greatly simplifies the workflow.

Below is an example that shows how to use one prompt to translate, correct spelling, adjust the tone, and convert the format of a text at the same time.


```python
prompt = f"""
针对以下三个反引号之间的英文评论文本，
首先进行拼写及语法纠错，
然后将其转化成中文，
再将其转化成优质淘宝评论的风格，从各种角度出发，分别说明产品的优点与缺点，并进行总结。
润色一下描述，使评论更具有吸引力。
输出结果格式为：
【优点】xxx
【缺点】xxx
【总结】xxx
注意，只需填写xxx部分，并分段输出。
将结果输出成Markdown格式。
```{text}```
"""
response = get_completion(prompt)
display(Markdown(response))
```


【优点】
- 超级柔软可爱，女儿生日礼物非常受欢迎。
- 成人也喜欢熊猫，我也很喜欢它。
- 提前一天到货，让我有时间玩一下。

【缺点】
- 一只耳朵比另一只低，不对称。
- 价格有点贵，但尺寸有点小，可能有更大的同价位选择。

【总结】
这只熊猫玩具非常适合作为生日礼物，柔软可爱，深受孩子喜欢。虽然价格有点贵，但尺寸有点小，不对称的设计也有点让人失望。如果你想要更大的同价位选择，可能需要考虑其他选项。总的来说，这是一款不错的熊猫玩具，值得购买。


Through this example, we can see that a large language model handles many transformation requests smoothly. It does Chinese translation, spelling correction, tone improvement, and format conversion.

With the strong combined transformation ability of a large language model, we can avoid many model calls for different transformations, and this greatly simplifies the workflow. This method of doing many transformations at once works well in many text processing and transformation cases.

## 6. English version

**1.1 Translate into Spanish**


```python
prompt = f"""
Translate the following English text to Spanish: \ 
```Hi, I would like to order a blender```
"""
response = get_completion(prompt)
print(response)
```

    Hola, me gustaría ordenar una licuadora.


**1.2 Identify the language**


```python
prompt = f"""
Tell me which language this is: 
```Combien coûte le lampadaire?```
"""
response = get_completion(prompt)
print(response)

```

    This language is French.


**1.3 Translate between many languages**


```python
prompt = f"""
Translate the following  text to French and Spanish
and English pirate: \
```I want to order a basketball```
"""
response = get_completion(prompt)
print(response)

```

    French: ```Je veux commander un ballon de basket```
    Spanish: ```Quiero ordenar una pelota de baloncesto```
    English: ```I want to order a basketball```


**1.4 Change the tone at the same time**


```python
prompt = f"""
Translate the following text to Spanish in both the \
formal and informal forms: 
'Would you like to order a pillow?'
"""
response = get_completion(prompt)
print(response)

```

    Formal: ¿Le gustaría ordenar una almohada?
    Informal: ¿Te gustaría ordenar una almohada?


**1.5 A universal translator**


```python
user_messages = [
  "La performance du système est plus lente que d'habitude.",  # System performance is slower than normal         
  "Mi monitor tiene píxeles que no se iluminan.",              # My monitor has pixels that are not lighting
  "Il mio mouse non funziona",                                 # My mouse is not working
  "Mój klawisz Ctrl jest zepsuty",                             # My keyboard has a broken control key
  "我的屏幕在闪烁"                                             # My screen is flashing
]
```


```python
for issue in user_messages:
    prompt = f"Tell me what language this is: ```{issue}```"
    lang = get_completion(prompt)
    print(f"Original message ({lang}): {issue}")

    prompt = f"""
    Translate the following  text to English \
    and Korean: ```{issue}```
    """
    response = get_completion(prompt)
    print(response, "\n")

```

    Original message (The language is French.): La performance du système est plus lente que d'habitude.
    The performance of the system is slower than usual.
    
    시스템의 성능이 평소보다 느립니다. 
    
    Original message (The language is Spanish.): Mi monitor tiene píxeles que no se iluminan.
    English: "My monitor has pixels that do not light up."
    
    Korean: "내 모니터에는 밝아지지 않는 픽셀이 있습니다." 
    
    Original message (The language is Italian.): Il mio mouse non funziona
    English: "My mouse is not working."
    Korean: "내 마우스가 작동하지 않습니다." 
    
    Original message (The language is Polish.): Mój klawisz Ctrl jest zepsuty
    English: "My Ctrl key is broken"
    Korean: "내 Ctrl 키가 고장 났어요" 
    
    Original message (The language is Chinese.): 我的屏幕在闪烁
    English: My screen is flickering.
    Korean: 내 화면이 깜박거립니다. 
    


**2.1 Adjust the tone style**


```python
prompt = f"""
Translate the following from slang to a business letter: 
'Dude, This is Joe, check out this spec on this standing lamp.'
"""
response = get_completion(prompt)
print(response)

```

    Dear Sir/Madam,
    
    I hope this letter finds you well. My name is Joe, and I am writing to bring your attention to a specification document regarding a standing lamp. 
    
    I kindly request that you take a moment to review the attached document, as it provides detailed information about the features and specifications of the aforementioned standing lamp. 
    
    Thank you for your time and consideration. I look forward to discussing this further with you.
    
    Yours sincerely,
    Joe


**3.1 File format conversion**


```python
data_json = { "resturant employees" :[ 
    {"name":"Shyam", "email":"shyamjaiswal@gmail.com"},
    {"name":"Bob", "email":"bob32@gmail.com"},
    {"name":"Jai", "email":"jai87@gmail.com"}
]}
```


```python
prompt = f"""
Translate the following python dictionary from JSON to an HTML \
table with column headers and title: {data_json}
"""
response = get_completion(prompt)
print(response)

```

    <!DOCTYPE html>
    <html>
    <head>
    <style>
    table {
      font-family: arial, sans-serif;
      border-collapse: collapse;
      width: 100%;
    }
    
    td, th {
      border: 1px solid #dddddd;
      text-align: left;
      padding: 8px;
    }
    
    tr:nth-child(even) {
      background-color: #dddddd;
    }
    </style>
    </head>
    <body>
    
    <h2>Restaurant Employees</h2>
    
    <table>
      <tr>
        <th>Name</th>
        <th>Email</th>
      </tr>
      <tr>
        <td>Shyam</td>
        <td>shyamjaiswal@gmail.com</td>
      </tr>
      <tr>
        <td>Bob</td>
        <td>bob32@gmail.com</td>
      </tr>
      <tr>
        <td>Jai</td>
        <td>jai87@gmail.com</td>
      </tr>
    </table>
    
    </body>
    </html>



```python
from IPython.display import display, Markdown, Latex, HTML, JSON
display(HTML(response))
```


<!DOCTYPE html>
<html>
<head>
<style>
table {
  font-family: arial, sans-serif;
  border-collapse: collapse;
  width: 100%;
}

td, th {
  border: 1px solid #dddddd;
  text-align: left;
  padding: 8px;
}

tr:nth-child(even) {
  background-color: #dddddd;
}
</style>
</head>
<body>

<h2>Restaurant Employees</h2>

<table>
  <tr>
    <th>Name</th>
    <th>Email</th>
  </tr>
  <tr>
    <td>Shyam</td>
    <td>shyamjaiswal@gmail.com</td>
  </tr>
  <tr>
    <td>Bob</td>
    <td>bob32@gmail.com</td>
  </tr>
  <tr>
    <td>Jai</td>
    <td>jai87@gmail.com</td>
  </tr>
</table>

</body>
</html>

**4.1 Spelling and grammar correction**


```python
text = [ 
  "The girl with the black and white puppies have a ball.",  # The girl has a ball.
  "Yolanda has her notebook.", # ok
  "Its going to be a long day. Does the car need it’s oil changed?",  # Homonyms
  "Their goes my freedom. There going to bring they’re suitcases.",  # Homonyms
  "Your going to need you’re notebook.",  # Homonyms
  "That medicine effects my ability to sleep. Have you heard of the butterfly affect?", # Homonyms
  "This phrase is to cherck chatGPT for spelling abilitty"  # spelling
]
```


```python
for t in text:
    prompt = f"""Proofread and correct the following text
    and rewrite the corrected version. If you don't find
    and errors, just say "No errors found". Don't use 
    any punctuation around the text:
    ```{t}```"""
    response = get_completion(prompt)
    print(response)

```

    The girl with the black and white puppies has a ball.
    No errors found.
    It's going to be a long day. Does the car need its oil changed?
    There goes my freedom. They're going to bring their suitcases.
    You're going to need your notebook.
    That medicine affects my ability to sleep. Have you heard of the butterfly effect?
    This phrase is to check chatGPT for spelling ability.



```python
text = f"""
Got this for my daughter for her birthday cuz she keeps taking \
mine from my room.  Yes, adults also like pandas too.  She takes \
it everywhere with her, and it's super soft and cute.  One of the \
ears is a bit lower than the other, and I don't think that was \
designed to be asymmetrical. It's a bit small for what I paid for it \
though. I think there might be other options that are bigger for \
the same price.  It arrived a day earlier than expected, so I got \
to play with it myself before I gave it to my daughter.
"""
```


```python
prompt = f"proofread and correct this review: ```{text}```"
response = get_completion(prompt)
print(response)

```

    Got this for my daughter for her birthday because she keeps taking mine from my room. Yes, adults also like pandas too. She takes it everywhere with her, and it's super soft and cute. However, one of the ears is a bit lower than the other, and I don't think that was designed to be asymmetrical. Additionally, it's a bit small for what I paid for it. I believe there might be other options that are bigger for the same price. On the positive side, it arrived a day earlier than expected, so I got to play with it myself before I gave it to my daughter.



```python
from redlines import Redlines
from IPython.display import display, Markdown

diff = Redlines(text,response)
display(Markdown(diff.output_markdown))
```


Got this for my daughter for her birthday <span style="color:red;font-weight:700;text-decoration:line-through;">cuz </span><span style="color:red;font-weight:700;">because </span>she keeps taking mine from my <span style="color:red;font-weight:700;text-decoration:line-through;">room.  </span><span style="color:red;font-weight:700;">room. </span>Yes, adults also like pandas <span style="color:red;font-weight:700;text-decoration:line-through;">too.  </span><span style="color:red;font-weight:700;">too. </span>She takes it everywhere with her, and it's super soft and <span style="color:red;font-weight:700;text-decoration:line-through;">cute.  One </span><span style="color:red;font-weight:700;">cute. However, one </span>of the ears is a bit lower than the other, and I don't think that was designed to be asymmetrical. <span style="color:red;font-weight:700;text-decoration:line-through;">It's </span><span style="color:red;font-weight:700;">Additionally, it's </span>a bit small for what I paid for <span style="color:red;font-weight:700;text-decoration:line-through;">it though. </span><span style="color:red;font-weight:700;">it. </span>I <span style="color:red;font-weight:700;text-decoration:line-through;">think </span><span style="color:red;font-weight:700;">believe </span>there might be other options that are bigger for the same <span style="color:red;font-weight:700;text-decoration:line-through;">price.  It </span><span style="color:red;font-weight:700;">price. On the positive side, it </span>arrived a day earlier than expected, so I got to play with it myself before I gave it to my <span style="color:red;font-weight:700;text-decoration:line-through;">daughter.
</span><span style="color:red;font-weight:700;">daughter.</span>


**5.1 Combined example**


```python
text = f"""
Got this for my daughter for her birthday cuz she keeps taking \
mine from my room.  Yes, adults also like pandas too.  She takes \
it everywhere with her, and it's super soft and cute.  One of the \
ears is a bit lower than the other, and I don't think that was \
designed to be asymmetrical. It's a bit small for what I paid for it \
though. I think there might be other options that are bigger for \
the same price.  It arrived a day earlier than expected, so I got \
to play with it myself before I gave it to my daughter.
"""
```


```python
prompt = f"""
proofread and correct this review. Make it more compelling. 
Ensure it follows APA style guide and targets an advanced reader. 
Output in markdown format.
Text: ```{text}```
"""
# Proofreading note: the APA Style Guide is a set of rules for writing and formatting research papers in psychology and related fields.
# It includes a short version of the text, meant for quick reading, with citations, explanations, and reference lists.
# For details, see: https://apastyle.apa.org/about-apa-style
# The Chinese prompt in the next cell was localized by the translator and is for reference only.
response = get_completion(prompt)
display(Markdown(response))

```


**Title: A Delightful Gift for Panda Enthusiasts: A Review of the Soft and Adorable Panda Plush Toy**

*Reviewer: [Your Name]*

---

I recently purchased this charming panda plush toy as a birthday gift for my daughter, who has a penchant for "borrowing" my belongings from time to time. As an adult, I must admit that I too have fallen under the spell of these lovable creatures. This review aims to provide an in-depth analysis of the product, catering to advanced readers who appreciate a comprehensive evaluation.

First and foremost, the softness and cuteness of this panda plush toy are simply unparalleled. Its irresistibly plush exterior makes it a joy to touch and hold, ensuring a delightful sensory experience for both children and adults alike. The attention to detail is evident, with its endearing features capturing the essence of a real panda. However, it is worth noting that one of the ears appears to be slightly asymmetrical, which may not have been an intentional design choice.

While the overall quality of the product is commendable, I must express my slight disappointment regarding its size in relation to its price. Considering the investment made, I expected a larger plush toy. It is worth exploring alternative options that offer a more substantial size for the same price point. Nevertheless, this minor setback does not overshadow the toy's undeniable appeal and charm.

In terms of delivery, I was pleasantly surprised to receive the panda plush toy a day earlier than anticipated. This unexpected early arrival allowed me to indulge in some personal playtime with the toy before presenting it to my daughter. Such promptness in delivery is a testament to the seller's efficiency and commitment to customer satisfaction.

In conclusion, this panda plush toy is a delightful gift for both children and adults who appreciate the enchanting allure of these beloved creatures. Its softness, cuteness, and attention to detail make it a truly captivating addition to any collection. While the size may not fully justify the price, the overall quality and prompt delivery make it a worthwhile purchase. I highly recommend this panda plush toy to anyone seeking a charming and endearing companion.

---

**Word Count: 305 words**
