---
title: "Chapter 2: Guidelines"
description: "The two key principles of prompt design: write clear and specific instructions, and give the model time to think."
---

# Chapter 2: Guidelines

How do you use a prompt to get the best performance from an LLM? First you must know the principles for prompt design. They are the base concepts that every developer must know. This chapter covers two key principles for efficient prompt design: **write clear and specific instructions**, and **give the model time to think**. These two points are very important for reliable interaction with a language model.

First, a prompt must state the need clearly and provide enough context, so the language model understands your intent exactly. Think of it as explaining the human world to an alien in detail. A prompt that is too short often makes it hard for the model to grasp the exact task.

Second, it is also very important to give the language model enough time to reason. This is like a person who solves a problem. A quick conclusion is often wrong. So a prompt must ask for step-by-step reasoning and give the model enough time to think. Then the output is more accurate and reliable.

If a prompt improves both points, the language model can reach its full potential and complete complex reasoning and generation tasks. Learning these prompt design principles is an important step for a developer who wants a successful language model application.

## 1. Principle one: write clear and specific instructions

Dear reader, when you interact with a language model, remember one point: state your need in a **clear and specific** way. Imagine a new friend from another planet sits in front of you, and that friend knows nothing about human language or common sense. In that case, you must explain your intent very clearly, with no ambiguity. In the same way, when you write a prompt, you must state your need and your context in a way that is detailed enough and easy to understand.

This does not mean that a prompt must be very short and simple. In fact, in many cases a longer and more complex prompt makes it easier for the language model to catch the key points and give the expected reply. The reason is that a complex prompt provides richer context and detail, so the model can grasp the required operation and the response style more accurately.

So remember to write the prompt in clear and detailed language, as if you were explaining the human world to an alien: *"Adding more context helps the model understand you better."*

From this principle, we give you a few skills for prompt design.

### 1.1 Use delimiters to show the different parts of the input clearly

When you write a prompt, you can use various punctuation marks as "delimiters" to separate different parts of the text.

A delimiter is like a wall inside the prompt. It separates different instructions, context, and input, and it prevents accidental confusion. You can use ` ``` `, `"""`, `< >`, `<tag> </tag>`, or `:` as a delimiter. Any mark works if it clearly separates the parts.

The use of delimiters is especially important to prevent **prompt injection**. What is prompt injection? The text that the user enters may contain content that conflicts with your preset prompt. Without a delimiter, this input can "inject" into the prompt and control the language model, so the model produces unrelated and messy output.

In the example below, we give a passage and ask GPT to summarize it. In this example, we use ``` as the delimiter.


```python
from tool import get_completion

text = f"""
您应该提供尽可能清晰、具体的指示，以表达您希望模型执行的任务。\
这将引导模型朝向所需的输出，并降低收到无关或不正确响应的可能性。\
不要将写清晰的提示词与写简短的提示词混淆。\
在许多情况下，更长的提示词可以为模型提供更多的清晰度和上下文信息，从而导致更详细和相关的输出。
"""
# Text content to summarize
prompt = f"""
把用三个反引号括起来的文本总结成一句话。
```{text}```
"""
# Instruction content, use ``` to separate the instruction from the content to summarize
response = get_completion(prompt)
print(response)
```

    To get the output you want, you should give clear and specific instructions, avoid confusing a clear prompt with a short prompt, and use a longer prompt to give more clarity and context. [Chinese example: the text to summarize]

### 1.2 Ask for a structured output

Sometimes we need the language model to give us a **structured output**, not just continuous text.

What is a structured output? It is content organized in a format such as JSON or HTML. This type of output is very good for further parsing and processing in code. For example, you can read it into a dictionary or a list in Python.

In the example below, we ask GPT to generate the title, author, and genre of three books, and we ask GPT to return them in JSON format. To make parsing easy, we specify the JSON keys.


```python
prompt = f"""
请生成包括书名、作者和类别的三本虚构的、非真实存在的中文书籍清单，\
并以 JSON 格式提供，其中包含以下键:book_id、title、author、genre。
"""
response = get_completion(prompt)
print(response)

```

    {
      "books": [
        {
          "book_id": 1,
          "title": "迷失的时光",
          "author": "张三",
          "genre": "科幻"
        },
        {
          "book_id": 2,
          "title": "幻境之门",
          "author": "李四",
          "genre": "奇幻"
        },
        {
          "book_id": 3,
          "title": "虚拟现实",
          "author": "王五",
          "genre": "科幻"
        }
      ]
    }

### 1.3 Ask the model to check whether conditions are satisfied

If a task contains assumptions (conditions) that may not hold, we can tell the model to check these assumptions first. If they do not hold, the model states that and stops the rest of the full process. You can also think about the edge cases that may appear and how the model responds to them. This avoids unexpected results or errors.

In the example below, we give the model two passages. One is the steps to make tea, and the other is a passage with no clear steps. We ask the model to decide whether the passage contains a sequence of instructions. If it does, the model rewrites the instructions in the given format. If it does not, the model answers "未提供步骤" (No steps provided).


```python
# Input that satisfies the condition (the text provides steps)
text_1 = f"""
泡一杯茶很容易。首先，需要把水烧开。\
在等待期间，拿一个杯子并把茶包放进去。\
一旦水足够热，就把它倒在茶包上。\
等待一会儿，让茶叶浸泡。几分钟后，取出茶包。\
如果您愿意，可以加一些糖或牛奶调味。\
就这样，您可以享受一杯美味的茶了。
"""
prompt = f"""
您将获得由三个引号括起来的文本。\
如果它包含一系列的指令，则需要按照以下格式重新编写这些指令：

第一步 - ...
第二步 - …
…
第N步 - …

如果文本中不包含一系列的指令，则直接写“未提供步骤”。"
\"\"\"{text_1}\"\"\"
"""
response = get_completion(prompt)
print("Text 1 的总结:")
print(response)
```

    Text 1 的总结:
    第一步 - 把水烧开。
    第二步 - 拿一个杯子并把茶包放进去。
    第三步 - 把烧开的水倒在茶包上。
    第四步 - 等待几分钟，让茶叶浸泡。
    第五步 - 取出茶包。
    第六步 - 如果需要，加入糖或牛奶调味。
    第七步 - 就这样，您可以享受一杯美味的茶了。


In the example above, the model identifies the sequence of instructions well and gives the output. In the next example, we give the model an input with no expected instructions. The model decides that no steps are provided.


```python
# Input that does not satisfy the condition (the text provides no expected instructions)
text_2 = f"""
今天阳光明媚，鸟儿在歌唱。\
这是一个去公园散步的美好日子。\
鲜花盛开，树枝在微风中轻轻摇曳。\
人们外出享受着这美好的天气，有些人在野餐，有些人在玩游戏或者在草地上放松。\
这是一个完美的日子，可以在户外度过并欣赏大自然的美景。
"""
prompt = f"""
您将获得由三个引号括起来的文本。\
如果它包含一系列的指令，则需要按照以下格式重新编写这些指令：

第一步 - ...
第二步 - …
…
第N步 - …

如果文本中不包含一系列的指令，则直接写“未提供步骤”。"
\"\"\"{text_2}\"\"\"
"""
response = get_completion(prompt)
print("Text 2 的总结:")
print(response)
```

    Text 2 的总结:
    未提供步骤。


### 1.4 Provide a few examples

"Few-shot" prompting means that before you ask the model to do the real task, you give the model one or two completed examples. The model then learns your needs and the output style you expect.

For example, in the sample below, we first give a grandparent and child dialogue sample. Then we ask the model to answer a question about "韧性" (resilience) in the same metaphorical style. This is a few-shot sample. It helps the model catch the tone and style we want quickly.

With few-shot samples, we can "warm up" the language model easily and get it ready for a new task. This is an efficient strategy to get the model started on a new task.


```python
prompt = f"""
您的任务是以一致的风格回答问题。

<孩子>: 请教我何为耐心。

<祖父母>: 挖出最深峡谷的河流源于一处不起眼的泉眼；最宏伟的交响乐从单一的音符开始；最复杂的挂毯以一根孤独的线开始编织。

<孩子>: 请教我何为韧性。
"""
response = get_completion(prompt)
print(response)
```

    <祖父母>: 韧性是一种坚持不懈的品质，就像一棵顽强的树在风雨中屹立不倒。它是面对困难和挑战时不屈不挠的精神，能够适应变化和克服逆境。韧性是一种内在的力量，让我们能够坚持追求目标，即使面临困难和挫折也能坚持不懈地努力。

## 2. Principle two: give the model time to think

When you design a prompt, it is very important to give the language model enough time to reason. A language model is like a person. It needs time to think and to solve a complex problem. If you make the language model rush to a conclusion, the result is often inaccurate. For example, if you want the language model to infer the topic of a book, a simple title and a one-sentence summary are not enough. This is like asking a person to solve a hard math problem in a very short time. Errors are hard to avoid.

Instead, we should guide the language model to think deeply through the prompt. We can ask it to list the different views on the problem first, explain the reasons for each view, and then give the final conclusion. When you add a step-by-step reasoning request to the prompt, the language model spends more time on logical thinking, and the output is more reliable and accurate.

In summary, giving the language model enough time to reason is a very important design principle in Prompt Engineering. It greatly improves the result of a language model on a complex problem. It is also the key to a high-quality prompt. A developer should leave room for the model to think, so the language model reaches its full potential.

### 2.1 Specify the steps required to complete a task


Next we show the effect of this strategy. We give a complex task, and we give a sequence of steps to complete it.

First we describe the story of Jack and Jill, and we give a prompt to do these operations. First, summarize the text delimited by triple backticks in one sentence. Second, translate the summary into English. Third, list each name in the English summary. Fourth, output a JSON object with these keys: English_summary and num_names. The output must be separated by line breaks.


```python
text = f"""
在一个迷人的村庄里，兄妹杰克和吉尔出发去一个山顶井里打水。\
他们一边唱着欢乐的歌，一边往上爬，\
然而不幸降临——杰克绊了一块石头，从山上滚了下来，吉尔紧随其后。\
虽然略有些摔伤，但他们还是回到了温馨的家中。\
尽管出了这样的意外，他们的冒险精神依然没有减弱，继续充满愉悦地探索。
"""
# example 1
prompt_1 = f"""
执行以下操作：
1-用一句话概括下面用三个反引号括起来的文本。
2-将摘要翻译成英语。
3-在英语摘要中列出每个人名。
4-输出一个 JSON 对象，其中包含以下键：english_summary，num_names。

请用换行符分隔您的答案。

Text:
```{text}```
"""
response = get_completion(prompt_1)
print("prompt 1:")
print(response)
```

    prompt 1:
    1-两个兄妹在山上打水时发生意外，但最终平安回家。
    2-In a charming village, siblings Jack and Jill set off to fetch water from a well on top of a hill. While singing joyfully, they climbed up, but unfortunately, Jack tripped on a stone and rolled down the hill, with Jill following closely behind. Despite some minor injuries, they made it back to their cozy home. Despite the mishap, their adventurous spirit remained undiminished as they continued to explore with delight.
    3-Jack, Jill
    4-{"english_summary": "In a charming village, siblings Jack and Jill set off to fetch water from a well on top of a hill. While singing joyfully, they climbed up, but unfortunately, Jack tripped on a stone and rolled down the hill, with Jill following closely behind. Despite some minor injuries, they made it back to their cozy home. Despite the mishap, their adventurous spirit remained undiminished as they continued to explore with delight.", "num_names": 2}


The output above still has a problem. For example, the key "姓名" (name) can be replaced with French. (Translator note: in the original English version, the task asks to translate from English to French, and the output of the third instruction step is 'Noms:', which is French for Name. This behavior is hard to predict and can cause problems for the export.)

So we improve the prompt. The first part of the prompt does not change, and at the same time we **specify the output format exactly**.


```python
prompt_2 = f"""
1-用一句话概括下面用<>括起来的文本。
2-将摘要翻译成英语。
3-在英语摘要中列出每个名称。
4-输出一个 JSON 对象，其中包含以下键：English_summary，num_names。

请使用以下格式：
文本：<要总结的文本>
摘要：<摘要>
翻译：<摘要的翻译>
名称：<英语摘要中的名称列表>
输出 JSON：<带有 English_summary 和 num_names 的 JSON>

Text: <{text}>
"""
response = get_completion(prompt_2)
print("\nprompt 2:")
print(response)
```

    
    prompt 2:
    Summary: 在一个迷人的村庄里，兄妹杰克和吉尔在山顶井里打水时发生了意外，但他们的冒险精神依然没有减弱，继续充满愉悦地探索。
    
    Translation: In a charming village, siblings Jack and Jill set off to fetch water from a well on top of a hill. Unfortunately, Jack tripped on a rock and tumbled down the hill, with Jill following closely behind. Despite some minor injuries, they made it back home safely. Despite the mishap, their adventurous spirit remained strong as they continued to explore joyfully.
    
    Names: Jack, Jill
    
    JSON Output: {"English_summary": "In a charming village, siblings Jack and Jill set off to fetch water from a well on top of a hill. Unfortunately, Jack tripped on a rock and tumbled down the hill, with Jill following closely behind. Despite some minor injuries, they made it back home safely. Despite the mishap, their adventurous spirit remained strong as they continued to explore joyfully.", "num_names": 2}

### 2.2 Instruct the model to find its own solution before it reaches a conclusion

When you design a prompt, you can also get a better result by telling the language model clearly to think on its own.

For example, suppose we want the language model to decide whether the solution to a math problem is correct. It is not enough to give only the problem and the solution. The language model may rush to a wrong decision.

Instead, we can ask the language model in the prompt to try to solve the problem first and find its own solution. Then it compares its solution with the given solution and decides on correctness. This way, the language model thinks on its own first, and it understands the problem more deeply, so it makes a more accurate decision.

Next we give a problem and a solution from a student, and we ask the model to decide whether the solution is correct:


```python
prompt = f"""
判断学生的解决方案是否正确。

问题:
我正在建造一个太阳能发电站，需要帮助计算财务。

    土地费用为 100美元/平方英尺
    我可以以 250美元/平方英尺的价格购买太阳能电池板
    我已经谈判好了维护合同，每年需要支付固定的10万美元，并额外支付每平方英尺10美元
    作为平方英尺数的函数，首年运营的总费用是多少。

学生的解决方案：
设x为发电站的大小，单位为平方英尺。
费用：

    土地费用：100x
    太阳能电池板费用：250x
    维护费用：100,000美元+100x
    总费用：100x+250x+100,000美元+100x=450x+100,000美元
"""
response = get_completion(prompt)
print(response)
```

    学生的解决方案是正确的。他正确地计算了土地费用、太阳能电池板费用和维护费用，并将它们相加得到了总费用。


But note that the student's solution is in fact wrong. (*The maintenance cost term 100x should be 10x, and the total cost 450x should be 360x*)

We can solve this problem by telling the model to find its own solution first.

In the next prompt, we ask the model to solve the problem on its own first. Then it compares its own solution with the student's solution, and decides whether the student's solution is correct. At the same time, we set the output format. When you split a task into parts and make the steps clear, the model has more time to think, and sometimes you get a more accurate result. In this example, the student's answer is wrong. But if we do not ask the model to calculate first, it may be misled and think the student is correct.


```python
prompt = f"""
请判断学生的解决方案是否正确，请通过如下步骤解决这个问题：

步骤：

    首先，自己解决问题。
    然后将您的解决方案与学生的解决方案进行比较，对比计算得到的总费用与学生计算的总费用是否一致，并评估学生的解决方案是否正确。
    在自己完成问题之前，请勿决定学生的解决方案是否正确。

使用以下格式：

    问题：问题文本
    学生的解决方案：学生的解决方案文本
    实际解决方案和步骤：实际解决方案和步骤文本
    学生计算的总费用：学生计算得到的总费用
    实际计算的总费用：实际计算出的总费用
    学生计算的费用和实际计算的费用是否相同：是或否
    学生的解决方案和实际解决方案是否相同：是或否
    学生的成绩：正确或不正确

问题：

    我正在建造一个太阳能发电站，需要帮助计算财务。 
    - 土地费用为每平方英尺100美元
    - 我可以以每平方英尺250美元的价格购买太阳能电池板
    - 我已经谈判好了维护合同，每年需要支付固定的10万美元，并额外支付每平方英尺10美元;

    作为平方英尺数的函数，首年运营的总费用是多少。

学生的解决方案：

    设x为发电站的大小，单位为平方英尺。
    费用：
    1. 土地费用：100x美元
    2. 太阳能电池板费用：250x美元
    3. 维护费用：100,000+100x=10万美元+10x美元
    总费用：100x美元+250x美元+10万美元+100x美元=450x+10万美元

实际解决方案和步骤：
"""
response = get_completion(prompt)
print(response)
```

    实际解决方案和步骤：
    
        1. 土地费用：每平方英尺100美元，所以总费用为100x美元。
        2. 太阳能电池板费用：每平方英尺250美元，所以总费用为250x美元。
        3. 维护费用：固定费用为10万美元，额外费用为每平方英尺10美元，所以总费用为10万美元+10x美元。
        4. 总费用：将上述三项费用相加，得到总费用为100x美元+250x美元+10万美元+10x美元=360x+10万美元。
    
    学生计算的总费用：450x+10万美元
    实际计算的总费用：360x+10万美元
    学生计算的费用和实际计算的费用是否相同：否
    学生的解决方案和实际解决方案是否相同：否
    学生的成绩：不正确

## 3. Limitations

**When you develop an application for a large model, always remember:**


**False knowledge**: sometimes the model generates knowledge that looks real but is in fact made up.

When you develop and use a language model, you must watch for the risk that it generates false information. The model does large-scale pretraining and has rich knowledge, but in fact it does not *completely* remember the information it saw. It cannot judge the limits of its own knowledge accurately, so it may make a wrong inference. If you ask a language model to describe a product that does not exist, it may build plausible details on its own. This is called "hallucination", and it is a big weakness of language models.

The example below shows a hallucination of a large model. We ask for information about the *GT Watch sports watch* that Huawei makes. In fact, the company is real, but the product is made up. The model provides the made-up knowledge in a very serious way, and it is very misleading.


```python
prompt = f"""
告诉我华为公司生产的GT Watch运动手表的相关信息
"""
response = get_completion(prompt)
print(response)
```

    华为公司生产的GT Watch运动手表是一款智能手表，具有多种功能和特点。以下是相关信息：
    
    1. 设计和外观：GT Watch采用圆形表盘设计，具有精致的外观和高质量的材料制造。它有多种颜色和表带选择，可以根据个人喜好进行定制。
    
    2. 显示屏：GT Watch配备了1.39英寸的AMOLED显示屏，具有高清分辨率和良好的可视性。用户可以通过触摸屏幕进行操作和导航。
    
    3. 运动追踪：GT Watch具有全天候的运动追踪功能，可以监测用户的步数、跑步距离、卡路里消耗和心率等数据。它还支持多种运动模式，如跑步、骑行、游泳等。
    
    4. 健康监测：GT Watch可以监测用户的心率、血氧饱和度和睡眠质量等健康指标。它还提供健康建议和提醒，帮助用户保持良好的健康状态。
    
    5. 通知和连接：GT Watch可以与用户的手机进行连接，通过蓝牙技术实现通知推送和电话提醒。用户可以在手表上查看短信、电话和社交媒体通知，无需拿出手机。
    
    6. 长续航时间：GT Watch具有较长的续航时间，一次充电可以使用数天。它还支持快速充电技术，可以在短时间内充满电。
    
    7. 其他功能：GT Watch还具有其他功能，如天气预报、闹钟、计时器、计步器等。它还支持NFC支付和音乐控制等便利功能。
    
    总体而言，华为GT Watch是一款功能强大、外观精致的智能运动手表，适合那些注重健康和运动的用户使用。


The "hallucination" problem, where a language model generates false information, is a risk that needs close attention when you use and develop a language model. Hallucinated information is often hard to tell apart from the truth, so a developer must watch for it and avoid it as much as possible.

Right now, OpenAI and other companies are actively researching solutions for the hallucination problem. Before the technology improves further, a developer can reduce the chance of hallucination through prompt design. For example, you can ask the language model to quote the exact sentences from the text first, and then give the answer. This lets you track the source of the information and lowers the risk of false content.

In summary, the hallucination problem of a language model affects the reliability and safety of an application. A developer must understand this weakness (note: as of July 2023) and use measures such as prompt improvement to reduce it, so they build a more trustworthy language model application. This is also one of the important directions for the future of language models.

**Note**:
  
A note about the backslash. In this course, we use a backslash `\` to fit the text to the screen and make it easier to read, and we do not use a newline character `\n`. GPT-3 is not affected by newline characters. But when you call other large models, you must think about whether a newline character affects the model performance.

## 4. Original English prompts

**1.1 Use delimiters to show the different parts of the input clearly**


```python
text = f"""
You should express what you want a model to do by \ 
providing instructions that are as clear and \ 
specific as you can possibly make them. \ 
This will guide the model towards the desired output, \ 
and reduce the chances of receiving irrelevant \ 
or incorrect responses. Don't confuse writing a \ 
clear prompt with writing a short prompt. \ 
In many cases, longer prompts provide more clarity \ 
and context for the model, which can lead to \ 
more detailed and relevant outputs.
"""
prompt = f"""
Summarize the text delimited by triple backticks \ 
into a single sentence.
```{text}```
"""
response = get_completion(prompt)
print(response)
```

    To guide a model towards the desired output and reduce irrelevant or incorrect responses, it is important to provide clear and specific instructions, which can be achieved through longer prompts that offer more clarity and context.


**1.2 Ask for a structured output**


```python
prompt = f"""
Generate a list of three made-up book titles along \ 
with their authors and genres. 
Provide them in JSON format with the following keys: 
book_id, title, author, genre.
"""
response = get_completion(prompt)
print(response)

```

    {
      "books": [
        {
          "book_id": 1,
          "title": "The Enigma of Elysium",
          "author": "Evelyn Sinclair",
          "genre": "Mystery"
        },
        {
          "book_id": 2,
          "title": "Whispers in the Wind",
          "author": "Nathaniel Blackwood",
          "genre": "Fantasy"
        },
        {
          "book_id": 3,
          "title": "Echoes of the Past",
          "author": "Amelia Hart",
          "genre": "Romance"
        }
      ]
    }


**1.3 Ask the model to check whether conditions are satisfied**


```python
text_1 = f"""
Making a cup of tea is easy! First, you need to get some \ 
water boiling. While that's happening, \ 
grab a cup and put a tea bag in it. Once the water is \ 
hot enough, just pour it over the tea bag. \ 
Let it sit for a bit so the tea can steep. After a \ 
few minutes, take out the tea bag. If you \ 
like, you can add some sugar or milk to taste. \ 
And that's it! You've got yourself a delicious \ 
cup of tea to enjoy.
"""
prompt = f"""
You will be provided with text delimited by triple quotes. 
If it contains a sequence of instructions, \ 
re-write those instructions in the following format:

Step 1 - ...
Step 2 - …
…
Step N - …

If the text does not contain a sequence of instructions, \ 
then simply write \"No steps provided.\"

\"\"\"{text_1}\"\"\"
"""
response = get_completion(prompt)
print("Completion for Text 1:")
print(response)
```

    Completion for Text 1:
    Step 1 - Get some water boiling.
    Step 2 - Grab a cup and put a tea bag in it.
    Step 3 - Once the water is hot enough, pour it over the tea bag.
    Step 4 - Let it sit for a bit so the tea can steep.
    Step 5 - After a few minutes, take out the tea bag.
    Step 6 - If you like, add some sugar or milk to taste.
    Step 7 - Enjoy your delicious cup of tea.



```python
text_2 = f"""
The sun is shining brightly today, and the birds are \
singing. It's a beautiful day to go for a \ 
walk in the park. The flowers are blooming, and the \ 
trees are swaying gently in the breeze. People \ 
are out and about, enjoying the lovely weather. \ 
Some are having picnics, while others are playing \ 
games or simply relaxing on the grass. It's a \ 
perfect day to spend time outdoors and appreciate the \ 
beauty of nature.
"""
prompt = f"""You will be provided with text delimited by triple quotes. 
If it contains a sequence of instructions, \ 
re-write those instructions in the following format:
Step 1 - ...
Step 2 - …
…
Step N - …

If the text does not contain a sequence of instructions, \ 
then simply write \"No steps provided.\"

\"\"\"{text_2}\"\"\"
"""
response = get_completion(prompt)
print("Completion for Text 2:")
print(response)
```

    Completion for Text 2:
    No steps provided.


**1.4 Provide a few examples** (Few-shot prompting)


```python
prompt = f"""
Your task is to answer in a consistent style.

<child>: Teach me about patience.

<grandparent>: The river that carves the deepest \ 
valley flows from a modest spring; the \ 
grandest symphony originates from a single note; \ 
the most intricate tapestry begins with a solitary thread.

<child>: Teach me about resilience.
"""
response = get_completion(prompt)
print(response)
```

    <grandparent>: Resilience is like a mighty oak tree that withstands the strongest storms, bending but never breaking. It is the unwavering determination to rise again after every fall, and the ability to find strength in the face of adversity. Just as a diamond is formed under immense pressure, resilience is forged through challenges and hardships, making us stronger and more resilient in the process.


**2.1 Specify the steps required to complete a task**


```python
text = f"""
In a charming village, siblings Jack and Jill set out on \ 
a quest to fetch water from a hilltop \ 
well. As they climbed, singing joyfully, misfortune \ 
struck—Jack tripped on a stone and tumbled \ 
down the hill, with Jill following suit. \ 
Though slightly battered, the pair returned home to \ 
comforting embraces. Despite the mishap, \ 
their adventurous spirits remained undimmed, and they \ 
continued exploring with delight.
"""
# example 1
prompt_1 = f"""
Perform the following actions: 
1 - Summarize the following text delimited by triple \
backticks with 1 sentence.
2 - Translate the summary into French.
3 - List each name in the French summary.
4 - Output a json object that contains the following \
keys: french_summary, num_names.

Separate your answers with line breaks.

Text:
```{text}```
"""
response = get_completion(prompt_1)
print("Completion for prompt 1:")
print(response)
```

    Completion for prompt 1:
    1 - Jack and Jill, siblings, go on a quest to fetch water from a hilltop well, but encounter misfortune when Jack trips on a stone and tumbles down the hill, with Jill following suit, yet they return home and remain undeterred in their adventurous spirits.
    
    2 - Jack et Jill, frère et sœur, partent en quête d'eau d'un puits au sommet d'une colline, mais rencontrent un malheur lorsque Jack trébuche sur une pierre et dévale la colline, suivi par Jill, pourtant ils rentrent chez eux et restent déterminés dans leur esprit d'aventure.
    
    3 - Jack, Jill
    
    4 - {
      "french_summary": "Jack et Jill, frère et sœur, partent en quête d'eau d'un puits au sommet d'une colline, mais rencontrent un malheur lorsque Jack trébuche sur une pierre et dévale la colline, suivi par Jill, pourtant ils rentrent chez eux et restent déterminés dans leur esprit d'aventure.",
      "num_names": 2
    }



```python
prompt_2 = f"""
Your task is to perform the following actions: 
1 - Summarize the following text delimited by <> with 1 sentence.
2 - Translate the summary into French.
3 - List each name in the French summary.
4 - Output a json object that contains the 
following keys: french_summary, num_names.

Use the following format:
Text: <text to summarize>
Summary: <summary>
Translation: <summary translation>
Names: <list of names in French summary>
Output JSON: <json with summary and num_names>

Text: <{text}>
"""
response = get_completion(prompt_2)
print("\nCompletion for prompt 2:")
print(response)
```

    
    Completion for prompt 2:
    Summary: Jack and Jill, siblings from a charming village, go on a quest to fetch water from a hilltop well, but encounter misfortune when Jack trips on a stone and tumbles down the hill, with Jill following suit, yet they remain undeterred and continue exploring with delight.
    
    Translation: Jack et Jill, frère et sœur d'un charmant village, partent en quête d'eau d'un puits au sommet d'une colline, mais rencontrent un malheur lorsque Jack trébuche sur une pierre et dévale la colline, suivi par Jill, pourtant ils restent déterminés et continuent à explorer avec joie.
    
    Names: Jack, Jill
    
    Output JSON: 
    {
      "french_summary": "Jack et Jill, frère et sœur d'un charmant village, partent en quête d'eau d'un puits au sommet d'une colline, mais rencontrent un malheur lorsque Jack trébuche sur une pierre et dévale la colline, suivi par Jill, pourtant ils restent déterminés et continuent à explorer avec joie.",
      "num_names": 2
    }


**2.2 Instruct the model to find its own solution before it reaches a conclusion**


```python
prompt = f"""
Determine if the student's solution is correct or not.

Question:
I'm building a solar power installation and I need \
 help working out the financials. 
- Land costs $100 / square foot
- I can buy solar panels for $250 / square foot
- I negotiated a contract for maintenance that will cost \ 
me a flat $100k per year, and an additional $10 / square \
foot
What is the total cost for the first year of operations 
as a function of the number of square feet.

Student's Solution:
Let x be the size of the installation in square feet.
Costs:
1. Land cost: 100x
2. Solar panel cost: 250x
3. Maintenance cost: 100,000 + 100x
Total cost: 100x + 250x + 100,000 + 100x = 450x + 100,000
"""
response = get_completion(prompt)
print(response)
```

    The student's solution is correct. They correctly identified the costs for land, solar panels, and maintenance, and calculated the total cost for the first year of operations as a function of the number of square feet.



```python
prompt = f"""
Your task is to determine if the student's solution \
is correct or not.
To solve the problem do the following:
- First, work out your own solution to the problem. 
- Then compare your solution to the student's solution \ 
and evaluate if the student's solution is correct or not. 
Don't decide if the student's solution is correct until 
you have done the problem yourself.

Use the following format:
Question:
```
question here
```
Student's solution:
```
student's solution here
```
Actual solution:
```
steps to work out the solution and your solution here
```
Is the student's solution the same as actual solution \
just calculated:
```
yes or no
```
Student grade:
```
correct or incorrect
```

Question:
```
I'm building a solar power installation and I need help \
working out the financials. 
- Land costs $100 / square foot
- I can buy solar panels for $250 / square foot
- I negotiated a contract for maintenance that will cost \
me a flat $100k per year, and an additional $10 / square \
foot
What is the total cost for the first year of operations \
as a function of the number of square feet.
``` 
Student's solution:
```
Let x be the size of the installation in square feet.
Costs:
1. Land cost: 100x
2. Solar panel cost: 250x
3. Maintenance cost: 100,000 + 100x
Total cost: 100x + 250x + 100,000 + 100x = 450x + 100,000
```
Actual solution:
"""
response = get_completion(prompt)
print(response)
```

    To calculate the total cost for the first year of operations, we need to add up the costs of land, solar panels, and maintenance.
    
    1. Land cost: $100 / square foot
    The cost of land is $100 multiplied by the number of square feet.
    
    2. Solar panel cost: $250 / square foot
    The cost of solar panels is $250 multiplied by the number of square feet.
    
    3. Maintenance cost: $100,000 + $10 / square foot
    The maintenance cost is a flat fee of $100,000 per year, plus $10 multiplied by the number of square feet.
    
    Total cost: Land cost + Solar panel cost + Maintenance cost
    
    So the actual solution is:
    Total cost = (100 * x) + (250 * x) + (100,000 + (10 * x))
    
    Is the student's solution the same as the actual solution just calculated:
    No
    
    Student grade:
    Incorrect


**3.1 Hallucination**


```python
prompt = f"""
Tell me about AeroGlide UltraSlim Smart Toothbrush by Boie
"""
response = get_completion(prompt)
print(response)
```

    The AeroGlide UltraSlim Smart Toothbrush by Boie is a technologically advanced toothbrush designed to provide a superior brushing experience. Boie is a company known for its innovative oral care products, and the AeroGlide UltraSlim Smart Toothbrush is no exception.
    
    One of the standout features of this toothbrush is its ultra-slim design. The brush head is only 2mm thick, making it much thinner than traditional toothbrushes. This slim profile allows for better access to hard-to-reach areas of the mouth, ensuring a thorough and effective clean.
    
    The AeroGlide UltraSlim Smart Toothbrush also incorporates smart technology. It connects to a mobile app via Bluetooth, allowing users to track their brushing habits and receive personalized recommendations for improving their oral hygiene routine. The app provides real-time feedback on brushing technique, duration, and coverage, helping users to achieve optimal oral health.
    
    The toothbrush features soft, antimicrobial bristles made from a durable thermoplastic elastomer. These bristles are gentle on the gums and teeth, while also being effective at removing plaque and debris. The antimicrobial properties help to keep the brush head clean and hygienic between uses.
    
    Another notable feature of the AeroGlide UltraSlim Smart Toothbrush is its long battery life. It can last up to 30 days on a single charge, making it convenient for travel or everyday use without the need for frequent recharging.
    
    Overall, the AeroGlide UltraSlim Smart Toothbrush by Boie offers a combination of advanced technology, slim design, and effective cleaning capabilities. It is a great option for those looking to upgrade their oral care routine and achieve a healthier smile.
