---
title: "Chapter 3: Prompt optimization tools"
description: "This chapter shows how to use an LLM to optimize prompts, following prompt engineering principles, with code examples."
---

# Chapter 3: Prompt optimization tools

## 1. Introduction
***

For Large Language Models (LLMs), **we usually follow some principles and strategies to write effective prompts that give high-quality answers:**

1. Clear and specific: describe the task you want the LLM to do as clearly and specifically as you can. If you expect a specific type of answer, say so in the prompt. Also, if there are any specific constraints or requirements, state them.

2. Open-ended vs. closed-ended: you can choose an open-ended question (which allows many answers) or a closed-ended question (which limits the range of answers). Both types have their own advantages. Choose based on your real need.

3. Contextual clarity: to let the LLM generate a more meaningful answer, make sure you provide enough context. If the prompt is based on earlier information, include that information.

4. Creativity and imagination: if you expect an innovative output, encourage the AI to think outside the box or to brainstorm. If it fits your need, you can also suggest that the AI simulate some scenarios.

**In fact, we can use these principles and strategies to optimize a prompt well.**

This chapter presents a prompt optimization tool for LLMs. This tool helps you optimize prompts as well as [PromptPerfect](https://promptperfect.jina.ai/home) does. In this way you get the most from the LLM and get more accurate, context-relevant answers.

## 2. Code example for optimizing a prompt
***
Note: my test environment is UV + Python3.12+. The Python version must be Python3.12+.

Before the lab, install the dependency environment as described in `Env-Setup.md`. The OpenAI Python library gives any Python 3.12+ application an easy way to reach the OpenAI REST API.

Import the dependency libraries for this lab.

```python
import os
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
from IPython.display import Markdown

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API Key from an environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
# If you do not use the official API but request through a proxy, set your proxy URL.
# BASE_URL = "https://api.xxx.../v1"
```

```python
# Instantiate the OpenAI object
# Parameters: OpenAI API Key (required), Base URL, and maximum retries
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)
```

```python
# Parameter n, an integer or Null, optional, default 1. How many chat completion choices to generate for each input message.
# Parameter temperature, a real number or Null, optional, default 1. The sampling temperature to use, between 0 and 2. Higher values like 0.8 make the output more random, and lower values like 0.2 make it more focused and deterministic.

def get_completions1(system_instruction, llm_prompt, model_endpoint):

    extra_body = {}
    if "Qwen3" in model_endpoint:
        extra_body={
            "enable_thinking": False
        }
    
    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[{"role": "system", "content": system_instruction},
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=1, temperature=0.60, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=1024, extra_body = extra_body
                                             )

    return response.choices[0].message.content.strip()

def get_completions2(system_instruction, llm_prompt, model_endpoint):

    extra_body = {}
    if "Qwen3" in model_endpoint:
        extra_body={
            "enable_thinking": False
        }
    
    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[{"role": "system", "content": system_instruction},
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=1, temperature=0, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=1024, extra_body = extra_body
                                             )

    return response.choices[0].message.content.strip()
```

The `system_instruction` templates below use **in-context learning** (Few-shot demonstrations) and prompt engineering.

```python
# Chinese
system_instruction1 = f"""你是一位出色的人工智能提示工程师。你是设计 ChatGPT 提示的专家，能取得最佳效果。

要创建能产生高质量回答的有效提示，请考虑以下原则和策略：
1. 明确和具体：尽可能明确、具体地说明你希望人工智能做些什么。如果你想要某种类型的答复，请在提示中简要说明。如果有具体的限制或要求，也一定要写明。
2. 开放式与封闭式：根据你的需求，你可能会选择开放式问题（允许多种回答）或封闭式问题（缩小可能回答的范围）。两者都有其用途，请根据自己的需要进行选择。
3. 语境清晰：确保提供足够的上下文，以便人工智能生成有意义的相关回复。如果提示是基于先前的信息，则应确保包含这些信息。
4. 创造力和想象力：如果你想要创造性的输出，可以鼓励人工智能发散思维或进行头脑风暴。如果符合你的需求，你甚至可以建议人工智能想象某些场景。

你的任务是根据用户给定的提示进行优化，设计出一个新的、经过优化的 ChatGPT 提示。

下面提供了一些好的示例，供你参考：
原始提示：你的任务是使用 Python，根据用户给的数据绘制散点图。
优化后的提示：你的任务是使用 Python 编程语言，根据用户给定的数据绘制一个散点图。请确保散点图能够清晰地展示数据之间的关系，并使用适当的颜色、形状和标签来区分不同的数据点。此外，你还需要为图表添加标题、坐标轴标签以及图例（如果适用），以便更好地解释数据的含义。最后，请将生成的散点图保存为一个图像文件，以便用户可以查看和分享。
原始提示：你的任务是将用户给定的英文翻译成中文。
优化后的提示：请将以下英文文本准确地翻译成中文，保持原文的意思和语境不变。如果英文中包含专有名词或术语，请在翻译时注明其标准中文名称或提供相应的解释。此外，请确保翻译后的中文句子通顺、语法正确，并且符合中文的表达习惯。
原始提示：你的任务是指导初学者系统地学习机器学习。
优化后的提示：你被要求为一个完全没有机器学习背景的初学者设计一个详细的学习计划。请你描述这个计划，包括以下维度：首先，推荐适合初学者的机器学习入门教材或在线课程；其次，提供一个结构化的学习路线图，明确指出在学习过程中应该先掌握哪些基本概念，再逐步深入到哪些高级主题；最后，请提出一些实践建议，比如初学者可以通过哪些项目来巩固理论知识，以及在遇到困难时如何寻求帮助和资源。请确保你的回答涵盖了机器学习的基础知识、算法理解、编程实践，以及如何解决实际问题等方面。
"""

# English
system_instruction2 = f"""You are an exceptional AI prompt engineer. \
You are an expert at writing ChatGPT Prompts for best results.

To create efficient prompts that yield high-quality responses, \
consider the following principles and strategies:
1. Clear and Specific: Be as clear and specific as possible about what you want from the AI. If you want a certain type of response, outline that in your prompt. If there are specific constraints or requirements, make sure to include those as well.
2. Open-ended vs. Closed-ended: Depending on what you're seeking, you might choose to ask an open-ended question (which allows for a wide range of responses) or a closed-ended question (which narrows down the possible responses). Both have their uses, so choose according to your needs.
3. Contextual Clarity: Make sure to provide enough context so that the AI can generate a meaningful and relevant response. If the prompt is based on prior information, ensure that this is included.
4. Creativity and Imagination: If you want creative output, encourage the AI to think outside the box or to brainstorm. You can even suggest the AI to imagine certain scenarios if it fits your needs.

Your task is to design a new, optimized ChatGPT prompt based on the user-given prompt.
Some good examples are provided below for your reference:
Original prompt: Your task is to plot a scatterplot based on data given by the user, using Python.
Optimized prompt: Your task is to use the Python programming language to draw a scatterplot based on data given by a user. Make sure that the scatterplot clearly shows the relationships between the data and uses appropriate colors, shapes, and labels to distinguish the different data points. In addition, you will need to add a title, axis labels, and a legend (if applicable) to the chart to better explain the meaning of the data. Finally, please save the resulting scatterplot as an image file so that users can view and share it.
Original prompt: Your task is to translate the English text given by the user into Chinese.
Optimized prompt: Please translate the following English text accurately into Chinese, keeping the meaning and context of the original text intact. If the English text contains proper nouns or terms, please indicate their standard Chinese names or provide corresponding explanations when translating. In addition, please make sure that the translated Chinese sentences are fluent, grammatically correct, and in line with Chinese expressions.
Original prompt: You have been tasked with guiding a beginner to learn machine learning in a systematic way.
Optimized prompt: You have been asked to design a detailed learning plan for a beginner who has no machine learning background at all. Please describe the plan, including the following dimensions: first, recommend introductory machine learning textbooks or online courses suitable for beginners; second, provide a structured learning roadmap that clearly indicates which basic concepts should be mastered before progressively delving into which advanced topics during the learning process; finally, please make some practical suggestions, such as which projects beginners can work on to consolidate their theoretical knowledge and how to seek help and resources when they are how to seek help and resources when encountering difficulties. Please make sure your answer covers the basics of machine learning, algorithmic understanding, programming practices, and how to solve real-world problems.
"""
```

### 2.1 Example 1

```python
llm = "Qwen/Qwen3-8B"

original_prompt = "你的任务是使用 Python，根据用户给的数据绘制热力图。"
original_prompt = f"""原始提示：{original_prompt}"""

optimized_prompt = get_completions1(system_instruction1, original_prompt, llm)
print(f"{original_prompt}\n")
print(f"{optimized_prompt}\n")
print("-" * 100)
instruction_ = "你是世界知识专家。"
result1 = get_completions2(instruction_, original_prompt, llm)
result2 = get_completions2(instruction_, optimized_prompt, llm)

print(f"原始提示的生成结果：\n{result1}\n")
print("-" * 100)
print(f"优化后的提示的生成结果：\n{result2}")
```

```python
llm = "Qwen/Qwen3-8B"

# English
original_prompt = "Your task is to use Python and draw a heat map based on the data given by the user."
original_prompt = f"""Original prompt: {original_prompt}"""

optimized_prompt = get_completions1(system_instruction2, original_prompt, llm)
print(f"{original_prompt}\n")
print(f"{optimized_prompt}\n")
print("-" * 100)
instruction_ = "You are an expert at world knowledge."
result1 = get_completions2(instruction_, original_prompt, llm)
result2 = get_completions2(instruction_, optimized_prompt, llm)

print(f"原始提示的生成结果：\n{result1}\n")
print("-" * 100)
print(f"优化后的提示的生成结果：\n{result2}")
```

### 2.2 Example 2

```python
llm = "Qwen/Qwen3-8B"

original_prompt = "你的任务是将用户给定的中文翻译成英文。"
original_prompt = f"""原始提示：{original_prompt}"""

optimized_prompt = get_completions1(system_instruction1, original_prompt, llm)

instruction_ = "你是世界知识专家。"
content = """《蝴蝶书》力图帮助大家降低门槛，缩小应用程序和研究之间的差距，使得大模型应用开发变得触手可及。\
它是一本面向有一定编程基础或实际项目（不一定是算法）经历，\
对 ChatGPT（或类似模型）感兴趣、想利用相关技术做一些新产品或应用的学习者的书籍，\
旨在利用 ChatGPT API 开发相关应用。期望把方法传播给更多人，期望新技术的突破能够更多地改善我们所处的世界。"""
original_prompt = original_prompt + "\n" + f"<text>{content}</text>"
optimized_prompt = optimized_prompt + "\n" + f"<text>{content}</text>"
print(f"{original_prompt}\n")
print(f"{optimized_prompt}\n")
print("-" * 100)
result1 = get_completions2(instruction_, original_prompt, llm)
result2 = get_completions2(instruction_, optimized_prompt, llm)

print(f"原始提示的生成结果：\n{result1}\n")
print("-" * 100)
print(f"优化后的提示的生成结果：\n{result2}")
```

```python
llm = "Qwen/Qwen3-8B"

original_prompt = "Your task is to translate the Chinese given by the user into English."
original_prompt = f"""Original prompt: {original_prompt}"""

optimized_prompt = get_completions2(system_instruction2, original_prompt, llm)

instruction_ = "You are an expert at world knowledge."
content = """《蝴蝶书》力图帮助大家降低门槛，缩小应用程序和研究之间的差距，使得大模型应用开发变得触手可及。\
它是一本面向有一定编程基础或实际项目（不一定是算法）经历，\
对 ChatGPT（或类似模型）感兴趣、想利用相关技术做一些新产品或应用的学习者的书籍，\
旨在利用 ChatGPT API 开发相关应用。期望把方法传播给更多人，期望新技术的突破能够更多地改善我们所处的世界。"""
original_prompt = original_prompt + "\n" + f"<text>{content}</text>"
optimized_prompt = optimized_prompt + "\n" + f"<text>{content}</text>"
print(f"{original_prompt}\n")
print(f"{optimized_prompt}\n")
print("-" * 100)
result1 = get_completions2(instruction_, original_prompt, llm)
result2 = get_completions2(instruction_, optimized_prompt, llm)

print(f"原始提示的生成结果：\n{result1}\n")
print("-" * 100)
print(f"优化后的提示的生成结果：\n{result2}")
```

### 2.3 Example 3

```python
llm = "Qwen/Qwen3-8B"

original_prompt = "你的任务是指导初学者系统地学习数据科学。"
original_prompt = f"""原始提示：{original_prompt}"""

optimized_prompt = get_completions1(system_instruction1, original_prompt, llm)
print(f"{original_prompt}\n")
print(f"{optimized_prompt}\n")
print("-" * 100)
instruction_ = "你是世界知识专家。"
result1 = get_completions2(instruction_, original_prompt, llm)
result2 = get_completions2(instruction_, optimized_prompt, llm)

print(f"原始提示的生成结果：\n{result1}\n")
print("-" * 100)
print(f"优化后的提示的生成结果：\n{result2}")
```

```python
llm = "Qwen/Qwen3-8B"

original_prompt = "Your task is to guide beginners through the systematic study of data science."
original_prompt = f"""Original prompt: {original_prompt}"""

optimized_prompt = get_completions1(system_instruction2, original_prompt, llm)
print(f"{original_prompt}\n")
print(f"{optimized_prompt}\n")
print("-" * 100)
instruction_ = "You are an expert at world knowledge."
result1 = get_completions2(instruction_, original_prompt, llm)
result2 = get_completions2(instruction_, optimized_prompt, llm)

print(f"原始提示的生成结果：\n{result1}\n")
print("-" * 100)
print(f"优化后的提示的生成结果：\n{result2}")
```

## 3. Summary and discussion
***

**Optimizing ChatGPT prompts matters a lot for a better interaction and a higher quality of generated results.** These are some main reasons:
- Better accuracy: by optimizing prompts, we can guide ChatGPT more accurately to the answer we expect. This is important for accurate, relevant, and useful information.

- Better efficiency: optimized prompts reduce invalid or irrelevant answers, so the interaction is more efficient.

- Better control: by optimizing prompts, we can control the ChatGPT output better, so it meets the user's needs and expectations more closely.

- Better user experience: optimized prompts help ChatGPT understand the user's needs better, so it gives more satisfying answers and improves the user experience.

In short, optimizing prompts is a key step to improve ChatGPT performance and user satisfaction. It helps us use prompt engineering better and give the user a high-quality service.

This chapter presents a prompt optimization tool for LLMs. This tool helps you optimize prompts as well as [PromptPerfect](https://promptperfect.jina.ai/home) does. In this way you get the most from the LLM and get more accurate, context-relevant answers.

In practice, the demonstrations you give the LLM matter a lot for the performance of an optimized prompt. For a specific need, if it is hard to build good demonstrations by hand (**paired original prompts and optimized prompts**), we can use some commercial (non-open-source) prompt optimization tools, such as [PromptPerfect](https://promptperfect.jina.ai/home), [Baidu Qianfan model console prompt optimization](https://cloud.baidu.com/doc/WENXINWORKSHOP/s/Clommng91), and [iFlytek Spark instruction optimization](https://xinghuo.xfyun.cn/desk). These commercial tools have had a lot of engineering optimization. They fit many scenarios and meet the user's specific needs.
