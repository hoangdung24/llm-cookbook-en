---
title: "Chapter 4: ReAct, reasoning and acting"
description: "This chapter explains the ReAct framework, which joins reasoning and acting, with code examples that use search and math tools."
---

# Chapter 4: ReAct, reasoning and acting

## 1. Introduction
***

Large Language Models (LLMs) such as GPT-3.5 Turbo and GPT-4 already show strong ability in language understanding and interactive decision tasks. But before ReAct, LLM ability in reasoning (such as chain of thought prompting) and in acting (such as action plan generation) was studied and used in isolation. (Now research on LLMs and LLM-based agents is growing fast.)

ReAct was the first to answer this question: when these two basic abilities are joined, what happens?

![image.png](/images/nb/12-advanced-prompting/4-1.png)

Source of the figure above: https://react-lm.github.io/

This chapter explains the ReAct framework in detail. ReAct is a short form of Reason and Action, **ReAct = Reason + Action**. We explain the key principles in detail and give real code examples. In this way the reader can fully understand the key principles of ReAct and its real use. After this chapter you will be able to understand and apply the ReAct framework in a more professional and accurate way.

## 2. Key points of the ReAct framework
***

### 2.1 Key principles of ReAct

When we humans do something, we first think (reason) and then do (act), right? For example, if you want to build with blocks, you may first think about what kind of block structure you want and what colors of blocks you need. Then you go and find those blocks and start building. This is human intelligence: we join thinking and doing closely.

Now there is a method called ReAct. It wants to model this human intelligence of joining thinking and doing inside a computer. It makes the computer first think (generate reasoning text) and then do (retrieve information or call a tool). In this way the computer can answer questions better and adapt better to a complex environment.

It is like playing a new game. You may first think about the rules and then play. If new situations appear in the game, you can adjust your actions based on your earlier thoughts. This is the core idea of the ReAct method. It lets the computer think first and then do, like humans, and so complete the task better.

### 2.2 ReAct prompt design

One key point of ReAct prompt design is the few-shot task-solving trajectory. **Its core is to make full use of in-context learning and to give good demonstrations**. These trajectories contain human-written text reasoning and action sequences, plus the observations of the related action environment. Here is an example ReAct prompt (from the paper):

```python
问题 科罗拉多造山带东部区域延伸到的区域的海拔范围是多少？

思考 1 我需要搜索科罗拉多造山带，找到科罗拉多造山带东段延伸的区域，然后找到该区域的海拔范围。
操作 1 搜索 [科罗拉多造山带]
观察 1 科罗拉多造山带是科罗拉多及其周边地区造山运动的一段。
思考 2 它没有提到东部地区。所以我需要查一下东部地区。
操作 2 查找 [东部地区]
观察 2 (结果 1 / 1) 东部区域延伸至高平原，称为中原造山带。
思考 3 科罗拉多造山运动的东部区域延伸到高平原。所以我需要搜索高平原，找到它的海拔范围。
操作 3 搜索 [高平原]
观察 3 高平原指的是两个截然不同的陆地区域之一。
思考 4 我需要搜索高平原（美国）
操作 4 搜索 [高平原（美国）]
观察 4 高平原是大平原的一个分区。从东到西，高平原的海拔从 1800 到 7000 英尺 (550 到 2130 米) 不等。[3]
思考 5 高平原海拔高度从 1800 到 7000 英尺，所以答案是 1800 到 7000 英尺。
操作 5 结束 [1800 到 7000 英尺]
...
```

In LangChain you can find the source code of the packaged ReAct module. It contains a more detailed prompt template and demonstrations: https://github.com/langchain-ai/langchain/tree/c4e9c9ca2959e2cf756fc499b7c6f35d8786e143/libs/langchain/langchain/agents/react

The ReAct prompt design is intuitive and flexible, and it reaches state-of-the-art few-shot performance on many tasks. The research paper shows that ReAct was evaluated on four benchmarks. These include question answering and fact verification tasks (such as HotpotQA and Fever) and interactive decision tasks (such as ALFWorld and WebShop). Across these different fields, ReAct beats pure reasoning and pure acting baseline methods in many ways. This shows the potential of a joined reasoning and acting system.

## 3. ReAct application examples
***

Note: my test environment is UV + Python3.12+. The Python version must be Python3.12+.

Before the lab, install the third-party dependency libraries for this lab:
- `openai`: the OpenAI Python library gives any Python 3.12+ application an easy way to reach the OpenAI REST API.

- `langchain`: LangChain is a framework for building applications on top of language models.

- `numexpr`: NumExpr is an efficient numerical expression calculator. It improves performance when you use an LLM for math.

Also, we need an API key named `SERPAPI_API_KEY`. You can get a key and more information on the official website: https://serpapi.com/dashboard

**SerpApi** is a powerful and reliable tool for getting search engine results. The SerpApi API can reach Google search results. It handles proxies and solves CAPTCHAs for the developer, and it parses all the rich structured data. Features: a fast, simple, and complete API that gets data from Google and other search engines. The supported search engines include Google, Bing, Yandex, and more. You can integrate it into common programming languages (such as Python, Java, Go, Rust, and Node.js) or use it directly in Google Sheets.

**SerpApi features**:

(1) Real-time and real results: every API request runs immediately, with no waiting for results. Also, every API request runs in a full browser. We even solve all CAPTCHAs and fully imitate human actions, so you get what a user really sees.

(2) Rich structured data: it gives regular organic search results, plus maps, local information, stories, shopping, direct answers, and knowledge graphs. Every result has a lot of structured data, including links, addresses, tweets, prices, thumbnails, ratings, reviews, and rich snippets.

Import the dependency libraries for this lab.

```python
import os
import warnings

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
from langchain.agents import AgentType
from langchain.agents import initialize_agent
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_community.chat_models import ChatOpenAI

warnings.filterwarnings("ignore")

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API Key from an environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
# If you do not use the official API but request through a proxy, set your proxy URL.
# BASE_URL = "https://api.xxx.../v1"
```

Lab 1: connect a search engine and compare the results with and without ReAct.

Given task 1: "你的任务是列出 Datawhale 的开源项目南瓜书的核心作者的姓名。" (Your task is to list the names of the core authors of Datawhale's open source project Pumpkin Book.)

**1. Instantiate an LLM object and set its key parameters**
   - temperature: sampling temperature is between 0 and 2. Higher values such as 0.8 make the output more random, and lower values such as 0.2 make it more focused and deterministic.
   
   - model_name: the model identifier to use. This lab demo uses `gpt-3.5-turbo-0125`.
   
   - max_tokens: the **maximum number of tokens** to generate in a chat completion. Note: the total length of input tokens and generated tokens is limited by the model context length.
  
   - openai_api_key: the required OpenAI API Key. Log in to https://platform.openai.com/ to get it.
   
   - openai_api_base: not required. If you do not use the official API but request through a proxy, provide your proxy URL.
   
   - max_retries: the maximum number of retries.
   
   - "seed=42, presence_penalty=0, frequency_penalty=0,": this promotes a deterministic output.
     For the meaning of these parameters, see: https://platform.openai.com/docs/api-reference/chat/create

**2. Use the load_tools method to load the "serpapi" tool**

**3. Pass in the tools and the LLM object, and instantiate a ReAct-based Agent**
   - If the verbose parameter is True, it prints all the execution details.

   - Set the agent parameter to AgentType.ZERO_SHOT_REACT_DESCRIPTION.

```python
llm = ChatOpenAI(temperature=0.3, model_name="Qwen/Qwen3-8B", max_tokens=1024,
                openai_api_key=API_KEY, 
                openai_api_base=BASE_URL,
                max_retries=3,
                model_kwargs={
                    "seed": 42,
                    "presence_penalty": 0,
                    "frequency_penalty": 0}
                )

tools = load_tools(["serpapi"])

agent_ReAct = initialize_agent(tools, llm, verbose=True,
                               agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                               handle_parsing_errors=True
                              )
```

```python
# View the prompt template that is used
print(agent_ReAct.agent.llm_chain.prompt.template)
```

```python
# Instantiate the OpenAI object
# Parameters: OpenAI API Key (required), Base URL, and maximum retries
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)
```

```python
def get_completions(llm_prompt, model_endpoint):

    extra_body = {}
    if "Qwen3" in model_endpoint:
        extra_body={
            "enable_thinking": False
        }
    
    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=1, temperature=0.20, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=1024, extra_body = extra_body
                                             )

    return response.choices[0].message.content.strip()
```

Without ReAct, direct prompting.

```python
prompt = "你的任务是列出 Datawhale 的开源项目南瓜书的核心作者的姓名。"

result_no_ReAct = get_completions(prompt, "Qwen/Qwen3-8B")
print(f"\n生成结果-中文：\n{result_no_ReAct}")
```

```python
prompt = "Your task is to list the names of the core authors of Datawhale's open source project Pumpkin Book."

result_no_ReAct = get_completions(prompt, "Qwen/Qwen3-8B")
print(f"\n生成结果-英文：\n{result_no_ReAct}")
```

With ReAct.

```python
# Use ReAct to answer  Chinese
question_Chinese = "你的任务是列出 Datawhale 的开源项目南瓜书的核心作者的姓名。用中文输出结果。"
result_Chinese = agent_ReAct.run(question_Chinese)
print(f"\n生成结果-中文：\n{result_Chinese}")
```

```python
# Use ReAct to answer  English
question_English = "Your task is to list the names of the core authors of Datawhale's open source project Pumpkin Book."
result_English = agent_ReAct.run(question_English)
print(f"\n生成结果-英文：\n{result_English}")
```

Analysis of the lab results:
- The traditional prompt method mainly relies on the LLM's own parametric knowledge. But in the lab above, gpt-3.5-turbo-0125 cannot answer the question accurately with either a Chinese or an English input prompt. In fact, the core author of the Datawhale open source project "Pumpkin Book" is "谢文睿" (Xie Wenrui). The LLM outputs content, but it has a hallucination problem.

- In contrast, ReAct emphasizes the cooperation between the LLM and external tools (for example, the search used in the lab above), which gives a more precise and context-aware response. With the Chinese prompt, gpt-3.5-turbo-0125 gives the accurate answer: "谢文睿". But with the English prompt, the generated result is: "The core authors of Datawhale's open source project Pumpkin Book are Michael and Lennon.", which is a hallucination. This may be caused by the quality of the Chinese or English keyword search results. In the Chinese setting, the information on the "Pumpkin Book" is richer.

Lab 2: connect a search engine and a math tool, and compare the results with and without ReAct.

Given task 2: "强化学习教程（蘑菇书）现在的价格是多少？如果我在此基础上降价 15% 卖出，应该如何定价？用中文输出结果。" (What is the current price of the Reinforcement Learning Tutorial (The Mushroom Book)? If I sell it with a 15% price reduction on top of that, how should I price it? Output the result in Chinese.)

```python
# Use the load_tools method to load the "serpapi" and "llm-math" tools
tools = load_tools(["serpapi", "llm-math"], llm=llm)

agent_ReAct = initialize_agent(tools, llm, verbose=True,
                               agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                               handle_parsing_errors=True
                              )
```

```python
# View the prompt template that is used
print(agent_ReAct.agent.llm_chain.prompt.template)
```

Without ReAct, direct prompting.

```python
prompt = "强化学习教程（蘑菇书）现在的价格是多少？如果我在此基础上降价 15% 卖出，应该如何定价？用中文输出结果。"

result_no_ReAct = get_completions(prompt, "Qwen/Qwen3-8B")
print(f"\n生成结果-中文：\n{result_no_ReAct}")
```

```python
prompt = "What is the current price of the Reinforcement Learning Tutorial (The Mushroom Book)? How should I price it if I sell it with a 15% price reduction on top of that?"

result_no_ReAct = get_completions(prompt, "Qwen/Qwen3-8B")
print(f"\n生成结果-英文：\n{result_no_ReAct}")
```

With ReAct.

```python
# The generated result with ReAct  Chinese
question_Chinese = "强化学习教程（蘑菇书）现在的价格是多少？如果我在此基础上降价 15% 卖出，应该如何定价？用中文输出结果。"
result_Chinese = agent_ReAct.run(question_Chinese)

print(f"\n生成结果-中文：\n{result_Chinese}")
```

```python
# The generated result with ReAct  English
question_English = "What is the current price of the Reinforcement Learning Tutorial (The Mushroom Book, By DataWhale)? How should I price it if I sell it with a 15% price reduction on top of that?"
result_English = agent_ReAct.run(question_English)

print(f"\n生成结果-英文：\n{result_English}")
```

We should point out that ReAct is not perfect. Sometimes many searches and calculations cause an error. While debugging, I met the following error:

![ReAct error](/images/nb/12-advanced-prompting/4-2.png)

Analysis of the lab results:
- For the given question: "强化学习教程（蘑菇书）现在的价格是多少？如果我在此基础上降价 15% 卖出，应该如何定价？". The reasoning path should be: first find the exact price of the book, and only then compute the price with a 15% reduction.

- Without ReAct and with direct prompting, gpt-3.5-turbo-0125 cannot answer the question accurately with either a Chinese or an English input prompt.

- With ReAct and a Chinese prompt, gpt-3.5-turbo-0125 gives an accurate answer: "我现在知道了强化学习教程（蘑菇书）的价格是 66.90 元，降价 15% 后的定价应为 56.865 元。"

- With ReAct and an English prompt, gpt-3.5-turbo-0125 cannot give an accurate answer. Its generated result is: "The current price of the Reinforcement Learning Tutorial (The Mushroom Book, By DataWhale) is 45.99 dollar, and it should be priced at 6.90 dollar if sold with a 15% reduction." (Note: the "$" symbol conflicts with Markdown rendering, so we use dollar instead.)

- With a Chinese prompt, the answers are all accurate. The analysis shows that in practice, for a Chinese setting, it is valuable to refer to the ReAct source code and to customize the Chinese prompt template and demonstrations for a specific need.

- By watching the ReAct execution, we found that it generates reasoning trajectories and task-specific actions in an interleaved way. This improves the interpretability of the LLM.

Lab 3: compare Chinese and English technical questions under direct prompting and ReAct.

This example fixes the version at Python 3.12 and asks which PEP numbers cover the type parameter syntax and the f-string syntax, and what each improves. It also asks for the official Python documentation links. We compare whether the two methods can correctly retrieve, summarize, and cite technical material.

```python
# Use a fixed-version technical question, for easy checking and comparison of the answers
question_Chinese = "Python 3.12 中，类型参数语法和 f-string 语法分别对应哪个 PEP？请分别概括一项改进，并提供对应的 Python 官方文档链接。请用中文回答。"
question_English = "In Python 3.12, which PEPs cover type parameter syntax and f-string syntax, respectively? Summarize one improvement for each and provide the corresponding official Python documentation links. Answer in English."
```

```python
# Direct prompting (Chinese)
result_no_ReAct = get_completions(question_Chinese, "Qwen/Qwen3-8B")
print(f"\n生成结果-中文：\n{result_no_ReAct}")
```

```python
# Direct prompting (English)
result_no_ReAct = get_completions(question_English, "Qwen/Qwen3-8B")
print(f"\n生成结果-英文：\n{result_no_ReAct}")
```

```python
# The generated result with ReAct (Chinese)
result_Chinese = agent_ReAct.run(question_Chinese)

print(f"\n生成结果-中文：\n{result_Chinese}")
```

When you check, open the official Python documentation that the answer cites. Check whether the version, the PEP number, and the improvement note match. A search snippet and a model-generated link are not by themselves a guarantee of correctness.

```python
# The generated result with ReAct (English)
result_English = agent_ReAct.run(question_English)

print(f"\n生成结果-英文：\n{result_English}")
```

When you analyze the lab results, you can compare these points:

- Whether the answer covers both syntax features and matches the official Python 3.12 documentation.
- Whether the cited links work and really support the claims in the answer.
- Whether ReAct actually called the search tool, and whether the retrieved results relate to the question.
- Whether the answers to the Chinese and English questions differ.

This example did not keep the run output. Run it and analyze the real results. Using ReAct does not guarantee a correct answer. Do not claim that one method or one language works better before you check. Before you publish the notebook, check the run output by hand and clean up unrelated content and unverified conclusions.

## 4. Summary and discussion
***

When we play with Lego blocks, we think, then take a block, then think again, then take another block, until we build what we want, right? This is our process of thinking and acting in turn. ReAct is like a smart robot that does the same. It thinks, then does something, then thinks again, then does something else, until it finishes its task. This is why we say that ReAct imitates the human way of solving problems by using language reasoning and executable plans in turn.

In this process, the LLM is like the robot's brain. It can control the robot's "hands" and "feet" and tell the robot what to do next. The advantage of ReAct is that it is flexible, like how we can build many different things with Lego blocks. It is also easy to use, like how we easily pick up and put down Lego blocks. And it can learn from very few examples, like how we can learn to build a house from a few blocks. Finally, its behavior is explainable, like how we can explain how we built a house with Lego blocks.

Also, **ReAct is an excellent fine-tuning format**. We can use reasoning trajectories and correct result data to build a dataset of the intermediate process. This is an effective way to lower the annotation cost. In this way we can build a high-quality fine-tuning dataset at a lower cost. Researchers have observed that when the model size is about 60B, the performance gain from fine-tuning is far greater than from the prompt method. This shows that ReAct together with fine-tuning may be an effective way to improve LLM performance.

Finally, it is worth noting that **ReAct can be seen as the pioneering work of the current hot Agent research in AI**. ReAct proposes an LLM-based Agent paradigm and gets good results on question answering and decision tasks, but its performance is limited by the LLM's ability. For complex tasks with a large action space, more demonstrations are needed for effective learning. But this easily exceeds the input length limit of the LLM's in-context learning.

References:
- ICLR 2023 - ReAct: Synergizing Reasoning and Acting in Language Models, https://openreview.net/forum?id=WE_vluYUL-X

- Lilian Weng - LLM Powered Autonomous Agents, https://lilianweng.github.io/posts/2023-06-23-agent/
