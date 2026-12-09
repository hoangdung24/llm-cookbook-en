---
title: "Chapter 2: Chain of thought and self-consistency"
description: "This chapter explains chain of thought, zero-shot chain of thought, and self-consistency, with code examples."
---

# Chapter 2: Chain of thought and self-consistency

## 1. Introduction
***

In 2021, research on **prompt learning** took off. As early as 2020, OpenAI had already looked at how to use prompt learning to improve the reasoning ability of Large Language Models (LLMs) in a NeurIPS 2020 paper, [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165). The paper introduces three different prompt methods: Zero-shot, One-shot, and Few-shot, as the figure below shows.

![Prompt Learning.png](/images/nb/12-advanced-prompting/2-1.png)

**In prompt learning, the difference between Zero-shot, One-shot, and Few-shot is:**

- Zero-shot learning means the model classifies an unknown class or does a task with no examples at all. In this case the model relies only on the knowledge and the generalization ability that it gained during training. For prompt learning, **a Zero-shot setting usually means you give the model a task description or a question, but no example as a reference**. The model must generate the answer from its prior knowledge and understanding.

- One-shot learning means the model can do a task or recognize a new class after it sees one example (or one example per class). This means the model learns a new concept or task from a single instance. In prompt learning, **this usually means you show the model one example** (a question and its answer), and then you immediately ask it to handle a similar but different question. This asks the model to learn quickly from very little data and generalize.

- Few-shot learning is similar to One-shot learning. It means the model does a task after it sees a few examples (usually several, not one, but far fewer than a traditional machine learning project uses). **This method lets the model understand a new task or class better by looking at several examples**. In the prompt learning framework, **this means you give the model several related questions and their answers as examples**, and then ask it to handle a new question.

**Summary**: Zero-shot, One-shot, and Few-shot learning are three stages of how much existing knowledge an LLM depends on when it handles an unknown task. Zero-shot relies on the model's generalization ability. One-shot asks the model to learn quickly from a single instance. Few-shot gives a few more examples to help the model adapt to a new task. Prompt learning is a flexible method and is useful in all three cases. It lets researchers interact with the model directly in natural language, so it is easier to guide the model to understand and do a new task.

But even the Few-shot prompt method has some weak points. For some fairly simple questions that need no logical reasoning, an LLM may do well by retrieving its parametric knowledge and reaching an answer. But **for questions that are not complex yet need reasoning**, for example simple arithmetic word problems, LLMs often do badly. So the **chain of thought (Chain-of-Thought, CoT)** method appeared.

This chapter explains the basic theory of chain of thought prompting, zero-shot chain of thought, and self-consistency in detail. We explain the key principles in detail and give real code examples. In this way the reader can fully understand and use chain of thought and self-consistency. After this chapter you will be able to understand and apply chain of thought and self-consistency in a professional and accurate way.

## 2. CoT prompting and code examples
***
Note: my test environment is UV + Python3.12+. The Python version must be Python3.12+.

Before the lab, install the dependency environment as described in `Env-Setup.md`. The OpenAI Python library gives any Python 3.12+ application an easy way to reach the OpenAI REST API.

Import the dependency libraries for this lab (the original version uses OPENAI; below we use the SiliconFlow API).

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

def get_completions(llm_prompt, model_endpoint):
    extra_body = {}
    if "Qwen3" in model_endpoint:
        extra_body={
            "enable_thinking": False
        }
        
    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[
                                                        {"role": "user",
                                                         "content": llm_prompt
                                                        }
                                                       ],
                                              n=1, temperature=0, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=512, extra_body = extra_body
                                             )

    return response.choices[0].message.content.strip()
```

### 2.1 The chain of thought prompt process

The core of chain of thought (CoT) is **discrete prompt learning**. OpenAI studied how to generate a chain of thought in a NeurIPS 2022 paper, [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://openreview.net/forum?id=_VjQlMeSB_J): **a series of intermediate reasoning steps** that greatly improve the LLM's ability to do complex reasoning. The paper shows that this reasoning ability can appear naturally in a large enough language model through a simple method called "**chain of thought prompting**". This method gives some **examples of a chain of thought** in the prompt, as the figure below shows:

![Chain of thought prompt process](/images/nb/12-advanced-prompting/2-2.png)

For a specific task, we need to design one or more chain of thought examples for chain of thought reasoning. This is in fact an application of in-context learning. As the figure below shows, these are examples of input, chain of thought, and output triples for some arithmetic, commonsense, and symbolic reasoning benchmarks.

![Examples of input, chain of thought, and output triples for arithmetic, commonsense, and symbolic reasoning benchmarks](/images/nb/12-advanced-prompting/2-3.png)

Here are three more simple Chinese examples (kept in the original language):

```
问：音乐会原定于 1943 年 6 月 1 日举行，但推迟了一天到今天。10 天前的日期（MM/DD/YYYY）是多少？
答：06/01/1943 后一天是 06/02/1943，所以今天是 06/02/1943。今天的前 10 天是 1943 年 5 月 23 日。所以答案是 05/23/1943。

问：输入 1 到 500 的数字需要击键多少次？答案选项：(a) 1156 (b) 1392 (c) 1480 (d) 1562 (e) 1788
答：1 到 9 有 9 个一位数。10 到 99 有 90 个两位数。100 到 500 有 401 个三位数。9 + 90(2) + 401(3) = 1392。答案是（b）。

问：把 "Lady Gaga" 中单词的最后一个字母连接起来。
答："Lady" 的最后一个字母是 "y"。"Gaga" 的最后一个字母是 "a"。连接起来就是 "ya"。所以答案是 "ya"。
```

Chain of thought prompting lets an LLM handle complex arithmetic, commonsense, and symbolic reasoning tasks. Experiments on three large language models show that chain of thought prompting can greatly improve the results on these tasks. For example, on the GSM8K math word problem benchmark, prompting PaLM 540B with only 8 chain of thought examples reached state-of-the-art accuracy. It even beat a fine-tuned GPT-3 with a verifier. These gains can be surprising. Also, the performance gain from chain of thought prompting may grow with model size.

### 2.2 Zero-shot chain of thought

A NeurIPS 2022 paper by Kojima et al., [Large Language Models are Zero-Shot Reasoners](https://openreview.net/forum?id=e2TBb5y0yFf), proposes zero-shot chain of thought (Zero-shot Chain of Thought, **Zero-shot-CoT**). It extends the chain of thought prompting above and introduces a simple zero-shot prompt method. As the figure below shows, the researchers found that by adding "**Let's think step by step.**" to the end of the question, **the LLM can generate a chain of thought that solves the question**. From this chain of thought, the LLM can reason more accurately.

![Zero-shot Cot.png](/images/nb/12-advanced-prompting/2-4.png)

From a technical view, the full zero-shot chain of thought process has two independent prompt${/}$completion results. In the figure below, the top-left bubble forms a chain of thought. The top-right bubble receives the output of the first prompt (including the prompt itself) and extracts the answer from the chain of thought. The second prompt is a self-augmented prompt.

![Zero-shot CoT process](/images/nb/12-advanced-prompting/2-5.png)

Zero-shot chain of thought is also effective at improving results on arithmetic, commonsense, and symbolic reasoning tasks. But it is sometimes less effective than the chain of thought prompt process. The extraction step usually needs to be task-specific, so the generalization ability of zero-shot chain of thought is not that strong. Kojima et al. tried many different zero-shot chain of thought prompts, such as "Let's solve this problem by splitting it into steps." or "Let's think about this logically." But they found that "Let's think step by step." was the most effective for their chosen tasks. Interested readers can read the experimental analysis in the paper.

So, **when a question is complex or chain of thought prompt examples are hard to get, zero-shot chain of thought can help.**

Adding "**Let's think step by step.**" (让我们一步一步地思考。) after the question can trigger the chain of thought process automatically.

Take an arithmetic problem as an example. We show the results for a direct question, a chain of thought prompt process with a 1-shot demonstration, and zero-shot chain of thought.

```python
# In Python you can generate a Markdown table with string concatenation and formatting.
# The following is example code that generates a Markdown table:
def generate_markdown_table(headers, rows):
    table = "| " + " | ".join(headers) + " |\n"
    table += "| " + " | ".join(["---"] * len(headers)) + " |\n"
    for row in rows:
        table += "| " + " | ".join(row) + " |\n"

    return table
```

```python
# We use Qwen/Qwen3-8B
llm = "Qwen/Qwen3-8B"

# Direct question
prompt1 = f"""问：输入 1 到 1200 的数字需要击键多少次？不要输出其他格式
答：
"""
# Chain of thought reasoning with a 1-shot demonstration
prompt2 = f"""问：输入 1 到 500 的数字需要击键多少次？不要输出其他格式
答：1-9 之间有 9 个数字，每个数字按一次键，共需 9 次键。10-99 之间有 90 个数字，每个数字按两次键，共需 180 次键。100-500 之间有 401 个数字，每个数字按三次键，共需 1203 次键。将这些数字相加，得到总共需要按键的次数为 9 + 180 + 1203 = 1392 次。
问：输入 1 到 1200 的数字需要击键多少次？
答：
"""
# Zero-shot chain of thought reasoning
prompt3 = f"""问：输入 1 到 1200 的数字需要击键多少次？不要输出其他格式
答：让我们一步一步地思考。
"""

result1 = get_completions(prompt1, llm)
result2 = get_completions(prompt2, llm)
result_CoT = get_completions(prompt3, llm)
prompt_and_CoT = prompt3 + result_CoT + "所以，最终答案是："
result3 = get_completions(prompt_and_CoT, llm)

headers = ["直接提问 \u274c", "带 1-shot 演示的思维链推理 \u2705", "零样本思维链推理 \u2705"]
rows = [[result1.replace("\n", ""),
         result2.replace("\n", ""),
         result_CoT.replace("\n", "") + "所以，最终答案是：" + result3
        ],
        ]
markdown_table = generate_markdown_table(headers, rows)
display(Markdown(markdown_table))
```

Chinese Prompt input: part of the reasoning in the direct question is wrong, so the final answer is not accurate and it has a "hallucination" problem. The reasoning process and the generated answer are correct for both the 1-shot chain of thought reasoning and the zero-shot chain of thought reasoning.

```python
llm = "Qwen/Qwen3-8B"

# Next is the English Prompt

# Direct question
prompt1 = f"""Q: How many keystrokes are needed to type the numbers from 1 to 1200? no more other formats
A: 
"""
# Chain of thought reasoning with a 1-shot demonstration
prompt2 = f"""Q: How many keystrokes are needed to type the numbers from 1 to 500? no more other formats
A: To type the numbers from 1 to 9, we need 9 keystrokes (1, 2, 3, 4, 5, 6, 7, 8, 9). To type the numbers from 10 to 99, we need 90 * 2 keystrokes (10-99 = 90 numbers, each number requires 2 keystrokes). To type the numbers from 100 to 500, we need 401 * 3 keystrokes (100-500 = 401 numbers, each number requires 3 keystrokes). Adding all these up, we get: 9 + 90 * 2 + 401 * 3 = 1392 keystrokes.
Q: How many keystrokes are needed to type the numbers from 1 to 1200?
A: 
"""
# Zero-shot chain of thought reasoning
prompt3 = f"""Q: How many keystrokes are needed to type the numbers from 1 to 1200? no more other formats
A: Let's think step by step. 
"""

result1 = get_completions(prompt1, llm)
result2 = get_completions(prompt2, llm)
result_CoT = get_completions(prompt3, llm)
prompt_and_CoT = prompt3 + result_CoT + "Therefore, the final answer is: "
result3 = get_completions(prompt_and_CoT, llm)

headers = ["直接提问 \u274c", "带 1-shot 演示的思维链推理 \u2705", "零样本思维链推理 \u274c"]
rows = [[result1.replace("\n", " "),
         result2.replace("\n", " "),
         result_CoT.replace("\n", " ") + " Therefore, the final answer is: " + result3
        ],
        ]
markdown_table = generate_markdown_table(headers, rows)
display(Markdown(markdown_table))
```

English Prompt input: part of the reasoning in the direct question is wrong, so the final answer is not accurate and it has a "hallucination" problem. Part of the reasoning in the zero-shot chain of thought reasoning is also wrong, so the final answer is not accurate and it also has a "hallucination" problem. The zero-shot chain of thought reasoning is close to correct, but one step is wrong: "To type the numbers from 1000 to 1200, it would take 603 keystrokes (1000-1200 = 201 numbers, each number requires 4 keystrokes).". Only the 1-shot chain of thought reasoning has a correct reasoning process and a correct answer. The generalization ability of zero-shot chain of thought is not that strong, and it is sometimes less effective than the chain of thought prompt process.

Also, practice shows that **zero-shot chain of thought prompting can sometimes effectively increase the length of the generated content**. For example, consider a standard prompt: "What is the connection between data science and machine learning?"

If you add "Let's think step by step." (让我们一步一步地思考。) at the end of this prompt, the generated completion may be longer and its quality may be better. The code example and the result are below:

```python
# Modify the Completions function to also return the number of tokens consumed
def get_completions(system_instruction, llm_prompt, model_endpoint):

    extra_body = {}
    if "Qwen3" in model_endpoint:
        extra_body={
            "enable_thinking": False
        }
    
    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[{"role": "system", "content": system_instruction},
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=1, temperature=0.30, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=1024, extra_body = extra_body
                                             )
    
    return response.choices[0].message.content.strip(), response.usage
```

```python
llm = "Qwen/Qwen3-8B"

system_instruction = "您是世界知识专家。"

prompt_standard = "数据科学与机器学习之间有什么联系？"
prompt_cot = "数据科学与机器学习之间有什么联系？让我们一步一步地思考。"

result_standard, tokens_count = get_completions(system_instruction, prompt_standard, llm)
print("-" * 88)
print(f"生成结果-中文-标准提示：\n{result_standard}\n")
print(f"提示的 tokens: {tokens_count.prompt_tokens} \t 补全的 tokens: {tokens_count.completion_tokens}")
print("-" * 88)
result_cot, tokens_count = get_completions(system_instruction, prompt_cot, llm)
print(f"生成结果-中文-零样本思维链：\n{result_cot}\n")
print(f"提示的 tokens: {tokens_count.prompt_tokens} \t 补全的 tokens: {tokens_count.completion_tokens}")
print("-" * 88)
```

```python
llm = "Qwen/Qwen3-8B"

system_instruction = "You are an expert at world knowledge."

prompt_standard = "What is the connection between data science and machine learning?"
prompt_cot = """What is the connection between data science and machine learning? \
Let's think step by step.
"""

result_standard, tokens_count = get_completions(system_instruction, prompt_standard, llm)
print("-" * 88)
print(f"生成结果-英文-标准提示：\n{result_standard}\n")
print(f"Prompt tokens: {tokens_count.prompt_tokens} \t Completion tokens: {tokens_count.completion_tokens}")
print("-" * 88)
result_cot, tokens_count = get_completions(system_instruction, prompt_cot, llm)
print(f"生成结果-英文-零样本思维链：\n{result_cot}\n")
print(f"Prompt tokens: {tokens_count.prompt_tokens} \t Completion tokens: {tokens_count.completion_tokens}")
print("-" * 88)
```

**About zero-shot chain of thought, here are a few more prompts I found while reading papers that work as well as "Let's think step by step.":**

- "Let's work this out in a step by step way to be sure we have the right answer." | ICLR 2023 - Large Language Models are Human-Level Prompt Engineers, https://openreview.net/forum?id=92gvk82DE-

- "Let's think things through one step at a time." | Google Inc - Automatic Engineering of Long Prompts, https://arxiv.org/abs/2311.10117

- "Let's think step by step, you must think more steps." | The Impact of Reasoning Step Length on Large Language Models, https://arxiv.org/abs/2401.04925

💻 So for zero-shot chain of thought prompting, we do not have to limit ourselves to "Let's think step by step.".

### 2.3 Self-consistency

Google proposed a new decoding strategy in an ICLR 2023 paper, [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171): self-consistency, **to replace the naive greedy decoding in chain of thought prompting**.

As the figure below shows, the self-consistency method has three steps: (1) use an LLM with chain of thought prompting; (2) sample from the language model decoder to generate a set of different reasoning paths, in place of "greedy decoding" in CoT prompting; and (3) marginalize the reasoning paths and aggregate by choosing the most consistent answer in the final answer set.

![Self-consistency](/images/nb/12-advanced-prompting/2-6.png)

**Self-consistency extends the chain of thought. It generates many chains of thought, not just one, and picks the final answer by majority vote.** Self-consistency uses one idea: a complex reasoning problem usually has one correct answer, but many different ways of thinking reach it. The implementation samples many different reasoning paths with few-shot CoT and picks the most consistent answer from the generated results.

```python
# Modify the Completions function: set parameter n=3 and temperature=0.80 to generate several different chains of thought

def get_completions(system_instruction, llm_prompt, model_endpoint):

    extra_body = {}
    if "Qwen3" in model_endpoint:
        extra_body={
            "enable_thinking": False
        }
    
    response = client.chat.completions.create(model=model_endpoint,
                                              messages=[{"role": "system", "content": system_instruction},
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=3, temperature=0.80, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=1024, extra_body = extra_body
                                             )

    return response.choices, response.usage
```

```python
llm = "Qwen/Qwen3-8B"

system_instruction = "您是世界知识专家。"

# Few-shot chain of thought prompt process
prompt = f"""问：罗杰有 5 个网球。他又买了 2 罐网球。每罐有 3 个网球。他现在有多少个网球？
答：罗杰开始有 5 个球。每罐有 3 个网球，两罐共有 6 个网球。5 + 6 = 11。答案是 11。
问：森林中开始有 15 棵树。林业工人今天将在林中种树。完成后，将有 21 棵树。林业工人今天种了多少棵树？
答：我们从 15 棵树开始。后来我们有 21 棵树。差异必须是他们种树的数量。因此，他们必须种了 21 - 15 = 6 棵树。答案是 6。
问：杰克有 23 美元。他以每个 3 美元的价格买了 5 个小蛋糕。他还剩下多少钱？
答：他以每个 3 美元的价格买了 5 个小蛋糕，总共花费了 3 * 5 = 15 美元。所以，他还剩下 23 - 15 = 8 美元。答案是 8 美元。
问：当我 6 岁时，我的妹妹的年龄是我的一半。现在我已经 24 岁了，那么我的妹妹现在的年龄是多少？
答：当你 6 岁时，你妹妹的年龄是 6 / 2 = 3 岁。现在你 24 岁，所以你妹妹的年龄是 24 - (6 - 3) = 21 岁。
问：李莉的鸭子每天下 16 个蛋。她每天早餐吃 3 个，每天用 4 个给朋友烤松饼。剩下的蛋她以每个 2 美元的价格出售。她每天能赚多少钱？
答：
"""

result_Chinese, tokens_count = get_completions(system_instruction, prompt, llm)
for response_num, con in enumerate(result_Chinese, start=1):
    result = con.message.content.strip()
    print(f"思维链-中文-{response_num}：\n{result}\n")
```

```python
llm = "Qwen/Qwen3-8B"

system_instruction = "You are an expert at world knowledge."

prompt = f"""Q: Roger has 5 tennis balls. He bought 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?
A: Roger starts with 5 balls. With 3 tennis balls in each can, there are 6 tennis balls in the two cans. 5 + 6 = 11. The answer is 11.
Q: There are 15 trees in the forest to begin with. Forest workers will plant trees in the forest today. When finished, there will be 21 trees. How many trees did the foresters plant today?
A: We started with 15 trees. Later we had 21 trees. The difference must be the number of trees they planted. Therefore, they must have planted 21 - 15 = 6 trees. The answer is 6.
Q: Jack has 23 dollars. He bought 5 cupcakes for $3 each. How much money does he have left?
A: He bought 5 cupcakes for $3 each and spent a total of 3 * 5 = $15. So, he has 23 - 15 = $8 left. The answer is $8.
Q: When I was 6 years old, my sister was half my age. Now that I am 24 years old, what is my sister's age now?
A: When you were 6 years old, your sister was 6 / 2 = 3 years old. Now you are 24, so your sister's age is 24 - (6 - 3) = 21.
Q: Lily's duck lays 16 eggs a day. She eats 3 each day for breakfast and uses 4 each day to bake muffins for her friends. She sells the remaining eggs for $2 each. How much money does she make each day?
A: 
"""

result_English, tokens_count = get_completions(system_instruction, prompt, llm)
for response_num, con in enumerate(result_English, start=1):
    result = con.message.content.strip()
    print(f"思维链-英文-{response_num}：\n{result}\n")
```

## 3. Summary and discussion
***

Key points:
- The core of **chain of thought** (Chain-of-Thought, CoT) is discrete prompt learning. The model generates a series of intermediate reasoning steps, and this improves the LLM's ability to do complex reasoning.

- When chain of thought prompt examples are few or hard to get, **zero-shot chain of thought** can help. But it is sometimes less effective than the chain of thought prompt process. The extraction step usually needs to be task-specific, so the generalization ability of zero-shot chain of thought is not that strong.

- **Self-consistency** extends the chain of thought. It generates many chains of thought and picks the final answer by majority vote. Self-consistency uses one idea: a complex reasoning problem usually has one correct answer, but many different ways of thinking reach it. This method usually performs well. Research finds that self-consistency also improves results on arithmetic, commonsense, and symbolic reasoning tasks. Even if the original chain of thought fails, self-consistency can still improve the result.

📚 Main references:
- NeurIPS 2020 - Language Models are Few-Shot Learners, https://arxiv.org/abs/2005.14165

- NeurIPS 2022 - Chain-of-Thought Prompting Elicits Reasoning in Large Language Models, https://openreview.net/forum?id=_VjQlMeSB_J

- NeurIPS 2022 - Large Language Models are Zero-Shot Reasoners, https://openreview.net/forum?id=e2TBb5y0yFf

- ICLR 2023 - Self-Consistency Improves Chain of Thought Reasoning in Language Models, https://arxiv.org/abs/2203.11171

- A survey on chain of thought reasoning from the HIT and Huawei teams, A Survey of Chain of Thought Reasoning: Advances, Frontiers and Future, https://arxiv.org/abs/2309.15402
