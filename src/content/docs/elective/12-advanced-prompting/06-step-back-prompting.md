---
title: "Chapter 6: Step-back prompting"
description: "This chapter explains step-back prompting, which first abstracts high-level concepts and principles, then reasons to the answer."
---

# Chapter 6: Step-back prompting

## 1. Introduction
***

On the purpose of abstraction: it is to create a new semantic level in which one can be absolutely precise, rather than to make things vague. — Edsger W. Dijkstra

Einstein once said: "All difficult problems have their answers on another level. A problem on one level is hard to solve by thinking on the same level." The meaning is that to solve a problem you must raise your thinking to a new level, or the problem is hard to solve. The reason is that the answer is always one dimension above the question.

Research shows that a simple prompt technique called "**step-back prompting**" lets Large Language Models (LLMs) abstract. The model abstracts **high-level concepts and key principles** from an example that contains specific details. It uses those concepts and principles to guide reasoning. In this way LLMs greatly improve their ability to follow the correct reasoning path. This method shows up to a 36% improvement over chain of thought prompting (CoT). The researchers ran step-back prompting experiments on the PaLM-2L, GPT-4, and Llama 2-70B models. They observed clear performance gains on many challenging reasoning-heavy tasks, including STEM fields, knowledge question answering, and multi-hop reasoning. For example, step-back prompting improves the PaLM-2L model by 7% and 11% on the MMLU physics and chemistry tasks, by 27% on the TimeQA task, and by 7% on the MuSiQue task.

**The difference between retrieval-augmented generation (RAG) and step-back prompting is**: RAG first retrieves related documents, then joins the documents and the question to generate an answer. Step-back prompting first abstracts the question, uses the LLM to generate the related background knowledge and principles, then reasons with the original question.

This chapter explains step-back prompting in detail. We explain the key principles in detail and give real code examples. In this way the reader can fully understand and use the key principles and the real use of step-back prompting. After this chapter you will be able to understand and apply step-back prompting in a more professional and accurate way.

## 2. Key points of step-back prompting
***

### 2.1 What is Step-Back Prompting?

Step-Back Prompting is an emerging prompt technique. It lets LLMs do an **abstraction**. From the abstraction the model gets high-level concepts and basic principles. It uses this background knowledge and these principles to reason and solve the problem, so it gives a more accurate answer. The motivation for Step-Back Prompting comes from this observation: many tasks we give LLMs are full of implicit and explicit details. When the model handles these tasks, it may have trouble retrieving the related facts.

![Step-Back Prompting diagram](/images/nb/12-advanced-prompting/6-1.png)

Source of the figure above: https://cobusgreyling.medium.com/a-new-prompt-engineering-technique-has-been-introduced-called-step-back-prompting-b00e8954cacb

Step-Back Prompting is inspired by the human tendency to stop and reflect when we face a challenging task or problem. In that situation we look for a higher-level concept or principle to guide our thinking. For example, when we are asked to compute the length of one side of a triangle, we may first recall the Pythagorean theorem. In the same way, if we need to explain a model prediction in practice, we think about model-agnostic interpretability methods.

### 2.2 Step-Back Prompting diagram

The Step-Back Prompting diagram, as the figure below shows:

![Step-Back Prompting technique diagram](/images/nb/12-advanced-prompting/6-2.png)

**How Step-Back Prompting works**

Step-Back Prompting is a technique that gives the model an extra prompt, so the model gets some abstract thinking ability before it answers the original question. So Step-Back Prompting has these two steps:
- Abstraction: first do an abstraction, instead of answering the question directly. We can first guide the LLM to raise high-level concepts and basic principles, still related to the main question.

- Reasoning: using the first prompt and answer as a basic mechanism, the LLM can now reason more accurately to a method that solves the original question.

Here are two real examples. If the main question is "我应该采取哪些具体步骤来减少家庭能源消耗？" (What specific steps should I take to reduce home energy use?), then the step-back question may be "节能的一般原则是什么？" (What are the general principles of saving energy?). Or, instead of going directly into "我该如何修复这行代码中的错误？" (How do I fix the error in this line of code?), the step-back question may be "这种类型错误的常见原因是什么？" (What are the common causes of this type of error?).

Summary: **step-back prompting is an excellent thinking strategy**. It aims to understand and analyze a specific problem or situation from a broader and more basic view, so it answers the original question more effectively. This strategy encourages LLMs to abstract the problem themselves, get higher-level concepts and basic principles, and use that knowledge to reason and solve the problem. This thinking mode is very similar to how humans solve problems, so the LLM can borrow existing rules to solve the problem.

## 3. Step-Back Prompting application examples
***

Note: my test environment is UV + Python3.12+. The Python version must be Python3.12+.

Before the lab, install the third-party dependency library for this lab: `openai`, the OpenAI Python library, which gives any Python 3.7+ application an easy way to reach the OpenAI REST API.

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

Based on the core idea of Step-Back Prompting, we designed a simple prompt template that can be used in practice (Chinese and English).

```python
prompt_English = f"""Here is a question or task: ```{Description of the problem/task}```

Let's think things through one step at a time:

Step 1 - Abstract the key concepts and principles relevant to this question:

Step 2 - Use the abstractions to reason through the question:

Final Answer:
"""

prompt_Chinese = f"""这里有一个问题/任务：```{问题/任务描述}```

让我们一步一步地把事情想清楚：

第 1 步 - 抽象出与原始问题相关的关键概念和基本原理：

第 2 步 - 利用这些抽象对问题进行推理：

最终答案：
"""
```

```python
# Instantiate the OpenAI object
# Parameters: OpenAI API Key (required), Base URL, and maximum retries
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)
```

```python
# Parameter n, an integer or Null, optional, default 1. How many chat completion choices to generate for each input message.
# Parameter temperature, a real number or Null, optional, default 1. The sampling temperature to use, between 0 and 2. Higher values like 0.8 make the output more random, and lower values like 0.2 make it more focused and deterministic.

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
                                              n=1, temperature=0.20, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=4096, extra_body = extra_body
                                             )

    return response.choices[0].message.content.strip()
```

First test an open question. We ask the LLM to answer "为什么可解释的人工智能对许多领域都极为重要？" (Why is explainable AI extremely important for many fields?)

```python
llm = "Qwen/Qwen3-8B"

question_Chinese = "为什么可解释的人工智能对许多领域都极为重要？"
print(f"中文问题：{question_Chinese}\n")

system_instruction = "您是机器学习和人工智能领域的专家。"

prompt = f"""这里有一个问题：```{question_Chinese}```

让我们一步一步地把事情想清楚：

第 1 步 - 抽象出与原始问题相关的关键概念和基本原理：

第 2 步 - 利用这些抽象对问题进行推理：

最终答案：
"""

result_Chinese = get_completions(system_instruction, prompt, llm)
print(f"生成结果-中文：\n{result_Chinese}")
```

```python
llm = "Qwen/Qwen3-8B"

question_English = "Why explainable artificial intelligence is extremely important for many fields?"
print(f"英文问题：{question_English}\n")

system_instruction = "You are an expert in the fields of machine learning and artificial intelligence."

prompt = f"""Here is a question: ```{question_English}```

Let’s think things through one step at a time:

Step 1 - Abstract the key concepts and principles relevant to this question:

Step 2 - Use the abstractions to reason through the question:

Final Answer:
"""

result_English = get_completions(system_instruction, prompt, llm)
print(f"生成结果-英文：\n{result_English}")
```

The analysis suggests that the English prompt input gives a slightly better result than the Chinese prompt input.

The first step abstracts two important concepts:

- Explainable AI (XAI): the ability of an AI system to give an explanation for its decisions and actions in a way that humans can understand.

- Importance: XAI is critical for many fields, such as health care, finance, and law, because the decisions that AI systems make can have a big effect on individuals and on society.

- Transparency: by letting users understand the reason behind an AI-generated result, XAI improves the transparency, accountability, and trust of AI systems.

- Ethical and legal compliance: XAI lets stakeholders assess and verify the fairness, bias, and reliability of AI decisions, so it helps make sure AI systems meet ethical standards, regulations, and law.

The second step uses the generated knowledge to answer the question. The generated content is reasonable, and by human evaluation its quality is high. The final answer is accurate and brief.

Also, Step-Back Prompting is a prompt technique. It turns the original question into a step-back question, and then it uses the answer to the step-back question to generate the final answer.

In practice, we can build a prompt template (based on in-context learning) to guide the LLM to generate the step-back question. Here is a concrete illustration:

```python
llm = "Qwen/Qwen3-8B"

system_instruction = "你是世界知识的专家。"

# The core is to use in-context learning to provide some demonstrations
prompt = f"""你的任务是后退一步，将一个问题转述为一个更通用的后退式问题，这样更容易回答。
这里有几个例子：
原始问题：周志华老师在 1996 年 9 月至 1999 年 6 月期间就读于哪所学校？
后退式问题：周志华老师的教育经历是什么？
原始问题：如果温度增加 2 倍，体积增加 8 倍，理想气体的压强 P 会发生什么变化？
后退式问题：这个问题背后的物理原理是什么？
原始问题：Rede Globo 的主播会说中文吗？
后退式问题：Rede Globo 的主播讲什么语言？
原始问题：如何利用大语言模型成功发表高质量 SCI 论文？
后退式问题：
"""

result_Chinese = get_completions(system_instruction, prompt, llm)
print(f"生成结果-中文：\n{result_Chinese}")
```

```python
llm = "Qwen/Qwen3-8B"

system_instruction = "You are an expert at world knowledge."

# The core is to use in-context learning to provide some demonstrations
prompt = f"""Your task is to step back and paraphrase a question to a more generic step-back question, \
which is easier to answer. 
Here are a few examples:
Original Question: Zhi-Hua Zhou went to which school between September 1996 and June 1999?
Stepback Question: What was the education history of Zhi-Hua Zhou?
Original Question: What happens to the pressure, P, of an ideal gas if the temperature is increased by a factor of 2 and the volume is increased by a factor of 8?
Stepback Question: What are the physics principles behind this question?
Original Question: Do the anchors on Rede Globo speak Chinese?
Stepback Question: What languages do the anchors on Rede Globo speak?
Original Question: How to use the large language model to successfully publish high quality SCI papers?
Stepback Question: 
"""

result_English = get_completions(system_instruction, prompt, llm)
print(f"生成结果-英文：\n{result_English}")
```

The last lab shows a full example that uses the original question, the step-back question, the principles, and the final answer generated by gpt-3.5-turbo-0125.

Problem analysis:

Potassium-40 is a radioactive isotope of potassium. It has 19 protons and 21 neutrons (because its atomic mass is 40 and its atomic number is 19, and atomic mass equals the number of protons plus the number of neutrons, so 40 = 19 + 21). If potassium-40 does not decay, its electron count equals its proton count, so 19 electrons, to stay electrically neutral.

When potassium-40 is part of potassium sulfate (K2SO4), its nucleus (which contains protons and neutrons) does not change from the formation of chemical bonds. So potassium-40 in potassium sulfate still has 19 protons and 21 neutrons. But a potassium atom loses one electron when it forms potassium sulfate and becomes a potassium ion (K+), so each potassium ion has only 18 electrons.

So the answer should be (A) 21 neutrons, 19 protons, 18 electrons.

```python
llm = "Qwen/Qwen3-8B"

system_instruction = "你是世界知识的专家。"

prompt = f"""原问题：“钾-40 是天然钾中的一种次要同位素。它具有放射性，可以在简单的辐射计数器上检测到。
当钾-40 是 K2SO4 的一部分时，它有多少个质子、中子和电子？
请从下面的列表中选择一个选项：
(A) 21 个中子、19 个质子、18 个电子
(B) 20 个中子、19 个质子、19 个电子
(C) 21 个中子、19 个质子、19 个电子
(D) 19 个中子、19 个质子、19 个电子”

后退式问题：“这个问题背后的化学原理是什么？”
原理：“1. 原子序数：元素的原子序数是该元素原子核中质子的数目。\n2. 原子得失电子形成离子。”
最终答案：
"""

result_Chinese = get_completions(system_instruction, prompt, llm)
print(f"生成结果-中文：\n{result_Chinese}")
```

```python
llm = "Qwen/Qwen3-8B"

system_instruction = "You are an expert at world knowledge."

prompt = f"""Original Question: "Potassium-40 is a minor isotope found in naturally occurring potassium. It is radioactive and can be detected on simple radiation counters.
How many protons, neutrons, and electrons does potassium-40 have when it is part of K2SO4?
Choose an option from the list below:
(A) 21 neutrons, 19 protons, 18 electrons
(B) 20 neutrons, 19 protons, 19 electrons
(C) 21 neutrons, 19 protons, 19 electrons
(D) 19 neutrons, 19 protons, 19 electrons"

Stepback Question: "What are the chemistry principles behind this question?"
Principles: "1. Atomic number: The atomic number of an element is the number of protons in the nucleus of an atom of that element. \n 2. Atoms gain and lose electrons to form ions."
Final Answer:
"""

result_English = get_completions(system_instruction, prompt, llm)
print(f"生成结果-英文：\n{result_English}")
```

With the English prompt input, gpt-3.5-turbo-0125 gives the correct reasoning process and answer. With the Chinese prompt input, it gives the wrong answer: "由于原子是电中性的，因此 钾-40 原子也应该有 19 个电子。因此，正确答案是 (A) 21 个中子、19 个质子、19 个电子。" (Because an atom is electrically neutral, a potassium-40 atom should also have 19 electrons. So the correct answer is (A) 21 neutrons, 19 protons, 19 electrons.)

The cause is that it did not understand that a K atom must lose one electron to become a K ion.

## 4. Summary and discussion
***

By using Step-Back Prompting to encourage abstraction, we can improve the reasoning ability of a large language model. Researchers are studying how abstraction can improve the ability of large language models to handle complex problems. This research again emphasizes the versatility of large language models, and it explores how to invent new ways to interact with large language models so as to use them fully. This technique also shows the wide use of static prompting, and it makes clear that as problem complexity grows, we need more enhancement tools, such as prompt chaining and autonomous agents.

The innovation and the simplicity of Step-Back Prompting encourage us to think about human-like abstraction more widely, so as to use the full potential of LLMs. The Step-Back Prompting research paper emphasizes the ability of large language models to handle abstraction, and it points out that reasoning is the main limit on prediction performance. Step-Back Prompting shows that although a large language model may grasp abstraction fairly easily, navigation in the reasoning stage is still challenging.

The future improvement direction is to raise the reasoning ability of LLMs. This concept also fits a philosophical premise: abstraction is not only a vague concept, but the basis of precision when we form higher-order understanding.

Key points:
- Large Language Models (LLMs) do well on many tasks, but they have trouble with complex reasoning. Step-Back Prompting aims to solve this problem.

- **Step-Back Prompting improves reasoning ability by using abstraction**. It imitates a human cognitive strategy to break down the reasoning process. In an engineering implementation, Step-Back Prompting can combine with RAG. It uses the abstract question generated by step-back prompting to get more context information related to the final answer. Then it passes the obtained context information together with the original question to the LLM, to improve the answer quality.

- This technique greatly improves performance on challenging tasks that need deep knowledge and multi-step reasoning, and it beats other methods. Experiments show that LLMs can abstract well, but reasoning is still a challenge, and Step-Back Prompting helps this process effectively. Future improvements should focus on refining the reasoning ability of LLMs and on treating human-like abstraction as an important basis for understanding.

📚 Main references:
- ICLR 2024 - Step-Back Prompting Enables Reasoning Via Abstraction in Large Language Models, https://openreview.net/forum?id=3bq3jsvcQ1

- Zhihu - 退一步，看得更远：通过抽象引发大型语言模型中的推理 (Step back and see further: triggering reasoning in large language models through abstraction), https://zhuanlan.zhihu.com/p/663680218

- Lilian Weng - LLM Powered Autonomous Agents, https://lilianweng.github.io/posts/2023-06-23-agent/
