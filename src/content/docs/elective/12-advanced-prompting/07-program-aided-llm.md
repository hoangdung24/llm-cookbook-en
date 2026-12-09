---
title: "Chapter 7: Program-aided LLM"
description: "This chapter explains PAL, which uses Python programs as intermediate reasoning steps, with code examples for math and color-object tasks."
---

# Chapter 7: Program-aided LLM

## 1. Introduction
***

Recently, Large Language Models (LLMs) have had big success on many tasks. These tasks include commonsense reasoning, math reasoning, and symbolic reasoning with Few-shot Prompting. Also, by asking the LLM to generate reasoning steps explicitly, the common chain of thought (COT) method gives the model the explicit intermediate steps it needs to reach the final answer. But although an LLM can break a natural language problem into steps and do simple arithmetic, its performance may drop a lot on complex arithmetic problems.

Luyu Gao et al. proposed **PAL: Program-aided Language Models** in a paper at [ICML 2023 - PAL: Program-aided Language Models](https://icml.cc/virtual/2023/poster/23864).

This study proposes a new natural language reasoning method. **It uses a program as an intermediate reasoning step** (instead of a natural language chain of thought), and it outsources the solving and the computing to an external Python interpreter, instead of relying on the language model alone.

![PAL: Program-aided Language Models](/images/nb/12-advanced-prompting/7-1.png)

The results show: the researchers verified the effectiveness of PAL on 13 **math, symbolic, and algorithmic reasoning** tasks. They found that PAL beats larger language models such as PaLM-540B that use the popular "chain of thought" method on all tasks, and it reaches a new best accuracy on all tasks.

The researchers analyzed the advantages and the limits of PAL. They found that PAL can work with different code language models that have good coding ability, and also with non-code language models. They also found that **using meaningful variable names and natural language comments can improve the PAL performance**, and that the generated Python code is always syntactically correct and rarely causes a runtime exception. The seamless cooperation between a neural LLM and a symbolic interpreter is an important step toward a general and robust AI reasoner.

This chapter explains the program-aided LLM in detail. We explain the key principles in detail and give real code examples. In this way the reader can fully understand and use the key principles and the real use of the program-aided LLM. After this chapter you will be able to understand and apply the program-aided LLM in a more professional and accurate way.

## 2. Program-aided LLM
***

Note: my test environment is UV + Python3.12+. The Python version must be Python3.12+.

Before the lab, install the third-party dependency libraries for this lab:

- `openai`: the OpenAI Python library gives any Python 3.7+ application an easy way to reach the OpenAI REST API.

- `langchain`: LangChain is a framework for building applications on top of language models. You may also need to install some LangChain extensions: `pip install -U langchain-openai`, `pip install langchain-experimental==0.0.50`

Import the dependency libraries for this lab.

```python
import os
import langchain
from dotenv import load_dotenv, find_dotenv
from langchain_experimental.pal_chain import PALChain
from langchain_openai.chat_models import ChatOpenAI
from langchain.chains.llm import LLMChain

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API Key from an environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
# If you do not use the official API but request through a proxy, set your proxy URL.
# BASE_URL = "https://api.xxx.../v1"
```

- `ChatOpenAI(...)`: this line initializes a `ChatOpenAI` object, that is, it creates a client that interacts with the OpenAI GPT-3.5 Turbo model. `ChatOpenAI` is a class defined in the LangChain library.

- `temperature=0.20`: the temperature setting controls the randomness of the generated text. A lower temperature makes the generated text more deterministic (that is, it tends toward the most likely output). Here, 0.20 means the generated text is fairly deterministic and not very random.

- `model_name="gpt-3.5-turbo-0125"`: it names the model to use. Here it uses the GPT-3.5 Turbo 0125 model.

- `max_tokens=1024`: it sets the maximum number of tokens to use when generating text. Here it is limited to 1024 tokens.

- `max_retries=3`: if an API request fails, it retries the request up to 3 times.

```python
llm = ChatOpenAI(temperature=0.20, model_name="Qwen/Qwen2.5-Coder-7B-Instruct", max_tokens=4096,
                     openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                     seed=42, presence_penalty=0.1, frequency_penalty=0.1
                     )
```

**How PAL works:**

- PAL uses a Large Language Model (LLM) to read a natural language question and generate a program as an intermediate reasoning step, but it outsources the solving steps to a Python interpreter.

- In PAL, we break the natural language question into executable steps, where the LLM is used only for the learning task, and the problem solving is outsourced to a Python interpreter. This method differs from chain of thought prompting, because it does not get the solution through free-form text. Instead, it moves the solving steps into a program execution environment such as a Python interpreter. For example, for a given natural language question $x$, we generate a reasoning process $t$ that contains interleaved natural language (NL) and programming language (PL) statements. Because we outsource the solution steps to a Python interpreter, we do not give the final answer in the prompt.

- In all these natural language reasoning tasks, using an LLM to generate code and using a Python interpreter to reason gives more accurate results than a larger model. This cooperation between a neural LLM and a symbolic interpreter was shown in 13 math, symbolic, and algorithmic reasoning tasks in BIG-Bench Hard and other benchmarks.

### 2.1 Math problem

```python
pal_chain = PALChain.from_math_prompt(llm, verbose=True, allow_dangerous_code=True)

prompt_Chinese = """罗杰有 5 个网球。他又买了 2 罐网球。
每罐有 3 个网球。他现在有多少个网球？
"""
print(f"中文 Prompt：{prompt_Chinese}")
pal_chain.invoke(prompt_Chinese, return_only_outputs=True)
```

```python
pal_chain = PALChain.from_math_prompt(llm, verbose=True, allow_dangerous_code=True)

prompt_English = """Roger has 5 tennis balls. \
He buys 2 more cans of tennis balls. \
Each can has 3 tennis balls. \
How many tennis balls does he have now?
"""
print(f"英文 Prompt：{prompt_English}")
pal_chain.invoke(prompt_English, return_only_outputs=True)
```

In the `langchain_experimental/pal_chain/math_prompt.py` source of `LangChain`, we can see a `Prompt template` designed for math problems. Its main purpose is to promote in-context learning by giving examples. As the figure below shows:

![PAL math problem prompt template](/images/nb/12-advanced-prompting/7-2.png)

Github link: https://github.com/langchain-ai/langchain/blob/master/libs/experimental/langchain_experimental/pal_chain/math_prompt.py

### 2.2 Color object problem

We solve problems about colored objects on a surface. This task needs us to track the relative position, the absolute position, and the color of each object.

```python
pal_chain = PALChain.from_colored_object_prompt(llm, verbose=True, allow_dangerous_code=True)

prompt_Chinese = """
仅输出代码，不要输出```符号。

在桌子上，你看到一堆物品排列成一排：
紫色回形针、粉色压力球、棕色钥匙扣、绿色抓握式手机充电器、淡紫色小飞虫和酒红色钢笔。
压力球右边的物体是什么颜色的？
"""
print(f"中文 Prompt：{prompt_Chinese}")
pal_chain.invoke(prompt_Chinese, return_only_outputs=True)
```

```python
pal_chain = PALChain.from_colored_object_prompt(llm, verbose=True, allow_dangerous_code=True)

prompt_English = """
only output code，DON'T OUTPUT ```。

On the table, you see a bunch of objects arranged in a row: \
a purple paperclip, a pink stress ball, a brown keychain, \
a green scrunchiephone charger, a mauve fidget spinner, and a burgundy pen. \
What is the color of the object directly to the right of the stress ball?
"""
print(f"英文 Prompt：{prompt_English}")
pal_chain.invoke(prompt_English, return_only_outputs=True)
```

In the `langchain_experimental/pal_chain/colored_object_prompt.py` source of `LangChain`, we can see a `Prompt template` designed for color object problems. Its main purpose is to promote in-context learning by giving examples. As the figure below shows:

![PAL color object problem prompt template](/images/nb/12-advanced-prompting/7-3.png)

Github link: https://github.com/langchain-ai/langchain/blob/master/libs/experimental/langchain_experimental/pal_chain/colored_object_prompt.py

## 3. Summary and discussion
***

The main advantages of PAL are:
- Effectiveness: on 13 math, symbolic, and algorithmic reasoning tasks, using a large language model to generate code and using a Python interpreter to reason is more accurate than using a larger model. For example, PAL with CODEX reached state-of-the-art few-shot accuracy on the GSM8K math word problem benchmark, beating the chain of thought PaLM-540B by an absolute 15% top1.

- Cooperation: the cooperation between a large language model and a symbolic interpreter covers 13 math, symbolic, and algorithmic reasoning tasks in BIG-Bench Hard and other benchmarks. This seamless cooperation is seen as an important step toward a general and robust AI reasoner.

- **Flexibility**: PAL can work with language models of different strength, and it can also work with non-code language models, as long as they have good enough coding ability.

In fact PAL is not fully general. It has some limits at present:
- PAL depends on the large language model to generate a correct program. If the program has a syntax error or a logic error, the interpreter cannot run it or it gives a wrong result.

- PAL at present only fits reasoning tasks that can be expressed in Python code. For some tasks that need a more complex or more specialized language or tool, this method may not apply directly, or it may not work well.

- **PAL needs a fitting program prompt process for each task** (in-context learning). This may need some programming knowledge and experience, and different prompts may affect the generation quality and efficiency of the language model.

Reasons why LLM code generation quality is high:
- The code data used for LLM training has higher quality than text data. Natural text data has too many conflicts in values.

- The "distance between syntax and semantics" in a formal language is lower than in the highly flexible natural language.

- An autoregressive LLM is very helpful for coding.

**Although PAL has limits, the method of generating a program as a reasoning step is still worth deep study, in order to solve more complex problems. This gives it the possibility of wide use.**

📚 Main references:
- ICML 2023 - PAL: Program-aided Language Models, https://icml.cc/virtual/2023/poster/23864

- The LangChain langchain_experimental pal_chain source, https://github.com/langchain-ai/langchain/tree/master/libs/experimental/langchain_experimental/pal_chain
