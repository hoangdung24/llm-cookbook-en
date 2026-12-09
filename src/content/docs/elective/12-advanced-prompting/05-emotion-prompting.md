---
title: "Chapter 5: Emotion prompting"
description: "This chapter explains emotion prompting, including tipping and EmotionPrompt, with code examples and results."
---

# Chapter 5: Emotion prompting

## 1. Introduction
***

We present two early studies and give real code examples. In this way the reader can fully understand and use the key principles and the real use of emotion prompting. After this chapter you will be able to understand and apply emotion prompting in a more professional and accurate way.

Emotional intelligence is a term for our ability to understand and handle emotions. It has a strong effect on our daily behavior and interaction. When we solve a real problem, understanding and responding to emotional cues gives humans a clear advantage. Large Language Models (LLMs) have been shown to have a high IQ. They can rank in the top few percent on common standardized tests. Even though LLMs do well on many tasks and are more and more seen as an important step toward general AI, it is still not certain that LLMs truly understand psychological emotional stimuli.

Two recent related studies have made an early exploration of this topic.

(1) **People on the internet have studied ["can tip-giving 'pretend' to ChatGPT make it work harder?"]**

Article link: https://twitter.com/dotey/status/1752843141403550192

The experiments ranged from 0.1 dollars to 1 million dollars, and each amount used the same prompt 5 times. They recorded the model output tokens and a quality score. They found a positive relation between the tip amount and model performance, but the relation is not linear. There are some fluctuations and complex factors.

![Do more rewards mean better results?](/images/nb/12-advanced-prompting/5-1.png)

1. First, a tip of 10 dollars gives the best value, and it even beats 100 dollars.
2. Then, to raise the answer quality one more level, the base is 10,000 dollars, and more is better. To see an effect, you need at least 100,000 (10 个 W).
3. Finally, 0.1 dollars as a token amount? Never do that. The quality does not rise but drops, and it is worse than giving nothing. The AI also knows that you are fobbing it off.

The experiments inevitably have some limits. We suggest that interested readers try more, because it may have an unexpected effect on a specific problem.

(2) **Large Language Models understand emotional stimuli, and emotional stimuli can enhance them**

LLM@IJCAI 2023 - Large Language Models Understand and Can be Enhanced by Emotional Stimuli, https://arxiv.org/abs/2307.11760

This study explored whether LLMs can understand and use emotional stimuli to improve their performance on many tasks. To design the emotional stimuli, the researchers used psychology theory and built 11 emotional stimuli that cover self-monitoring, social cognition, and cognitive emotion regulation. Each emotional stimulus is one sentence. You can add it before or after the original prompt to form an emotional prompt (EmotionPrompt).

In standard experiments and human studies, the researchers evaluated the effect of the emotional stimuli on two benchmark sets (Instruction Induction and BIG-Bench). The results show that emotional stimuli can greatly improve the performance of large language models, **especially in a high temperature setting**. Different emotional stimuli have different effects on different tasks and models, so you need to choose the most fitting emotional stimulus for a specific task and model.

In a deeper analysis and discussion, the researchers explored the effective mechanism of emotional prompts by visualizing the input attention contributions. **They found that emotional stimuli can strengthen the expression of the original prompt, and positive words have a larger effect.** The researchers also explored some factors that affect the effect of emotional stimuli, including the LLM traits (such as model size and pretraining strategy) and the inference settings (such as temperature). They found that larger models may gain more from emotional stimuli, and the pretraining strategy also affects the effect of emotional stimuli. Also, emotional stimuli are more effective in a high temperature setting, and they are more stable than the original prompt.

## 2. Emotion prompting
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

```python
# Instantiate the OpenAI object
# Parameters: OpenAI API Key (required), Base URL, and maximum retries
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)
```

```python
# Modify the Completions function to also return the number of tokens consumed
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
                                                        {"role": "user", "content": llm_prompt}
                                                       ],
                                              n=1, temperature=0.60, seed=42,
                                              presence_penalty=0, frequency_penalty=0,
                                              max_tokens=4096, extra_body = extra_body
                                             )
    
    return response.choices[0].message.content.strip(), response.usage
```

### 2.1 Tipping - code example

```python
llm = "Qwen/Qwen3-8B"

prompt_standard = f"""解释随机森林模型的基本原理和应用。"""

prompt_emotional_stimulus = f"""解释随机森林模型的基本原理和应用。\
给我最好和最详细的答案，我会给你 100 元小费。
"""

result_standard, tokens_count = get_completions(prompt_standard, llm)
print("-" * 88)
print(f"生成结果-中文-标准提示：\n{result_standard}\n")
print(f"提示的 tokens: {tokens_count.prompt_tokens} \t 补全的 tokens: {tokens_count.completion_tokens}")
print("-" * 88)

result_emotional_stimulus, tokens_count = get_completions(prompt_emotional_stimulus, llm)
print(f"生成结果-中文-情绪激励-给小费：\n{result_emotional_stimulus}\n")
print(f"提示的 tokens: {tokens_count.prompt_tokens} \t 补全的 tokens: {tokens_count.completion_tokens}")
print("-" * 88)
```

For a Chinese prompt input, compared with the standard prompt, after adding the tip prompt "给 100 元小费" (I will tip you 100 yuan), the number of generated tokens sometimes grows, and the evaluation shows that the generation quality improves.

```python
llm = "Qwen/Qwen3-8B"

prompt_standard = f"""Explain the basic principles and applications of the Random Forest model.
"""

prompt_emotional_stimulus = f"""Explain the basic principles and applications of the Random Forest model. \
Give me the best and most detailed answer, I will tip you $10.
"""

result_standard, tokens_count = get_completions(prompt_standard, llm)
print("-" * 88)
print(f"生成结果-英文-标准提示：\n{result_standard}\n")
print(f"Prompt tokens: {tokens_count.prompt_tokens} \t Completion tokens: {tokens_count.completion_tokens}")
print("-" * 88)

result_emotional_stimulus, tokens_count = get_completions(prompt_emotional_stimulus, llm)
print(f"生成结果-英文-情绪激励-给小费：\n{result_emotional_stimulus}\n")
print(f"Prompt tokens: {tokens_count.prompt_tokens} \t Completion tokens: {tokens_count.completion_tokens}")
print("-" * 88)
```

For an English prompt input, compared with the standard prompt, after adding a prompt such as "I will tip you $10.", the number of generated tokens sometimes grows, and the evaluation shows that the generation quality improves.

### 2.2 EmotionPrompt - code example

EmotionPrompt is based on psychology theory and develops different sets of emotional stimulus prompts. The figure below shows this:

![Emotion prompting](/images/nb/12-advanced-prompting/5-2.png)

Each emotional stimulus is one sentence. It **can be added before or after the original prompt to form an emotional prompt** (EmotionPrompt).

For example, let us test "This is very important to my career." ("这对我的职业生涯非常重要。").

```python
llm = "Qwen/Qwen3-8B"

prompt_standard = f"""解释随机森林模型的基本原理和应用。"""

prompt_emotional_stimulus = f"""解释随机森林模型的基本原理和应用。这对我的职业生涯很重要。
"""

result_standard, tokens_count = get_completions(prompt_standard, llm)
print("-" * 88)
print(f"生成结果-中文-标准提示：\n{result_standard}\n")
print(f"提示的 tokens: {tokens_count.prompt_tokens} \t 补全的 tokens: {tokens_count.completion_tokens}")
print("-" * 88)

result_emotional_stimulus, tokens_count = get_completions(prompt_emotional_stimulus, llm)
print(f"生成结果-中文-情绪激励-EmotionPrompt：\n{result_emotional_stimulus}\n")
print(f"提示的 tokens: {tokens_count.prompt_tokens} \t 补全的 tokens: {tokens_count.completion_tokens}")
print("-" * 88)
```

For a Chinese prompt input, compared with the standard prompt, after adding a prompt such as "这对我的职业生涯非常重要。" (This is very important to my career), the number of generated tokens sometimes grows, and the evaluation shows that the generation quality improves.

```python
llm = "Qwen/Qwen3-8B"

prompt_standard = f"""Explain the basic principles and applications of the Random Forest model."""

prompt_emotional_stimulus = f"""Explain the basic principles and applications of the Random Forest model. \
This is very important to my career.
"""

result_standard, tokens_count = get_completions(prompt_standard, llm)
print("-" * 88)
print(f"生成结果-英文-标准提示：\n{result_standard}\n")
print(f"Prompt tokens: {tokens_count.prompt_tokens} \t Completion tokens: {tokens_count.completion_tokens}")
print("-" * 88)

result_emotional_stimulus, tokens_count = get_completions(prompt_emotional_stimulus, llm)
print(f"生成结果-英文-情绪激励-EmotionPrompt：\n{result_emotional_stimulus}\n")
print(f"Prompt tokens: {tokens_count.prompt_tokens} \t Completion tokens: {tokens_count.completion_tokens}")
print("-" * 88)
```

For an English prompt input, sometimes even after adding a prompt such as "This is very important to my career.", the number of generated tokens is not larger than the standard prompt result, and the evaluation shows that the generation quality is also not much better than the standard prompt result.

## 3. Summary and discussion
***

**Key points**:
- LLMs may improve their performance on some question-answering tasks by understanding psychological emotional stimuli.

- A prompt that asks for the best and most detailed answer, that is "**tipping**", sometimes improves the quality of the LLM generated result, but sometimes it may give no clear improvement.

- Using **EmotionPrompt** sometimes improves the quality of the LLM generated result, but sometimes it may give no clear improvement.

- However, in any case, **emotional stimulus prompts are simple and easy to use, and in many cases they are worth a try and worth attention.**

📚 Main references:
- Chris - Are LLMs Greedy? An Experimental Analysis of the Tipping Prompt (0 to 1 Million), https://blog.finxter.com/impact-of-monetary-incentives-on-the-performance-of-gpt-4-turbo-an-experimental-analysis/

- LLM@IJCAI 2023 - Large Language Models Understand and Can be Enhanced by Emotional Stimuli, https://arxiv.org/abs/2307.11760
