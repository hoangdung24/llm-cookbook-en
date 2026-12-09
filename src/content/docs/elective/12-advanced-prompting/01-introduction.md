---
title: "Chapter 1: Introduction"
description: "This chapter introduces the course on advanced prompting methods, with theory and code for each technique."
---

# Chapter 1: Introduction

👨‍💻👨‍💻 Contributors: Zeng Haolong (prospective Datawhale member) and Zou Yuheng (Datawhale member).

🎉🎉 Welcome to this course. Here we look closely at some advanced prompting methods. We cover their basic theory and their code. We explain the key principles in detail and give real code examples. In this way you can fully understand and use these methods.

🚀🚀 This course is an important part of the LLM practice courses that Datawhale gives to developers.

## 1. Course overview

> Let us be empowered by AI, not crushed by AI.

Prompt engineering for Large Language Models (LLMs) means designing high-quality prompts on purpose. A good prompt guides the LLM to more accurate and reliable output. It also helps the model meet the goal. In this way you get more efficient and more intelligent information processing and decisions.

Datawhale gives a Chinese course on ChatGPT prompt engineering for developers. That course is based on the [ChatGPT Prompt Engineering for Developers](https://www.deeplearning.ai/short-courses/chatgpt-prompt-engineering-for-developers/) course by [Andrew Ng](https://www.andrewng.org/) and [Isa <span style="color:black">&#8226;</span> Fulford](https://twitter.com/isafulf). That course is an easy introduction to building prompts. It also shows how to use the OpenAI API for common tasks: summarizing, inferring, and transforming. It is the first step in LLM development. But it is not enough if you want to study prompt engineering deeply and use the full power of LLMs.

🥳🥳 So this course focuses on the basic theory and code for some advanced prompting methods. We explain the key principles in detail and give real code examples. In this way the reader can fully understand and use these advanced prompting methods. After this course you will be able to understand and apply these advanced prompting methods in a professional and accurate way. **The main topics of this course are:**

- **Chain of thought and self-consistency.** The core of chain of thought (CoT) is discrete prompt learning. The model generates a series of intermediate reasoning steps, and this improves its ability to do complex reasoning. When examples for a chain of thought prompt are few or hard to get, zero-shot chain of thought helps. Self-consistency extends the chain of thought. It generates many chains of thought and picks the final answer by majority vote. Self-consistency uses one idea: a complex reasoning problem usually has one correct answer, but many different ways of thinking reach it.

- **Prompt optimization tools.** Use an LLM to optimize the input prompt. We usually follow some principles and strategies to write an effective prompt that gives a high-quality answer. In fact, we can also use these principles and strategies to optimize a prompt well.

- **ReAct, reasoning and acting.** ReAct = Reason + Action. The ReAct method guides the LLM to generate reasoning text for a task. That text triggers a search action or a tool call. In this way it improves performance on question-answering tasks.

- **Emotion prompting.** LLMs may improve their performance on some question-answering tasks by reading psychological and emotional stimuli. Emotional prompts are simple and easy to use. In many cases they are worth a try and worth attention.

- **Step-back prompting.** A simple prompt technique called step-back prompting lets LLMs abstract. The model abstracts high-level concepts and key principles from an example that contains specific details. It uses those concepts and principles to guide reasoning. In this way LLMs greatly improve their ability to follow the correct reasoning path.

- **Program-aided LLM.** PAL: **P**rogram-**a**ided **L**anguage Models use a Python program as an intermediate reasoning step. They outsource the solving and the computing to an external Python interpreter, instead of relying on the language model alone.

- **Skeleton of thought.** Skeleton of Thought (SoT) does not generate the answer in order. It generates different parts of the answer in parallel. More precisely, given a question, SoT first guides the LLM to build a thought skeleton (several key points). Then it uses batch decoding or parallel API calls to expand the key points in parallel. Finally it joins the outputs to get the final answer.

## 2. Other notes

📢📢 While making this course, we left out some well-known prompting methods:

- Generated knowledge prompting. Paper: [ACL 2022 - Generated Knowledge Prompting for Commonsense Reasoning](https://arxiv.org/abs/2110.08387). This method generates knowledge from the language model. Then it uses that knowledge as extra input when it answers the question. This shows that an LLM can be a flexible external source of knowledge that improves commonsense reasoning. Reason for omission: step-back prompting is more advanced. It works in a similar way, by generating background knowledge and basic principles to help reasoning.

- Prompt chaining. Prompt chaining ([Prompt Chaining](https://docs.anthropic.com/claude/docs/prompt-chaining)) is a method that breaks a task into subtasks. After you define the subtasks, you give the subtask prompts to the LLM. The result becomes part of a new prompt. Reason for omission: breaking a task into well-defined subtasks is sometimes hard. The difficulty of making a good prompt chain also varies with the problem. Also, if an early response is wrong, it can cause confusion in later prompts.

- Some automatic prompt engineering methods already exist, for example [APE](https://openreview.net/forum?id=92gvk82DE-), [AutoPrompt](https://aclanthology.org/2020.emnlp-main.346.pdf), [PromptBreeder](https://arxiv.org/pdf/2309.16797.pdf), and [PromptAgent](https://arxiv.org/abs/2310.16427). Reason for omission: they are not as general, effective, or easy to use as expected. They need search and optimization for each specific task, and they are still being studied.

- [Active Prompting](https://arxiv.org/pdf/2302.12246.pdf). A method that uses chain of thought to actively prompt an LLM. The first step is to choose whether to query the LLM with a few CoT examples. Then it generates k possible answers for a set of training questions and computes an uncertainty value from those k answers (using disagreement). Next, a human annotates the most uncertain questions, and the new annotated examples are used to infer each question. Reason for omission: it improves chain-of-thought reasoning only a little, and it sometimes needs human-designed CoT reasoning for annotation. That is inconvenient.

- [Least to Most Prompting (LtM)](https://openreview.net/forum?id=WZH7099tgfM). It develops the chain of thought prompt process further. Like chain of thought prompting, the problem is broken into a set of subtasks that build on each other. In the second step, the subtasks are solved one by one. Unlike chain of thought, the solutions to earlier subtasks go into the prompt to help solve the next question. Reason for omission: it is similar to CoT.

- [Directional stimulus prompting](https://arxiv.org/pdf/2302.11520.pdf). A new framework that guides black-box LLMs toward a specific expected output direction. This method does not tune the LLM directly. Instead it trains an adjustable policy LM that generates an extra directional stimulus prompt for each input example. These prompts act as subtle, instance-specific hints that guide the LLM to the wanted result, for example to include specific keywords in a generated summary. Reason for omission: the implementation is complex and not easy to use.

- Some very complex prompting strategies, such as [ToT (Tree of Thoughts)](https://arxiv.org/abs/2305.10601), [PoT (Program of Thoughts)](https://openreview.net/forum?id=YfZ4ZPt8zd), [GoT (Graph of Thoughts)](https://arxiv.org/abs/2308.09687), and [AoT (Algorithm of Thoughts)](https://arxiv.org/abs/2308.10379). Reason for omission: these methods are not widely applicable, and their implementation is quite complex. They are mainly used to study how to improve reasoning, and they set new best results on some benchmarks. For many existing tasks that GPT-3.5 Turbo and GPT-4 already do well, such as creative writing, knowledge question answering, text summarization, sentiment analysis, and machine translation, a deliberate search such as ToT may not be needed.

💻💻 Programming environment for the lab code:

- `Anaconda + Python 3.8.10` (Python version must be Python 3.7+)

- Main dependency libraries: `openai==1.10.0`, `langchain==0.1.5`, `langchain-experimental==0.0.50`, `langchain-openai==0.0.5`, `numexpr==2.8.6`, `google-search-results==2.4.2`

- LLM: `gpt-3.5-turbo-0125`

📚📚 Prerequisites:

- Know the basic concepts related to LLMs, such as prompt learning, prompt engineering, instruction following, zero-shot and few-shot prompting, in-context learning, and retrieval-augmented generation.

- Know the OpenAI API, including keys, key parameters, and message types, and be able to use the Python openai library well.
