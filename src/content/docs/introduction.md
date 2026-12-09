---
title: "Introduction"
description: "What the LLM Cookbook covers, who it is for, and what you need to start."
---

Welcome to *LLM Cookbook for Developers*. This book collects the classic large
language model courses that Andrew Ng built with OpenAI, and it explains them
for developers who want to build applications.

Recent large pretrained language models such as GPT-4 hold billions of
parameters. They learn from large text corpora and gain strong language
understanding and generation. At the same time, API services from OpenAI and
other companies make these models easy to reach. This book shows you how to use
these models to build useful applications.

## What the book covers

First, the book explains Prompt Engineering. A prompt is the bridge between the
user and the model, and a better prompt gives a better result. Through examples,
you learn prompt design for common tasks such as text summarization, reasoning,
and transformation.

Second, the book shows you how to build a complete question and answer system on
the ChatGPT API. This part covers the basic rules for large language models,
input classification and moderation, chain of thought reasoning, chained
prompts, and output checks. This part introduces a new way to build applications
with large models.

A prompt or a chain of prompts is only part of an application. Many application
steps share glue code, such as parsing output and passing values between steps.
Harrison Chase created LangChain, an open source framework for large model
applications, to remove this glue code.

In the LangChain part, you learn how to combine LangChain with the ChatGPT API
to build a large model application. This part covers models, prompts and
parsers, the memory an application needs, chains, a question and answer system
over documents, evaluation, and agents.

Current large pretrained language models such as ChatGPT depend on general
training data. They cannot use your private data, such as your own information
or your company data, to make a personal answer. They also cannot read your
latest data, because they stop at the end of their training set. As a result,
they fail on many questions that need your own context. When you give a model
direct access to your own data, and let it read your newest data, its answers
improve a lot.

The last part of the book shows you how to use LangChain with your own data.
This part covers loading and splitting local documents, vector stores and
embeddings, retrieval, and question answering and chat over private data.

The book covers many sides of large model application development. Even without
years of programming experience, you can start with large models and build a
useful AI product. If you meet a problem while you learn, ask us at any time.
Enjoy your journey with large models.
