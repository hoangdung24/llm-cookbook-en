---
title: "Chapter 1: Introduction"
description: "Welcome to the LLM finetuning course and a preview of prompt engineering versus finetuning."
---

# Chapter 1: Introduction

**Instructor: Professor Andrew Ng**

Welcome to the LLM finetuning course taught by Sharon Zhou. When I visit different research groups, I often hear the same question: how can we use these LLMs on our own data or tasks? You may already know how to write prompts for an LLM. This course covers another important tool: finetuning an LLM.

## 1. Prompt engineering and finetuning

In short, finetuning means taking an open source LLM and training it further on your own data. Writing a prompt works well to make an LLM follow instructions and do a task. Examples are extracting keywords or classifying text as positive or negative sentiment.

If you finetune, you can make the LLM do the task you want more reliably. I find it hard to write a prompt that makes an LLM speak in a certain style, such as being more helpful or more polite, or being concise instead of wordy by a specific amount.

Finetuning is also a good way to adjust the tone of an LLM. People now know how well ChatGPT and other popular LLMs answer many questions on specific topics. But individuals and companies also want their own private and proprietary data to have the same connections and interface. One way to do this is to train an LLM on your data. Of course, building an LLM from scratch needs a huge amount of data, maybe hundreds of billions or even over a trillion words, plus a lot of GPU compute.

But with finetuning, you can take an existing LLM and train it further on your own data.

## 2. What the course covers

So in this course you will learn *what* finetuning is, when finetuning helps your *application*, how finetuning fits into *training*, how finetuning differs from *prompt engineering or retrieval augmented generation*, and *how to combine these techniques with finetuning*. You will also look closely at one special variant of finetuning that turned GPT-3 into ChatGPT. It is called instruction finetuning, and it makes an LLM follow instructions.

This course took a lot of work. We thank the whole Laminar team, especially Nina Wei for design, and Tommy Nelson and Jeff Lodwig at deeplearning.ai. In about one hour, this short course will give you a close look at how to build your own LLM by finetuning an existing LLM on your own data. Let's get started.
