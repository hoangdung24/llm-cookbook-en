---
title: "LangChain: Chat with Your Data: Chapter 1: Introduction"
description: "What this course covers and how LangChain lets a language model answer with your own data."
---

Welcome to "Part 4: Use LangChain to access personal data"!

This course is based on the "LangChain Chat With your Data" course, which LangChain founder Harrison Chase made with Deeplearning.ai. It shows how to use the LangChain framework to let a language model access and use your own data.

## 1. Background

A large language model (LLM), such as ChatGPT, can answer many different questions. But the knowledge in a large model comes from its training data set. It does not have your information, such as your personal data or your company data. It also does not have the newest news, such as articles or news published after the model was trained. So the answers from the model are limited.

If you can **let the large model answer your question with information from your own data, on top of its training data set**, then you get more useful answers.

## 2. Course basics

**LangChain is an open source framework for building large model applications.** It comes as two packages, one for Python and one for JavaScript. It is made of modular components. You can use each component alone, or chain them together for an end-to-end application.

The LangChain components are:

- Prompts: the way to make the model do an action.
- Models: large language models, chat models, and text representation models. Many model integrations are included.
- Indexes: the way to get data, and you can use them with a model.
- Chains: end-to-end features.
- Agents: use the model as a reasoning engine.

This course shows a typical LangChain case: **a chat system built on your own data**. First, we learn how to load documents from different data sources with the LangChain document loader. Then, we learn how to split those documents into chunks with full meaning. This step looks simple, but different handling can change the result a lot. Next, we explain semantic search and information retrieval to get reference documents related to a user question. This method is simple, but it does not work in some cases. We analyze those cases and give solutions. Last, we explain how to use the retrieved documents to let a large language model (LLM) answer questions about the documents.

The whole flow covers data import, information retrieval, and question answering. You can learn how to use each component, and you can also build the chat system as a whole. If you want to learn the basics of LangChain first, you can study the "LangChain for LLM Application Development" part.

This unit helps you gain the skill to build a language model application with your own data. Let us start and explore the power of a personal chat system!
