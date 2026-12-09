---
title: "Chapter 1: Introduction"
description: "Welcome to the course on large language models with semantic search, taught by Jay Alammar and Luis Serrano from Cohere."
---

# Chapter 1: Introduction

Welcome to the **short course "Large Language Models with Semantic Search", built by Andrew Ng and Cohere partners**. The teachers of this course are **Jay Alammar and Luis Serrano**. Jay and Luis are both experienced machine learning engineers and educators. Jay is a co-author of the book "Hands-On Large Language Models". Luis is the author of "Grokking Machine Learning", and he also taught the "Math for Machine Learning" course at DeepLearning.ai. At Cohere, Jay and Luis work with Neil Amir on a site called LLMU. There they built a lot of experience in teaching developers to use large language models (LLMs). In this course, we will learn how to bring LLMs into the information search of your own applications. For example, suppose we run a site with many articles, like Wikipedia. Or suppose we run a site with many e-commerce products. With LLMs, we can do more.

First, we can let users ask a question, and then the system searches the site or the database to answer it. Second, an LLM can make the retrieved results fit the meaning, or the semantics, of the user question better.

This course includes the following content.

1. We will learn how to use basic keyword retrieval, also called lexical search. This algorithm finds the documents with the highest number of matching words against the query.

2. We will learn how to improve keyword retrieval with a method called Re-rank. As the name suggests, this algorithm ranks the responses by their relevance to the query.

3. We will learn a more advanced search method: dense retrieval (Dense Retrieval). This algorithm tries to search with the real meaning, or the semantic meaning, of the text. This method uses embeddings, a way to map each piece of text to a word vector. We will also build a new vector index from scratch.

4. Like other models, a search algorithm needs a proper evaluation. So we will also learn how to evaluate it well.

5. LLMs can generate answers. So we will also learn how to insert search results into an LLM and let it generate an answer from those results. Dense retrieval with embeddings greatly improves the question-answering ability of an LLM. The LLM first searches and retrieves related documents, then generates an answer from the retrieved information.

Next, let us go deeper and start the lessons.
