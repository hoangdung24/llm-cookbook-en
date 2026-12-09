---
title: "Advanced Retrieval: Chapter 1: Introduction"
description: "Welcome to Advanced Retrieval for AI with Chroma, and an overview of the course topics."
---

## Advanced Retrieval Techniques with Chroma

## Introduction

Welcome to the "Advanced Retrieval Techniques with Chroma" course 👏🏻👏🏻

Chroma co-founder Anton Troynikov and DeepLearning.AI developed this course together. It introduces advanced retrieval techniques built on `chroma`, with the goal of improving the accuracy of retrieval results.

RAG (Retrieval Augmented Generation) finds relevant text and gives it to a large language model (LLM) as reference material. This improves the accuracy and reliability of the LLM on a specific task.

The problem with this method is that the embedding model may find text on a similar topic to the query, but the text does not contain the answer we want. That text then interferes with the LLM answer. To solve this problem, we can use query expansion. Method one: rephrase or rewrite the initial query in different ways, and expand it into several queries. Method two: guess or supply a reference answer, so we can see whether our text collection holds something closer to the answer. This avoids distractors that match the query topic but do not hold the answer.

Query expansion is only one method. After this course, you will know more ways to improve retrieval, and you can build stronger AI systems.


## Course content

In this course, you will learn a set of ideas and techniques:

 - Overview of embeddings-based retrieval
 - Pitfalls of retrieval: why simple vector retrieval sometimes fails
 - Query expansion
 - Re-ranking with cross-encoders
 - Embedding Adaptors
 - Other techniques

## Acknowledgements

Finally, special thanks to the Chroma team (Jeff Huber, Hammad Bashir, Liquan Pei, Ben Eggers) and the DeepLearning.AI team (Geoff Ladwig and Esmael Gargari) for their contributions to this course.
