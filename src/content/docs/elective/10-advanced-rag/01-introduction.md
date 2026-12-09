---
title: "Chapter 1: Introduction"
description: "This chapter introduces the course on building and evaluating advanced RAG applications with LLMs."
---

# Chapter 1: Introduction

This course looks in depth at how to use Retrieval-Augmented Generation (RAG) to let Large Language Models (LLMs) answer questions on the user's own data. The goal of this course is to present the key techniques and evaluation frameworks you need to build and run a high-quality RAG system.

## 1. Background

In this course, we first look at why RAG matters. RAG gives the LLM highly relevant context through effective retrieval, so the model can produce accurate answers. We also show how a good evaluation framework helps you iterate on and improve the RAG system during initial development and after deployment.

## 2. Course overview

- **Advanced retrieval methods**: This course presents two advanced retrieval methods, sentence window retrieval and auto-merging retrieval. These methods give the LLM better context than traditional methods.
  - **Sentence window retrieval**: This method retrieves not only the most relevant sentence, but also a window of sentences before and after it in the document.
  - **Auto-merging retrieval**: This method organizes documents into a tree structure. When a child node is found relevant, it provides the full text of the parent node as context.

- **Evaluation metrics**: This course explains how to use three evaluation metrics (context relevance, groundedness, and answer relevance) to measure the performance of an LLM question-answering system.
  - **Context relevance**: This metric measures how relevant the retrieved text chunks are to the user's question.
  - **Groundedness**: This metric checks whether the generated answer is based on reliable sources of information.
  - **Answer relevance**: This metric checks whether the generated answer relates directly to the user's question.

- **Hands-on practice**: The second half of the course gives hands-on work. It teaches how to use these retrieval and evaluation methods to iterate on and improve a RAG system. It also shows how to use systematic experiment tracking to set a baseline and improve quickly.

## 3. Expert guidance

- **Jerry Liu**: Jerry is the co-founder and CEO of LlamaIndex. He shares his views on the evolution of RAG practice from social media.
- **Anupam Datta**: Anupam is the co-founder and chief scientist of TruEra. He brings more than ten years of research on trustworthy AI and on how to monitor, evaluate, and improve AI application performance, and he gives deep insight for the course.

## 4. Course highlights

- **Sentence window retrieval and auto-merging retrieval**: These two methods improve the LLM's understanding of context by providing more coherent text chunks.
- **The RAG triad evaluation system**: This course presents an effective set of metrics to measure how a RAG system performs in retrieval, understanding, and answer generation.
- **Hands-on work**: The course uses code demos and real cases, so students can practice these advanced retrieval and evaluation methods themselves.

## 5. Audience and expected outcomes

- **Who should take this course**: This course suits data scientists, machine learning engineers, and AI researchers. Students need basic knowledge of machine learning and natural language processing.
- **Expected outcomes**: After the course, students will be able to design and implement an efficient RAG system, improve the LLM's context retrieval, and effectively evaluate and improve the performance of these systems.

## 6. Acknowledgments

Thanks to everyone who helped create this course, including Logan Markehwich from the LlamaIndex team, Shayak Sen, Joshua Reini, and Barbara Lewis from the TruEra team, and Eddie Shyu and Dialla Ezzeddine from the DeepLearning.ai team.
