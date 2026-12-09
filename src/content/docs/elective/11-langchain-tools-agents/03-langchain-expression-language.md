---
title: "Chapter 3: LangChain Expression Language"
description: "How to use LCEL to build chains, with vector stores, binding, fallbacks, and the standard interfaces."
---

# Chapter 3: LangChain Expression Language

In this chapter we introduce the LangChain Expression Language (LCEL). LCEL is a new syntax and an important addition to the LangChain toolkit. It has many advantages that make working with LangChain and agents simpler and easier.

1. LCEL provides async, batch, and stream support. This makes the code flexible, and the code can run quickly on different servers.
    - Async: a program can run several tasks at the same time, not one after another in order.
    - Batch: a method that processes a group of tasks or data as one batch, not one item at a time.
    - Stream: a method that processes data continuously. Data keeps entering the system and is processed. Stream processing handles data as soon as it arrives, in a continuous way with low latency.

2. LCEL has fallbacks, also called a fallback safety mechanism. Sometimes the LLM result is not reliable. Then you can fall back from the result, and you can even attach the fallback to a whole chain.

3. LCEL adds parallelism to LLMs. LLM runs usually take time, and parallelism speeds up the result.

4. LCEL has built-in logging that records how the agent runs. Even a complex agent benefits from logs, because logs help you understand complex chains and how the agent runs.

In earlier courses we learned that LangChain provides components and chains that combine components to give the LLM more power. But the syntax was very complex. Here LCEL provides a pipe syntax that makes building a complex chain from basic components easy. We can build `Chain = prompt | LLM |OutputParser` with LangChain. We discuss the details below. A chain usually combines a large language model (LLM) with a prompt (Prompt). On that basis we can run a series of operations on text or data.

![image.png](/images/LCEL.png)

- [1. Simple chain](#1-simple-chain)
- [2. A more complex chain](#2-a-more-complex-chain)
  - [2.1 Build a simple vector database](#21-build-a-simple-vector-database)
  - [2.2 Use RunnableMap](#22-use-runnablemap)
- [3. Bind](#3-bind)
  - [3.1 Bind one function](#31-bind-one-function)
  - [3.2 Bind several functions](#32-bind-several-functions)
- [4. Fallbacks](#4-fallbacks)
  - [4.1 Format the output with an older model](#41-format-the-output-with-an-older-model)
  - [4.2 Format the output with a new model](#42-format-the-output-with-a-new-model)
  - [4.3 The fallbacks method](#43-the-fallbacks-method)
- [5. Interface](#5-interface)
  - [5.1 The invoke interface](#51-the-invoke-interface)
  - [5.2 The batch interface](#52-the-batch-interface)
  - [5.3 The stream interface](#53-the-stream-interface)
  - [5.4 The async interface](#54-the-async-interface)
- [6. English prompts](#6-english-prompts)

For easier experiments, we use the SiliconFlow API for the examples below, so the code is modified too.

## 1. Simple chain

Next we still use the OpenAI API, so first we initialize our API key. This method is the same as in the last chapter.

```python
# !pip install langchain
# !pip install openai==0.28
# !pip install "langchain[docarray]"
# !pip install tiktoken
```

```python
import os

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API key from the environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
```

Next we import the LangChain libraries and define a simple chain. This chain has a prompt template, a large language model, and an output parser. We can see it prints the large language model result correctly, so a simple chain is complete.

```python
# Import the modules needed by LangChain
from langchain.prompts import ChatPromptTemplate
from langchain_openai.chat_models import ChatOpenAI
from langchain.schema.output_parser import StrOutputParser

# Use ChatPromptTemplate to create a prompt from a template. The {topic} in the template is replaced with the real topic in later code
prompt = ChatPromptTemplate.from_template(
    "告诉我一个关于{topic}的短笑话"
)

# Create a ChatOpenAI model instance, using Qwen/Qwen3-8B by default
model = ChatOpenAI(temperature=0, model_name="Qwen/Qwen3-8B", max_tokens=4096,
                   openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                   seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                   extra_body={
                       "enable_thinking": False
                   }
                  )

# Create a StrOutputParser instance to parse the output
output_parser = StrOutputParser()

# Create a chain call that connects prompt, model, and output_parser
chain = prompt | model | output_parser

# Call the chain and pass the arguments
print(chain.invoke({"topic": "熊"}))
```

If we look at the output of `Chain`, we see it is the same as we defined: it has three parts, that is `Chain = prompt | LLM |OutputParser `. The `|` symbol is like the Unix pipe operator. It links different components together. It takes the output of one component as the input to the next component. In this chain, the user input passes to the prompt template, then the prompt template output passes to the model, then the model output passes to the output parser.

```python
# Look at the value of Chain
chain
```

## 2. A more complex chain

Next we create a more complex chain. In the earlier courses we saw how to do retrieval augmented generation. So next we use LCEL to repeat that process. We combine the user question with the vector database retrieval result, and use RunnableMap to build a more complex chain.

### 2.1 Build a simple vector database

First we build a vector database. This simple vector database holds only two sentences. It uses OpenAI Embedding as the embedding model. Then we create a retriever with `vector store.as_retriever `.

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import DocArrayInMemorySearch

embedding_model = OpenAIEmbeddings(
    openai_api_key=API_KEY,
    openai_api_base=BASE_URL,
    model="BAAI/bge-m3"
)

# Create a DocArrayInMemorySearch object to store and search document vectors
vectorstore = DocArrayInMemorySearch.from_texts(
    ["哈里森在肯肖工作", "熊喜欢吃蜂蜜"],
    embedding=embedding_model
)

# Create a retriever
retriever = vectorstore.as_retriever()
```

From our earlier learning, if we call `retriever.get_relevant_documents`, we get the relevant retrieved documents. First we ask "哈里森在哪里工作？" (Where does Harrison work?). We see a list of documents returned. It returns the document list sorted by similarity, so the most relevant one is first.

```python
# Get the documents related to the question "Where does Harrison work?"
retriever.invoke("哈里森在哪里工作？")
```

If we change the question, for example "熊喜欢吃什么" (What do bears like to eat?), we can see the order of the questions changes.

```python
# Get the documents related to the question "What do bears like to eat"
retriever.invoke("熊喜欢吃什么")
```

### 2.2 Use RunnableMap

The example above returns two results because there are only two documents in the list. This works for more documents too. Next we add `RunnableMap`. Inside this `RunnableMap` there is not only the user question, but also the matching document list for the question. This adds context to the large model's documents, so it completes the retrieval augmentation. If we ask a question normally, we can see the large model returns the right result from the documents and gives the correct output.

```python
from langchain.schema.runnable import RunnableMap

# Define a template string
template = """仅根据以下上下文回答问题：
{context}

问题：{question}
"""

# Use template as the template
prompt = ChatPromptTemplate.from_template(template)

# Create a processing chain that has the RunnableMap, prompt, model, and output_parser components
chain = RunnableMap({
    "context": lambda x: retriever.get_relevant_documents(x["question"]),
    "question": lambda x: x["question"]
}) | prompt | model | output_parser

# Call the invoke method of chain
chain.invoke({"question": "哈里森在哪里工作?"})
```

If we want to dig deeper into how it works, we can look at `RunnableMap`. We create it as an input and operate on it the same way. We can see that inside it, `RunnableMap` provides two variables, `context` and `question`. One is the retrieved document list, the other is the matching question. Then the large model can summarize and answer the matching question from the provided documents.

```python
# Create a RunnableMap object with two key-value pairs
# The key "context" maps to a lambda function that gets the related documents. The input parameter x is the input dictionary, and the return value is retriever.get_relevant_documents(x["question"])
# The key "question" maps to a lambda function that gets the question. The input parameter x is the input dictionary, and the return value is x["question"]
inputs = RunnableMap({
    "context": lambda x: retriever.get_relevant_documents(x["question"]),
    "question": lambda x: x["question"]
})

# Call the invoke method of inputs and pass a dictionary. The dictionary has one key-value pair, the key "question" and the value "哈里森在哪里工作?"
inputs.invoke({"question": "哈里森在哪里工作?"})
```

## 3. Bind

In the last chapter we introduced OpenAI function calling. The new `function` parameter can decide automatically whether to use a tool function, and if so it returns the arguments to use. Next we also use LangChain to implement this new OpenAI function calling feature. First we need a function description and a function definition. Here the function is still the `get_current_weather` function from the last chapter.

```python
# Define a function
get_current_weather_fn = {
    "name": "get_current_weather",
    "description": "获取指定位置的当前天气情况",
    "parameters": {
      "type": "object",
      "properties": {
        "location": {
          "type": "string",
          "description": "城市和省份，例如：北京，北京市",
        },
        "unit": {"type": "string", "enum": ["摄氏度", "华氏度"]},
      },
      "required": ["location"],
    },
}
```

### 3.1 Bind one function

Next we use the `bind` method to bind the tool function to the large model, and build a simple chain. After the call we can see an `AIMessage` returned. Its `content` is empty, but it returns the arguments for the tool function we need to call.

```python
# Use ChatPromptTemplate.from_messages to create a ChatPromptTemplate object
prompt = ChatPromptTemplate.from_messages(
    [
        ("human", "{input}")
    ]
)

# Use the bind method to bind the functions parameter
model = model.bind(tools=[
    {
        "type": "function",
        "function": get_current_weather_fn
    }
])

runnable = prompt | model

# Call the invoke method
runnable.invoke({"input": "北京天气怎么样？"})
```

### 3.2 Bind several functions

We can also define several `function`s. The large model can decide automatically which function to use in a conversation. Here we define two functions. The first is like the earlier `weather_search`, which searches the weather for a given airport. Then we also define `sports_search`, which searches sports event news. The weather function `weather_search` takes a parameter `airport_code`, the airport code. The sports news function `sports_search` takes a parameter `team_name`, the sports team name. We do not need to run these functions here, because the large model decides automatically from the question whether to call them and returns the arguments. It does not call them for us directly.

```python
weather_search_fn = {
    "name": "weather_search",
    "description": "搜索给定机场代码的天气",
    "parameters": {
        "type": "object",
        "properties": {
            "airport_code": {
                "type": "string",
                "description": "要获取天气的机场代码"
            },
        },
        "required": ["airport_code"]
    }
}

sports_search_fn = {
    "name": "sports_search",
        "description": "搜索最近体育赛事的新闻",
        "parameters": {
            "type": "object",
            "properties": {
                "team_name": {
                    "type": "string",
                    "description": "要搜索的体育队名"
                },
            },
            "required": ["team_name"]
        }
}
```

Next we can use the functions to bind the large model and define a simple chain. We can see that after we ask a related question, the large model can decide automatically and return the correct arguments. It knows a function needs to be called.

```python
# Bind the large model
model = model.bind(tools=[
    {
        "type": "function",
        "function": weather_search_fn
    },
    {
        "type": "function",
        "function": sports_search_fn
    }
])

runnable = prompt | model

runnable.invoke({"input": "爱国者队昨天表现的怎么样?"})
```

## 4. Fallbacks

When we use early OpenAI models such as "text-davinci-001", these models do not support formatted output in a conversation. They output results as strings. This causes trouble when we need to parse the LLM output. For example, the example below uses the early model "text-davinci-001" to answer a user question. We want the LLM to output the result in JSON format.

We define an OpenAI model and create a simple chain, and we add JSON because we want JSON output. We ask simple_model to write three poems and output them in JSON format. Each poem must have: title, author, and the first line of the poem. We can see the result is only a string. It cannot output the specified format. It has some `[`, but in essence it is still one large string, so we cannot parse the output.

> OpenAI retired the model text-davinci-001 on January 4, 2024. You will use the replacement model gpt-3.5-turbo-instruct that OpenAI recommends.

When you use a language model, you often meet problems from the underlying API, whether rate limits or downtime. So when you move an LLM application to a real production environment, guarding against these problems becomes more important. That is why we introduce the idea of `Fallbacks`.

### 4.1 Format the output with an older model

```python
from langchain.llms import OpenAI
import json

# Use an early OpenAI model
simple_model = OpenAI(
    temperature=0,
    max_tokens=1000,
    model="gpt-3.5-turbo-instruct"
)
simple_chain = simple_model | json.loads

challenge = "写三首诗，并以josn格式输出，每首诗必须包含:标题，作者和诗的第一句。"

simple_model.invoke(challenge)
```

If we run with `simple_chain`, we see a JSON decode error, because the returned result is just a string and cannot be parsed. So the code below raises an error.

```python
simple_chain.invoke(challenge)
```

### 4.2 Format the output with a new model

So we see that early OpenAI models do not support formatted output. Even with LangChain and `json.load` added, an error still appears. But if we use the new `gpt-3.5-turbo` model, this problem does not appear.

```python
import json

# Use the new model by default
model = ChatOpenAI(temperature=0, model_name="Qwen/Qwen3-8B", max_tokens=4096,
                   openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                   seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                   extra_body={
                       "enable_thinking": False
                   }
                  )

chain = model | StrOutputParser() | json.loads

challenge = "写三首诗，并以josn格式输出，不要输出其他内容，每首诗必须包含:标题，作者和诗的第一句。"

chain.invoke(challenge)
```

### 4.3 The fallbacks method

Then you may wonder: is there a way to give an early model the formatted output effect without changing much code, instead of writing complex formatting code to work on the result? Here we can use `fallbacks` to give an early model this formatting ability. From the result we can also see that we successfully used `fallbacks` to give the simple model formatting ability.

```python
# Use the with_fallbacks mechanism
final_chain = simple_chain.with_fallbacks([chain])

# Call the invoke method of final_chain and pass the challenge argument
final_chain.invoke(challenge)
```

### 4.4 How do fallbacks work?

When we call an LLM, the call often fails because of an underlying API problem, a rate problem, or a network problem. In this case we can use the fallback method to solve it. Specifically, it uses another LLM in place of the LLM that cannot run, to produce a result. See the example below:

```python
from langchain_core.chat_models.openai import ChatOpenAI
from langchain_core.chat_models.anthropic import ChatAnthropic

model = ChatAnthropic().with_fallbacks([ChatOpenAI()])
model.invoke('hello')
```

In this case it usually answers with ChatAnthropic first. But if the ChatAnthropic call fails, it falls back to the ChatOpenAI model to generate the response. If both LLMs fail, it falls back to a hard-coded response. The hard-coded default response handles exception cases or gives a backup option when the needed information cannot come from an external source, for example "Looks like our LLM providers are down. Here's a nice 🦜️ emoji for you instead." (It looks like our LLM providers have a problem. So here is a cute 🦜️ emoji for you.)

If you want to learn more about fallbacks, see the [official documentation](https://python.langchain.com/docs/guides/fallbacks).

## 5. Interface

In LangChain there are many interfaces. The standard interfaces that are exposed include:

- stream: return the output as a stream.
- invoke: call the chain on an input.
- batch: call the chain in parallel on a list of inputs.

These also have matching async methods:

- astream: return the output as an async stream.
- ainvoke: call the chain asynchronously on an input.
- abatch: call the chain in parallel asynchronously on a list of inputs.

First we define a simple prompt template, "给我讲一个关于{主题}的短笑话" (Tell me a short joke about {topic}). Then we define a simple chain `Chain = prompt | LLM | OutputParser`.

```python
# Create a ChatPromptTemplate object, using the template "Tell me a short joke about {topic}"
prompt = ChatPromptTemplate.from_template(
    "给我讲一个关于{topic}的短笑话"
)

# Create a ChatOpenAI model
model = ChatOpenAI(temperature=0, model_name="Qwen/Qwen3-8B", max_tokens=4096,
                   openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                   seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                   extra_body={
                       "enable_thinking": False
                   }
                  )

# Create a StrOutputParser object
output_parser = StrOutputParser()

# Create a chain that connects prompt, model, and output_parser
chain = prompt | model | output_parser
```

### 5.1 The invoke interface

Next we use the matching interfaces. For example, first we use the normal `invoke` call. This is also the method shown above. We get the matching result.

```python
chain.invoke({"topic": "熊"})
```

### 5.2 The batch interface

We try the `batch` interface. We see the large model can return answers for two questions. We give the chain a list of inputs. The list can hold several questions, and it returns the answers for several questions at the end.

```python
chain.batch([{"topic": "熊"}, {"topic": "狐狸"}])
```

### 5.3 The stream interface

Next let us look at the `stream` interface, that is streaming output. This feature matters, because it can save the user from waiting. The user sees word after word appear instead of an empty screen, which gives a better user experience.

```python
for t in chain.stream({"topic": "熊"}):
    print(t)
```

### 5.4 The async interface

We can also try an async call, using `ainvoke`.

```python
response = await chain.ainvoke({"topic": "熊"})
response
```

## 6. English prompts

**1. Build a simple chain**

```python
prompt = ChatPromptTemplate.from_template(
    "tell me a short joke about {topic}"
)
model = ChatOpenAI(temperature=0, model_name="Qwen/Qwen3-8B", max_tokens=4096,
                   openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                   seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                   extra_body={
                       "enable_thinking": False
                   }
                  )
output_parser = StrOutputParser()

chain = prompt | model | output_parser

chain.invoke({"topic": "bears"})
```

**2.1 Build a simple document database**

```python
embedding_model = OpenAIEmbeddings(
    openai_api_key=API_KEY,
    openai_api_base=BASE_URL,
    model="BAAI/bge-m3"
)

vectorstore = DocArrayInMemorySearch.from_texts(
    ["harrison worked at kensho", "bears like to eat honey"],
    embedding=embedding_model
)
retriever = vectorstore.as_retriever()
```

```python
retriever.invoke("where did harrison work?")
```

```python
retriever.invoke("what do bears like to eat")
```

```python
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

chain = RunnableMap({
    "context": lambda x: retriever.invoke(x["question"]),
    "question": lambda x: x["question"]
}) | prompt | model | output_parser

chain.invoke({"question": "where did harrison work?"})
```

**3.2 Use RunnableMap**

```python
inputs = RunnableMap({
    "context": lambda x: retriever.invoke(x["question"]),
    "question": lambda x: x["question"]
})

inputs.invoke({"question": "where did harrison work?"})
```

**3.1 Bind one function**

```python
weather_search_fn {
  "name": "weather_search",
  "description": "Search for weather given an airport code",
  "parameters": {
    "type": "object",
    "properties": {
      "airport_code": {
        "type": "string",
        "description": "The airport code to get the weather for"
      },
    },
    "required": ["airport_code"]
  }
}
```

```python
prompt = ChatPromptTemplate.from_messages(
    [
        ("human", "{input}")
    ]
)
model = model.bind(tools=[
    {
        "type": "function",
        "function": weather_search_fn
    },
])

runnable = prompt | model

runnable.invoke({"input": "what is the weather in sf"})
```

**3.2 Bind several functions**

```python
weather_search = {
  "name": "weather_search",
  "description": "Search for weather given an airport code",
  "parameters": {
    "type": "object",
    "properties": {
      "airport_code": {
        "type": "string",
        "description": "The airport code to get the weather for"
      },
    },
    "required": ["airport_code"]
  }
}
sports_search_fn = {
  "name": "sports_search",
  "description": "Search for news of recent sport events",
  "parameters": {
    "type": "object",
    "properties": {
      "team_name": {
        "type": "string",
        "description": "The sports team to search for"
      },
    },
    "required": ["team_name"]
  }
}
```

```python
model = model.bind(tools=[
    {
        "type": "function",
        "function": weather_search_fn
    },
    {
        "type": "function",
        "function": sports_search_fn
    }
])

runnable = prompt | model

runnable.invoke({"input": "how did the patriots do yesterday?"})
```

**4.1 Format the output with an older model**

```python
simple_model = OpenAI(
    temperature=0,
    max_tokens=1000,
    model="gpt-3.5-turbo-instruct"
)
simple_chain = simple_model | json.loads

challenge = "write three poems in a json blob, where each poem is a json blob of a title, author, and first line"

simple_model.invoke(challenge)
```

**The older model does not support it, so a decode error appears**

```python
simple_chain.invoke(challenge)
```

**4.2 A newer model can format the output**

```python
model = ChatOpenAI(temperature=0, model_name="Qwen/Qwen3-8B", max_tokens=4096,
                   openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                   seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                   extra_body={
                       "enable_thinking": False
                   }
                  )

chain = model | StrOutputParser() | json.loads

challenge = "write three poems in a json blob, where each poem is a json blob of a title, author, and first line"

chain.invoke(challenge)
```

**4.3 The fallback mechanism**

```python
final_chain = simple_chain.with_fallbacks([chain])

final_chain.invoke(challenge)
```

**5. Interface**

```python
prompt = ChatPromptTemplate.from_template(
    "Tell me a short joke about {topic}"
)

output_parser = StrOutputParser()

chain = prompt | model | output_parser
```

**5.1 The invoke interface**

```python
chain.invoke({"topic": "bears"})
```

**5.2 The batch interface**

```python
chain.batch([{"topic": "bears"}, {"topic": "frogs"}])
```

**5.3 The stream interface**

```python
for t in chain.stream({"topic": "bears"}):
    print(t)
```

**5.4 The async interface**

```python
response = await chain.ainvoke({"topic": "bears"})
response
```
