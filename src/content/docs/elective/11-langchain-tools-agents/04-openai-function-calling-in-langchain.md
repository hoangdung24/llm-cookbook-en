---
title: "Chapter 4: OpenAI Function Calling in LangChain"
description: "How to use Pydantic to define OpenAI functions and call them from LangChain chains."
---

# Chapter 4: OpenAI Function Calling in LangChain

 - [1. Set the OpenAI API key](#1-set-the-openai-api-key)
 - [2. Pydantic syntax](#2-pydantic-syntax)
     - [2.1 Create a simple Python class](#21-create-a-simple-python-class)
     - [2.2 Create a class with Pydantic](#22-create-a-class-with-pydantic)
 - [3. Define an OpenAI function based on Pydantic](#3-define-an-openai-function-based-on-pydantic)
     - [3.1 Build the OpenAI function](#31-build-the-openai-function)
     - [3.2 Use the function through LangChain](#32-use-the-function-through-langchain)
     - [3.3 Force the function](#33-force-the-function)
 - [4. Use functions](#4-use-functions)
     - [4.1 Use in a chain](#41-use-in-a-chain)
     - [4.2 Use several functions](#42-use-several-functions)

For easier experiments, we use the SiliconFlow API for the examples below, so the code is modified too.

# 1. Set the OpenAI API key

See the file `设置OpenAI_API_KEY.ipynb` for details.

# 2. Pydantic syntax

Pydantic is Python's "data validation library".
- It works with Python type annotations. But unlike static type checking, they are actively used at runtime for data validation and conversion.
- It provides built-in methods to serialize and deserialize models to JSON, dictionaries, and more.
- LangChain uses Pydantic to create JSONSchema descriptions of functions.

## 2.1 Create a simple Python class

In standard Python you can create a `User` class with three attributes: `name`, `age`, `email`. If you create it directly, you cannot constrain the field types. That is, age may receive a non-conforming string type.

```python
from typing import List
from pydantic import BaseModel, Field
```

```python
# Create the User class
class User:
    def __init__(self, name: str, age: int, email: str):
        self.name = name
        self.age = age
        self.email = email
```

```python
# Create a user object
foo = User(name="Joe",age=32, email="joe@gmail.com")

# Print the name field in foo
print(foo.name)
```

```python
# Create a user object
foo = User(name="Joe",age="bar", email="joe@gmail.com")

# Print the name field in foo
# The name field holds a string type, but it is created and printed successfully
print(foo.age)
```

## 2.2 Create a class with Pydantic

When you create a class with Pydantic, you can constrain the format of the class attributes. When you create the class, it validates the format. If the format does not meet the requirement, it raises an error.

```python
# Use Pydantic to create the pUser class, and state that age uses the int type
class pUser(BaseModel):
    name: str
    age: int
    email: str
```

```python
# Create a user object
foo_p = pUser(name="Jane", age=32, email="jane@gmail.com")

# Print the name field in foo
print(foo_p.name)
```

```python
# It uses Pydantic. Since age is not an int, it raises an error. Print the error content
try:
    foo_p = pUser(name="Jane", age="bar", email="jane@gmail.com")
except Exception as e:
    print(e)
```

```python
class Class(BaseModel):
    students: List[pUser]
```

```python
obj = Class(
    students=[pUser(name="Jane", age=32, email="jane@gmail.com")]
)
obj
```

# 3. Define an OpenAI function based on Pydantic

## 3.1 Build the OpenAI function

We create a `WeatherSearch` class. It inherits from the Pydantic BaseModel subclass. So all members of the `WeatherSearch` class get a data type validation mechanism. The class has a str member `airport_code` that means the airport code, and it has a description that explains what airport_code does. Above airport_code there is also a text description: enter an airport code to get the weather information for that airport. This text describes the `WeatherSearch` class, and it means that you can query the weather through an airport code.

At the same time, we use LangChain to convert this `WeatherSearch` class into an OpenAI function description object:

```python
# Define WeatherSearch
# The WeatherSearch function needs a docstring to complete the function description
class WeatherSearch(BaseModel):
    """输入机场代码，获取该机场的天气信息"""
    airport_code: str = Field(description="输入机场代码查询天气")
```

```python
# Import langchain
from langchain_core.utils.function_calling import convert_to_openai_tool
```

```python
# Convert to OpenAI function calling mode
weather_tool = convert_to_openai_tool(WeatherSearch)
weather_tool
```

Next, we use the LangChain `convert_pydantic_to_openai_function` method to convert the Pydantic class into an OpenAI function description object. Note that the text description is required when you define a Pydantic class. A missing text description causes an error at conversion time.

- `WeatherSearch1`: since we did not add a description of the class itself to `WeatherSearch1`, the conversion raises an error.
- `WeatherSearch2`: it adds a description of the class itself, so no error appears.

```python
# WeatherSearch1 has no docstring, so it raises an error
class WeatherSearch1(BaseModel):
    airport_code: str = Field(description="输入机场代码查询天气")

convert_to_openai_tool(WeatherSearch1)
```

```python
# Build WeatherSearch2, without a parameter docstring
class WeatherSearch2(BaseModel):
    """输入机场代码，获取该机场的天气信息"""
    airport_code: str

convert_to_openai_tool(WeatherSearch2)
```

## 3.2 Use the function through LangChain

There are two ways to make the LLM call a function:

- Specify functions in `invoke`.
- Use the `bind` method to bind the function description object before running `invoke`.

```python
import os

from dotenv import load_dotenv, find_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_openai.chat_models import ChatOpenAI

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API key from the environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
```

```python
model = ChatOpenAI(temperature=0, model_name="deepseek-ai/DeepSeek-V3", max_tokens=4096,
                        openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                        seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                        extra_body={
                            "enable_thinking": False
                        }
                        )
```

```python
# Use the OpenAI function feature in invoke

tools = [
    weather_tool
]

model.invoke("今天旧金山的天气怎么样？", tools=tools)
```

```python
# Declare functions directly when building the model, so no need to declare them in the conversation
model_with_function = model.bind(tools=tools)
model_with_function.invoke("今天旧金山的天气怎么样？")
```

## 3.3 Force the function

If you want to force the function, you add a `function_call` parameter in `bind`.

```python
# Force the function, declaring function_call when building the model
tool_choice={
    "type": "function",
    "function": {
     "name": "WeatherSearch"
    }
}

model_with_forced_function = model.bind(tools=tools, tool_choice=tool_choice)
```

```python
# Chat based on the declared function, can call the function
model_with_forced_function.invoke("旧金山的天气怎么样？")
```

```python
# Input hi. The model forces the function, so it hits even when the prompt is unrelated to the function description
model_with_forced_function.invoke("你好!")
```

```python
# Input hi. The model does not force the function, so the prompt is unrelated to the function description and does not hit
model_with_function.invoke("你好!")
```

# 4. Use functions

Usually we use a chain to run the whole question and answer flow. Next we create a chain to run the function calling feature.

## 4.1 Use in a chain

```python
# Import the needed environment
from langchain.prompts import ChatPromptTemplate
```

```python
# Create the chat code with a predefined template
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的助手"),
    ("user", "{input}")
])
```

```python
# Combine prompt + model_with_function
chain = prompt | model_with_function
```

```python
# Create a question that hits the function
chain.invoke({"input": "今天旧金山的天气怎么样？"})
```

```python
# Create a question that does not hit the function
chain.invoke({"input": "你好!"})
```

## 4.2 Use several functions

We can pass a group of functions and let the LLM decide which function to use from the question context.

```python
# Create the ArtistSearch function
class ArtistSearch(BaseModel):
    """调用此命令可以获得特定艺术家的歌曲名称"""
    artist_name: str = Field(description="要查的艺术家的名字")
    n: int = Field(description="number of results")
```

```python
# Assemble the WeatherSearch and ArtistSearch functions
tools = [
    convert_to_openai_tool(WeatherSearch),
    convert_to_openai_tool(ArtistSearch)
]
```

```python
# Put the two functions into the model
model_with_functions = model.bind(tools=tools)
```

```python
# Hit the WeatherSearch function
model_with_functions.invoke("旧金山的天气怎么样？")
```

```python
# Hit the ArtistSearch function
model_with_functions.invoke("找到泰勒·斯威夫特的三首歌？")
```

```python
# Hit neither
model_with_functions.invoke("你好!")
```

# 5. English prompts

**3.1 Build the OpenAI function**

```python
class WeatherSearch(BaseModel):
    """Call this with an airport code to get the weather at that airport"""
    airport_code: str = Field(description="airport code to get weather for")
```

```python
class WeatherSearch1(BaseModel):
    airport_code: str = Field(description="airport code to get weather for")
```

```python
class WeatherSearch2(BaseModel):
    """Call this with an airport code to get the weather at that airport"""
    airport_code: str
```

**4.1 Use in a chain**

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    ("user", "{input}")
])
```

**4.2 Use several functions**

```python
class ArtistSearch(BaseModel):
    """Call this to get the names of songs by a particular artist"""
    artist_name: str = Field(description="name of artist to look up")
    n: int = Field(description="number of results")
```
