---
title: "Chapter 2: OpenAI Function Calling"
description: "How the OpenAI function calling feature works, and how to control when the model calls a function."
---

# Chapter 2: OpenAI Function Calling

This chapter introduces a new feature of the OpenAI API. In recent months, OpenAI fine-tuned some new models: `gpt-3.5-turbo-0613` and `gpt-4-0613`.

Suppose we have a tool function that is needed in some specific cases. After fine-tuning, these models can take a new parameter. The model uses this new parameter to decide automatically whether to call the tool function. If it decides to call it, the model returns the tool function and the matching input arguments.

- [1. The new OpenAI function parameter](#1-the-new-openai-function-parameter)
  - [1.1 A simple example: get the current weather](#11-a-simple-example-get-the-current-weather)
  - [1.2 The new parameter: functions](#12-the-new-parameter-functions)
  - [1.3 Result for a related prompt](#13-result-for-a-related-prompt)
  - [1.4 Result for an unrelated prompt](#14-result-for-an-unrelated-prompt)
- [2. Function call parameter modes](#2-function-call-parameter-modes)
  - [2.1 Automatic decision](#21-automatic-decision)
  - [2.2 Force no call](#22-force-no-call)
  - [2.3 Force a call](#23-force-a-call)
- [3. Function calling and executing the function](#3-function-calling-and-executing-the-function)
- [4. English prompts](#4-english-prompts)

For easier experiments, we use the SiliconFlow API for the examples below, so the code is modified too.

## 1. The new OpenAI function parameter

First we define and use `OPENAI_API_KEY` directly, so we can call the OpenAI API and use its functions later.

```python
import os

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API key from the environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"

# An OpenAI instance based on openai
openai_client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)
```

### 1.1 A simple example: get the current weather

First we use the first example from OpenAI. We define a `get_current_weather` function. Normally, getting the current weather is something a language model cannot fully do on its own. So we want to combine the language model with a function like this to enhance it with current information.

In this function we fix the return values. For example, the temperature is always 22 degrees Celsius. In a real application, this may involve calling a weather API or some external knowledge source.

```python
import json

# Define a function to get the current weather for a given location
def get_current_weather(location, unit="摄氏度"):
    """Get the current weather for the specified location"""
    # An example function that simulates returning the same weather
    # In a real application, this could be a weather API
    # Create a dictionary of weather information
    weather_info = {
        "location": location,  # The location of the weather
        "temperature": "22",  # Temperature
        "unit": unit,  # Temperature unit, Celsius by default
        "forecast": ["晴", "多云"],  # Weather forecast ("sunny", "cloudy")
    }
    # Convert the weather information to a JSON string and return it
    return json.dumps(weather_info, ensure_ascii=False)
```

### 1.2 The new parameter: functions

So how do we pass a function like this to the language model? OpenAI introduced a new parameter named `functions`. With this parameter we can pass a list of function definitions. Since we have only one function, the list has one element. It is a JSON object with several different parameters.

- name: the name of the function.
- description: the description of the function.
- parameters: a parameter object with some property settings.
  - type: the type.
  - properties: itself an object, and it holds the descriptions of the matching parameters. In the example we can see two elements, `location` and `unit`. Each of these elements has a type, a string, and then a description. `unit` is a setting for an external parameter. For example, here we want it to be Celsius or Fahrenheit, so we can define its type and its enum values here.
  - required: the required parameters. For example, the parameter we need here is `location`.

In the function definition, the `description` and the parameters inside `properties` are very important. They pass directly to the language model. The language model uses these descriptions to decide whether to use this function.

```python
# Define a function
get_current_weather_function = {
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

### 1.3 Result for a related prompt

Next we can define a weather question, such as "北京的天气怎么样？" (How is the weather in Beijing?). Then we use the OpenAI function to call the chat API. First we must pick a newer model, such as `gpt-3.5-turbo-0613`. Then we pass the `function` we defined above and look at the final response.

The result shows that the returned message has the role assistant and empty content. It has a function call parameter `function_call`, which holds two objects, `name` and `arguments`. `Name` is `get_current_weather`, the same as the name of the function we passed. Then `arguments` is a JSON dictionary with the parameters we need.

```python
# Define the input messages
messages = [
    {
        "role": "user",
        "content": "北京的天气怎么样?"
    }
]

# Call the OpenAI chat.completions API to get the response
response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function,
        }
    ],
    extra_body = {
            "enable_thinking": False # no thinking needed
        }
)

# Print the response
print(response)
```

We can also see the response parameters. Here there are two parameters, `location` and `unit`.

```python
# Print the passed-in parameters
response.choices[0].message.tool_calls[0]
```

If we look closely at the response, we see that the content is now empty. `function_call` is a dictionary, and the `arguments` parameter inside `function_call` is itself a JSON dictionary. So we can use `json.loads` to load it into a Python dictionary. The returned arguments can pass directly to the `get_current_weather` function we defined above.

Note that using OpenAI for function calling does not directly call the tool function. We still have to call the tool function ourselves. It only tells us which function to call, that is the name, and what the function arguments should be. Since it does not execute the function, if we hit a problem when decoding with `json.loads`, that is actually a model problem. So you can consider adding some protections when you write the tool function. We discuss this point later too.

```python
# Get the message inside the response
response_message = response.choices[0].message

response_message
```

```python
# Print the arguments
print(response.choices[0].message.tool_calls[0].function.arguments)
```

```python
# Convert the JSON string to a Python object
args = json.loads(response_message.tool_calls[0].function.arguments)

# Call the get_current_weather function and pass the args
print(get_current_weather(args))
```

### 1.4 Result for an unrelated prompt

Next let us explore what happens if the question is unrelated to the function, that is unrelated to the weather. What information is returned? The result shows that the returned content is normal and has no `function_call` parameter. So the language model decided not to use the tool function.

```python
# Call with a prompt unrelated to the weather
messages = [
    {
        "role": "user",
        "content": "你好!",
    }
]

response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function,
        }
    ],
    extra_body = {
            "enable_thinking": False # no thinking needed
        }
)

print(response)
```

Because of encoding problems, we can print the returned text on its own.

```python
print(response.choices[0].message.content)
```

## 2. Function call parameter modes

The `function_call` parameter has 3 modes in total. We can pass other `function_call` parameters to force the model to use or not use a function.

1. By default it is set to `auto`, which means the model chooses by itself.
2. In the second mode, we can force it to call a function. Use this if we always want a function returned.
3. Another mode is `none`. This forces the language model not to use any of the functions provided.

### 2.1 Automatic decision

The `auto` mode means the large model chooses by itself whether to return parameters. This is the default. All the methods above use `auto` mode.

### 2.2 Force no call

The `none` mode does not matter for this example, because the content `你好` (hello) needs no function call. So we see it is not used.

```python
# Force no call with an unrelated prompt
messages = [
    {
        "role": "user",
        "content": "你好",
    }
]

response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function,
        }
    ],
    tool_choice="none",
    extra_body = {
            "enable_thinking": False # no thinking needed
        }
)

print(response)
print(response.choices[0].message.content)
```

What if we force no call when the function is needed (that is, the second mode)? The result shows that it still has a normal `role` and `content`. But because we forced no call, it tries to return the correct parameters, yet they are not correct.

```python
# Force no call with a related prompt
messages = [
    {
        "role": "user",
        "content": "北京天气怎么样?",
    }
]

response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function,
        }
    ],
    tool_choice="none",
    extra_body = {
            "enable_thinking": False # no thinking needed
        }
)

print(response)
print(response.choices[0].message.content)
```

### 2.3 Force a call

The last mode of the `function_call` parameter forces a function call. The method is simple: just pass the name of the function in the parameter. Here we set `name` to `get_current_weather`. This forces it to use the `get_current_weather` function. If we look at the result, we really do see this `function_call` object returned, with some parameters and a `name` of `get_current_weather`.

For fun, we pass an argument unrelated to the weather, then force it to use the `get_current_weather` function. But the arguments we pass hold no information about how it should call the function. So here it makes up the arguments Beijing, Beijing city. If we run it again, it keeps calling with the Beijing city arguments.

We can also try different model functions to call, different parameter values, and different input messages. But note one thing: the function itself and its description both count toward the token limit passed to OpenAI. So if we run this, we can see the returned prompt tokens are 95. If we comment out `functions` and `function_call`, we can see the prompt tokens drop to 15. Because OpenAI models have token limits, when we build the messages to pass to OpenAI we must now watch not only the message length but also the length of the functions we pass.

```python
# Force a function call with an unrelated prompt
messages = [
    {
        "role": "user",
        "content": "你好!",
    }
]

response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    extra_body={
        "enable_thinking": False  # no thinking needed
    },
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function,
        }
    ],
    tool_choice={
        "type": "function",
        "function": {
            "name": "get_current_weather",
        }
    },
)

print(response)
print(response.choices[0].message.tool_calls[0].function.arguments)
```

## 3. Function calling and executing the function

Finally, let us see how to pass these function calls and the result of actually executing the function back to the language model. This matters, because usually we want the language model to decide which function to call, then we run that function, then pass the result back to the language model to get the final response.

We go through this flow. First we ask a question and get a response with a `function call` parameter. Then we add this message to our message list. Then we simulate calling the `get_current_weather` function with the arguments the language model provided, and save the result in a variable `observation`. Next we define a new message list that represents the result of the function just called. One important point is that `role` equals `function`, which tells the language model this is the response to the function call. Besides that, we pass the function name `name` and a `content` variable, set to the `observation` computed above.

If we then call the language model with this message list, we can see the language model answers very well: the weather in Beijing is currently 22 degrees Celsius, mostly sunny with some cloudy periods.

```python
# Call with a prompt unrelated to the weather
messages = [
    {
        "role": "user",
        "content": "你好!",
    }
]

response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    extra_body={
        "enable_thinking": False  # no thinking needed
    },
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function,
        }
    ],
    tool_choice="auto",
)

print(response)
```

Because of encoding problems, we can print the returned text on its own.

```python
print(response.choices[0].message.content)
```

## 4. English prompts

**1.1 A simple example: get the current weather**

```python
import json

# Example dummy function hard coded to return the same weather
# In production, this could be your backend API or an external API
def get_current_weather_en(location, unit="fahrenheit"):
    """Get the current weather in a given location"""
    weather_info = {
        "location": location,
        "temperature": "72",
        "unit": unit,
        "forecast": ["sunny", "windy"],
    }
    return json.dumps(weather_info)
```

**1.2 Define the function**

```python
# define a function
get_current_weather_function_en = {
    "name": "get_current_weather_en",
    "description": "Get the current weather in a given location",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city and state, e.g. San Francisco, CA",
            },
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["location"],
    },
}
```

**1.3 Result for a related prompt**

```python
messages = [
    {
        "role": "user",
        "content": "What's the weather like in Boston?"
    }
]

response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    extra_body={
        "enable_thinking": False  # no thinking needed
    },
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function_en,
        }
    ]
)

print(response.to_json())
```

**1.4 Result for an unrelated prompt**

```python
messages = [
    {
        "role": "user",
        "content": "hi!",
    }
]

response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    extra_body={
        "enable_thinking": False  # no thinking needed
    },
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function_en,
        }
    ]
)

print(response.to_json())
```

**2.1 Automatic decision**

Decide automatically whether to call the function, based on whether the prompt is related to the function.

```python
messages = [
    {
        "role": "user",
        "content": "hi!",
    }
]
response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    extra_body={
        "enable_thinking": False  # no thinking needed
    },
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function_en,
        }
    ],
    tool_choice="auto",
)

print(response.to_json())
```

**2.2 Force no call**

Force no call with an unrelated prompt. The result is normal.

```python
messages = [
    {
        "role": "user",
        "content": "hi!",
    }
]
response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    extra_body={
        "enable_thinking": False  # no thinking needed
    },
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function_en,
        }
    ],
    tool_choice="none",
)

print(response.to_json())
```

**2.3 Force a call**

Force a call with an unrelated question.

```python
messages = [
    {
        "role": "user",
        "content": "hi!",
    }
]

response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    extra_body={
        "enable_thinking": False  # no thinking needed
    },
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function_en,
        }
    ],
    tool_choice={
        "type": "function",
        "function": {
            "name": "get_current_weather_en",
        }
    },
)

print(response.to_json())
```

Force a call with a related question. The result is the same as `auto`.

```python
messages = [
    {
        "role": "user",
        "content": "What's the weather like in Boston!",
    }
]

response = openai_client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=messages,
    extra_body={
        "enable_thinking": False  # no thinking needed
    },
    tools=[
        {
            "type": "function",
            "function": get_current_weather_function_en,
        }
    ],
    tool_choice={
        "type": "function",
        "function": {
            "name": "get_current_weather_en",
        }
    },
)
print(response.to_json())
```
