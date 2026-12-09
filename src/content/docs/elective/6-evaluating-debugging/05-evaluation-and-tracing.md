---
title: "Chapter 5: LLM Evaluation and Tracing with W&B"
description: "Evaluate LLM output with W&B tables, trace a chain, and trace a LangChain agent."
---

# Chapter 5: LLM Evaluation and Tracing with W&B

We explore three examples:
1. Using the LLM API together with wandb tables
2. Using a tracer to trace an LLM chain
3. Tracing a LangChain agent

## 1. Evaluation with Tables

In this section, we call an OpenAI large language model to generate names for our game assets. We use W&B tables for the evaluation.

In this case, we follow a simple workflow. First, we design the system and user prompt. Then we call the OpenAI API. As the API responds, we parse the result and record it with a wandb table.

![1.png](/images/E%20&%20T-5-1.png)

```python
# Import the relevant libraries
import os
import random
import time
import datetime

import openai

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential, # for exponential backoff
)  
import wandb
from wandb.sdk.data_types.trace_tree import Trace
```

```python
# Get the OpenAI API
import openai

# Your OpenAI API
openai.api_key = 'sk-XXX'
```

```python
# Define the relevant variables
PROJECT = "dlai_llm"
MODEL_NAME = "gpt-3.5-turbo"
```

```python
# Log in to wandb
wandb.login(anonymous="allow")
```

```python
# Initialization
run = wandb.init(project=PROJECT, job_type="generation")
```

### Simple Generation

Use the OpenAI `ChatCompletion` to generate names for game assets, then save the generations in a W&B table.

```python
@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def completion_with_backoff(**kwargs):
    "This function avoids rate limits"
    
    return openai.ChatCompletion.create(**kwargs)
```

Here we define a function that contains the system and user prompt and the W&B table. We use the `completion_with_backoff` function to collect the responses. We also track the start and end time after each response. For each generated response, we print the result. If we run many experiments, printing the results is not very efficient. This is why we log all the output to a table.

```python
def generate_and_print(system_prompt, user_prompt, table, n=5):
    messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    start_time = time.time()
    responses = completion_with_backoff(
        model=MODEL_NAME,
        messages=messages,
        n = n,
        )
    elapsed_time = time.time() - start_time
    for response in responses.choices:
        generation = response.message.content
        print(generation)
    table.add_data(system_prompt,
                user_prompt,
                [response.message.content for response in responses.choices],
                elapsed_time,
                datetime.datetime.fromtimestamp(responses.created),
                responses.model,
                responses.usage.prompt_tokens,
                responses.usage.completion_tokens,
                responses.usage.total_tokens
                )
```

Next, we define the system prompt. It turns the language model into a creative copywriter, able to generate names for game assets based on the category.

```python
system_prompt = """You are a creative copywriter.
You're given a category of game asset, \
and your goal is to design a name of that asset.
The game is set in a fantasy world \
where everyone laughs and respects each other, 
while celebrating diversity."""
```

```python
system_prompt_cn = """你是一个有创意的撰稿人。 \
根据给定的游戏资产类别， \
你的目标是为该资产设计一个名称。 \
游戏设定在一个幻想的世界里，每个人都很快乐且互相尊重，同时庆祝多样性。"""  # Chinese version of the system prompt
```

The Chinese string `你是一个有创意的撰稿人。` means "You are a creative copywriter." The Chinese user prompts below are `英雄` (hero), `珠宝` (jewel), and `食物` (food).

```python
# Define the W&B table containing the column names to track
columns = ["system_prompt", "user_prompt", "generations", "elapsed_time", "timestamp",\
            "model", "prompt_tokens", "completion_tokens", "total_tokens"]
table = wandb.Table(columns=columns)
```

Then we set the user prompt to start with hero, and see what the model can generate.

```python
user_prompt = "hero"
generate_and_print(system_prompt, user_prompt, table)
```

```python
user_prompt_cn = "英雄"
generate_and_print(system_prompt_cn, user_prompt_cn, table)
```

Next, we set the user prompt to jewel, and see what the model can generate.

```python
user_prompt = "jewel"
generate_and_print(system_prompt, user_prompt, table)
```

```python
user_prompt_cn = "珠宝"
generate_and_print(system_prompt_cn, user_prompt_cn, table)
```

Now we log this table and go look at it in wandb.

```python
wandb.log({"simple_generations": table})
run.finish()
```

Open the URL on the second line of the results above, and add a cost column (token count * 0.0000015).

![2.png](/images/E%20&%20T-5-2.png)

![3.png](/images/E%20&%20T-5-3.png)

![4.png](/images/E%20&%20T-5-4.png)

## 2. Using a Tracer to Record More Complex Chains

How do we get more creative output? Let us design a large language chain that first randomly picks a fantasy world, then generates a character name. We will show how to use a tracer in such a scenario. We log the input and output, the start and end time, whether the OpenAI call succeeded, the token usage, and extra metadata.

Our chain has two parts. The first step is to pick a virtual world, which we call World Picker. When we use this tool, we track several aspects, such as the input, output, start and end time, result, and whether the operation succeeded. Then we pass the output (the virtual world) to the next step in the chain, which generates a description. This step has another set of outputs and inputs, and their start and end time in the final result, which we track. Both steps are tracked as spans. They become part of the MyChain Trace, which lets us understand and analyze this workflow.

![5.png](/images/E%20&%20T-5-5.png)

First we generate three worlds, and pick one at random.

```python
worlds = [
    "a mystic medieval island inhabited by intelligent and funny frogs",
    "a modern castle sitting on top of a volcano in a faraway galaxy",
    "a digital world inhabited by friendly machine learning engineers"
]
```

```python
worlds_cn = [
    "一个神秘的中世纪岛屿，居住着聪明有趣的青蛙",
    "一座坐落在遥远星系火山顶上的现代城堡",
    "一个由友好的机器学习工程师居住的数字世界"
]
```

The first Chinese world means "a mysterious medieval island inhabited by intelligent and funny frogs".

```python
# Define the config
model_name = "gpt-3.5-turbo"
temperature = 0.7
system_message = """You are a creative copywriter. 
You're given a category of game asset and a fantasy world.
Your goal is to design a name of that asset.
Provide the resulting name only, no additional description.
Single name, max 3 words output, remember!"""
system_message_cn = """你是一个有创意的撰稿人。给你一个游戏资产类别和一个幻想世界。您的目标是为该资产设计一个名称。只提供结果名称，不提供其他描述。单一名称，最多3个字输出，记住!"""
```

```python
def run_creative_chain(query):
    # Part 1 - the chain starts
    start_time_ms = round(datetime.datetime.now().timestamp() * 1000)

    # We start from the top-level root span
    root_span = Trace(
          name="MyCreativeChain",
          kind="chain",
          start_time_ms=start_time_ms,
          metadata={"user": "student_1"},
          model_dict={"_kind": "CreativeChain"}
          )

    # Part 2 - the chain randomly picks a fantasy world
    time.sleep(3)
    world = random.choice(worlds)
    expanded_prompt = f'Game asset category: {query}; fantasy world description: {world}'
    tool_end_time_ms = round(datetime.datetime.now().timestamp() * 1000)

    # Create a tool span
    tool_span = Trace(
          name="WorldPicker",
          kind="tool",
          status_code="success",
          start_time_ms=start_time_ms,
          end_time_ms=tool_end_time_ms,
          inputs={"input": query},
          outputs={"result": expanded_prompt},
          model_dict={"_kind": "tool", "num_worlds": len(worlds)}
          )

    # Add the tool span above as a child of the root span
    root_span.add_child(tool_span)

    # Part 3 - pass the output of the tool span to the LLM chain
    messages=[
      {"role": "system", "content": system_message},
      {"role": "user", "content": expanded_prompt}
    ]

    response = completion_with_backoff(model=model_name,
                                       messages=messages,
                                       max_tokens=12,
                                       temperature=temperature)   

    llm_end_time_ms = round(datetime.datetime.now().timestamp() * 1000)
    response_text = response["choices"][0]["message"]["content"]
    token_usage = response["usage"].to_dict()

    llm_span = Trace(
          name="OpenAI",
          kind="llm",
          status_code="success",
          metadata={"temperature":temperature,
                    "token_usage": token_usage, 
                    "model_name":model_name},
          start_time_ms=tool_end_time_ms,
          end_time_ms=llm_end_time_ms,
          inputs={"system_prompt":system_message, "query":expanded_prompt},
          outputs={"response": response_text},
          model_dict={"_kind": "Openai", "engine": response["model"], "model": response["object"]}
          )

    # Add the LLM span as a child of the chain span
    root_span.add_child(llm_span)

    # Update the inputs and outputs of the chain span
    root_span.add_inputs_and_outputs(
          inputs={"query":query},
          outputs={"response": response_text})

    # Update the end time of the chain span
    root_span.end_time_ms = llm_end_time_ms

    # Part 4 - record all spans to the W&B table by logging the root span
    root_span.log(name="creative_trace")
    print(f"Result: {response_text}")
```

```python
def run_creative_chain_cn(query):
    # Part 1 - the chain starts
    start_time_ms = round(datetime.datetime.now().timestamp() * 1000)

    # We start from the top-level root span
    root_span = Trace(
          name="MyCreativeChain",
          kind="chain",
          start_time_ms=start_time_ms,
          metadata={"user": "student_1"},
          model_dict={"_kind": "CreativeChain"}
          )

    # Part 2 - the chain randomly picks a fantasy world
    time.sleep(3)
    world = random.choice(worlds_cn)
    expanded_prompt = f'Game asset category: {query}; fantasy world description: {world}'
    tool_end_time_ms = round(datetime.datetime.now().timestamp() * 1000)

    # Create a tool span
    tool_span = Trace(
          name="WorldPicker",
          kind="tool",
          status_code="success",
          start_time_ms=start_time_ms,
          end_time_ms=tool_end_time_ms,
          inputs={"input": query},
          outputs={"result": expanded_prompt},
          model_dict={"_kind": "tool", "num_worlds": len(worlds)}
          )

    # Add the tool span above as a child of the root span
    root_span.add_child(tool_span)

    # Part 3 - pass the output of the tool span to the LLM chain
    messages=[
      {"role": "system", "content": system_message_cn},
      {"role": "user", "content": expanded_prompt}
    ]

    response = completion_with_backoff(model=model_name,
                                       messages=messages,
                                       max_tokens=12,
                                       temperature=temperature)   

    llm_end_time_ms = round(datetime.datetime.now().timestamp() * 1000)
    response_text = response["choices"][0]["message"]["content"]
    token_usage = response["usage"].to_dict()

    llm_span = Trace(
          name="OpenAI",
          kind="llm",
          status_code="success",
          metadata={"temperature":temperature,
                    "token_usage": token_usage, 
                    "model_name":model_name},
          start_time_ms=tool_end_time_ms,
          end_time_ms=llm_end_time_ms,
          inputs={"system_prompt":system_message, "query":expanded_prompt},
          outputs={"response": response_text},
          model_dict={"_kind": "Openai", "engine": response["model"], "model": response["object"]}
          )

    # Add the LLM span as a child of the chain span
    root_span.add_child(llm_span)

    # Update the inputs and outputs of the chain span
    root_span.add_inputs_and_outputs(
          inputs={"query":query},
          outputs={"response": response_text})

    # Update the end time of the chain span
    root_span.end_time_ms = llm_end_time_ms

    # Part 4 - record all spans to the W&B table by logging the root span
    root_span.log(name="creative_trace")
    print(f"Result: {response_text}")
```

```python
# Start a new W&B table
wandb.init(project=PROJECT, job_type="generation")
```

```python
# Run
run_creative_chain("hero")
```

```python
# Run
run_creative_chain_cn("英雄")
```

```python
# Run
run_creative_chain("jewel")
```

```python
# Run
run_creative_chain_cn("珠宝")
```

```python
wandb.finish()
```

Open the URL on the second line of the results above and view the related results. Click World Picker and OpenAI, and you can see the corresponding process behind them.

![6.png](/images/E%20&%20T-5-6.png)

![7.png](/images/E%20&%20T-5-7.png)

![8.png](/images/E%20&%20T-5-8.png)

## 3. LangChain Agent

In the third scenario, we introduce an agent that can use tools like WorldPicker and NameValidator to come up with the final name. We also use LangChain here, and explain its W&B integration.

In contrast to a chain, where every step is pre-determined and fixed, an agent uses LLM reasoning to decide which steps to take or which tools to use. In the demo, we see that the agent is more unpredictable. It is less certain, so it is harder to debug, which makes a tracer very helpful. Besides the WorldPicker tool, this time we give the agent a new tool, NameValidator, to check whether a name is suitable.

![9.png](/images/E%20&%20T-5-9.png)

```python
# Import the needed libraries
from langchain.agents import AgentType, initialize_agent
from langchain.chat_models import ChatOpenAI
from langchain.tools import BaseTool

from typing import Optional

from langchain.callbacks.manager import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
```

```python
# Initialization
wandb.init(project=PROJECT, job_type="generation")
```

```python
# This sets up tracing, so these traces are logged automatically
os.environ["LANGCHAIN_WANDB_TRACING"] = "true"
```

```python
class WorldPickerTool(BaseTool):
    # Randomly return one choice from the list
    
    name = "pick_world"
    description = "pick a virtual game world for your character or item naming"
    worlds = [
                "a mystic medieval island inhabited by intelligent and funny frogs",
                "a modern anthill featuring a cyber-ant queen and her cyber-ant-workers",
                "a digital world inhabited by friendly machine learning engineers"
            ]

    def _run(
        self, query: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Use the tool"""
        time.sleep(1)
        return random.choice(self.worlds)

    async def _arun(
        self, query: str, run_manager: Optional[AsyncCallbackManagerForToolRun] = None
    ) -> str:
        """Do not use the tool asynchronously"""
        raise NotImplementedError("pick_world does not support async")
        
class NameValidatorTool(BaseTool):
    # Check whether query or name is less than 20 characters
    
    name = "validate_name"
    description = "validate if the name is properly generated"

    def _run(
        self, query: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Use the tool"""
        time.sleep(1)
        if len(query) < 20:
            return f"This is a correct name: {query}"
        else:
            return f"This name is too long. It should be shorter than 20 characters."

    async def _arun(
        self, query: str, run_manager: Optional[AsyncCallbackManagerForToolRun] = None
    ) -> str:
        """Do not use the tool asynchronously"""
        raise NotImplementedError("validate_name does not support async")
```

```python
class WorldPickerTool_cn(BaseTool):
    # Randomly return one choice from the list
    
    name = "pick_world"
    description = "为命名或角色选择一个虚拟的游戏世界"
    worlds = [
                "一个神秘的中世纪岛屿，居住着聪明有趣的青蛙",
                "一个现代蚁丘，有一个网络蚁女王和她的网络蚁工",
                "一个由友好的机器学习工程师居住的数字世界"
            ]

    def _run(
        self, query: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Use the tool"""
        time.sleep(1)
        return random.choice(self.worlds)

    async def _arun(
        self, query: str, run_manager: Optional[AsyncCallbackManagerForToolRun] = None
    ) -> str:
        """Do not use the tool asynchronously"""
        raise NotImplementedError("pick_world does not support async")
        
class NameValidatorTool_cn(BaseTool):
    # Check whether query or name is less than 20 characters
    
    name = "validate_name"
    description = "验证名称是否正确生成"

    def _run(
        self, query: str, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> str:
        """Use the tool"""
        time.sleep(1)
        if len(query) < 20:
            return f"这是正确名字: {query}"
        else:
            return f"这个名字太长了，它应该少于20个字符"

    async def _arun(
        self, query: str, run_manager: Optional[AsyncCallbackManagerForToolRun] = None
    ) -> str:
        """Do not use the tool asynchronously"""
        raise NotImplementedError("validate_name does not support async")
```

```python
# Instantiate the LLM
llm = ChatOpenAI(temperature=0.7, openai_api_key=openai.api_key)
```

The Chinese agent prompts below mean "Find a virtual game world for me and imagine the name of a hero / a jewel / food in that world".

```python
# Generate the list of selectable tools, then generate the agent
tools = [WorldPickerTool(), NameValidatorTool()]
agent = initialize_agent(
    tools, 
    llm, 
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    handle_parsing_errors=True,
    verbose=True
)
```

```python
# Generate the selectable tools variable, then generate the agent
tools_cn = [WorldPickerTool_cn(), NameValidatorTool_cn()]
agent_cn = initialize_agent(
    tools_cn, 
    llm, 
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    handle_parsing_errors=True,
    verbose=True
)
```

```python
# Input, run
agent.run(
    "Find a virtual game world for me and imagine the name of a hero in that world"
)
```

```python
# Input, run
agent_cn.run(
    "为我找一个虚拟的游戏世界，想象一下那个世界里英雄的名字"
)
```

```python
# Input, run
agent.run(
    "Find a virtual game world for me and imagine the name of a jewel in that world"
)
```

```python
# Input, run
agent_cn.run(
    "为我找一个虚拟的游戏世界，想象一下那个世界里一颗宝石的名字"
)
```

```python
# Input, run
agent.run(
    "Find a virtual game world for me and imagine the name of food in that world."
)
```

```python
# Input, run
agent_cn.run(
    "给我找一个虚拟的游戏世界，想象一下这个世界里食物的名字。"
)
```

```python
wandb.finish()
```

Open the URL on the third line of the results above and view the results. Click the related sections, and you can see the corresponding process behind them.

![10.png](/images/E%20&%20T-5-10.png)

**Note**: LLM output varies, so the result may not be the same every time.
