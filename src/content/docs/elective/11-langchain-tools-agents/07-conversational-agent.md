---
title: "Chapter 7: Conversational Agent"
description: "How to build a conversational agent step by step, add memory, and give it a chat interface."
---

## Conversational agent

 - [1. Set the OpenAI API key](#1-set-the-openai-api-key)
 - [2. Build the Agent step by step](#2-build-the-agent-step-by-step)
     - [2.1 Define tools and functions](##21-define-tools-and-functions)
     - [2.2 Add the intermediate step result](##22-add-the-intermediate-step-result)
     - [2.3 Add the chat history](##23-add-the-chat-history)
 - [3. Create a chat bot](#3-create-a-chat-bot)
 - [4. English prompts](#4-english-prompts)

## 1. Set the OpenAI API key

See the file `设置OpenAI_API_KEY.ipynb` for details.

```python
import os

from dotenv import load_dotenv, find_dotenv
from langchain_openai.chat_models import ChatOpenAI

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API key from the environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
```

## 2. Build the Agent step by step

## 2.1 Define tools and functions

```python
# Import the tool package and the needed libraries
from langchain.tools import tool
import requests
from pydantic import BaseModel, Field
import datetime
```

```python
# Define the input format
class OpenMeteoInput(BaseModel):
    latitude: float = Field(..., description="要获取天气数据的位置的纬度") 
    longitude: float = Field(..., description="要获取天气数据的位置的经度") 

# Use the @tool decorator and specify the input format
@tool(args_schema=OpenMeteoInput)
def get_current_temperature(latitude: float, longitude: float) -> dict:
    """"根据给定的坐标位置获得温度"""
    
    # The URL of the Open Meteo API
    BASE_URL = "https://api.open-meteo.com/v1/forecast"
    
    # Request parameters
    params = {
        'latitude': latitude,
        'longitude': longitude,
        'hourly': 'temperature_2m',
        'forecast_days': 1,
    }

    # Send the API request
    response = requests.get(BASE_URL, params=params)
    
    # Check the response status code
    if response.status_code == 200:
        # Parse the JSON response
        results = response.json()
    else:
        # Handle the request failure case
        raise Exception(f"API Request failed with status code: {response.status_code}")

    # Get the current UTC time
    current_utc_time = datetime.datetime.now(datetime.UTC)
    
    # Convert the time strings to datetime objects
    time_list = [datetime.datetime.fromisoformat(time_str).replace(tzinfo=datetime.timezone.utc) for time_str in results['hourly']['time']]
    
    # Get the temperature list
    temperature_list = results['hourly']['temperature_2m']
    
    # Find the index closest to the current time
    closest_time_index = min(range(len(time_list)), key=lambda i: abs(time_list[i] - current_utc_time))
    
    # Get the current temperature
    current_temperature = temperature_list[closest_time_index]
    
    # Return the current temperature as a string
    return f'现在温度是 {current_temperature}°C。'
```

```python
import wikipedia

# Define the Wikipedia search tool
@tool
def search_wikipedia(query: str) -> str:
    """Run Wikipedia search and get page summaries."""
    page_titles = wikipedia.search(query)
    summaries = []
    for page_title in page_titles[: 3]: # take the first three page titles
        try:
            #Use the page function of the wikipedia module to get the Wikipedia page object for the given title.
            wiki_page =  wikipedia.page(title=page_title, auto_suggest=False) 
            # Get the page summary
            summaries.append(f"页面: {page_title}\n摘要: {wiki_page.summary}")
        except (
            wikipedia.exceptions.PageError,
            wikipedia.exceptions.DisambiguationError,
        ):
            pass
    if not summaries:
        return "维基百科没有搜索到合适的结果"
    return "\n\n".join(summaries)
```

```python
# Add to the tools list
tools = [get_current_temperature, search_wikipedia]
```

```python
from langchain_openai.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.utils.function_calling import convert_to_openai_function
from langchain.agents.output_parsers import ToolsAgentOutputParser
```

```python
# Format the tools as OpenAI functions
functions = [convert_to_openai_function(f) for f in tools]

tools = [{"type": "function", "function": x} for x in functions]

# Create the ChatOpenAI model, set temperature to 0, and bind the generated OpenAI function list

model = ChatOpenAI(temperature=0, model_name="deepseek-ai/DeepSeek-V3", max_tokens=4096,
                        openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                        seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                        extra_body={
                            "enable_thinking": False
                        }
                        ).bind(tools=tools)

# Create the ChatPromptTemplate and get the user input from the message template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful but sassy assistant"),
    ("user", "{input}"),
])

# Create the processing chain, connecting prompt, model, and OpenAIFunctionsAgentOutputParser
chain = prompt | model | ToolsAgentOutputParser()
```

```python
# Call it
result = chain.invoke({"input": "现在圣佛朗西斯科的温度是多少?"})
```

```python
# Look at the tool that was called
result[0].tool
```

```python
# Look at the tool input
result[0].tool_input
```

## 2.2 Add the intermediate step result

```python
# Create the ChatPromptTemplate and get the user input from the message template
from langchain.prompts import MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个安全且乐于助人的助手"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad") # parse and validate the input data in the keyword arguments
])
```

```python
# Create the processing chain, connecting prompt, model, and OpenAIFunctionsAgentOutputParser
chain = prompt | model | ToolsAgentOutputParser()
```

```python
# Call it
result1 = chain.invoke({
    "input": "现在圣佛朗西斯科的温度是多少?",
    "agent_scratchpad": []
})
```

```python
# Look at the tool that was called
result1[0].tool
```

```python
# Get the result of the tool call
observation = get_current_temperature.invoke(result1[0].tool_input)
```

```python
# Look at the result
observation
```

```python
# Look at the output type
type(result1[0])
```

```python
from langchain.agents.format_scratchpad import format_to_tool_messages
```

```python
# Look at the call log
result1[0].message_log
```

```python
# Convert the function and tool results into OpenAI function format
format_to_tool_messages([(result1[0], observation), ])
```

```python
# Build the input format for the Agent. agent_scratchpad is the result of the intermediate steps
result2 = chain.invoke({
    "input": "现在圣佛朗西斯科的温度是多少?", 
    "agent_scratchpad": format_to_tool_messages([(result1[0], observation)])
})
```

```python
# Look at the Agent output result
result2
```

```python
from langchain.schema.agent import AgentFinish

def run_agent(user_input):
    # A list that stores the intermediate steps
    intermediate_steps = []

    # Loop to run the agent actions
    while True:
        # Call the invoke method of the chain, passing the user input and the intermediate steps in OpenAI function form
        result = chain.invoke({
            "input": user_input,
            "agent_scratchpad": format_to_tool_messages(intermediate_steps)
        })

        # If the result is of type AgentFinish, stop running and return the result
        if isinstance(result, AgentFinish):
            return result

        # Choose the matching tool function by the tool name in the result
        tool = {
            "search_wikipedia": search_wikipedia,
            "get_current_temperature": get_current_temperature,
        }[result[0].tool]

        # Run the chosen tool function and get the observation
        observation = tool.run(result[0].tool_input)

        # Add the result and the observation to the intermediate steps list
        intermediate_steps.append((result[0], observation))
```

```python
from langchain.schema.runnable import RunnablePassthrough

# Create RunnablePassthrough, to convert the intermediate step result stored in agent_scratchpad into OpenAI function form
agent_chain = RunnablePassthrough.assign(
    agent_scratchpad=lambda x: format_to_tool_messages(x["intermediate_steps"])
) | chain
```

```python
# Define a function that runs the agent
def run_agent(user_input):
    # A list that stores the intermediate steps
    intermediate_steps = []

    # Loop to run the agent actions
    while True:
        # Call the invoke method through agent_chain, passing the user input and the intermediate steps list
        result = agent_chain.invoke({
            "input": user_input,
            "intermediate_steps": intermediate_steps
        })

        # If the result is of type AgentFinish, stop the loop and return the result
        if isinstance(result, AgentFinish):
            return result

        # Choose the matching tool function by the tool name in the result
        tool = {
            "search_wikipedia": search_wikipedia,
            "get_current_temperature": get_current_temperature,
        }[result[0].tool]

        # Run the chosen tool function and get the observation
        observation = tool.run(result[0].tool_input)

        # Add the result and the observation to the intermediate steps list
        intermediate_steps.append((result[0], observation))
```

```python
run_agent("圣弗朗西斯科的温度是多少？")
```

```python
run_agent("什么是langchain?")
```

```python
run_agent("你好！")
```

```python
tools
```

```python
# Wrap the agent with AgentExecutor
from langchain.agents import AgentExecutor

tools = [get_current_temperature, search_wikipedia]

agent_executor = AgentExecutor(agent=agent_chain, tools=tools, verbose=True)
```

```python
agent_executor.invoke({"input": "什么是langchain?"})
```

```python
agent_executor.invoke({"input": "我的名字是bob"})
```

```python
agent_executor.invoke({"input": "我的名字是什么？"})
```

## 2.3 Add the chat history

```python
# Add the user's chat history
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful but sassy assistant"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])
```

```python
# Build the processing chain for the agent
agent_chain = RunnablePassthrough.assign(
    agent_scratchpad= lambda x: format_to_tool_messages(x["intermediate_steps"])
) | prompt | model | ToolsAgentOutputParser()
```

```python
# Add the chat memory module
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(return_messages=True,memory_key="chat_history")
```

```python
# Wrap AgentExecutor
agent_executor = AgentExecutor(agent=agent_chain, tools=tools, verbose=True, memory=memory)
```

```python
agent_executor.invoke({"input": "我的名字是bob"})
```

```python
agent_executor.invoke({"input": "我的名字是什么？"})
```

```python
agent_executor.invoke({"input": "圣弗朗西斯科现在的温度是多少？"})
```

## 3. Create a chat bot

```python
# A custom tool (write your own)
@tool
def create_your_own(query: str) -> str:
    """可以自定义的功能函数 """
    print(type(query))
    return query[::-1]
```

```python
# Add the previously defined tools to the tools list
tools = [get_current_temperature, search_wikipedia, create_your_own]
```

```python
chat_model = ChatOpenAI(temperature=0, model_name="Qwen/Qwen3-8B", max_tokens=4096,
                        openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                        seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                        extra_body={
                            "enable_thinking": False
                        }
                        )
```

```python
import panel as pn  # GUI
pn.extension()

import panel as pn
import param

# Define the cbfs class
class cbfs(param.Parameterized):
    
    # Initialization function
    def __init__(self, tools, **params):
        super(cbfs, self).__init__(**params)
        self.panels = []  # store the GUI panels
        self.functions = [convert_to_openai_function(f) for f in tools]  # format the tools as OpenAI functions
        self.tools = [{"type": "function", "function": x} for x in self.functions]
        self.model = chat_model.bind(tools=self.tools)  # create the ChatOpenAI model
        self.memory = ConversationBufferMemory(return_messages=True, memory_key="chat_history")  # create ConversationBufferMemory
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "You are helpful but sassy assistant"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])  # create ChatPromptTemplate
        self.chain = RunnablePassthrough.assign(
            agent_scratchpad=lambda x: format_to_tool_messages(x["intermediate_steps"])
        ) | self.prompt | self.model | ToolsAgentOutputParser()  # create the processing chain
        self.qa = AgentExecutor(agent=self.chain, tools=tools, verbose=False, memory=self.memory)  # create AgentExecutor
    
    # Chat chain function
    def convchain(self, query):
        if not query:
            return
        inp.value = ''
        result = self.qa.invoke({"input": query})
        self.answer = result['output']
        self.panels.extend([
            pn.Row('User:', pn.pane.Markdown(query, width=450)),
            pn.Row('ChatBot:', pn.pane.Markdown(self.answer, width=450, styles={'background-color': '#F6F6F6'}))
        ])
        return pn.WidgetBox(*self.panels, scroll=True)

    # Function to clear the history record
    def clr_history(self, count=0):
        self.panels = []  # clear the list that stores the conversation panels
        self.memory.clear()  # clear the conversation memory
        return pn.WidgetBox(scroll=True, height=400, width=539)  # return the cleared conversation panel
```

```python
# Create the cbfs object and pass the tools list
cb = cbfs(tools)

# Create the text input box component
inp = pn.widgets.TextInput(placeholder='请输入文本...')

# Create the send button
send_button = pn.widgets.Button(name='发送', button_type='primary')

# Create the clear conversation record button
clear_button = pn.widgets.Button(name='清空会话', button_type='danger')

# The initial conversation panel
conversation = pn.WidgetBox(scroll=True, height=400, width=539)

# Define the function that sends a message
def send_message(event):
    query = inp.value
    if query:
        result = cb.convchain(query)
        conversation.objects += result.objects
        inp.value = ''  # clear the input box

def handle_enter_event(event):
    if inp.value != '':
        send_message(event)

# Listen for the enter event
inp.param.watch(handle_enter_event, 'enter_pressed')

# Define the function that clears the conversation record
def clear_conversation(event):
    print(event)
    result = cb.clr_history()
    conversation.objects = result.objects

# Bind the button click event to the send message function
send_button.on_click(send_message)

# Bind the button click event to the clear conversation record function
clear_button.on_click(clear_conversation)

# Create the dashboard, with the title, input box, send button, and conversation record panel
dashboard = pn.Column(
    pn.pane.Markdown('# 对话机器人'),  # show the title
    pn.Row(inp, send_button, clear_button),  # show the text input box and send button
    pn.layout.Divider(),
    pn.panel(conversation, loading_indicator=True),  # show the conversation chain panel
    pn.layout.Divider(),
)

dashboard
```

The chat bot result looks like this:

![The chat bot dashboard showing the conversation result](/images/chat_bot.webp)

## 4. English prompts

Let us summarize the flow of building a chat bot:

Define tools and functions --> Build the model --> Add the intermediate step result --> Add the memory mechanism --> Interaction interface

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful but sassy assistant"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])
```

```python
# Build the processing chain for the agent
agent_chain = RunnablePassthrough.assign(
    agent_scratchpad= lambda x: format_to_tool_messages(x["intermediate_steps"])
) | prompt | model | ToolsAgentOutputParser()
```

```python
# Add the chat memory module
from langchain.memory import ConversationBufferMemory
memory = ConversationBufferMemory(return_messages=True, memory_key="chat_history")
```

```python
# Wrap AgentExecutor
agent_executor = AgentExecutor(agent=agent_chain, tools=tools, verbose=True, memory=memory)
```

```python
agent_executor.invoke({"input": "my name is bob"})
```

```python
agent_executor.invoke({"input": "what is my name"})
```

```python
agent_executor.invoke({"input": "whats the weather in sf?"})
```
