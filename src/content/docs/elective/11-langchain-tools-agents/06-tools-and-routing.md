---
title: "Chapter 6: Tools and Routing"
description: "How to define tools in LangChain, convert them to OpenAI functions, and route a question to the right tool."
---

## Tools and Routing

 - [1. Set the OpenAI API key](#1-set-the-openai-api-key)
 - [2. Define tools with LangChain](#2-define-tools-with-langchain)
     - [2.1 Define a Tool with a decorator](#21-define-a-tool-with-a-decorator)
     - [2.2 Define a Tool with a Pydantic class](#22-define-a-tool-with-a-pydantic-class)
     - [2.3 A weather lookup application example](#23-a-weather-lookup-application-example)
     - [2.4 Define a function with tool](#24-define-a-function-with-tool)
     - [2.5 Define a function from an API example](#25-define-a-function-from-an-api-example)
 - [3. Routing](#3-routing)
     - [3.1 Convert tools to functions](#31-convert-tools-to-functions)
     - [3.2 Choose tools with route](#32-choose-tools-with-route)
     - [3.3 The output parser](#33-the-output-parser)
 - [4. Summary](#4-summary)

## 1. Set the OpenAI API key

See the file `设置OpenAI_API_KEY.ipynb` for details.

```python
import os

from dotenv import load_dotenv, find_dotenv

loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API key from the environment variable, or assign it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"
```

## 2. Define tools with LangChain

## 2.1 Define a Tool with a decorator

```python
from langchain.agents import tool

# The tool decorator wraps the search function
@tool
def search(query: str) -> str:
    """在网络上查询天气"""
    return "42度"
```

```python
# The function name of the search tool
print(search.name)
#The function description of the search tool (that is, the function docstring)
print(search.description)
# The arguments the search tool needs
print(search.args)
```

## 2.2 Define a Tool with a Pydantic class

```python
# Import the BaseModel class and Field function from the Pydantic library. They define data models and fields.
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    """
    Defines a property query in the SearchInput class. It is a string type. With the Field function you give this field some configuration.
    The description parameter describes the purpose of this field, that is "Thing to search for".
    """
    query: str = Field(description="你需要搜索的东西")
```

```python
# The arguments the search tool class needs
search.args
```

```python
# The args_schema parameter passes the SearchInput tool class
@tool(args_schema=SearchInput)
def search_zh(query: str) -> str:
    """在网上查找温度"""
    return "42度"
```

```python
search.args
```

```python
search.run("圣弗朗西斯科")
```

## 2.3 A weather lookup application example

The overall code logic:
1. Use Pydantic to define the input class OpenMeteoInput, and the input format of its two parameters (latitude and longitude).
2. Define a function get_current_temperature. This function uses the OpenMeteo API to get the current temperature at a given coordinate.
3. The get_current_temperature function sends an HTTP request to get the API response, then extracts and computes the temperature for the current time from the response.
4. The get_current_temperature function returns a string that includes the current temperature information.

```python
# Import the needed libraries
import requests
from pydantic import BaseModel, Field
import datetime

# Define the input schema
class OpenMeteoInput(BaseModel):
    latitude: float = Field(..., description="要获取天气数据的位置的纬度") 
    longitude: float = Field(..., description="要获取天气数据的位置的经度") 

# Use the @tool decorator and specify the input model
@tool(args_schema=OpenMeteoInput)
def get_current_temperature(latitude: float, longitude: float) -> dict:
    """"获取给定坐标的温度"""
    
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
    return f'当前的温度是 {current_temperature}°C'
```

```python
# The name of the tool
print(get_current_temperature.name)
# The function description of the tool
print(get_current_temperature.description)
# The input arguments of the tool
print(get_current_temperature.args)
```

## 2.4 Define a function with tool

```python
# Import the OpenAI template
from langchain_core.utils.function_calling import convert_to_openai_function
```

```python
# Pass the defined tool directly into the template, and print the tool name, description, and input argument format
convert_to_openai_function(get_current_temperature)
```

```python
# Call the tool
get_current_temperature.invoke({"latitude": 13, "longitude": 14})
```

```python
import wikipedia

# Define the Wikipedia search tool
@tool
def search_wikipedia(query: str) -> str:
    """打开维基百科搜索并获得页面的摘要"""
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
# The name of the tool
search_wikipedia.name
```

```python
# The description of the tool
search_wikipedia.description
```

```python
# Format the tool as an OpenAI function
convert_to_openai_function(search_wikipedia)
```

```python
# Call it
search_wikipedia.invoke({"query": "langchain"})
```

## 2.5 Define a function from an API example

```python
# openapi_spec_to_openai_fn can convert a JSON API definition into OpenAI function call format
from langchain.chains.openai_functions.openapi import openapi_spec_to_openai_fn
from langchain.chains.openai_tools.openapi import openapi_spec_to_openai_fn

# OpenAPISpec is a standardized API format definition
from langchain.utilities.openapi import OpenAPISpec
```

```python
# The API definition in JSON format
text = """
{
  "openapi": "3.1.0",
  "info": {
    "version": "1.0.0",
    "title": "Swagger Petstore",
    "license": {
      "name": "MIT"
    }
  },
  "servers": [
    {
      "url": "http://petstore.swagger.io/v1"
    }
  ],
  "paths": {
    "/pets": {
      "get": {
        "summary": "List all pets",
        "operationId": "listPets",
        "tags": [
          "pets"
        ],
        "parameters": [
          {
            "name": "limit",
            "in": "query",
            "description": "How many items to return at one time (max 100)",
            "required": false,
            "schema": {
              "type": "integer",
              "maximum": 100,
              "format": "int32"
            }
          }
        ],
        "responses": {
          "200": {
            "description": "A paged array of pets",
            "headers": {
              "x-next": {
                "description": "A link to the next page of responses",
                "schema": {
                  "type": "string"
                }
              }
            },
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Pets"
                }
              }
            }
          },
          "default": {
            "description": "unexpected error",
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Error"
                }
              }
            }
          }
        }
      },
      "post": {
        "summary": "Create a pet",
        "operationId": "createPets",
        "tags": [
          "pets"
        ],
        "responses": {
          "201": {
            "description": "Null response"
          },
          "default": {
            "description": "unexpected error",
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Error"
                }
              }
            }
          }
        }
      }
    },
    "/pets/{petId}": {
      "get": {
        "summary": "Info for a specific pet",
        "operationId": "showPetById",
        "tags": [
          "pets"
        ],
        "parameters": [
          {
            "name": "petId",
            "in": "path",
            "required": true,
            "description": "The id of the pet to retrieve",
            "schema": {
              "type": "string"
            }
          }
        ],
        "responses": {
          "200": {
            "description": "Expected response to a valid request",
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Pet"
                }
              }
            }
          },
          "default": {
            "description": "unexpected error",
            "content": {
              "application/json": {
                "schema": {
                  "$ref": "#/components/schemas/Error"
                }
              }
            }
          }
        }
      }
    }
  },
  "components": {
    "schemas": {
      "Pet": {
        "type": "object",
        "required": [
          "id",
          "name"
        ],
        "properties": {
          "id": {
            "type": "integer",
            "format": "int64"
          },
          "name": {
            "type": "string"
          },
          "tag": {
            "type": "string"
          }
        }
      },
      "Pets": {
        "type": "array",
        "maxItems": 100,
        "items": {
          "$ref": "#/components/schemas/Pet"
        }
      },
      "Error": {
        "type": "object",
        "required": [
          "code",
          "message"
        ],
        "properties": {
          "code": {
            "type": "integer",
            "format": "int32"
          },
          "message": {
            "type": "string"
          }
        }
      }
    }
  }
}
"""
```

```python
# Import the detailed API definition from text
spec = OpenAPISpec.from_text(text)
```

```python
# Convert to OpenAI function call format
pet_openai_functions, pet_callables = openapi_spec_to_openai_fn(spec)
```

```python
# Look at the function definition
pet_openai_functions
```

```python
# Import the model
from langchain_openai.chat_models import ChatOpenAI
```

```python
# Set the model temperature and pass the function
model = ChatOpenAI(temperature=0, model_name="deepseek-ai/DeepSeek-V3", max_tokens=4096,
                        openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                        seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                        extra_body={
                            "enable_thinking": False
                        }
                        )
pet_openai_tools = [{"type": "function", "function": x} for x in pet_openai_functions]
model = model.bind(tools=pet_openai_tools)
```

```python
# Input a query and look at the function the model calls and the returned information
model.invoke("这三只宠物的名字叫什么？")
```

```python
model.invoke("告诉我id为42的宠物的消息")
```

## 3. Routing

We show a function calling example that decides between two candidate functions.

## 3.1 Convert tools to functions

Given the tools above, let us format them as OpenAI functions and show the same behavior.

```python
# Format the tools as OpenAI functions
functions = [
    convert_to_openai_function(f) for f in [
        search_wikipedia, get_current_temperature
    ]
]

tools = [{"type": "function", "function": x} for x in functions]

model = model.bind(tools=tools)
```

```python
# Model call
model.invoke("圣佛朗西斯科现在的温度是多少？")
```

```python
# Model call
model.invoke("什么是langchain？")
```

```python
# Build the prompt with a template
from langchain.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是个乐于助人的助理"),
    ("user", "{input}"),
])

# Create the processing chain, connecting prompt and model
chain = prompt | model
```

```python
# Input a query and call it
chain.invoke({"input": "圣佛朗西斯科现在的温度是多少？"})
```

```python
# Import the output parsing package
from langchain.agents.output_parsers import ToolsAgentOutputParser
```

```python
# Create the processing chain, connecting prompt, model, and ToolsAgentOutputParser
chain = prompt | model | ToolsAgentOutputParser()
```

```python
# Call it
result = chain.invoke({"input": "圣佛朗西斯科现在的温度是多少？"})
```

```python
# Print the returned type, which shows whether a function call was produced
type(result)
```

```python
# Look at the tool that was called
result[0].tool
```

```python
# Look at the tool input. result.message_log shows the call result
result[0].tool_input
```

```python
# Call the temperature tool
get_current_temperature(result[0].tool_input)
```

```python
# Call again
result = chain.invoke({"input": "你好!"})
```

```python
# Print the returned type, which shows whether a function call was produced
type(result)
```

```python
# Look at the return values
result.return_values
```

## 3.2 Choose tools with route

```python
"""
route chooses tools based on result:
AgentFinish: means it is finished and can output
AgentActionMessageLog: means it is not finished and needs to continue routing to call tools
"""
from langchain.schema.agent import AgentFinish

def route(result):
    if isinstance(result, AgentFinish):
        return result.return_values['output']
    else:
        tools = {
            "search_wikipedia": search_wikipedia, 
            "get_current_temperature": get_current_temperature,
        }
        return tools[result[0].tool].run(result[0].tool_input)
```

```python
chain = prompt | model | ToolsAgentOutputParser() | route
```

```python
chain.invoke({"input": "你好！"})
```

```python
chain.invoke({"input": "圣弗朗西斯科的天气现在怎么样？"})
```

```python
chain.invoke({"input": "什么是langchain?"})
```

## 4. Summary

Let us summarize the complete call flow:

Build the prompt --> Call the model --> Parse the result returned by the model --> Route to the matching tool

```python
@tool
def search(query: str) -> str:
    """"Search for weather online"""
    return "42f"
```

```python
# The function name of the search tool
print(search.name)
#The function description of the search tool (that is, the function docstring)
print(search.description)
# The arguments the search tool needs
print(search.args)
```

```python
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="Thing to search for")
```

```python
search.args
```

```python
search.run("sf")
```

```python
# Import the needed libraries
import requests
from pydantic import BaseModel, Field
import datetime

# Define the input schema
class OpenMeteoInput(BaseModel):
    latitude: float = Field(..., description="Latitude of the location to fetch weather data for") # latitude of the location to fetch weather data for
    longitude: float = Field(..., description="Longitude of the location to fetch weather data for") # longitude of the location to fetch weather data for

# Use the @tool decorator and specify the input model
@tool(args_schema=OpenMeteoInput)
def get_current_temperature(latitude: float, longitude: float) -> dict:
    """"Fetch current temperature for given coordinates."""
    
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
    return f'The current temperature is {current_temperature}°C'
```

```python
# The name of the tool
print(get_current_temperature.name)
# The function description of the tool
print(get_current_temperature.description)
# The input arguments of the tool
print(get_current_temperature.args)
```

```python
# Import the OpenAI template
from langchain_core.utils.function_calling import convert_to_openai_function

convert_to_openai_function(get_current_temperature)
```

```python
get_current_temperature({"latitude": 13, "longitude": 14})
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
            summaries.append(f"Page: {page_title}\nSummary: {wiki_page.summary}")
        except (
            wikipedia.exceptions.PageError,
            wikipedia.exceptions.DisambiguationError,
        ):
            pass
    if not summaries:
        return "No good Wikipedia Search Result was found"
    return "\n\n".join(summaries)
```

```python
# Format the tool as an OpenAI function
convert_to_openai_function(search_wikipedia)
```

```python
from langchain_openai.chat_models import ChatOpenAI
# Format the tools as OpenAI functions

functions = [
    convert_to_openai_function(f) for f in [
        search_wikipedia, get_current_temperature
    ]
]

model = ChatOpenAI(temperature=0, model_name="deepseek-ai/DeepSeek-V3", max_tokens=4096,
                        openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                        seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                        extra_body={
                            "enable_thinking": False
                        }
                        )

pet_openai_tools = [{"type": "function", "function": x} for x in functions]

model = model.bind(tools=pet_openai_tools)
```

```python
# Build the prompt with a template
from langchain.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful but sassy assistant"),
    ("user", "{input}"),
])

# Create the processing chain, connecting prompt and model
chain = prompt | model
```

```python
# Import the output parsing package
from langchain.agents.output_parsers import ToolsAgentOutputParser

chain = prompt | model | ToolsAgentOutputParser()
```

```python
# Call it
chain.invoke({"input": "what is the weather in sf right now"})
```

```python
# Call it and look at the result
chain.invoke({"input": "hi!"})
```

```python
# Call it
result = chain.invoke({"input": "langchain?"})
result
```

```python
# Call it
result = chain.invoke({"input": "What is the weather in san francisco right now?"})
result
```

```python
# Import the tool package
from langchain.agents import tool
```

```python
from langchain.schema.agent import AgentFinish
def route(result):
    if isinstance(result, AgentFinish):
        return result.return_values['output']
    else:
        tools = {
            "search_wikipedia": search_wikipedia, 
            "get_current_temperature": get_current_temperature,
        }
        return tools[result[0].tool].run(result[0].tool_input)
```

```python
chain = prompt | model | ToolsAgentOutputParser() | route
```

```python
# Call it and look at the result
chain.invoke({"input": "hi!"})
```

```python
# Call it
result = chain.invoke({"input": "What is langchain?"})
result
```

```python
# Call it
result = chain.invoke({"input": "What is the weather in san francisco right now?"})
result
```
