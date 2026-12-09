---
title: "Chapter 5: Tagging and Extraction"
description: "How to use function calling for tagging and extraction, with output parsers and a full text example."
---

## Tagging and Extraction

 - [1. Set the OpenAI API key](#1-set-the-openai-api-key)
 - [2. Tagging](#2-tagging)
     - [2.1 Create the Tagging function](#21-create-the-tagging-function)
     - [2.2 Do tagging with LangChain](#22-do-tagging-with-langchain)
     - [2.3 Parse the tagging result structurally](#23-parse-the-tagging-result-structurally)
 - [3. Extraction](#3-extraction)
     - [3.1 Create the Extraction function](#31-create-the-extraction-function)
     - [3.2 Create the Extraction function with LangChain](#32-create-the-extraction-function-with-langchain)
     - [3.3 Parse the extraction result structurally](#33-parse-the-extraction-result-structurally)
 - [4. Application example](#4-application-example)
     - [4.1 Load the data](#41-load-the-data)
     - [4.2 Extract an article overview](#42-extract-an-article-overview)
     - [4.3 Extract article information](#43-extract-article-information)
     - [4.4 Extract from chunks of text](#44-extract-from-chunks-of-text)

For easier experiments, we use the SiliconFlow API for the examples below, so the code is modified too.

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

## 2. Tagging

What is `Tagging`:
- The LLM is given a function description, chooses parameters from the input text, and generates a structured output that forms a function call.
- More generally, the LLM can evaluate the input text and generate a **structured output**.

## 2.1 Create the Tagging function

We define a `Tagging` class. It inherits from the Pydantic BaseModel class, so the `Tagging` class also has strict data type validation. The `Tagging` class has 2 member variables: `sentiment` and `language`:
- `sentiment`: used to judge the sentiment of the user message, including pos (positive), neg (negative), neutral (neutral).
- `language`: used to judge which country's language the user uses. It must follow the ISO 639-1 code standard.

```python
# Import the modules
from typing import List  
from pydantic import BaseModel, Field  
from langchain_core.utils.function_calling import convert_to_openai_tool
```

```python
# Create the Tagging class
# This class tags the text sentiment based on the input text: `pos` (positive), `neg` (negative) or `neutral` (neutral)
class Tagging(BaseModel):
    """用特定信息标记这段文本。"""
    # The emotion label of the text. The allowed values are `pos` (positive), `neg` (negative) or `neutral` (neutral)
    sentiment: str = Field(description="文本的情绪，请从“正面”、“负面”或“中立”中选择")
    # The language label of the text. It should be an ISO 639-1 standard code
    language: str = Field(description="文本语言(应采用ISO 639-1代码)")
```

```python
# Convert the Tagging data model to an OpenAI function
convert_to_openai_tool(Tagging)
```

## 2.2 Do tagging with LangChain

Next we convert the `Tagging` class into a function description object that OpenAI can recognize.

```python
# Import the modules
from langchain.prompts import ChatPromptTemplate 
from langchain_openai.chat_models import ChatOpenAI
```

```python
# Create a ChatOpenAI model instance with temperature 0
model = ChatOpenAI(temperature=0, model_name="deepseek-ai/DeepSeek-V3", max_tokens=4096,
                        openai_api_key=API_KEY, openai_api_base=BASE_URL, max_retries=3,
                        seed=42, presence_penalty=0.1, frequency_penalty=0.1,
                        extra_body={
                            "enable_thinking": False
                        }
                        )
```

```python
# Apply Tagging 
tools = [
   convert_to_openai_tool(Tagging)
]
```

With the function description variable, we use `LCEL` syntax to create a chain. Before that we must create the prompt, the model, and bind the function description variable, and finally create the chain.

```python
# Create the chat prompt template with the from_messages method of ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    ("system", "仔细思考，然后按指示标记文本"),
    ("user", "{input}")
])
```

```python
# Bind the model with the functions and specify the name of the function call
tool_choice = {"type": "function", "function": {"name": "Tagging"}}

model_with_functions = model.bind(
    tools=tools, tool_choice=tool_choice
)
```

```python
# Create a tagging chain that combines the prompt template and the model
tagging_chain = prompt | model_with_functions
```

```python
# Call the tagging chain and pass the input text
tagging_chain.invoke({"input": "我爱langchain"})
```

```python
# Call the tagging chain again and pass another input text
tagging_chain.invoke({"input": "我想要问的不是这些问题"})
```

## 2.3 Parse the tagging result structurally

The output above is an AIMessage result from the LLM. We can solve this with `LCEL` syntax: when we create the chain, we attach a JSON output parser.

```python
# Import JsonOutputFunctionsParser from the langchain.output_parsers.openai_functions module

from langchain.output_parsers.openai_tools import JsonOutputToolsParser
```

```python
# Create a new tagging chain that combines the prompt template, the model, and the JsonOutputFunctionsParser parser

tagging_chain = prompt | model_with_functions | JsonOutputToolsParser()
```

```python
# Call the tagging chain and pass the input text
tagging_chain.invoke({"input": "我爱langchain"})
```

## 3. Extraction

What is Extraction:
- Extraction is similar to tagging, but used to extract several pieces of information.
- When given an input JSON schema, the LLM has been fine-tuned to find and fill the parameters of that schema.
- This feature is not limited to function mode. It can be used for general-purpose extraction.

## 3.1 Create the Extraction function

```python
# Import the modules
from typing import Optional  
from pydantic import BaseModel, Field
```

We define two classes, `Person` and `Information`:
- The `person` class has 2 members, name and age, where age is optional.
- The `Information` class has a people member, a collection (List) of person.

```python
# Create the Person class
class Person(BaseModel):
    """个人信息"""
    name: str = Field(description="人的名字")  # person's name
    age: Optional[int] = Field(description="人的年龄")  # person's age, optional field
```

```python
# Create the Information class
class Information(BaseModel):
    """要提取的信息"""
    people: List[Person] = Field(description="关于人的信息列表")  # the list of information about people
```

```python
# Convert the Information data model to an OpenAI function
convert_to_openai_tool(Information)
```

```python
# Create the extraction function list and bind the extraction function to the model
extraction_tools = [convert_to_openai_tool(Information)]

tool_choice = {"type": "function", "function": {"name": "Information"}}

extraction_model = model.bind(tools=extraction_tools, tool_choice=tool_choice)
```

```python
# Call the extraction model and pass text information
extraction_model.invoke("乔30岁，他妈妈叫玛莎")
```

## 3.2 Create the Extraction function with LangChain

```python
# Create a prompt template with ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    ("system", "提取相关信息，如果没有明确提供不要猜测。可以提取部分信息"), 
    ("human", "{input}")  
])
```

```python
# Create the extraction chain, combining the prompt template and the extraction model
extraction_chain = prompt | extraction_model
```

```python
# Call the extraction chain and pass the input text
extraction_chain.invoke({"input": "乔30岁，他妈妈叫玛莎"})
```

```python
# Create a new extraction chain, adding JsonOutputFunctionsParser to parse the output
extraction_chain = prompt | extraction_model | JsonOutputToolsParser()
```

```python
# Call the extraction chain again
extraction_chain.invoke({"input": "乔30岁，他妈妈叫玛莎"})
```

## 3.3 Parse the extraction result structurally

```python
# Import the modules
from langchain.output_parsers.openai_tools import JsonOutputKeyToolsParser
```

```python
# Create the extraction chain and specify the key "name" to parse the output
extraction_chain = prompt | extraction_model | JsonOutputKeyToolsParser(key_name="Information")
```

```python
# Call the extraction chain and pass the input text
extraction_chain.invoke({"input": "乔30岁，他妈妈叫玛莎"})
```

## 4. Application example

We can apply tagging to a larger body of text. For example, load a blog post and extract tag information from a subset of the text.

## 4.1 Load the data

```python
# Load the document with WebBaseLoader
from langchain_community.document_loaders import WebBaseLoader
loader = WebBaseLoader("https://lilianweng.github.io/posts/2023-06-23-agent/")
documents = loader.load()
```

```python
# Get the first document
doc = documents[0]
```

```python
# Get the first 10000 characters of the page content
page_content = doc.page_content[:10000]
```

## 4.2 Extract an article overview

```python
# Import BaseModel and Field from pydantic to create the data model
from pydantic import BaseModel, Field
```

Define a Pydantic class `Overview`:
- `summary`: a summary of the article content.
- `language`: the language used in the article.
- `keyword`: the keywords in the article.

```python
# Create the Overview class
class Overview(BaseModel):
    """一段文本的概述"""
    summary: str = Field(description="提供内容的简明总结。")  # content summary
    language: str = Field(description="提供编写内容所用的语言。")  # content language
    keywords: str = Field(description="提供与内容相关的关键字。")  # keywords
```

```python
# Convert the Overview data model to an OpenAI function
overview_tagging_tools = [
    convert_to_openai_tool(Overview)
]

tool_choice = {"type": "function", "function": {"name": "Overview"}}

tagging_model = model.bind(
    tools=overview_tagging_tools,
    tool_choice=tool_choice  # bind the function call
)

tagging_chain = prompt | tagging_model | JsonOutputToolsParser()  # create the tagging chain and add the parser
```

```python
# Call the tagging chain
tagging_chain.invoke({"input": page_content})
```

## 4.3 Extract article information

```python
# Create the Paper class, for the title and author
class Paper(BaseModel):
    """提到的论文信息。"""
    title: str  # paper title
    author: Optional[str]  # author, optional field

# Create Info, to extract the list of paper information
class Info(BaseModel):
    """要提取的信息"""
    papers: List[Paper]
```

```python
# Convert the Info data model to an OpenAI function
paper_extraction_tools = [
    convert_to_openai_tool(Info)
]

tool_choice = {"type": "function", "function": {"name": "Info"}}

extraction_model = model.bind(
    tools=paper_extraction_tools, 
    tool_choice=tool_choice  # bind the function call
)
```

```python
# Create the extraction chain and add the parser
extraction_chain = prompt | extraction_model | JsonOutputToolsParser(key_name="Info")
```

```python
# Call the extraction chain. It extracts the name of the article itself, so we can improve it with a prompt
extraction_chain.invoke({"input": page_content})
```

```python
template = """
A article will be passed to you. Extract from it all papers that are mentioned by this article. 
Do not extract the name of the article itself. If no papers are mentioned that's fine - you don't need to extract any! Just return an empty list.
Do not make up or guess ANY extra information. Only extract what exactly is in the text.
"""

template_chinese = """
一篇文章将转交给你。把这篇文章中提到的所有论文都摘录出来。
不要提取文章本身的名称。如果没有提到论文，那很好——你不需要提取任何论文!只返回一个空列表。
不要编造或猜测任何额外的信息。只提取文本中的内容。
"""
```

```python
# Create the chat prompt with a custom prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", template_chinese),
    ("human", "{input}")
])
```

```python
# Recreate the extraction chain
extraction_chain = prompt | extraction_model | JsonOutputToolsParser(key_name="Paper")
```

```python
# Call the extraction chain again
extraction_chain.invoke({"input": page_content})
```

```python
# Call the extraction chain with unrelated input. It returns no valid information
extraction_chain.invoke({"input": "hi"})
```

## 4.4 Extract from chunks of text

```python
# Import the modules
from langchain.text_splitter import RecursiveCharacterTextSplitter 

# Instantiate the text splitter
text_splitter = RecursiveCharacterTextSplitter(chunk_overlap=0)
```

```python
# Split the document content. text_splitter can split long text into several short texts
splits = text_splitter.split_text(doc.page_content)  

# Get the number of paragraphs after splitting
len(splits)
```

```python
# Define a function to flatten a list
def flatten(matrix):
    flat_list = []
    for row in matrix:
        flat_list += row
    return flat_list
```

```python
# Example call of the flatten function
flatten([[1, 2], [3, 4]])
```

```python
# Print the last one thousand characters of the first split text chunk
print(splits[0][-1000:])
```

```python
# Import the modules
from langchain.schema.runnable import RunnableLambda
```

```python
# Create a Lambda function to preprocess the text
prep = RunnableLambda(
    lambda x: [{"input": doc} for doc in text_splitter.split_text(x)]  
)
```

```python
# Test prep
print(prep.invoke("hi"))
print(len(prep.invoke("hi")))

# Put long text in, and it splits into several short texts
print(len(prep.invoke(doc.page_content)))
```

```python
# Create the chain call, including preprocessing and mapped extraction
# Each short text is extracted with extraction_chain, and the result lists are flattened together with the flatten function
chain = prep | extraction_chain.map() | flatten
```

```python
chain.invoke(doc.page_content)
```

## 5. English templates

**2.1 Create the Tagging function**

```python
class Tagging(BaseModel):
    """Tag the piece of text with particular info."""
    sentiment: str = Field(description="sentiment of text, should be `pos`, `neg`, or `neutral`")
    language: str = Field(description="language of text (should be ISO 639-1 code)")
```

**2.2 Do tagging with LangChain**

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Think carefully, and then tag the text as instructed"),
    ("user", "{input}")
])
```

**3.1 Create the Extraction function**

```python
class Person(BaseModel):
    """Information about a person."""
    name: str = Field(description="person's name")  
    age: Optional[int] = Field(description="person's age")
```

```python
class Information(BaseModel):
    """Information to extract."""
    people: List[Person] = Field(description="List of info about people")
```

**3.2 Create the Extraction function with LangChain**

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract the relevant information, if not explicitly provided do not guess. Extract partial info"), 
    ("human", "{input}")  
])
```

**4.2 Extract an article overview**

```python
class Overview(BaseModel):
    """Overview of a section of text."""
    summary: str = Field(description="Provide a concise summary of the content.") 
    language: str = Field(description="Provide the language that the content is written in.") 
    keywords: str = Field(description="Provide keywords related to the content.")
```

**4.3 Extract article information**

```python
class Paper(BaseModel):
    """Information about papers mentioned."""
    title: str  
    author: Optional[str]  

class Info(BaseModel):
    """Information to extract"""
    papers: List[Paper]
```

The prompt uses `template`.

```python
template = """
A article will be passed to you. Extract from it all papers that are mentioned by this article. 
Do not extract the name of the article itself. If no papers are mentioned that's fine - you don't need to extract any! Just return an empty list.
Do not make up or guess ANY extra information. Only extract what exactly is in the text.
"""
```
