---
title: "Appendix: Set the OpenAI API key"
description: "Steps to get an OpenAI API key and load it from a .env file."
---

## 1. Set the OpenAI API key

Log in to your [OpenAI account](https://platform.openai.com/account/api-keys) to get an API key. Then set it as an environment variable.

- If you want a global environment variable, see this [Zhihu article](https://zhuanlan.zhihu.com/p/627665725).
- If you want a local or project environment variable, create a `.env` file in this file's directory and enter the following content.

    <p style="font-family:verdana; font-size:12px;color:green">
    OPENAI_API_KEY="your_api_key" 
    </p>
  
  Replace "your_api_key" with your own API key.

```python
# Download the needed packages python-dotenv and openai
# If you want to see the install log, delete -q
!pip install -q python-dotenv
!pip install -q openai
```

```python
import os
import openai
from dotenv import load_dotenv, find_dotenv
```

```python
"""
1. find_dotenv() finds and locates the path of the .env file
2. load_dotenv() reads that .env file and loads its environment variables into the current runtime
3. If you set a global environment variable, this line has no effect
"""
_ = load_dotenv(find_dotenv()) 
openai.api_key = os.environ['OPENAI_API_KEY']
```
