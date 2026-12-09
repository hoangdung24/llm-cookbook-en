---
title: "Environment setup"
description: "Install Python, Jupyter Notebook, and the OpenAI API key you need to run the course code."
---

This chapter shows you how to set up the environment for this course. The setup
covers Python, Jupyter Notebook, an OpenAI API key, and the libraries the code
needs.

Some steps you do once, such as installing Python and Jupyter Notebook. Some
steps you repeat each time you run the code, such as setting the OpenAI API key.

## 1. Install Anaconda

The official site is slow in some regions. You can install
[Anaconda](https://mirrors.tuna.tsinghua.edu.cn/anaconda/archive) from the
Tsinghua mirror.

<p align="center">
  <img src="/images/docs/C0/Anaconda-file-list.webp" width="1000" alt="Anaconda download list">
</p>

Download the version for your system and install it. If you already have
Anaconda, skip the rest of this step.

- On Windows, download `Anaconda3-2023.07-1-Windows-x86_64.exe` and install it.
- On macOS:
    1. Intel chip: download `Anaconda3-2023.07-1-MacOSX-x86_64.sh`.
    2. Apple chip: download `Anaconda3-2023.07-1-MacOSX-arm64.sh`.

Then run the installer:

```python
# The Intel processor example. The file name can change.
sh Anaconda3-2023.07-1-MacOSX-x86_64.sh -b
```

Next, initialize the terminal shell so you can run `conda` directly.

```python
~/anaconda3/bin/conda init
```

Now close and reopen the shell. The command line shows `(base)` at the front.
This is the base `python` environment of Anaconda. Create a new environment with
this command:

```python
# Create an environment named chatgpt with python version 3.9
conda create --name chatgpt python=3.9 -y
```

After the command finishes, activate the chatgpt environment:

```python
conda activate chatgpt
```

## 2. Install the Python libraries the book needs

```python
!pip install -q python-dotenv
!pip install -q openai
## and more python packages
```

## 3. Get and set the OpenAI API key

Before you get an OpenAI API key, register an account at the
[OpenAI website](https://openai.com/). This guide assumes you already have an
account. Log in at the [OpenAI website](https://openai.com/). The page looks
like this after you log in:

<p align="center">
  <img src="/images/docs/C0/openai-choose.webp" width="1000" alt="Select API after login on the OpenAI website">
</p>

Select `API`, then click the avatar in the top right corner and select
`View API keys`:

<p align="center">
  <img src="/images/docs/C0/openai-get-key.webp" width="1000" alt="Get a key on the OpenAI website">
</p>

Click the `Create new secret key` button to create an OpenAI API key. Copy the
key and save it in this form, `OPENAI_API_KEY="sk-..."`, in a `.env` file. Save
the `.env` file in the project root directory.

This code reads the `.env` file:

```python
import os
import openai
from dotenv import load_dotenv, find_dotenv

# Read the local environment variables of the project.

# find_dotenv() finds and locates the path of the .env file.
# load_dotenv() reads the .env file and loads its variables into the current environment.
# If you set a global environment variable, this line does nothing.
_ = load_dotenv(find_dotenv())

# Get the OPENAI_API_KEY environment variable.
openai.api_key = os.environ['OPENAI_API_KEY']
```

Wrap the code that reads the `.env` file in a function. Every chapter calls this
function to get the OpenAI API key.

```python
import os
from dotenv import load_dotenv, find_dotenv
def get_openai_key():
    _ = load_dotenv(find_dotenv())
    return os.environ['OPENAI_API_KEY']

openai.api_key = get_openai_key()
```
