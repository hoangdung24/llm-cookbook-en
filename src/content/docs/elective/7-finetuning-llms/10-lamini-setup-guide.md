---
title: "Appendix: Lamini Setup and Usage Guide"
description: "How to install the lamini library, register for an API key, and configure the key."
---

In this course we will see a lot of code like `from llama import BasicModelRunner`. Many students may think they need to install the `llama` library, but that is not the case. <b>What you need to install is the `lamini` library</b>. `llama` is only a subset of the `lamini` library. Below are the installation and usage instructions for the `lamini` library.

## Installation
Installing the `lamini` library is very simple. You only need to run the following command:

`pip install lamini`

## Registration
Next we need to go to the [lamini website](https://www.lamini.ai/) to register an account and get an api key, before we can use all the features of the `lamini` library.
![lamini website](/images/Finetuning%20Large%20Language%20Models/lamini官网.webp)

You can register an account with a Google email (the default) or another email. After registration, click `Account` in the top left of the website to see your api key and remaining quota.

![lamini website](/images/Finetuning%20Large%20Language%20Models/lamini官网_apikey.webp)

## Usage
### 1. Default way
By default, `lamini` needs a configuration file `~/.powerml/configure_llama.yaml` in your user directory, and you write the configuration information as follows:

```
production:
    key: "<YOUR-KEY-HERE>"
```

The user directory is usually `C:\Users\Administrator` on Windows, and usually `~/` on Linux/maxOS.

### 2. Simpler way
Since the default way is a bit troublesome, we provide a more convenient method for you. When we need to use the `LLMEngine` or `BasicModelRunner` class of `llama`, just write `production.key` directly into the `config` parameter of the class, for example:

```
llm = LLMEngine(
    id="example_llm",
    config={"production.key": "<YOUR-KEY-HERE>"}
    )
```

Or:

```
non_finetuned = BasicModelRunner("meta-llama/Llama-2-7b-hf", 
                config={"production.key": "<YOUR-KEY-HERE>"})

```

You only need to replace `<YOUR-KEY-HERE>` with your api key from the `lamini` website.

If you worry about leaking the api key in code, you can follow the way ChatGPT is used and store `production.key` in a configuration file. We will not go into detail here.
