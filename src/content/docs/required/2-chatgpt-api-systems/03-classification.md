---
title: "Chapter 3: Classification"
description: "How to classify customer service queries into primary and secondary categories and return the result as JSON."
---

## Chapter 3: Check input, with classification

In this chapter we focus on why checking input matters. It affects the quality and safety of the whole system.

When you handle tasks with several independent instruction sets, it helps to first classify the query type. Then you pick the instructions from that class. You can do this with fixed categories and hard-coded instructions for each category. For example, when you build a customer service assistant, classifying the query type is often key. If a user asks to close their account, the second-level instruction may add notes on how to close an account. If a user asks about a specific product, the second-level instruction may give more product information.

```python
delimiter = "####"
```

In this example we use the system message as the global guide for the whole system, and we pick "#" as the delimiter. `A delimiter is a tool to mark off different parts of an instruction or output`. It helps the model tell the parts apart, so the system is more accurate and efficient at a task. "#" is also a good delimiter because it can count as a single token.

This is the system message we define. We ask the model in the following way.

```python
system_message = f"""
你将获得客户服务查询。
每个客户服务查询都将用{delimiter}字符分隔。
将每个查询分类到一个主要类别和一个次要类别中。
以 JSON 格式提供你的输出，包含以下键：primary 和 secondary。

主要类别：计费（Billing）、技术支持（Technical Support）、账户管理（Account Management）或一般咨询（General Inquiry）。

计费次要类别：
取消订阅或升级（Unsubscribe or upgrade）
添加付款方式（Add a payment method）
收费解释（Explanation for charge）
争议费用（Dispute a charge）

技术支持次要类别：
常规故障排除（General troubleshooting）
设备兼容性（Device compatibility）
软件更新（Software updates）

账户管理次要类别：
重置密码（Password reset）
更新个人信息（Update personal information）
关闭账户（Close account）
账户安全（Account security）

一般咨询次要类别：
产品信息（Product information）
定价（Pricing）
反馈（Feedback）
与人工对话（Speak to a human）

"""
```

Now that we know the system message, here is an example of a user message.

```python
user_message = f"""\ 
我希望你删除我的个人资料和所有用户数据。"""
```

First, format this user message into a message list. Separate the system message and the user message with "####".

```python
messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
]
```

If you judge it yourself, which category does this sentence fall into: "I want you to delete my profile"? Let us think. It seems to fit "Account Management" or "Close account".

Let us see how the model thinks:

```python
from tool import get_completion_from_messages

response = get_completion_from_messages(messages)
print(response)
```

    {
      "primary": "账户管理",
      "secondary": "关闭账户"
    }


The model's classification puts "账户管理" (Account Management) as "primary" and "关闭账户" (Close account) as "secondary".

The good thing about asking for structured output such as JSON is that you can easily read it into an object, for example a Python dict. In another language you can turn it into another object, then feed it into later steps.

Here is another example:
```
用户消息: “告诉我更多关于你们的平板电脑的信息”
```
(User message: "Tell me more about your tablet.")

We use the same message list to get the model response, then print it.

```python
user_message = f"""\
告诉我更多有关你们的平板电脑的信息"""
messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 
response = get_completion_from_messages(messages)
print(response)
```

    {
      "primary": "一般咨询",
      "secondary": "产品信息"
    }


This returns another classification, and it looks correct. So based on the query class, we can now give a more specific instruction set for later steps. In this case we may add extra tablet information. In another case we may want to give a link to close the account, or something like that. This returns another classification, and it should be correct.

In the next chapter we look at more ways to check input, especially how to make sure users use the system in a responsible way.

## English version

```python
system_message = f"""
You will be provided with customer service queries. \
The customer service query will be delimited with \
{delimiter} characters.
Classify each query into a primary category \
and a secondary category. 
Provide your output in json format with the \
keys: primary and secondary.

Primary categories: Billing, Technical Support, \
Account Management, or General Inquiry.

Billing secondary categories:
Unsubscribe or upgrade
Add a payment method
Explanation for charge
Dispute a charge

Technical Support secondary categories:
General troubleshooting
Device compatibility
Software updates

Account Management secondary categories:
Password reset
Update personal information
Close account
Account security

General Inquiry secondary categories:
Product information
Pricing
Feedback
Speak to a human

"""
```

```python
user_message = f"""\ 
I want you to delete my profile and all of my user data"""
```

```python
messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
]
```

```python
response = get_completion_from_messages(messages)
print(response)
```

    {
      "primary": "Account Management",
      "secondary": "Close account"
    }

```python
user_message = f"""\
Tell me more about your flat screen tvs"""
messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 
response = get_completion_from_messages(messages)
print(response)
```

    {
      "primary": "General Inquiry",
      "secondary": "Product information"
    }
