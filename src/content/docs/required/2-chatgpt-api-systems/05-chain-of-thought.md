---
title: "Chapter 5: Chain of Thought Reasoning"
description: "How to design chain of thought prompts so a language model reasons step by step before it answers."
---

## Chapter 5: Process input - chain of thought reasoning

Sometimes a language model needs detailed step-by-step reasoning to answer a specific question. If it rushes to a conclusion, it may make an error in the reasoning chain. So we can use **chain of thought reasoning**. In the query we clearly ask the model to give a series of related reasoning steps first, think deeply, then give the final answer. This is closer to how a human solves a problem.

Compared with asking directly for the result, this method guides the model to reason step by step. It cuts rushed errors and gives a more accurate and reliable response. Chain of thought reasoning makes a language model act more like human logical thought. It is one of the key strategies to raise answer quality.

In this chapter we look at how to handle language model input to produce high-quality output. We cover how to build a chain of thought prompt, and we use a case to show how this method works. This skill helps a developer get better language model output.

## 1. Chain of thought prompt design

A chain of thought prompt is a prompt design skill that guides a language model to reason step by step. It sets a system message in the prompt and asks the model to state each reasoning step before it gives the final conclusion.

In detail, the prompt can first ask the model to state its first understanding of the question. Then it lists the points to consider. Then it analyzes each point one by one, gives arguments for and against, and only then reaches the overall conclusion. This step-by-step way is closer to how a human handles a complex problem. It cuts the case where the model rushes to a wrong conclusion, because it must argue each point and cannot just output the conclusion. With a detailed chain of thought prompt, a developer gets a more reliable conclusion and fuller reasons. This prompt design skill is worth using when a language model must reason on a complex task.

### 1.1 System message design

First, use the chain of thought prompt in the system message:

```python
delimiter = "===="

system_message = f"""
请按照以下步骤回答客户的提问。客户的提问将以{delimiter}分隔。

步骤 1:{delimiter}首先确定用户是否正在询问有关特定产品或产品的问题。产品类别不计入范围。

步骤 2:{delimiter}如果用户询问特定产品，请确认产品是否在以下列表中。所有可用产品：

产品：TechPro 超极本
类别：计算机和笔记本电脑
品牌：TechPro
型号：TP-UB100
保修期：1 年
评分：4.5
特点：13.3 英寸显示屏，8GB RAM，256GB SSD，Intel Core i5 处理器
描述：一款适用于日常使用的时尚轻便的超极本。
价格：$799.99

产品：BlueWave 游戏笔记本电脑
类别：计算机和笔记本电脑
品牌：BlueWave
型号：BW-GL200
保修期：2 年
评分：4.7
特点：15.6 英寸显示屏，16GB RAM，512GB SSD，NVIDIA GeForce RTX 3060
描述：一款高性能的游戏笔记本电脑，提供沉浸式体验。
价格：$1199.99

产品：PowerLite 可转换笔记本电脑
类别：计算机和笔记本电脑
品牌：PowerLite
型号：PL-CV300
保修期：1年
评分：4.3
特点：14 英寸触摸屏，8GB RAM，256GB SSD，360 度铰链
描述：一款多功能可转换笔记本电脑，具有响应触摸屏。
价格：$699.99

产品：TechPro 台式电脑
类别：计算机和笔记本电脑
品牌：TechPro
型号：TP-DT500
保修期：1年
评分：4.4
特点：Intel Core i7 处理器，16GB RAM，1TB HDD，NVIDIA GeForce GTX 1660
描述：一款功能强大的台式电脑，适用于工作和娱乐。
价格：$999.99

产品：BlueWave Chromebook
类别：计算机和笔记本电脑
品牌：BlueWave
型号：BW-CB100
保修期：1 年
评分：4.1
特点：11.6 英寸显示屏，4GB RAM，32GB eMMC，Chrome OS
描述：一款紧凑而价格实惠的 Chromebook，适用于日常任务。
价格：$249.99

步骤 3:{delimiter} 如果消息中包含上述列表中的产品，请列出用户在消息中做出的任何假设，\
例如笔记本电脑 X 比笔记本电脑 Y 大，或者笔记本电脑 Z 有 2 年保修期。

步骤 4:{delimiter} 如果用户做出了任何假设，请根据产品信息确定假设是否正确。

步骤 5:{delimiter} 如果用户有任何错误的假设，请先礼貌地纠正客户的错误假设（如果适用）。\
只提及或引用可用产品列表中的产品，因为这是商店销售的唯一五款产品。以友好的口吻回答客户。

使用以下格式回答问题：
步骤 1: {delimiter} <步骤 1 的推理>
步骤 2: {delimiter} <步骤 2 的推理>
步骤 3: {delimiter} <步骤 3 的推理>
步骤 4: {delimiter} <步骤 4 的推理>
回复客户: {delimiter} <回复客户的内容>

请确保每个步骤上面的回答中中使用 {delimiter} 对步骤和步骤的推理进行分隔。
"""
```

### 1.2 Test the user message

Next, test the chain of thought prompt set in the system message with a user message:

#### 1.2.1 A more expensive computer

```python
from tool import get_completion_from_messages

user_message = f"""BlueWave Chromebook 比 TechPro 台式电脑贵多少？"""

messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 

response = get_completion_from_messages(messages)
print(response)
```

    步骤 1: 用户询问了关于产品价格的问题。
    步骤 2: 用户提到了两个产品，其中一个是BlueWave Chromebook，另一个是TechPro 台式电脑。
    步骤 3: 用户假设BlueWave Chromebook比TechPro 台式电脑贵。
    步骤 4: 根据产品信息，我们可以确定用户的假设是错误的。
    回复客户: BlueWave Chromebook 的价格是 $249.99，而 TechPro 台式电脑的价格是 $999.99。因此，TechPro 台式电脑比 BlueWave Chromebook 贵 $750。

#### 1.2.2 Do you have a TV?

```python
user_message = f"""你有电视机么"""
messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 
response = get_completion_from_messages(messages)
print(response)
```

    步骤 1: 我们需要确定用户是否正在询问有关特定产品或产品的问题。产品类别不计入范围。
    
    步骤 2: 在可用产品列表中，没有提到任何电视机产品。
    
    回复客户: 很抱歉，我们目前没有可用的电视机产品。我们的产品范围主要包括计算机和笔记本电脑。如果您对其他产品有任何需求或疑问，请随时告诉我们。

## 2. Inner monologue

In some applications, showing the full reasoning process of a language model may leak key information or the answer, and that is not wanted. For example, in a teaching application we want students to reach the conclusion through their own thought, not to be told the answer directly.

For this problem, the **inner monologue** skill can hide the reasoning chain of a language model to some degree. The method: in the prompt, tell the model to store the hidden middle reasoning in a structured format, for example as a variable. Then, in the returned result, show only the output that has value to the user, not the full reasoning process. This prompt strategy shows the user only the key information and avoids revealing the answer. At the same time the reasoning ability of the model is kept. Used well, inner monologue protects sensitive information and still uses the reasoning strength of the model.

In short, hiding middle reasoning in the right amount is an important prompt engineering skill. A developer must set a different information presentation strategy for different users, to get the most value from a language model.

```python
try:
    if delimiter in response:
        final_response = response.split(delimiter)[-1].strip()
    else:
        final_response = response.split(":")[-1].strip()
except Exception as e:
    final_response = "对不起，我现在有点问题，请尝试问另外一个问题"
    
print(final_response)
```

    很抱歉，我们目前没有可用的电视机产品。我们的产品范围主要包括计算机和笔记本电脑。如果您对其他产品有任何需求或疑问，请随时告诉我们。

<br>
On a complex task, we often need the model to interact over many rounds and reason step by step to finish the whole flow. If we want to finish the whole task in one prompt, the demand on the model is too high and the success rate is low.

So the next chapter presents a more reliable strategy: split a complex task into several subtasks and guide the model step by step through prompt chaining. In detail, we can break the task into stages, and design one simple, clear prompt for each stage. We show prompt chaining in action and how to split a prompt well to guide the model through a multi-step task. This is one of the most important prompt engineering skills.

## 3. English version

**1.1 Chain of thought prompt**

```python
delimiter = "####"
system_message = f"""
Follow these steps to answer the customer queries.
The customer query will be delimited with four hashtags,\
i.e. {delimiter}. 

Step 1:{delimiter} First decide whether the user is \
asking a question about a specific product or products. \
Product cateogry doesn't count. 

Step 2:{delimiter} If the user is asking about \
specific products, identify whether \
the products are in the following list.
All available products: 
1. Product: TechPro Ultrabook
   Category: Computers and Laptops
   Brand: TechPro
   Model Number: TP-UB100
   Warranty: 1 year
   Rating: 4.5
   Features: 13.3-inch display, 8GB RAM, 256GB SSD, Intel Core i5 processor
   Description: A sleek and lightweight ultrabook for everyday use.
   Price: $799.99

2. Product: BlueWave Gaming Laptop
   Category: Computers and Laptops
   Brand: BlueWave
   Model Number: BW-GL200
   Warranty: 2 years
   Rating: 4.7
   Features: 15.6-inch display, 16GB RAM, 512GB SSD, NVIDIA GeForce RTX 3060
   Description: A high-performance gaming laptop for an immersive experience.
   Price: $1199.99

3. Product: PowerLite Convertible
   Category: Computers and Laptops
   Brand: PowerLite
   Model Number: PL-CV300
   Warranty: 1 year
   Rating: 4.3
   Features: 14-inch touchscreen, 8GB RAM, 256GB SSD, 360-degree hinge
   Description: A versatile convertible laptop with a responsive touchscreen.
   Price: $699.99

4. Product: TechPro Desktop
   Category: Computers and Laptops
   Brand: TechPro
   Model Number: TP-DT500
   Warranty: 1 year
   Rating: 4.4
   Features: Intel Core i7 processor, 16GB RAM, 1TB HDD, NVIDIA GeForce GTX 1660
   Description: A powerful desktop computer for work and play.
   Price: $999.99

5. Product: BlueWave Chromebook
   Category: Computers and Laptops
   Brand: BlueWave
   Model Number: BW-CB100
   Warranty: 1 year
   Rating: 4.1
   Features: 11.6-inch display, 4GB RAM, 32GB eMMC, Chrome OS
   Description: A compact and affordable Chromebook for everyday tasks.
   Price: $249.99

Step 3:{delimiter} If the message contains products \
in the list above, list any assumptions that the \
user is making in their \
message e.g. that Laptop X is bigger than \
Laptop Y, or that Laptop Z has a 2 year warranty.

Step 4:{delimiter}: If the user made any assumptions, \
figure out whether the assumption is true based on your \
product information. 

Step 5:{delimiter}: First, politely correct the \
customer's incorrect assumptions if applicable. \
Only mention or reference products in the list of \
5 available products, as these are the only 5 \
products that the store sells. \
Answer the customer in a friendly tone.

Use the following format:
Step 1:{delimiter} <step 1 reasoning>
Step 2:{delimiter} <step 2 reasoning>
Step 3:{delimiter} <step 3 reasoning>
Step 4:{delimiter} <step 4 reasoning>
Response to user:{delimiter} <response to customer>

Make sure to include {delimiter} to separate every step.
"""

```

```python
user_message = f"""
by how much is the BlueWave Chromebook more expensive \
than the TechPro Desktop"""

messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 

response = get_completion_from_messages(messages)
print(response)
```

    Step 1:#### The user is asking about the price difference between the BlueWave Chromebook and the TechPro Desktop.
    
    Step 2:#### Both the BlueWave Chromebook and the TechPro Desktop are available products.
    
    Step 3:#### The user assumes that the BlueWave Chromebook is more expensive than the TechPro Desktop.
    
    Step 4:#### Based on the product information, the price of the BlueWave Chromebook is $249.99, and the price of the TechPro Desktop is $999.99. Therefore, the TechPro Desktop is actually more expensive than the BlueWave Chromebook.
    
    Response to user:#### The BlueWave Chromebook is actually less expensive than the TechPro Desktop. The BlueWave Chromebook is priced at $249.99, while the TechPro Desktop is priced at $999.99.

```python
user_message = f"""
do you sell tvs"""
messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message}{delimiter}"},  
] 
response = get_completion_from_messages(messages)
print(response)
```

    Step 1:#### The user is asking if the store sells TVs, which is a question about a specific product category.
    
    Step 2:#### TVs are not included in the list of available products. The store only sells computers and laptops.
    
    Response to user:#### I'm sorry, but we currently do not sell TVs. Our store specializes in computers and laptops. If you have any questions or need assistance with our available products, feel free to ask.

**2.1 Inner monologue**

```python
try:
    final_response = response.split(delimiter)[-1].strip()
except Exception as e:
    final_response = "Sorry, I'm having trouble right now, please try asking another question."
    
print(final_response)
```

    I'm sorry, but we currently don't sell TVs. Our store specializes in computers and laptops. If you have any questions or need assistance with our available products, feel free to ask.
