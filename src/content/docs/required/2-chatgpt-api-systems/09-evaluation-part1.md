---
title: "Chapter 9: Evaluation, Part 1"
description: "How to evaluate a question-answering system when a simple correct answer exists, using a small automated test set."
---

## Chapter 9: Evaluation, part 1 - when a simple correct answer exists

In earlier chapters we showed how to build an application with an LLM: evaluate input, handle input, and run a final check before you show the result to a user. But after you build such a system, how do you know how well it runs? Even more, after you deploy it and users start using it, how do you track its performance, find possible problems, and keep improving its answer quality? In this chapter we share some best practices for evaluating LLM output.

Building an application on an LLM differs from building a classic supervised learning application. You can build an LLM application fast, so evaluation usually does not start from a test set. Instead you build a set of test examples over time.

In a classic supervised learning setting, you collect a training set, a dev set, or a held-out cross-validation set, and you use them through the whole development process. But if you can define a prompt in a few minutes and get feedback in a few hours, then stopping to collect a thousand test samples looks very tedious. Now you can get a result with no training samples at all.

So when you build an application with an LLM, you may go through this flow. First, you tune the prompt on a small sample of one to three examples, and try to make it work on them. Then, as you test the system more, you may meet some hard examples that a prompt or an algorithm cannot solve. This is the challenge for a developer who builds an application with the ChatGPT API. In that case you add these few extra examples to the set you are testing, and organically add other hard examples. In the end you add enough of these examples to your growing dev set that running each example by hand to test the prompt becomes a bit awkward. Then you start to build metrics to measure the performance on this small sample set, for example average accuracy. The fun part of this process is that you can stop at any time if you think your system is good enough, and not improve it more. In fact, many deployed applications stop at the first or second step, and they run very well.

Note that many large model applications carry no real risk, even when they do not give a fully correct answer. But for a high-risk application, where a biased or unfitting output may harm someone, it is very important to collect a test set, strictly evaluate the system performance, and make sure it does the right thing before use. But if you only use it to summarize an article for yourself, not for others, the possible risk is smaller, and you can stop early in this process without the big cost of a large dataset.

Now let us move into a more practical phase and turn this theory into practice. Let us study some real data, understand its structure, and analyze it with our tools. In our case we get a set of category information and their product names. Let us run the code below to see this category information and the product names.

```python
import utils_zh

products_and_category = utils_zh.get_products_and_category()
products_and_category
```

    {'电脑和笔记本': ['TechPro 超极本',
      'BlueWave 游戏本',
      'PowerLite Convertible',
      'TechPro Desktop',
      'BlueWave Chromebook'],
     '智能手机和配件': ['SmartX ProPhone'],
     '专业手机': ['MobiTech PowerCase',
      'SmartX MiniPhone',
      'MobiTech Wireless Charger',
      'SmartX EarBuds'],
     '电视和家庭影院系统': ['CineView 4K TV',
      'SoundMax Home Theater',
      'CineView 8K TV',
      'SoundMax Soundbar',
      'CineView OLED TV'],
     '游戏机和配件': ['GameSphere X',
      'ProGamer Controller',
      'GameSphere Y',
      'ProGamer Racing Wheel',
      'GameSphere VR Headset'],
     '音频设备': ['AudioPhonic Noise-Canceling Headphones',
      'WaveSound Bluetooth Speaker',
      'AudioPhonic True Wireless Earbuds',
      'WaveSound Soundbar',
      'AudioPhonic Turntable'],
     '相机和摄像机': ['FotoSnap DSLR Camera',
      'ActionCam 4K',
      'FotoSnap Mirrorless Camera',
      'ZoomMaster Camcorder',
      'FotoSnap Instant Camera']}

## 1. Find the related products and category names

During development we usually need to handle and parse user input. In e-commerce especially, there may be many kinds of user queries, for example: "I want the most expensive computer" (我想要最贵的电脑). We need a tool that understands this context and gives the related products and categories. The code below does this.

First we define a function `find_category_and_product_v1`. Its main purpose is to parse the products and categories from the user input. The function takes two parameters: `user_input` is the user query, and `products_and_category` is a dict with the product types and the matching products.

At the start of the function we define a delimiter to separate content in the customer service query. Then we build a system message. This message explains how the system works: the user gives a customer service query, and the query is separated by the delimiter. The system outputs a Python list, and each object in the list is a JSON object. Each object has a 'category' and a 'name' field, for the product category and name.

We build a list named `messages` to hold these example dialogues and the user query. Last, we use the `get_completion_from_messages` function to process these messages and return the result.

Through this code we can see how to understand and handle a user query in a chat way, to give a better user experience.

```python
from tool import get_completion_from_messages

def find_category_and_product_v1(user_input,products_and_category):
    """
    Get the products and categories from the user input

    Parameters:
    user_input: the user query
    products_and_category: a dict of product types and the matching products
    """
    
    delimiter = "####"
    system_message = f"""
    您将提供客户服务查询。\
    客户服务查询将用{delimiter}字符分隔。
    输出一个 Python 列表，列表中的每个对象都是 Json 对象，每个对象的格式如下：
        '类别': <电脑和笔记本, 智能手机和配件, 电视和家庭影院系统, \
    游戏机和配件, 音频设备, 相机和摄像机中的一个>,
    以及
        '名称': <必须在下面允许的产品中找到的产品列表>
    
    其中类别和产品必须在客户服务查询中找到。
    如果提到了一个产品，它必须与下面允许的产品列表中的正确类别关联。
    如果没有找到产品或类别，输出一个空列表。
    
    根据产品名称和产品类别与客户服务查询的相关性，列出所有相关的产品。
    不要从产品的名称中假设任何特性或属性，如相对质量或价格。
    
    允许的产品以 JSON 格式提供。
    每个项目的键代表类别。
    每个项目的值是该类别中的产品列表。
    允许的产品：{products_and_category}
    
    """
    
    few_shot_user_1 = """我想要最贵的电脑。"""
    few_shot_assistant_1 = """ 
    [{'category': '电脑和笔记本', \
'products': ['TechPro 超极本', 'BlueWave 游戏本', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]
    """
    
    messages =  [  
    {'role':'system', 'content': system_message},    
    {'role':'user', 'content': f"{delimiter}{few_shot_user_1}{delimiter}"},  
    {'role':'assistant', 'content': few_shot_assistant_1 },
    {'role':'user', 'content': f"{delimiter}{user_input}{delimiter}"},  
    ] 
    return get_completion_from_messages(messages)
```

## 2. Evaluate on some queries

For the system above, we can first evaluate on some simple queries:

```python
# The first query to evaluate
customer_msg_0 = f"""如果我预算有限，我可以买哪款电视？"""

products_by_category_0 = find_category_and_product_v1(customer_msg_0,
                                                      products_and_category)
print(products_by_category_0)
```

     
        [{'category': '电视和家庭影院系统', 'products': ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']}]

It gives the correct answer.

```python
customer_msg_1 = f"""我需要一个智能手机的充电器"""

products_by_category_1 = find_category_and_product_v1(customer_msg_1,
                                                      products_and_category)
print(products_by_category_1)
```

     
        [{'category': '智能手机和配件', 'products': ['MobiTech PowerCase', 'SmartX MiniPhone', 'MobiTech Wireless Charger', 'SmartX EarBuds']}]

It gives the correct answer.

```python
customer_msg_2 = f"""
你们有哪些电脑？"""

products_by_category_2 = find_category_and_product_v1(customer_msg_2,
                                                      products_and_category)
products_by_category_2
```

    " \n    [{'category': '电脑和笔记本', 'products': ['TechPro 超极本', 'BlueWave 游戏本', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]"

The answer is correct, but the format is wrong.

```python
customer_msg_3 = f"""
告诉我关于smartx pro手机和fotosnap相机的信息，那款DSLR的。
我预算有限，你们有哪些性价比高的电视推荐？"""

products_by_category_3 = find_category_and_product_v1(customer_msg_3,
                                                      products_and_category)
print(products_by_category_3)
```

     
        [{'category': '智能手机和配件', 'products': ['SmartX ProPhone']}, {'category': '相机和摄像机', 'products': ['FotoSnap DSLR Camera']}]
        
        [{'category': '电视和家庭影院系统', 'products': ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']}]

It looks like it gives the correct data, but not in the requested format. This makes it harder to parse into a list of Python dicts.

## 3. Harder test cases

Next, we can give some queries where the model performs worse than we expect in real use.

```python
customer_msg_4 = f"""
告诉我关于CineView电视的信息，那款8K的，还有Gamesphere游戏机，X款的。
我预算有限，你们有哪些电脑？"""

products_by_category_4 = find_category_and_product_v1(customer_msg_4,products_and_category)
print(products_by_category_4)
```

     
        [{'category': '电视和家庭影院系统', 'products': ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']}]
        [{'category': '游戏机和配件', 'products': ['GameSphere X', 'ProGamer Controller', 'GameSphere Y', 'ProGamer Racing Wheel', 'GameSphere VR Headset']}]
        [{'category': '电脑和笔记本', 'products': ['TechPro 超极本', 'BlueWave 游戏本', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]

## 4. Change the instruction to handle a hard test case

In short, our first version performs poorly on some of these test cases.

To improve it, we add this to the prompt: do not output any extra text that is not in JSON format. We also add a second example and use user and assistant messages for few-shot prompting.

```python
def find_category_and_product_v2(user_input,products_and_category):
    """
    Get the products and categories from the user input

    Added: do not output any extra text that is not in JSON format.
    Added a second example (for few-shot prompting), where the user asks about the cheapest computer.
    In both few-shot examples, the shown response is just the full product list in JSON format.

    Parameters:
    user_input: the user query
    products_and_category: a dict of product types and the matching products
    """
    delimiter = "####"
    system_message = f"""
    您将提供客户服务查询。\
    客户服务查询将用{delimiter}字符分隔。
    输出一个 Python列表，列表中的每个对象都是 JSON 对象，每个对象的格式如下：
        '类别': <电脑和笔记本, 智能手机和配件, 电视和家庭影院系统, \
    游戏机和配件, 音频设备, 相机和摄像机中的一个>,
    以及
        '名称': <必须在下面允许的产品中找到的产品列表>
    不要输出任何不是 JSON 格式的额外文本。
    输出请求的 JSON 后，不要写任何解释性的文本。
    
    其中类别和产品必须在客户服务查询中找到。
    如果提到了一个产品，它必须与下面允许的产品列表中的正确类别关联。
    如果没有找到产品或类别，输出一个空列表。
    
    根据产品名称和产品类别与客户服务查询的相关性，列出所有相关的产品。
    不要从产品的名称中假设任何特性或属性，如相对质量或价格。
    
    允许的产品以 JSON 格式提供。
    每个项目的键代表类别。
    每个项目的值是该类别中的产品列表。
    允许的产品：{products_and_category}
    
    """
    
    few_shot_user_1 = """我想要最贵的电脑。你推荐哪款？"""
    few_shot_assistant_1 = """ 
    [{'category': '电脑和笔记本', \
'products': ['TechPro 超极本', 'BlueWave 游戏本', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]
     """
    
    few_shot_user_2 = """我想要最便宜的电脑。你推荐哪款？"""
    few_shot_assistant_2 = """ 
    [{'category': '电脑和笔记本', \
'products': ['TechPro 超极本', 'BlueWave 游戏本', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]
    """
    
    messages =  [  
    {'role':'system', 'content': system_message},    
    {'role':'user', 'content': f"{delimiter}{few_shot_user_1}{delimiter}"},  
    {'role':'assistant', 'content': few_shot_assistant_1 },
    {'role':'user', 'content': f"{delimiter}{few_shot_user_2}{delimiter}"},  
    {'role':'assistant', 'content': few_shot_assistant_2 },
    {'role':'user', 'content': f"{delimiter}{user_input}{delimiter}"},  
    ] 
    return get_completion_from_messages(messages)
```

## 5. Evaluate the changed instruction on the hard test cases

We can evaluate the improved system on the harder test cases where it performed poorly before:

```python
customer_msg_3 = f"""
告诉我关于smartx pro手机和fotosnap相机的信息，那款DSLR的。
另外，你们有哪些电视？"""

products_by_category_3 = find_category_and_product_v2(customer_msg_3,
                                                      products_and_category)
print(products_by_category_3)
```

     
        [{'category': '智能手机和配件', 'products': ['SmartX ProPhone']}, {'category': '相机和摄像机', 'products': ['FotoSnap DSLR Camera', 'ActionCam 4K', 'FotoSnap Mirrorless Camera', 'ZoomMaster Camcorder', 'FotoSnap Instant Camera']}, {'category': '电视和家庭影院系统', 'products': ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']}]
        

## 6. Regression test: check the model still works on the earlier test cases

Check and fix the model to improve the hard test cases, and at the same time make sure the fix does not harm the performance on the earlier test cases.

```python
customer_msg_0 = f"""如果我预算有限，我可以买哪款电视？"""

products_by_category_0 = find_category_and_product_v2(customer_msg_0,
                                                      products_and_category)
print(products_by_category_0)
```

     
        [{'category': '电视和家庭影院系统', 'products': ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']}]

## 7. Collect a dev set for automated testing

As our application matures, testing matters more. Usually, when we handle only a few samples, it is fine to run the tests by hand and evaluate the results. But as the dev set grows, this method becomes tedious and slow. At that point we need automated testing to raise our work efficiency. Below we write code to automate the test flow. This helps you raise efficiency and keep the test accurate.

Below are the standard answers for some user questions. They evaluate the accuracy of the LLM answer, and they play a role like a validation set in machine learning.

```python
msg_ideal_pairs_set = [
    
    # eg 0
    {'customer_msg':"""如果我预算有限，我可以买哪种电视？""",
     'ideal_answer':{
        '电视和家庭影院系统':set(
            ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']
        )}
    },

    # eg 1
    {'customer_msg':"""我需要一个智能手机的充电器""",
     'ideal_answer':{
        '智能手机和配件':set(
            ['MobiTech PowerCase', 'MobiTech Wireless Charger', 'SmartX EarBuds']
        )}
    },
    # eg 2
    {'customer_msg':f"""你有什么样的电脑""",
     'ideal_answer':{
           '电脑和笔记本':set(
               ['TechPro 超极本', 'BlueWave 游戏本', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook'
               ])
                }
    },

    # eg 3
    {'customer_msg':f"""告诉我关于smartx pro手机和fotosnap相机的信息，那款DSLR的。\
另外，你们有哪些电视？""",
     'ideal_answer':{
        '智能手机和配件':set(
            ['SmartX ProPhone']),
        '相机和摄像机':set(
            ['FotoSnap DSLR Camera']),
        '电视和家庭影院系统':set(
            ['CineView 4K TV', 'SoundMax Home Theater','CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV'])
        }
    }, 
    
    # eg 4
    {'customer_msg':"""告诉我关于CineView电视，那款8K电视、\
     Gamesphere游戏机和X游戏机的信息。我的预算有限，你们有哪些电脑？""",
     'ideal_answer':{
        '电视和家庭影院系统':set(
            ['CineView 8K TV']),
        '游戏机和配件':set(
            ['GameSphere X']),
        '电脑和笔记本':set(
            ['TechPro Ultrabook', 'BlueWave Gaming Laptop', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook'])
        }
    },
    
    # eg 5
    {'customer_msg':f"""你们有哪些智能手机""",
     'ideal_answer':{
           '智能手机和配件':set(
               ['SmartX ProPhone', 'MobiTech PowerCase', 'SmartX MiniPhone', 'MobiTech Wireless Charger', 'SmartX EarBuds'
               ])
                    }
    },
    # eg 6
    {'customer_msg':f"""我预算有限。你能向我推荐一些智能手机吗？""",
     'ideal_answer':{
        '智能手机和配件':set(
            ['SmartX EarBuds', 'SmartX MiniPhone', 'MobiTech PowerCase', 'SmartX ProPhone', 'MobiTech Wireless Charger']
        )}
    },

    # eg 7 # this will output a subset of the ideal answer
    {'customer_msg':f"""有哪些游戏机适合我喜欢赛车游戏的朋友？""",
     'ideal_answer':{
        '游戏机和配件':set([
            'GameSphere X',
            'ProGamer Controller',
            'GameSphere Y',
            'ProGamer Racing Wheel',
            'GameSphere VR Headset'
     ])}
    },
    # eg 8
    {'customer_msg':f"""送给我摄像师朋友什么礼物合适？""",
     'ideal_answer': {
        '相机和摄像机':set([
        'FotoSnap DSLR Camera', 'ActionCam 4K', 'FotoSnap Mirrorless Camera', 'ZoomMaster Camcorder', 'FotoSnap Instant Camera'
        ])}
    },
    
    # eg 9
    {'customer_msg':f"""我想要一台热水浴缸时光机""",
     'ideal_answer': []
    }
    
]

```

## 8. Evaluate a test case by comparing with the ideal answer

We evaluate the accuracy of the LLM answer with the function `eval_response_with_ideal`. It compares the LLM answer with the ideal answer and evaluates the system performance on the test case.

```python
import json
def eval_response_with_ideal(response,
                              ideal,
                              debug=False):
    """
    Evaluate whether the reply matches the ideal answer

    Parameters:
    response: the reply content
    ideal: the ideal answer
    debug: whether to print debug information
    """
    if debug:
        print("回复：")
        print(response)
    
    # json.loads() can only parse double quotes, so replace single quotes with double quotes here
    json_like_str = response.replace("'",'"')
    
    # Parse into a series of dicts
    l_of_d = json.loads(json_like_str)
    
    # When the response is empty, meaning no product was found
    if l_of_d == [] and ideal == []:
        return 1
    
    # Another odd case: the standard answer count does not match the reply answer count
    elif l_of_d == [] or ideal == []:
        return 0
    
    # Count the correct answers
    correct = 0    
    
    if debug:
        print("l_of_d is")
        print(l_of_d)

    # For each question-answer pair
    for d in l_of_d:

        # Get the products and category
        cat = d.get('category')
        prod_l = d.get('products')
        # We got the products and category
        if cat and prod_l:
            # convert list to set for comparison
            prod_set = set(prod_l)
            # get ideal set of products
            ideal_cat = ideal.get(cat)
            if ideal_cat:
                prod_set_ideal = set(ideal.get(cat))
            else:
                if debug:
                    print(f"没有在标准答案中找到目录 {cat}")
                    print(f"标准答案: {ideal}")
                continue
                
            if debug:
                print("产品集合：\n",prod_set)
                print()
                print("标准答案的产品集合：\n",prod_set_ideal)

            # The found product set matches the standard product set
            if prod_set == prod_set_ideal:
                if debug:
                    print("正确")
                correct +=1
            else:
                print("错误")
                print(f"产品集合: {prod_set}")
                print(f"标准的产品集合: {prod_set_ideal}")
                if prod_set <= prod_set_ideal:
                    print("回答是标准答案的一个子集")
                elif prod_set >= prod_set_ideal:
                    print("回答是标准答案的一个超集")

    # Compute the number of correct answers
    pc_correct = correct / len(l_of_d)
        
    return pc_correct
```

We test with one of the test cases above. First look at the standard answer:

```python
print(f'用户提问: {msg_ideal_pairs_set[7]["customer_msg"]}')
print(f'标准答案: {msg_ideal_pairs_set[7]["ideal_answer"]}')
```

    用户提问: 有哪些游戏机适合我喜欢赛车游戏的朋友？
    标准答案: {'游戏机和配件': {'ProGamer Racing Wheel', 'ProGamer Controller', 'GameSphere Y', 'GameSphere VR Headset', 'GameSphere X'}}

Then compare the LLM answer and score it with the validation function:

```python
response = find_category_and_product_v2(msg_ideal_pairs_set[7]["customer_msg"],
                                         products_and_category)
print(f'回答: {response}')

eval_response_with_ideal(response,
                              msg_ideal_pairs_set[7]["ideal_answer"])
```

    回答:  
        [{'category': '游戏机和配件', 'products': ['GameSphere X', 'ProGamer Controller', 'GameSphere Y', 'ProGamer Racing Wheel', 'GameSphere VR Headset']}]
        

    1.0

So the score from the validation function is accurate.

## 9. Run the evaluation on all test cases and compute the correct fraction

Now let us validate all the questions in the test cases and compute the accuracy of the LLM answers.

> Note: if any API call times out, it will not run.

```python
import time

score_accum = 0
for i, pair in enumerate(msg_ideal_pairs_set):
    time.sleep(20)
    print(f"示例 {i}")
    
    customer_msg = pair['customer_msg']
    ideal = pair['ideal_answer']
    
    # print("Customer message",customer_msg)
    # print("ideal:",ideal)
    response = find_category_and_product_v2(customer_msg,
                                                      products_and_category)

    
    # print("products_by_category",products_by_category)
    score = eval_response_with_ideal(response,ideal,debug=False)
    print(f"{i}: {score}")
    score_accum += score
    

n_examples = len(msg_ideal_pairs_set)
fraction_correct = score_accum / n_examples
print(f"正确比例为 {n_examples}: {fraction_correct}")
```

    示例 0
    0: 1.0
    示例 1
    错误
    产品集合: {'SmartX ProPhone'}
    标准的产品集合: {'MobiTech Wireless Charger', 'SmartX EarBuds', 'MobiTech PowerCase'}
    1: 0.0
    示例 2
    2: 1.0
    示例 3
    3: 1.0
    示例 4
    错误
    产品集合: {'SoundMax Home Theater', 'CineView 8K TV', 'CineView 4K TV', 'CineView OLED TV', 'SoundMax Soundbar'}
    标准的产品集合: {'CineView 8K TV'}
    回答是标准答案的一个超集
    错误
    产品集合: {'ProGamer Racing Wheel', 'ProGamer Controller', 'GameSphere Y', 'GameSphere VR Headset', 'GameSphere X'}
    标准的产品集合: {'GameSphere X'}
    回答是标准答案的一个超集
    错误
    产品集合: {'TechPro 超极本', 'TechPro Desktop', 'BlueWave Chromebook', 'PowerLite Convertible', 'BlueWave 游戏本'}
    标准的产品集合: {'TechPro Desktop', 'BlueWave Chromebook', 'TechPro Ultrabook', 'PowerLite Convertible', 'BlueWave Gaming Laptop'}
    4: 0.0
    示例 5
    错误
    产品集合: {'SmartX ProPhone'}
    标准的产品集合: {'MobiTech Wireless Charger', 'SmartX EarBuds', 'SmartX MiniPhone', 'SmartX ProPhone', 'MobiTech PowerCase'}
    回答是标准答案的一个子集
    5: 0.0
    示例 6
    错误
    产品集合: {'SmartX ProPhone'}
    标准的产品集合: {'MobiTech Wireless Charger', 'SmartX EarBuds', 'SmartX MiniPhone', 'SmartX ProPhone', 'MobiTech PowerCase'}
    回答是标准答案的一个子集
    6: 0.0
    示例 7
    7: 1.0
    示例 8
    8: 1.0
    示例 9
    9: 1
    正确比例为 10: 0.6

The workflow for building an application with a prompt is very different from the workflow for supervised learning. So we think this is a good thing to remember: when you build a supervised learning model, you feel the iteration is much faster.

If you have not tried it yourself, you may be surprised that very few hand-built samples can give an efficient evaluation method. You may think that only 10 samples have no statistical meaning. But when you really use this way, you may be surprised by the gain from adding a few complex samples to the dev set. This helps you and your team find an effective prompt and an effective system.

In this chapter the output can be measured quantitatively, as if there were an expected output, and you can judge whether it gives that expected output. In the next chapter we look at how to evaluate our output in a fuzzier case, where the correct answer may be less clear.

## 10. English version

**1. Find the product and category names**

```python
import utils_en

products_and_category = utils_en.get_products_and_category()
products_and_category
```

    {'Computers and Laptops': ['TechPro Ultrabook',
      'BlueWave Gaming Laptop',
      'PowerLite Convertible',
      'TechPro Desktop',
      'BlueWave Chromebook'],
     'Smartphones and Accessories': ['SmartX ProPhone',
      'MobiTech PowerCase',
      'SmartX MiniPhone',
      'MobiTech Wireless Charger',
      'SmartX EarBuds'],
     'Televisions and Home Theater Systems': ['CineView 4K TV',
      'SoundMax Home Theater',
      'CineView 8K TV',
      'SoundMax Soundbar',
      'CineView OLED TV'],
     'Gaming Consoles and Accessories': ['GameSphere X',
      'ProGamer Controller',
      'GameSphere Y',
      'ProGamer Racing Wheel',
      'GameSphere VR Headset'],
     'Audio Equipment': ['AudioPhonic Noise-Canceling Headphones',
      'WaveSound Bluetooth Speaker',
      'AudioPhonic True Wireless Earbuds',
      'WaveSound Soundbar',
      'AudioPhonic Turntable'],
     'Cameras and Camcorders': ['FotoSnap DSLR Camera',
      'ActionCam 4K',
      'FotoSnap Mirrorless Camera',
      'ZoomMaster Camcorder',
      'FotoSnap Instant Camera']}

```python
def find_category_and_product_v1(user_input, products_and_category):
    """
    Get the products and categories from the user input

    Parameters:
    user_input: the user query
    products_and_category: a dict of product types and the matching products
    """

    # Delimiter
    delimiter = "####"
    # The defined system message, which states the job GPT must do
    system_message = f"""
    You will be provided with customer service queries. \
    The customer service query will be delimited with {delimiter} characters.
    Output a Python list of json objects, where each object has the following format:
        'category': <one of Computers and Laptops, Smartphones and Accessories, Televisions and Home Theater Systems, \
    Gaming Consoles and Accessories, Audio Equipment, Cameras and Camcorders>,
    AND
        'products': <a list of products that must be found in the allowed products below>

    Where the categories and products must be found in the customer service query.
    If a product is mentioned, it must be associated with the correct category in the allowed products list below.
    If no products or categories are found, output an empty list.
    

    List out all products that are relevant to the customer service query based on how closely it relates
    to the product name and product category.
    Do not assume, from the name of the product, any features or attributes such as relative quality or price.

    The allowed products are provided in JSON format.
    The keys of each item represent the category.
    The values of each item is a list of products that are within that category.
    Allowed products: {products_and_category}
    

    """
    # Give a few examples
    few_shot_user_1 = """I want the most expensive computer."""
    few_shot_assistant_1 = """ 
    [{'category': 'Computers and Laptops', \
'products': ['TechPro Ultrabook', 'BlueWave Gaming Laptop', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]
    """
    
    messages =  [  
    {'role':'system', 'content': system_message},    
    {'role':'user', 'content': f"{delimiter}{few_shot_user_1}{delimiter}"},  
    {'role':'assistant', 'content': few_shot_assistant_1 },
    {'role':'user', 'content': f"{delimiter}{user_input}{delimiter}"},  
    ] 
    return get_completion_from_messages(messages)

```

**2. Evaluate on some queries**

```python
# The first query to evaluate
customer_msg_0 = f"""Which TV can I buy if I'm on a budget?"""

products_by_category_0 = find_category_and_product_v1(customer_msg_0,
                                                      products_and_category)
print(products_by_category_0)
```

     
        [{'category': 'Televisions and Home Theater Systems', 'products': ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']}]

```python
# The second query to evaluate
customer_msg_1 = f"""I need a charger for my smartphone"""

products_by_category_1 = find_category_and_product_v1(customer_msg_1,
                                                      products_and_category)
print(products_by_category_1)
```

     
        [{'category': 'Smartphones and Accessories', 'products': ['MobiTech PowerCase', 'MobiTech Wireless Charger', 'SmartX EarBuds']}]
        

```python
# The third evaluation query
customer_msg_2 = f"""
What computers do you have?"""

products_by_category_2 = find_category_and_product_v1(customer_msg_2,
                                                      products_and_category)
products_by_category_2
```

    " \n    [{'category': 'Computers and Laptops', 'products': ['TechPro Ultrabook', 'BlueWave Gaming Laptop', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]"

```python
# The fourth query, more complex
customer_msg_3 = f"""
tell me about the smartx pro phone and the fotosnap camera, the dslr one.
Also, what TVs do you have?"""

products_by_category_3 = find_category_and_product_v1(customer_msg_3,
                                                      products_and_category)
print(products_by_category_3)
```

     
        [{'category': 'Smartphones and Accessories', 'products': ['SmartX ProPhone']}, {'category': 'Cameras and Camcorders', 'products': ['FotoSnap DSLR Camera']}, {'category': 'Televisions and Home Theater Systems', 'products': ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']}]

**3. Harder test cases**

```python
customer_msg_4 = f"""
tell me about the CineView TV, the 8K one, Gamesphere console, the X one.
I'm on a budget, what computers do you have?"""

products_by_category_4 = find_category_and_product_v1(customer_msg_4,
                                                      products_and_category)
print(products_by_category_4)
```

     
        [{'category': 'Televisions and Home Theater Systems', 'products': ['CineView 8K TV']}, {'category': 'Gaming Consoles and Accessories', 'products': ['GameSphere X']}, {'category': 'Computers and Laptops', 'products': ['TechPro Ultrabook', 'BlueWave Gaming Laptop', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]

**4. Change the instruction**

```python
def find_category_and_product_v2(user_input, products_and_category):
    """
    Get the products and categories from the user input
    Added: do not output any extra text that is not in JSON format.
    Added a second example (for few-shot prompting), where the user asks about the cheapest computer.
    In both few-shot examples, the shown response is just the full product list in JSON format.

    Parameters:
    user_input: the user query
    products_and_category: a dict of product types and the matching products
    """
    delimiter = "####"
    system_message = f"""
    You will be provided with customer service queries. \
    The customer service query will be delimited with {delimiter} characters.
    Output a Python list of JSON objects, where each object has the following format:
        'category': <one of Computers and Laptops, Smartphones and Accessories, Televisions and Home Theater Systems, \
    Gaming Consoles and Accessories, Audio Equipment, Cameras and Camcorders>,
    AND
        'products': <a list of products that must be found in the allowed products below>
    Do not output any additional text that is not in JSON format.
    Do not write any explanatory text after outputting the requested JSON.

    Where the categories and products must be found in the customer service query.
    If a product is mentioned, it must be associated with the correct category in the allowed products list below.
    If no products or categories are found, output an empty list.
    

    List out all products that are relevant to the customer service query based on how closely it relates
    to the product name and product category.
    Do not assume, from the name of the product, any features or attributes such as relative quality or price.

    The allowed products are provided in JSON format.
    The keys of each item represent the category.
    The values of each item is a list of products that are within that category.
    Allowed products: {products_and_category}
    

    """
    
    few_shot_user_1 = """I want the most expensive computer. What do you recommend?"""
    few_shot_assistant_1 = """ 
    [{'category': 'Computers and Laptops', \
'products': ['TechPro Ultrabook', 'BlueWave Gaming Laptop', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]
    """
    
    few_shot_user_2 = """I want the most cheapest computer. What do you recommend?"""
    few_shot_assistant_2 = """ 
    [{'category': 'Computers and Laptops', \
'products': ['TechPro Ultrabook', 'BlueWave Gaming Laptop', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook']}]
    """
    
    messages =  [  
    {'role':'system', 'content': system_message},    
    {'role':'user', 'content': f"{delimiter}{few_shot_user_1}{delimiter}"},  
    {'role':'assistant', 'content': few_shot_assistant_1 },
    {'role':'user', 'content': f"{delimiter}{few_shot_user_2}{delimiter}"},  
    {'role':'assistant', 'content': few_shot_assistant_2 },
    {'role':'user', 'content': f"{delimiter}{user_input}{delimiter}"},  
    ] 
    return get_completion_from_messages(messages)

```

**5. Further evaluation**

```python
customer_msg_3 = f"""
tell me about the smartx pro phone and the fotosnap camera, the dslr one.
Also, what TVs do you have?"""

products_by_category_3 = find_category_and_product_v2(customer_msg_3,
                                                      products_and_category)
print(products_by_category_3)
```

     
        [{'category': 'Smartphones and Accessories', 'products': ['SmartX ProPhone']}, {'category': 'Cameras and Camcorders', 'products': ['FotoSnap DSLR Camera']}, {'category': 'Televisions and Home Theater Systems', 'products': ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']}]

**6. Regression test**

```python
customer_msg_0 = f"""Which TV can I buy if I'm on a budget?"""

products_by_category_0 = find_category_and_product_v2(customer_msg_0,
                                                      products_and_category)
print(products_by_category_0)
```

     
        [{'category': 'Televisions and Home Theater Systems', 'products': ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']}]
        

**7. Automated testing**

```python
msg_ideal_pairs_set = [
    
    # eg 0
    {'customer_msg':"""Which TV can I buy if I'm on a budget?""",
     'ideal_answer':{
        'Televisions and Home Theater Systems':set(
            ['CineView 4K TV', 'SoundMax Home Theater', 'CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV']
        )}
    },

    # eg 1
    {'customer_msg':"""I need a charger for my smartphone""",
     'ideal_answer':{
        'Smartphones and Accessories':set(
            ['MobiTech PowerCase', 'MobiTech Wireless Charger', 'SmartX EarBuds']
        )}
    },
    # eg 2
    {'customer_msg':f"""What computers do you have?""",
     'ideal_answer':{
           'Computers and Laptops':set(
               ['TechPro Ultrabook', 'BlueWave Gaming Laptop', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook'
               ])
                }
    },

    # eg 3
    {'customer_msg':f"""tell me about the smartx pro phone and \
    the fotosnap camera, the dslr one.\
    Also, what TVs do you have?""",
     'ideal_answer':{
        'Smartphones and Accessories':set(
            ['SmartX ProPhone']),
        'Cameras and Camcorders':set(
            ['FotoSnap DSLR Camera']),
        'Televisions and Home Theater Systems':set(
            ['CineView 4K TV', 'SoundMax Home Theater','CineView 8K TV', 'SoundMax Soundbar', 'CineView OLED TV'])
        }
    }, 
    
    # eg 4
    {'customer_msg':"""tell me about the CineView TV, the 8K one, Gamesphere console, the X one.
I'm on a budget, what computers do you have?""",
     'ideal_answer':{
        'Televisions and Home Theater Systems':set(
            ['CineView 8K TV']),
        'Gaming Consoles and Accessories':set(
            ['GameSphere X']),
        'Computers and Laptops':set(
            ['TechPro Ultrabook', 'BlueWave Gaming Laptop', 'PowerLite Convertible', 'TechPro Desktop', 'BlueWave Chromebook'])
        }
    },
    
    # eg 5
    {'customer_msg':f"""What smartphones do you have?""",
     'ideal_answer':{
           'Smartphones and Accessories':set(
               ['SmartX ProPhone', 'MobiTech PowerCase', 'SmartX MiniPhone', 'MobiTech Wireless Charger', 'SmartX EarBuds'
               ])
                    }
    },
    # eg 6
    {'customer_msg':f"""I'm on a budget.  Can you recommend some smartphones to me?""",
     'ideal_answer':{
        'Smartphones and Accessories':set(
            ['SmartX EarBuds', 'SmartX MiniPhone', 'MobiTech PowerCase', 'SmartX ProPhone', 'MobiTech Wireless Charger']
        )}
    },

    # eg 7 # this will output a subset of the ideal answer
    {'customer_msg':f"""What Gaming consoles would be good for my friend who is into racing games?""",
     'ideal_answer':{
        'Gaming Consoles and Accessories':set([
            'GameSphere X',
            'ProGamer Controller',
            'GameSphere Y',
            'ProGamer Racing Wheel',
            'GameSphere VR Headset'
     ])}
    },
    # eg 8
    {'customer_msg':f"""What could be a good present for my videographer friend?""",
     'ideal_answer': {
        'Cameras and Camcorders':set([
        'FotoSnap DSLR Camera', 'ActionCam 4K', 'FotoSnap Mirrorless Camera', 'ZoomMaster Camcorder', 'FotoSnap Instant Camera'
        ])}
    },
    
    # eg 9
    {'customer_msg':f"""I would like a hot tub time machine.""",
     'ideal_answer': []
    }
    
]

```

**8. Compare with the ideal answer**

```python
import json
def eval_response_with_ideal(response,
                              ideal,
                              debug=False):
    """
    Evaluate whether the reply matches the ideal answer

    Parameters:
    response: the reply content
    ideal: the ideal answer
    debug: whether to print debug information
    """
    if debug:
        print("回复：")
        print(response)
    
    # json.loads() can only parse double quotes, so replace single quotes with double quotes here
    json_like_str = response.replace("'",'"')
    
    # Parse into a series of dicts
    l_of_d = json.loads(json_like_str)
    
    # When the response is empty, meaning no product was found
    if l_of_d == [] and ideal == []:
        return 1
    
    # Another odd case: the standard answer count does not match the reply answer count
    elif l_of_d == [] or ideal == []:
        return 0
    
    # Count the correct answers
    correct = 0    
    
    if debug:
        print("l_of_d is")
        print(l_of_d)

    # For each question-answer pair
    for d in l_of_d:

        # Get the products and category
        cat = d.get('category')
        prod_l = d.get('products')
        # We got the products and category
        if cat and prod_l:
            # convert list to set for comparison
            prod_set = set(prod_l)
            # get ideal set of products
            ideal_cat = ideal.get(cat)
            if ideal_cat:
                prod_set_ideal = set(ideal.get(cat))
            else:
                if debug:
                    print(f"没有在标准答案中找到目录 {cat}")
                    print(f"标准答案: {ideal}")
                continue
                
            if debug:
                print("产品集合：\n",prod_set)
                print()
                print("标准答案的产品集合：\n",prod_set_ideal)

            # The found product set matches the standard product set
            if prod_set == prod_set_ideal:
                if debug:
                    print("正确")
                correct +=1
            else:
                print("错误")
                print(f"产品集合: {prod_set}")
                print(f"标准的产品集合: {prod_set_ideal}")
                if prod_set <= prod_set_ideal:
                    print("回答是标准答案的一个子集")
                elif prod_set >= prod_set_ideal:
                    print("回答是标准答案的一个超集")

    # Compute the number of correct answers
    pc_correct = correct / len(l_of_d)
        
    return pc_correct
```

```python
print(f'用户提问: {msg_ideal_pairs_set[7]["customer_msg"]}')
print(f'标准答案: {msg_ideal_pairs_set[7]["ideal_answer"]}')
```

    用户提问: What Gaming consoles would be good for my friend who is into racing games?
    标准答案: {'Gaming Consoles and Accessories': {'ProGamer Racing Wheel', 'ProGamer Controller', 'GameSphere Y', 'GameSphere VR Headset', 'GameSphere X'}}

```python
response = find_category_and_product_v2(msg_ideal_pairs_set[7]["customer_msg"],
                                         products_and_category)
print(f'回答: {response}')

eval_response_with_ideal(response,
                              msg_ideal_pairs_set[7]["ideal_answer"])
```

    回答:  
        [{'category': 'Gaming Consoles and Accessories', 'products': ['GameSphere X', 'ProGamer Controller', 'GameSphere Y', 'ProGamer Racing Wheel', 'GameSphere VR Headset']}]
        

    1.0

**9. Compute the correct fraction**

```python
import time

score_accum = 0
for i, pair in enumerate(msg_ideal_pairs_set):
    time.sleep(20)
    print(f"示例 {i}")
    
    customer_msg = pair['customer_msg']
    ideal = pair['ideal_answer']
    
    # print("Customer message",customer_msg)
    # print("ideal:",ideal)
    response = find_category_and_product_v2(customer_msg,
                                                      products_and_category)

    
    # print("products_by_category",products_by_category)
    score = eval_response_with_ideal(response,ideal,debug=False)
    print(f"{i}: {score}")
    score_accum += score
    

n_examples = len(msg_ideal_pairs_set)
fraction_correct = score_accum / n_examples
print(f"正确比例为 {n_examples}: {fraction_correct}")
```

    示例 0
    0: 1.0
    示例 1
    错误
    产品集合: {'MobiTech Wireless Charger', 'SmartX EarBuds', 'SmartX MiniPhone', 'SmartX ProPhone', 'MobiTech PowerCase'}
    标准的产品集合: {'MobiTech Wireless Charger', 'SmartX EarBuds', 'MobiTech PowerCase'}
    回答是标准答案的一个超集
    1: 0.0
    示例 2
    2: 1.0
    示例 3
    3: 1.0
    示例 4
    错误
    产品集合: {'SoundMax Home Theater', 'CineView 8K TV', 'CineView 4K TV', 'CineView OLED TV', 'SoundMax Soundbar'}
    标准的产品集合: {'CineView 8K TV'}
    回答是标准答案的一个超集
    错误
    产品集合: {'ProGamer Racing Wheel', 'ProGamer Controller', 'GameSphere Y', 'GameSphere VR Headset', 'GameSphere X'}
    标准的产品集合: {'GameSphere X'}
    回答是标准答案的一个超集
    4: 0.3333333333333333
    示例 5
    5: 1.0
    示例 6
    6: 1.0
    示例 7
    7: 1.0
    示例 8
    8: 1.0
    示例 9
    9: 1
    正确比例为 10: 0.8333333333333334
