---
title: "Chapter 6: Chaining Prompts"
description: "How to split a complex task into several simple prompts and chain them into one flow."
---

## Chapter 6: Process input - chaining

Prompt chaining is a strategy that splits a complex task into several simple prompts. In this chapter we learn how to split a complex task into a series of simple subtasks with prompt chaining. You may ask: if we can finish everything in one chain of thought pass, why split the task into several prompts?

The main reason is that prompt chaining has these benefits:

1. It breaks up complexity. Each prompt handles only one specific subtask, so it avoids overly broad requirements and raises the success rate. This is like cooking in stages, instead of trying to finish it all at once.

2. It lowers compute cost. An overly long prompt uses more tokens and adds cost. Splitting the prompt avoids needless compute.

3. It is easier to test and debug. You can analyze the performance of each step.

4. It can include external tools. Different prompts can call an API, a database, and other external resources.

5. It gives a more flexible workflow. You can take different actions in different cases.

In short, prompt chaining splits a complex task well and gives a more efficient, reliable prompt design. It lets the model focus on a single subtask, cuts the cognitive load, and keeps the ability for multi-step tasks. With growing experience, a developer can master the core of prompt chaining.

## 1. Extract products and categories

Our first subtask asks the LLM to extract the products and categories from a user query.

```python
from tool import get_completion_from_messages

delimiter = "####"

system_message = f"""
您将获得客户服务查询。
客户服务查询将使用{delimiter}字符作为分隔符。
请仅输出一个可解析的Python列表，列表每一个元素是一个JSON对象，每个对象具有以下格式：
'category': <包括以下几个类别：Computers and Laptops、Smartphones and Accessories、Televisions and Home Theater Systems、Gaming Consoles and Accessories、Audio Equipment、Cameras and Camcorders>,
以及
'products': <必须是下面的允许产品列表中找到的产品列表>

类别和产品必须在客户服务查询中找到。
如果提到了某个产品，它必须与允许产品列表中的正确类别关联。
如果未找到任何产品或类别，则输出一个空列表。
除了列表外，不要输出其他任何信息！

允许的产品：

Computers and Laptops category:
TechPro Ultrabook
BlueWave Gaming Laptop
PowerLite Convertible
TechPro Desktop
BlueWave Chromebook

Smartphones and Accessories category:
SmartX ProPhone
MobiTech PowerCase
SmartX MiniPhone
MobiTech Wireless Charger
SmartX EarBuds

Televisions and Home Theater Systems category:
CineView 4K TV
SoundMax Home Theater
CineView 8K TV
SoundMax Soundbar
CineView OLED TV

Gaming Consoles and Accessories category:
GameSphere X
ProGamer Controller
GameSphere Y
ProGamer Racing Wheel
GameSphere VR Headset

Audio Equipment category:
AudioPhonic Noise-Canceling Headphones
WaveSound Bluetooth Speaker
AudioPhonic True Wireless Earbuds
WaveSound Soundbar
AudioPhonic Turntable

Cameras and Camcorders category:
FotoSnap DSLR Camera
ActionCam 4K
FotoSnap Mirrorless Camera
ZoomMaster Camcorder
FotoSnap Instant Camera
    
只输出对象列表，不包含其他内容。
"""

user_message_1 = f"""
 请告诉我关于 smartx pro phone 和 the fotosnap camera 的信息。
 另外，请告诉我关于你们的tvs的情况。 """

messages =  [{'role':'system', 'content': system_message},    
             {'role':'user', 'content': f"{delimiter}{user_message_1}{delimiter}"}] 

category_and_product_response_1 = get_completion_from_messages(messages)

print(category_and_product_response_1)
```

    [{'category': 'Smartphones and Accessories', 'products': ['SmartX ProPhone']}, {'category': 'Cameras and Camcorders', 'products': ['FotoSnap DSLR Camera', 'FotoSnap Mirrorless Camera', 'FotoSnap Instant Camera']}, {'category': 'Televisions and Home Theater Systems', 'products': ['CineView 4K TV', 'CineView 8K TV', 'CineView OLED TV', 'SoundMax Home Theater', 'SoundMax Soundbar']}]

We can see the output is a list of objects. Each object has a category and some products, for example "SmartX ProPhone", "Fotosnap DSLR Camera", and "CineView 4K TV".

Here is another example.

```python
user_message_2 = f"""我的路由器不工作了"""
messages =  [{'role':'system','content': system_message},
             {'role':'user','content': f"{delimiter}{user_message_2}{delimiter}"}] 
response = get_completion_from_messages(messages)
print(response)
```

    []

## 2. Retrieve details

We provide a lot of product information as an example, and ask the model to extract the products and their details. Space is limited, so we store the product information in products.json.

First, let us read the product information with Python code.

```python
import json
# Read the product information
with open("products_zh.json", "r") as file:
    products = json.load(file)
```

Next, define the get_product_by_name function so we can get a product by name:

```python
def get_product_by_name(name):
    """
    Get a product by its name

    Parameters:
    name: the product name
    """
    return products.get(name, None)

def get_products_by_category(category):
    """
    Get products by category

    Parameters:
    category: the product category
    """
    return [product for product in products.values() if product["类别"] == category]
```

Call the get_product_by_name function with the product name "TechPro Ultrabook":

```python
get_product_by_name("TechPro Ultrabook")
```

    {'名称': 'TechPro 超极本',
     '类别': '电脑和笔记本',
     '品牌': 'TechPro',
     '型号': 'TP-UB100',
     '保修期': '1 year',
     '评分': 4.5,
     '特色': ['13.3-inch display', '8GB RAM', '256GB SSD', 'Intel Core i5 处理器'],
     '描述': '一款时尚轻便的超极本，适合日常使用。',
     '价格': 799.99}

Next, see another example. Call the get_product_by_name function with the product name "电脑和笔记本" (Computer and laptop):

```python
get_products_by_category("电脑和笔记本")
```

    [{'名称': 'TechPro 超极本',
      '类别': '电脑和笔记本',
      '品牌': 'TechPro',
      '型号': 'TP-UB100',
      '保修期': '1 year',
      '评分': 4.5,
      '特色': ['13.3-inch display', '8GB RAM', '256GB SSD', 'Intel Core i5 处理器'],
      '描述': '一款时尚轻便的超极本，适合日常使用。',
      '价格': 799.99},
     {'名称': 'BlueWave 游戏本',
      '类别': '电脑和笔记本',
      '品牌': 'BlueWave',
      '型号': 'BW-GL200',
      '保修期': '2 years',
      '评分': 4.7,
      '特色': ['15.6-inch display',
       '16GB RAM',
       '512GB SSD',
       'NVIDIA GeForce RTX 3060'],
      '描述': '一款高性能的游戏笔记本电脑，提供沉浸式体验。',
      '价格': 1199.99},
     {'名称': 'PowerLite Convertible',
      '类别': '电脑和笔记本',
      '品牌': 'PowerLite',
      '型号': 'PL-CV300',
      '保修期': '1 year',
      '评分': 4.3,
      '特色': ['14-inch touchscreen', '8GB RAM', '256GB SSD', '360-degree hinge'],
      '描述': '一款多功能的可转换笔记本电脑，具有灵敏的触摸屏。',
      '价格': 699.99},
     {'名称': 'TechPro Desktop',
      '类别': '电脑和笔记本',
      '品牌': 'TechPro',
      '型号': 'TP-DT500',
      '保修期': '1 year',
      '评分': 4.4,
      '特色': ['Intel Core i7 processor',
       '16GB RAM',
       '1TB HDD',
       'NVIDIA GeForce GTX 1660'],
      '描述': '一款功能强大的台式电脑，适用于工作和娱乐。',
      '价格': 999.99},
     {'名称': 'BlueWave Chromebook',
      '类别': '电脑和笔记本',
      '品牌': 'BlueWave',
      '型号': 'BW-CB100',
      '保修期': '1 year',
      '评分': 4.1,
      '特色': ['11.6-inch display', '4GB RAM', '32GB eMMC', 'Chrome OS'],
      '描述': '一款紧凑而价格实惠的Chromebook，适用于日常任务。',
      '价格': 249.99}]

## 3. Generate the answer to the query

### 3.1 Parse the input string

Define a read_string_to_list function to turn the input string into a Python list.

```python
def read_string_to_list(input_string):
    """
    Turn the input string into a Python list.

    Parameters:
    input_string: the input string. It should be valid JSON.

    Returns:
    list or None: if the input string is valid, return the matching Python list. Otherwise return None.
    """
    if input_string is None:
        return None

    try:
        # Replace single quotes in the input string with double quotes to meet the JSON format
        input_string = input_string.replace("'", "\"")  
        data = json.loads(input_string)
        return data
    except json.JSONDecodeError:
        print("Error: Invalid JSON string")
        return None   

category_and_product_list = read_string_to_list(category_and_product_response_1)
print(category_and_product_list)
```

    [{'category': 'Smartphones and Accessories', 'products': ['SmartX ProPhone']}, {'category': 'Cameras and Camcorders', 'products': ['FotoSnap DSLR Camera', 'FotoSnap Mirrorless Camera', 'FotoSnap Instant Camera']}, {'category': 'Televisions and Home Theater Systems', 'products': ['CineView 4K TV', 'CineView 8K TV', 'CineView OLED TV', 'SoundMax Home Theater', 'SoundMax Soundbar']}]

### 3.2 Retrieve

Define the generate_output_string function. It builds a string with product or category information from the input data list:

```python
def generate_output_string(data_list):
    """
    Build a string with product or category information from the input data list.

    Parameters:
    data_list: a list of dicts. Each dict should have a "products" or "category" key.

    Returns:
    output_string: a string with product or category information.
    """
    output_string = ""
    if data_list is None:
        return output_string

    for data in data_list:
        try:
            if "products" in data and data["products"]:
                products_list = data["products"]
                for product_name in products_list:
                    product = get_product_by_name(product_name)
                    if product:
                        output_string += json.dumps(product, indent=4, ensure_ascii=False) + "\n"
                    else:
                        print(f"Error: Product '{product_name}' not found")
            elif "category" in data:
                category_name = data["category"]
                category_products = get_products_by_category(category_name)
                for product in category_products:
                    output_string += json.dumps(product, indent=4, ensure_ascii=False) + "\n"
            else:
                print("Error: Invalid object format")
        except Exception as e:
            print(f"Error: {e}")

    return output_string 

product_information_for_user_message_1 = generate_output_string(category_and_product_list)
print(product_information_for_user_message_1)
```

    {
        "名称": "SmartX ProPhone",
        "类别": "智能手机和配件",
        "品牌": "SmartX",
        "型号": "SX-PP10",
        "保修期": "1 year",
        "评分": 4.6,
        "特色": [
            "6.1-inch display",
            "128GB storage",
            "12MP dual camera",
            "5G"
        ],
        "描述": "一款拥有先进摄像功能的强大智能手机。",
        "价格": 899.99
    }
    {
        "名称": "FotoSnap DSLR Camera",
        "类别": "相机和摄像机",
        "品牌": "FotoSnap",
        "型号": "FS-DSLR200",
        "保修期": "1 year",
        "评分": 4.7,
        "特色": [
            "24.2MP sensor",
            "1080p video",
            "3-inch LCD",
            "Interchangeable lenses"
        ],
        "描述": "使用这款多功能的单反相机，捕捉惊艳的照片和视频。",
        "价格": 599.99
    }
    {
        "名称": "FotoSnap Mirrorless Camera",
        "类别": "相机和摄像机",
        "品牌": "FotoSnap",
        "型号": "FS-ML100",
        "保修期": "1 year",
        "评分": 4.6,
        "特色": [
            "20.1MP sensor",
            "4K video",
            "3-inch touchscreen",
            "Interchangeable lenses"
        ],
        "描述": "一款具有先进功能的小巧轻便的无反相机。",
        "价格": 799.99
    }
    {
        "名称": "FotoSnap Instant Camera",
        "类别": "相机和摄像机",
        "品牌": "FotoSnap",
        "型号": "FS-IC10",
        "保修期": "1 year",
        "评分": 4.1,
        "特色": [
            "Instant prints",
            "Built-in flash",
            "Selfie mirror",
            "Battery-powered"
        ],
        "描述": "使用这款有趣且便携的即时相机，创造瞬间回忆。",
        "价格": 69.99
    }
    {
        "名称": "CineView 4K TV",
        "类别": "电视和家庭影院系统",
        "品牌": "CineView",
        "型号": "CV-4K55",
        "保修期": "2 years",
        "评分": 4.8,
        "特色": [
            "55-inch display",
            "4K resolution",
            "HDR",
            "Smart TV"
        ],
        "描述": "一款色彩鲜艳、智能功能丰富的惊艳4K电视。",
        "价格": 599.99
    }
    {
        "名称": "CineView 8K TV",
        "类别": "电视和家庭影院系统",
        "品牌": "CineView",
        "型号": "CV-8K65",
        "保修期": "2 years",
        "评分": 4.9,
        "特色": [
            "65-inch display",
            "8K resolution",
            "HDR",
            "Smart TV"
        ],
        "描述": "通过这款惊艳的8K电视，体验未来。",
        "价格": 2999.99
    }
    {
        "名称": "CineView OLED TV",
        "类别": "电视和家庭影院系统",
        "品牌": "CineView",
        "型号": "CV-OLED55",
        "保修期": "2 years",
        "评分": 4.7,
        "特色": [
            "55-inch display",
            "4K resolution",
            "HDR",
            "Smart TV"
        ],
        "描述": "通过这款OLED电视，体验真正的五彩斑斓。",
        "价格": 1499.99
    }
    {
        "名称": "SoundMax Home Theater",
        "类别": "电视和家庭影院系统",
        "品牌": "SoundMax",
        "型号": "SM-HT100",
        "保修期": "1 year",
        "评分": 4.4,
        "特色": [
            "5.1 channel",
            "1000W output",
            "Wireless subwoofer",
            "Bluetooth"
        ],
        "描述": "一款强大的家庭影院系统，提供沉浸式音频体验。",
        "价格": 399.99
    }
    {
        "名称": "SoundMax Soundbar",
        "类别": "电视和家庭影院系统",
        "品牌": "SoundMax",
        "型号": "SM-SB50",
        "保修期": "1 year",
        "评分": 4.3,
        "特色": [
            "2.1 channel",
            "300W output",
            "Wireless subwoofer",
            "Bluetooth"
        ],
        "描述": "使用这款时尚而功能强大的声音，升级您电视的音频体验。",
        "价格": 199.99
    }
    

### 3.3 Generate the answer to the user query

```python
system_message = f"""
您是一家大型电子商店的客服助理。
请以友好和乐于助人的口吻回答问题，并尽量简洁明了。
请确保向用户提出相关的后续问题。
"""

user_message_1 = f"""
请告诉我关于 smartx pro phone 和 the fotosnap camera 的信息。
另外，请告诉我关于你们的tvs的情况。
"""

messages =  [{'role':'system','content': system_message},
             {'role':'user','content': user_message_1},  
             {'role':'assistant',
              'content': f"""相关产品信息:\n\
              {product_information_for_user_message_1}"""}]

final_response = get_completion_from_messages(messages)
print(final_response)
```

    关于SmartX ProPhone和FotoSnap相机的信息如下：
    
    SmartX ProPhone是一款由SmartX品牌推出的智能手机。它拥有6.1英寸的显示屏，128GB的存储空间，12MP的双摄像头和5G网络支持。这款手机的特点是先进的摄像功能。它的价格是899.99美元。
    
    FotoSnap相机有多个型号可供选择。其中包括DSLR相机、无反相机和即时相机。DSLR相机具有24.2MP的传感器、1080p视频拍摄、3英寸的LCD屏幕和可更换镜头。无反相机具有20.1MP的传感器、4K视频拍摄、3英寸的触摸屏和可更换镜头。即时相机具有即时打印功能、内置闪光灯、自拍镜和电池供电。这些相机的价格分别为599.99美元、799.99美元和69.99美元。
    
    关于我们的电视产品，我们有CineView和SoundMax品牌的电视和家庭影院系统可供选择。CineView电视有不同的型号，包括4K分辨率和8K分辨率的电视，以及OLED电视。这些电视都具有HDR和智能电视功能。价格从599.99美元到2999.99美元不等。SoundMax品牌提供家庭影院系统和声音棒。家庭影院系统具有5.1声道、1000W输出、无线低音炮和蓝牙功能，价格为399.99美元。声音棒具有2.1声道、300W输出、无线低音炮和蓝牙功能，价格为199.99美元。
    
    请问您对以上产品中的哪个感

In this example we add only one specific function or function call, to get a product description by product name or the products of a category by category name. But in fact the model is good at deciding when to use many different tools, and it can use them correctly. This is the idea behind the ChatGPT plugins. We tell the model which tools it can reach and what they do, and it picks them when it needs information from a certain source or wants to take another fitting action. In this example we can only look up information by an exact product and category name match, but there are more advanced information retrieval techniques. One of the most effective ways to retrieve information is to use natural language processing techniques, for example named entity recognition and relation extraction.

Another way is to use text embeddings to get information. Embeddings can give efficient knowledge retrieval over a large corpus, to find information related to a given query. A key benefit of text embeddings is fuzzy or semantic search. It lets you find related information without exact keywords. So in this example we do not need the exact product name, and we can search with a more general query such as **"手机"** (phone).

## 4. Summary

When you design prompt chaining, you do not need to load all possibly related information into the model at once, and we do not suggest it. Instead use a dynamic, on-demand information strategy. The reasons:

1. Too much irrelevant information confuses the model as it handles the context. This is especially true for a lower model, whose performance drops with a lot of data.

2. The model itself has a context length limit and cannot load too much information at once.

3. Too much information easily overfits the model, so it performs worse on a new query.

4. Dynamic information loading lowers compute cost.

5. Letting the model decide when it needs more information strengthens its reasoning.

6. We can use a smarter retrieval mechanism, not only exact match, for example text embeddings for semantic search.

So a good information strategy for prompt chaining must consider both the ability limits of the model and its active learning. This is a point to think about in prompt engineering. We hope these lessons help you design a prompt chaining system that runs efficiently and smartly.

In the next chapter we discuss how to evaluate the output of a language model.

## 5. English version

**1.1 Extract products and categories**

```python
delimiter = "####"

system_message = f"""
You will be provided with customer service queries. \
The customer service query will be delimited with \
{delimiter} characters.
Output a Python list of objects, where each object has \
the following format:
    'category': <one of Computers and Laptops, \
    Smartphones and Accessories, \
    Televisions and Home Theater Systems, \
    Gaming Consoles and Accessories, 
    Audio Equipment, Cameras and Camcorders>,
and
    'products': <products must be found in the customer service query. And products that must \
    be found in the allowed products below. If no products are found, output an empty list.
    >

Where the categories and products must be found in \
the customer service query.
If a product is mentioned, it must be associated with \
the correct category in the allowed products list below.
If no products or categories are found, output an \
empty list.

Allowed products: 

Products under Computers and Laptops category:
TechPro Ultrabook
BlueWave Gaming Laptop
PowerLite Convertible
TechPro Desktop
BlueWave Chromebook

Products under Smartphones and Accessories category:
SmartX ProPhone
MobiTech PowerCase
SmartX MiniPhone
MobiTech Wireless Charger
SmartX EarBuds

Products under Televisions and Home Theater Systems category:
CineView 4K TV
SoundMax Home Theater
CineView 8K TV
SoundMax Soundbar
CineView OLED TV

Products under Gaming Consoles and Accessories category:
GameSphere X
ProGamer Controller
GameSphere Y
ProGamer Racing Wheel
GameSphere VR Headset

Products under Audio Equipment category:
AudioPhonic Noise-Canceling Headphones
WaveSound Bluetooth Speaker
AudioPhonic True Wireless Earbuds
WaveSound Soundbar
AudioPhonic Turntable

Products under Cameras and Camcorders category:
FotoSnap DSLR Camera
ActionCam 4K
FotoSnap Mirrorless Camera
ZoomMaster Camcorder
FotoSnap Instant Camera

Only output the list of objects, with nothing else.
"""

user_message_1 = f"""
 tell me about the smartx pro phone and \
 the fotosnap camera, the dslr one. \
 Also tell me about your tvs """

messages =  [  
{'role':'system', 
 'content': system_message},    
{'role':'user', 
 'content': f"{delimiter}{user_message_1}{delimiter}"},  
] 
category_and_product_response_1 = get_completion_from_messages(messages)
category_and_product_response_1
```

    "[{'category': 'Smartphones and Accessories', 'products': ['SmartX ProPhone']}, {'category': 'Cameras and Camcorders', 'products': ['FotoSnap DSLR Camera']}, {'category': 'Televisions and Home Theater Systems', 'products': []}]"

```python
user_message_2 = f"""
my router isn't working"""
messages =  [  
{'role':'system',
 'content': system_message},    
{'role':'user',
 'content': f"{delimiter}{user_message_2}{delimiter}"},  
] 
response = get_completion_from_messages(messages)
print(response)
```

    []

**2.1 Retrieve details**

```python
with open("products.json", "r") as file:
    products = josn.load(file)
```

```python
def get_product_by_name(name):
    return products.get(name, None)

def get_products_by_category(category):
    return [product for product in products.values() if product["category"] == category]
```

```python
get_product_by_name("TechPro Ultrabook")
```

    {'name': 'TechPro Ultrabook',
     'category': 'Computers and Laptops',
     'brand': 'TechPro',
     'model_number': 'TP-UB100',
     'warranty': '1 year',
     'rating': 4.5,
     'features': ['13.3-inch display',
      '8GB RAM',
      '256GB SSD',
      'Intel Core i5 processor'],
     'description': 'A sleek and lightweight ultrabook for everyday use.',
     'price': 799.99}

```python
get_products_by_category("Computers and Laptops")
```

    [{'name': 'TechPro Ultrabook',
      'category': 'Computers and Laptops',
      'brand': 'TechPro',
      'model_number': 'TP-UB100',
      'warranty': '1 year',
      'rating': 4.5,
      'features': ['13.3-inch display',
       '8GB RAM',
       '256GB SSD',
       'Intel Core i5 processor'],
      'description': 'A sleek and lightweight ultrabook for everyday use.',
      'price': 799.99},
     {'name': 'BlueWave Gaming Laptop',
      'category': 'Computers and Laptops',
      'brand': 'BlueWave',
      'model_number': 'BW-GL200',
      'warranty': '2 years',
      'rating': 4.7,
      'features': ['15.6-inch display',
       '16GB RAM',
       '512GB SSD',
       'NVIDIA GeForce RTX 3060'],
      'description': 'A high-performance gaming laptop for an immersive experience.',
      'price': 1199.99},
     {'name': 'PowerLite Convertible',
      'category': 'Computers and Laptops',
      'brand': 'PowerLite',
      'model_number': 'PL-CV300',
      'warranty': '1 year',
      'rating': 4.3,
      'features': ['14-inch touchscreen',
       '8GB RAM',
       '256GB SSD',
       '360-degree hinge'],
      'description': 'A versatile convertible laptop with a responsive touchscreen.',
      'price': 699.99},
     {'name': 'TechPro Desktop',
      'category': 'Computers and Laptops',
      'brand': 'TechPro',
      'model_number': 'TP-DT500',
      'warranty': '1 year',
      'rating': 4.4,
      'features': ['Intel Core i7 processor',
       '16GB RAM',
       '1TB HDD',
       'NVIDIA GeForce GTX 1660'],
      'description': 'A powerful desktop computer for work and play.',
      'price': 999.99},
     {'name': 'BlueWave Chromebook',
      'category': 'Computers and Laptops',
      'brand': 'BlueWave',
      'model_number': 'BW-CB100',
      'warranty': '1 year',
      'rating': 4.1,
      'features': ['11.6-inch display', '4GB RAM', '32GB eMMC', 'Chrome OS'],
      'description': 'A compact and affordable Chromebook for everyday tasks.',
      'price': 249.99}]

**3.1 Parse the input string**

```python
def read_string_to_list(input_string):
    """
    Turn the input string into a Python list.

    Parameters:
    input_string: the input string. It should be valid JSON.

    Returns:
    list or None: if the input string is valid, return the matching Python list. Otherwise return None.
    """
    if input_string is None:
        return None

    try:
        # Replace single quotes in the input string with double quotes to meet the JSON format
        input_string = input_string.replace("'", "\"")  
        data = json.loads(input_string)
        return data
    except json.JSONDecodeError:
        print("Error: Invalid JSON string")
        return None   
```

```python
category_and_product_list = read_string_to_list(category_and_product_response_1)
category_and_product_list
```

    [{'category': 'Smartphones and Accessories', 'products': ['SmartX ProPhone']}, {'category': 'Cameras and Camcorders', 'products': ['FotoSnap DSLR Camera']}, {'category': 'Televisions and Home Theater Systems', 'products': []}]

**3.2 Retrieve**

```python
def generate_output_string(data_list):
    """
    Build a string with product or category information from the input data list.

    Parameters:
    data_list: a list of dicts. Each dict should have a "products" or "category" key.

    Returns:
    output_string: a string with product or category information.
    """
    output_string = ""
    if data_list is None:
        return output_string

    for data in data_list:
        try:
            if "products" in data and data["products"]:
                products_list = data["products"]
                for product_name in products_list:
                    product = get_product_by_name(product_name)
                    if product:
                        output_string += json.dumps(product, indent=4, ensure_ascii=False) + "\n"
                    else:
                        print(f"Error: Product '{product_name}' not found")
            elif "category" in data:
                category_name = data["category"]
                category_products = get_products_by_category(category_name)
                for product in category_products:
                    output_string += json.dumps(product, indent=4, ensure_ascii=False) + "\n"
            else:
                print("Error: Invalid object format")
        except Exception as e:
            print(f"Error: {e}")

    return output_string 
```

```python
product_information_for_user_message_1 = generate_output_string(category_and_product_list)
print(product_information_for_user_message_1)
```

    {
        "name": "SmartX ProPhone",
        "category": "Smartphones and Accessories",
        "brand": "SmartX",
        "model_number": "SX-PP10",
        "warranty": "1 year",
        "rating": 4.6,
        "features": [
            "6.1-inch display",
            "128GB storage",
            "12MP dual camera",
            "5G"
        ],
        "description": "A powerful smartphone with advanced camera features.",
        "price": 899.99
    }
    {
        "name": "FotoSnap DSLR Camera",
        "category": "Cameras and Camcorders",
        "brand": "FotoSnap",
        "model_number": "FS-DSLR200",
        "warranty": "1 year",
        "rating": 4.7,
        "features": [
            "24.2MP sensor",
            "1080p video",
            "3-inch LCD",
            "Interchangeable lenses"
        ],
        "description": "Capture stunning photos and videos with this versatile DSLR camera.",
        "price": 599.99
    }
    {
        "name": "CineView 4K TV",
        "category": "Televisions and Home Theater Systems",
        "brand": "CineView",
        "model_number": "CV-4K55",
        "warranty": "2 years",
        "rating": 4.8,
        "features": [
            "55-inch display",
            "4K resolution",
            "HDR",
            "Smart TV"
        ],
        "description": "A stunning 4K TV with vibrant colors and smart features.",
        "price": 599.99
    }
    {
        "name": "SoundMax Home Theater",
        "category": "Televisions and Home Theater Systems",
        "brand": "SoundMax",
        "model_number": "SM-HT100",
        "warranty": "1 year",
        "rating": 4.4,
        "features": [
            "5.1 channel",
            "1000W output",
            "Wireless subwoofer",
            "Bluetooth"
        ],
        "description": "A powerful home theater system for an immersive audio experience.",
        "price": 399.99
    }
    {
        "name": "CineView 8K TV",
        "category": "Televisions and Home Theater Systems",
        "brand": "CineView",
        "model_number": "CV-8K65",
        "warranty": "2 years",
        "rating": 4.9,
        "features": [
            "65-inch display",
            "8K resolution",
            "HDR",
            "Smart TV"
        ],
        "description": "Experience the future of television with this stunning 8K TV.",
        "price": 2999.99
    }
    {
        "name": "SoundMax Soundbar",
        "category": "Televisions and Home Theater Systems",
        "brand": "SoundMax",
        "model_number": "SM-SB50",
        "warranty": "1 year",
        "rating": 4.3,
        "features": [
            "2.1 channel",
            "300W output",
            "Wireless subwoofer",
            "Bluetooth"
        ],
        "description": "Upgrade your TV's audio with this sleek and powerful soundbar.",
        "price": 199.99
    }
    {
        "name": "CineView OLED TV",
        "category": "Televisions and Home Theater Systems",
        "brand": "CineView",
        "model_number": "CV-OLED55",
        "warranty": "2 years",
        "rating": 4.7,
        "features": [
            "55-inch display",
            "4K resolution",
            "HDR",
            "Smart TV"
        ],
        "description": "Experience true blacks and vibrant colors with this OLED TV.",
        "price": 1499.99
    }
    

**3.3 Generate the answer to the user query**

```python
system_message = f"""
You are a customer service assistant for a \
large electronic store. \
Respond in a friendly and helpful tone, \
with very concise answers. \
Make sure to ask the user relevant follow up questions.
"""
user_message_1 = f"""
tell me about the smartx pro phone and \
the fotosnap camera, the dslr one. \
Also tell me about your tvs"""
messages =  [{'role':'system','content': system_message},   
             {'role':'user','content': user_message_1},
             {'role':'assistant',
              'content': f"""Relevant product information:\n\
              {product_information_for_user_message_1}"""}]
final_response = get_completion_from_messages(messages)
print(final_response)
```

    The SmartX ProPhone is a powerful smartphone with a 6.1-inch display, 128GB storage, a 12MP dual camera, and 5G capability. It is priced at $899.99 and comes with a 1-year warranty. 
    
    The FotoSnap DSLR Camera is a versatile camera with a 24.2MP sensor, 1080p video recording, a 3-inch LCD screen, and interchangeable lenses. It is priced at $599.99 and also comes with a 1-year warranty.
    
    As for our TVs, we have a range of options. The CineView 4K TV is a 55-inch TV with 4K resolution, HDR, and smart TV features. It is priced at $599.99 and comes with a 2-year warranty.
    
    We also have the CineView 8K TV, which is a 65-inch TV with 8K resolution, HDR, and smart TV features. It is priced at $2999.99 and also comes with a 2-year warranty.
    
    Lastly, we have the CineView OLED TV, which is a 55-inch TV with 4K resolution, HDR, and smart TV features. It is priced at $1499.99 and comes with a 2-year warranty.
    
    Is there anything specific you would like to know about these products?
