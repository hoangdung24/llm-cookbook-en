---
title: "Chapter 3: Iterative prompt development"
description: "How to improve a prompt through iteration, using a product fact sheet and a marketing description as an example."
---

# Chapter 3: Iterative prompt development

When you develop a large language model application, it is hard to get a perfect prompt on the first try. The key is to have a **good iteration process** that keeps improving the prompt. A prompt may succeed more often than a trained machine learning model, but you still need many iterations to find the form that fits your application best.

This chapter uses the example of generating marketing copy from a product fact sheet. It shows the idea of iterative prompt development. This is similar to the machine learning model development process that Andrew Ng demonstrates in the machine learning course: after you have an idea, you write code, get data, train the model, and look at the results. You analyze the errors to find the areas that fit, adjust the plan, and train again. Prompt development uses a similar loop, and it moves step by step toward the best result. To be specific, after you have the task idea, you write a first version of the prompt. Remember to be clear and to give the model enough time to think. Then you run it and check the result. If the result is not good, you analyze the reason, such as a prompt that is not clear enough or not enough thinking time. You make an improvement and run it again. After many loops, you find the prompt that fits your application.
  
![1](/images/docs/C1/Iterative-Prompt-Develelopment.png)

<div align=center>Figure 1.3 Prompt iteration process </div>

In summary, it is hard to have a "best prompt" that fits every case. The key to developing an efficient prompt is to find a good iteration process, not to be perfect from the start. Through fast trial and error, you can find the best prompt form for a specific application.


## 1. Generate a marketing product description from a product fact sheet

We are given a fact sheet for a chair. The description says it is part of the *mid-century inspired* series, made in Italy, and it lists parameters such as materials, construction, dimensions, and optional accessories. Suppose you want to use this fact sheet to help a marketing team write a marketing description for an e-commerce platform:


```python
# Example: product fact sheet
fact_sheet_chair = """
概述

    美丽的中世纪风格办公家具系列的一部分，包括文件柜、办公桌、书柜、会议桌等。
    多种外壳颜色和底座涂层可选。
    可选塑料前后靠背装饰（SWC-100）或10种面料和6种皮革的全面装饰（SWC-110）。
    底座涂层选项为：不锈钢、哑光黑色、光泽白色或铬。
    椅子可带或不带扶手。
    适用于家庭或商业场所。
    符合合同使用资格。

结构

    五个轮子的塑料涂层铝底座。
    气动椅子调节，方便升降。

尺寸

    宽度53厘米|20.87英寸
    深度51厘米|20.08英寸
    高度80厘米|31.50英寸
    座椅高度44厘米|17.32英寸
    座椅深度41厘米|16.14英寸

选项

    软地板或硬地板滚轮选项。
    两种座椅泡沫密度可选：中等（1.8磅/立方英尺）或高（2.8磅/立方英尺）。
    无扶手或8个位置PU扶手。

材料
外壳底座滑动件

    改性尼龙PA6/PA66涂层的铸铝。
    外壳厚度：10毫米。
    座椅
    HD36泡沫

原产国

    意大利
"""
```

### 1.1 Initial prompt


```python
from tool import get_completion

# Prompt: create a marketing description based on the fact sheet
prompt = f"""
您的任务是帮助营销团队基于技术说明书创建一个产品的营销描述。

根据```标记的技术说明书中提供的信息，编写一个产品描述。

技术说明: ```{fact_sheet_chair}```
"""
response = get_completion(prompt)
print(response)

```

    产品描述：
    
    我们自豪地推出美丽的中世纪风格办公家具系列，其中包括文件柜、办公桌、书柜、会议桌等。我们的产品采用多种外壳颜色和底座涂层，以满足您的个性化需求。您可以选择塑料前后靠背装饰（SWC-100）或10种面料和6种皮革的全面装饰（SWC-110），以使您的办公室更加舒适和时尚。
    
    我们的底座涂层选项包括不锈钢、哑光黑色、光泽白色或铬，以满足您的不同需求。椅子可带或不带扶手，适用于家庭或商业场所。我们的产品符合合同使用资格，为您提供更加可靠的保障。
    
    我们的产品采用五个轮子的塑料涂层铝底座，气动椅子调节，方便升降。尺寸为宽度53厘米|20.87英寸，深度51厘米|20.08英寸，高度80厘米|31.50英寸，座椅高度44厘米|17.32英寸，座椅深度41厘米|16.14英寸，为您提供舒适的使用体验。
    
    我们的产品还提供软地板或硬地板滚轮选项，两种座椅泡沫密度可选：中等（1.8磅/立方英尺）或高（2.8磅/立方英尺），以及无扶手或8个位置PU扶手，以满足您的不同需求。
    
    我们的产品采用改性尼龙PA6/PA66涂层的铸铝外壳底座滑动件，外壳厚度为10毫米，座椅采用HD36泡沫，为您提供更加舒适的使用体验。我们的产品原产国为意大利，为您提供更加优质的品质保证。


### 1.2 Prompt improvement 1: fix the text that is too long

It seems to complete the request well. It writes a product description from the technical fact sheet, and it introduces a fine mid-century style office chair. But when I look at this generated content, I feel it is **too long**.

After we see the first version of the marketing copy that the language model generates from the product fact sheet, we notice the text is too long. It is not a good fit as a short e-commerce slogan. So at this point we must improve the prompt. To be specific, the first version meets the request to convert a technical fact sheet into marketing copy, and it describes the details of the mid-century style office chair. But the text is too long, so it is not a good fit for an e-commerce case. At this point we can **add a length limit to the prompt** and ask for shorter copy.


We take the answer and split it by spaces. The Chinese answer has 97 characters, so it meets the design request well.


```python
# Improved Prompt, ask for a description of at most 50 words
prompt = f"""
您的任务是帮助营销团队基于技术说明书创建一个产品的零售网站描述。

根据```标记的技术说明书中提供的信息，编写一个产品描述。

使用最多50个词。

技术规格：```{fact_sheet_chair}```
"""
response = get_completion(prompt)
print(response)

```

    中世纪风格办公家具系列，包括文件柜、办公桌、书柜、会议桌等。多种颜色和涂层可选，可带或不带扶手。底座涂层选项为不锈钢、哑光黑色、光泽白色或铬。适用于家庭或商业场所，符合合同使用资格。意大利制造。


We can calculate the length of the output.


```python
# Chinese needs word segmentation, so here we calculate the total length directly
len(response)
```

    97


When you set a length limit in the prompt, the output length from the language model does not always match the request exactly. But it usually stays within an acceptable range of error. For example, if you ask for a 50-word text, the language model sometimes gives about 60 words. But the total is close to the set length.

The reason is that **the language model depends on a tokenizer when it calculates and judges text length**, and a tokenizer does not have perfect precision for character counts. Today there are many methods to control the output length of a language model. Examples are specifying a number of sentences, a number of words, or a number of Chinese characters.

The language model does not follow a length constraint with 100 percent precision. But through iterative testing, you can find the best length prompt expression, so the generated text mostly matches the length request. This needs some understanding of how the language model judges length, and a willingness to run many tests to find the most reliable length setting.

### 1.3 Prompt improvement 2: handle missed text details

When you iterate on a prompt, you must also check whether the details of the generated text match your expectations.

For example, in this case, a closer analysis shows that the chair is for a furniture retailer, not for the end consumer. So the generated copy emphasizes style and atmosphere too much, and it covers the product technical details too little. This does not match the interests of the target audience. At this point we can adjust the prompt again and state clearly that the model must generate a description for a furniture retailer, and that it must focus more on materials, craftsmanship, and construction.

When you analyze the result step by step and check whether it catches the right details, you improve the prompt step by step. Then the text that the language model generates matches the expected style and content better. Precise control of details is very important in a language generation task. We must train the language model to **focus on different areas for different target audiences, and to output text that fits the audience in both style and content**.


```python
# Improved Prompt, state the target audience, the nature, and the focus
prompt = f"""
您的任务是帮助营销团队基于技术说明书创建一个产品的零售网站描述。

根据```标记的技术说明书中提供的信息，编写一个产品描述。

该描述面向家具零售商，因此应具有技术性质，并侧重于产品的材料构造。

使用最多50个单词。

技术规格： ```{fact_sheet_chair}```
"""
response = get_completion(prompt)
print(response)
```

    这款中世纪风格办公家具系列包括文件柜、办公桌、书柜和会议桌等，适用于家庭或商业场所。可选多种外壳颜色和底座涂层，底座涂层选项为不锈钢、哑光黑色、光泽白色或铬。椅子可带或不带扶手，可选软地板或硬地板滚轮，两种座椅泡沫密度可选。外壳底座滑动件采用改性尼龙PA6/PA66涂层的铸铝，座椅采用HD36泡沫。原产国为意大利。


You can see that the model now leans toward specific features and technical details.

I may want to show the product ID at the end of the description. So I can improve the prompt again and ask to show the 7-character product ID from the fact sheet at the end of the description.


```python
# Go further
prompt = f"""
您的任务是帮助营销团队基于技术说明书创建一个产品的零售网站描述。

根据```标记的技术说明书中提供的信息，编写一个产品描述。

该描述面向家具零售商，因此应具有技术性质，并侧重于产品的材料构造。

在描述末尾，包括技术规格中每个7个字符的产品ID。

使用最多50个单词。

技术规格： ```{fact_sheet_chair}```
"""
response = get_completion(prompt)
print(response)
```

    这款中世纪风格的办公家具系列包括文件柜、办公桌、书柜和会议桌等，适用于家庭或商业场所。可选多种外壳颜色和底座涂层，底座涂层选项为不锈钢、哑光黑色、光泽白色或铬。椅子可带或不带扶手，可选塑料前后靠背装饰或10种面料和6种皮革的全面装饰。座椅采用HD36泡沫，可选中等或高密度，座椅高度44厘米，深度41厘米。外壳底座滑动件采用改性尼龙PA6/PA66涂层的铸铝，外壳厚度为10毫米。原产国为意大利。产品ID：SWC-100/SWC-110。


From the examples above, we can see the general process of iterative prompt development. Like training a machine learning model, efficient prompt design needs many versions of trial and error.

To be specific, the first version of the prompt must satisfy the two principles: be clear, and give the model time to think. On that base, the general iteration flow is: try a first version, analyze the result, then keep improving the prompt, and move step by step toward the best. Many successful prompts come from this kind of multi-round adjustment.

Next I show a more complex prompt case, so you understand the strong ability of the language model more deeply. But before that, I want to stress that prompt design is a step-by-step process. A developer must be ready for many trials and errors. Only through constant adjustment and improvement can you find the prompt form that fits your specific case best. This needs wisdom and persistence, but the result is usually worth it.

Let us keep exploring the secrets of prompt engineering, and build amazing large language model applications.

### 1.4 Prompt improvement 3: add a table description
Keep adding guidance. Ask to extract the product dimension information and organize it into a table. Specify the columns, the table name, and the format. Then format everything as HTML that you can use on a web page.


```python
# Ask it to extract information and organize it into a table, and specify the columns, table name, and format
prompt = f"""
您的任务是帮助营销团队基于技术说明书创建一个产品的零售网站描述。

根据```标记的技术说明书中提供的信息，编写一个产品描述。

该描述面向家具零售商，因此应具有技术性质，并侧重于产品的材料构造。

在描述末尾，包括技术规格中每个7个字符的产品ID。

在描述之后，包括一个表格，提供产品的尺寸。表格应该有两列。第一列包括尺寸的名称。第二列只包括英寸的测量值。

给表格命名为“产品尺寸”。

将所有内容格式化为可用于网站的HTML格式。将描述放在<div>元素中。

技术规格：```{fact_sheet_chair}```
"""

response = get_completion(prompt)
print(response)
```

    <div>
    <h2>中世纪风格办公家具系列椅子</h2>
    <p>这款椅子是中世纪风格办公家具系列的一部分，适用于家庭或商业场所。它有多种外壳颜色和底座涂层可选，包括不锈钢、哑光黑色、光泽白色或铬。您可以选择带或不带扶手的椅子，以及软地板或硬地板滚轮选项。此外，您可以选择两种座椅泡沫密度：中等（1.8磅/立方英尺）或高（2.8磅/立方英尺）。</p>
    <p>椅子的外壳底座滑动件是改性尼龙PA6/PA66涂层的铸铝，外壳厚度为10毫米。座椅采用HD36泡沫，底座是五个轮子的塑料涂层铝底座，可以进行气动椅子调节，方便升降。此外，椅子符合合同使用资格，是您理想的选择。</p>
    <p>产品ID：SWC-100</p>
    </div>
    
    <table>
      <caption>产品尺寸</caption>
      <tr>
        <th>宽度</th>
        <td>20.87英寸</td>
      </tr>
      <tr>
        <th>深度</th>
        <td>20.08英寸</td>
      </tr>
      <tr>
        <th>高度</th>
        <td>31.50英寸</td>
      </tr>
      <tr>
        <th>座椅高度</th>
        <td>17.32英寸</td>
      </tr>
      <tr>
        <th>座椅深度</th>
        <td>16.14英寸</td>
      </tr>
    </table>


The output above is HTML code. We can use the IPython library of Python to load the HTML code.


```python
# The table is in HTML format, so load it
from IPython.display import display, HTML

display(HTML(response))
```


<div>
<h2>中世纪风格办公家具系列椅子</h2>
<p>这款椅子是中世纪风格办公家具系列的一部分，适用于家庭或商业场所。它有多种外壳颜色和底座涂层可选，包括不锈钢、哑光黑色、光泽白色或铬。您可以选择带或不带扶手的椅子，以及软地板或硬地板滚轮选项。此外，您可以选择两种座椅泡沫密度：中等（1.8磅/立方英尺）或高（2.8磅/立方英尺）。</p>
<p>椅子的外壳底座滑动件是改性尼龙PA6/PA66涂层的铸铝，外壳厚度为10毫米。座椅采用HD36泡沫，底座是五个轮子的塑料涂层铝底座，可以进行气动椅子调节，方便升降。此外，椅子符合合同使用资格，是您理想的选择。</p>
<p>产品ID：SWC-100</p>
</div>

<table>
  <caption>产品尺寸</caption>
  <tr>
    <th>宽度</th>
    <td>20.87英寸</td>
  </tr>
  <tr>
    <th>深度</th>
    <td>20.08英寸</td>
  </tr>
  <tr>
    <th>高度</th>
    <td>31.50英寸</td>
  </tr>
  <tr>
    <th>座椅高度</th>
    <td>17.32英寸</td>
  </tr>
  <tr>
    <th>座椅深度</th>
    <td>16.14英寸</td>
  </tr>
</table>

## 2. Summary


This chapter explains the process of iterative prompt improvement when you develop a large language model application. As a prompt engineer, the key is not to demand a perfect prompt from the start. The key is to master an efficient prompt development process.

To be specific, first write the first version of the prompt, then improve it through many rounds of adjustment, until the result is good. For a more complex application, you can do iterative training on many samples and evaluate the average performance of the prompt. After the application is fairly mature, you can evaluate the prompt performance on many sample sets for fine improvement. This is because that approach needs a lot of compute resources.

In summary, the core of a prompt engineer is to master the skills of iterative prompt development and improvement, not to demand 100 percent perfection from the start. Through constant adjustment and trial and error, you finally find a reliable prompt form. That is the right method for prompt design.

You can practice the examples in this chapter in a Jupyter Notebook. Change the prompt and watch the different outputs, so you understand the iterative prompt development process deeply. This is good practice preparation for more complex language model applications.


## 3. English version

**Product fact sheet**


```python
fact_sheet_chair = """
OVERVIEW
- Part of a beautiful family of mid-century inspired office furniture, 
including filing cabinets, desks, bookcases, meeting tables, and more.
- Several options of shell color and base finishes.
- Available with plastic back and front upholstery (SWC-100) 
or full upholstery (SWC-110) in 10 fabric and 6 leather options.
- Base finish options are: stainless steel, matte black, 
gloss white, or chrome.
- Chair is available with or without armrests.
- Suitable for home or business settings.
- Qualified for contract use.

CONSTRUCTION
- 5-wheel plastic coated aluminum base.
- Pneumatic chair adjust for easy raise/lower action.

DIMENSIONS
- WIDTH 53 CM | 20.87”
- DEPTH 51 CM | 20.08”
- HEIGHT 80 CM | 31.50”
- SEAT HEIGHT 44 CM | 17.32”
- SEAT DEPTH 41 CM | 16.14”

OPTIONS
- Soft or hard-floor caster options.
- Two choices of seat foam densities: 
medium (1.8 lb/ft3) or high (2.8 lb/ft3)
- Armless or 8 position PU armrests 

MATERIALS
SHELL BASE GLIDER
- Cast Aluminum with modified nylon PA6/PA66 coating.
- Shell thickness: 10 mm.
SEAT
- HD36 foam

COUNTRY OF ORIGIN
- Italy
"""
```

**1.1 English initial prompt**


```python
#   Prompt: create a marketing description based on the fact sheet
prompt = f"""
Your task is to help a marketing team create a 
description for a retail website of a product based 
on a technical fact sheet.

Write a product description based on the information 
provided in the technical specifications delimited by 
triple backticks.

Technical specifications: ```{fact_sheet_chair}```
"""
response = get_completion(prompt)
print(response)
```

    Introducing our stunning mid-century inspired office chair, the perfect addition to any home or business setting. This chair is part of a beautiful family of office furniture, including filing cabinets, desks, bookcases, meeting tables, and more, all designed with a timeless mid-century aesthetic.
    
    One of the standout features of this chair is the variety of customization options available. You can choose from several shell colors and base finishes to perfectly match your existing decor. The chair is available with either plastic back and front upholstery or full upholstery in a range of 10 fabric and 6 leather options, allowing you to create a look that is uniquely yours.
    
    The chair is also available with or without armrests, giving you the flexibility to choose the option that best suits your needs. The base finish options include stainless steel, matte black, gloss white, or chrome, ensuring that you can find the perfect match for your space.
    
    In terms of construction, this chair is built to last. It features a 5-wheel plastic coated aluminum base, providing stability and mobility. The pneumatic chair adjust allows for easy raise and lower action, ensuring optimal comfort throughout the day.
    
    When it comes to dimensions, this chair is designed with both style and comfort in mind. With a width of 53 cm (20.87"), depth of 51 cm (20.08"), and height of 80 cm (31.50"), it offers ample space without overwhelming your space. The seat height is 44 cm (17.32") and the seat depth is 41 cm (16.14"), providing a comfortable seating experience for extended periods.
    
    We understand that every space is unique, which is why we offer a range of options to further customize your chair. You can choose between soft or hard-floor caster options, ensuring that your chair glides smoothly on any surface. Additionally, you have the choice between two seat foam densities: medium (1.8 lb/ft3) or high (2.8 lb/ft3), allowing you to select the level of support that suits your preferences. The chair is also available with armless design or 8 position PU armrests, providing additional comfort and versatility.
    
    When it comes to materials, this chair is crafted with the utmost attention to quality. The shell base glider is made of cast aluminum with a modified nylon PA6/PA66 coating, ensuring durability and longevity. The shell thickness is 10 mm, providing a sturdy and reliable structure. The seat is made of HD36 foam, offering a comfortable and supportive seating experience.
    
    Finally, this chair is proudly made in Italy, known for its exceptional craftsmanship and attention to detail. With its timeless design and superior construction, this chair is not only a stylish addition to any space but also a reliable and functional piece of furniture.
    
    Upgrade your office or home with our mid-century inspired office chair and experience the perfect blend of style, comfort, and functionality.


**1.2 Limit the generation length**


```python
# Improved Prompt, ask for a description of at most 50 words
prompt = f"""
Your task is to help a marketing team create a 
description for a retail website of a product based 
on a technical fact sheet.

Write a product description based on the information 
provided in the technical specifications delimited by 
triple backticks.

Use at most 50 words.

Technical specifications: ```{fact_sheet_chair}```
"""
response = get_completion(prompt)
print(response)

```

    Introducing our mid-century inspired office chair, part of a beautiful furniture collection. With various color and finish options, it can be customized to suit any space. Choose between plastic or full upholstery in a range of fabrics and leathers. The chair features a durable aluminum base and easy height adjustment. Suitable for both home and business use. Made in Italy.



```python
lst = response.split()
print(len(lst))
```

    60


**1.3 Handle missed text details**


```python
# Improved Prompt, state the target audience, the nature, and the focus
prompt = f"""
Your task is to help a marketing team create a 
description for a retail website of a product based 
on a technical fact sheet.

Write a product description based on the information 
provided in the technical specifications delimited by 
triple backticks.

The description is intended for furniture retailers, 
so should be technical in nature and focus on the 
materials the product is constructed from.

Use at most 50 words.

Technical specifications: ```{fact_sheet_chair}```
"""
response = get_completion(prompt)
print(response)
```

    Introducing our mid-century inspired office chair, part of a beautiful furniture collection. With various shell colors and base finishes, it offers versatility for any setting. Choose between plastic or full upholstery in a range of fabric and leather options. The chair features a durable aluminum base with 5-wheel design and pneumatic chair adjustment. Made in Italy.



```python
# Go further, ask to include the 7-character product ID at the end of the description
prompt = f"""
Your task is to help a marketing team create a 
description for a retail website of a product based 
on a technical fact sheet.

Write a product description based on the information 
provided in the technical specifications delimited by 
triple backticks.

The description is intended for furniture retailers, 
so should be technical in nature and focus on the 
materials the product is constructed from.

At the end of the description, include every 7-character 
Product ID in the technical specification.

Use at most 50 words.

Technical specifications: ```{fact_sheet_chair}```
"""
response = get_completion(prompt)
print(response)
```

    Introducing our mid-century inspired office chair, part of a beautiful family of furniture. This chair offers a range of options, including different shell colors and base finishes. Choose between plastic or full upholstery in various fabric and leather options. The chair is constructed with a 5-wheel plastic coated aluminum base and features a pneumatic chair adjust for easy raise/lower action. With its sleek design and multiple customization options, this chair is suitable for both home and business settings. Made in Italy.
    
    Product IDs: SWC-100, SWC-110


**1.4 English version: add a table description**


```python
# Ask it to extract information and organize it into a table, and specify the columns, table name, and format
prompt = f"""
Your task is to help a marketing team create a 
description for a retail website of a product based 
on a technical fact sheet.

Write a product description based on the information 
provided in the technical specifications delimited by 
triple backticks.

The description is intended for furniture retailers, 
so should be technical in nature and focus on the 
materials the product is constructed from.

At the end of the description, include every 7-character 
Product ID in the technical specification.

After the description, include a table that gives the 
product's dimensions. The table should have two columns.
In the first column include the name of the dimension. 
In the second column include the measurements in inches only.

Give the table the title 'Product Dimensions'.

Format everything as HTML that can be used in a website. 
Place the description in a <div> element.

Technical specifications: ```{fact_sheet_chair}```
"""

response = get_completion(prompt)
print(response)

# The table is in HTML format, so load it
from IPython.display import display, HTML

display(HTML(response))
```

    <div>
      <h2>Product Description</h2>
      <p>
        Introducing our latest addition to our mid-century inspired office furniture collection, the SWC-100 Chair. This chair is part of a beautiful family of furniture that includes filing cabinets, desks, bookcases, meeting tables, and more. With its sleek design and customizable options, it is perfect for both home and business settings.
      </p>
      <p>
        The SWC-100 Chair is available in several options of shell color and base finishes, allowing you to choose the perfect combination to match your space. You can opt for plastic back and front upholstery or full upholstery in a variety of fabric and leather options. The base finish options include stainless steel, matte black, gloss white, or chrome. Additionally, you have the choice of having armrests or going armless.
      </p>
      <p>
        Constructed with durability and comfort in mind, the SWC-100 Chair features a 5-wheel plastic coated aluminum base for stability and mobility. The chair also has a pneumatic adjuster, allowing for easy raise and lower action to find the perfect height for your needs.
      </p>
      <p>
        The SWC-100 Chair is designed to provide maximum comfort and support. The seat is made with HD36 foam, ensuring a plush and comfortable seating experience. You also have the option to choose between soft or hard-floor casters, depending on your flooring needs. Additionally, you can select from two choices of seat foam densities: medium (1.8 lb/ft3) or high (2.8 lb/ft3). The chair is also available with 8 position PU armrests for added convenience.
      </p>
      <p>
        Made with high-quality materials, the SWC-100 Chair is built to last. The shell base glider is constructed with cast aluminum and modified nylon PA6/PA66 coating, providing durability and stability. The shell has a thickness of 10 mm, ensuring strength and longevity. The chair is proudly made in Italy, known for its craftsmanship and attention to detail.
      </p>
      <p>
        Whether you need a chair for your home office or a professional workspace, the SWC-100 Chair is the perfect choice. Its stylish design, customizable options, and high-quality construction make it a standout piece of furniture that will enhance any space.
      </p>
      <h2>Product Dimensions</h2>
      <table>
        <tr>
          <th>Dimension</th>
          <th>Measurement (inches)</th>
        </tr>
        <tr>
          <td>Width</td>
          <td>20.87"</td>
        </tr>
        <tr>
          <td>Depth</td>
          <td>20.08"</td>
        </tr>
        <tr>
          <td>Height</td>
          <td>31.50"</td>
        </tr>
        <tr>
          <td>Seat Height</td>
          <td>17.32"</td>
        </tr>
        <tr>
          <td>Seat Depth</td>
          <td>16.14"</td>
        </tr>
      </table>
    </div>
    
    Product IDs: SWC-100, SWC-110



<div>
  <h2>Product Description</h2>
  <p>
    Introducing our latest addition to our mid-century inspired office furniture collection, the SWC-100 Chair. This chair is part of a beautiful family of furniture that includes filing cabinets, desks, bookcases, meeting tables, and more. With its sleek design and customizable options, it is perfect for both home and business settings.
  </p>
  <p>
    The SWC-100 Chair is available in several options of shell color and base finishes, allowing you to choose the perfect combination to match your space. You can opt for plastic back and front upholstery or full upholstery in a variety of fabric and leather options. The base finish options include stainless steel, matte black, gloss white, or chrome. Additionally, you have the choice of having armrests or going armless.
  </p>
  <p>
    Constructed with durability and comfort in mind, the SWC-100 Chair features a 5-wheel plastic coated aluminum base for stability and mobility. The chair also has a pneumatic adjuster, allowing for easy raise and lower action to find the perfect height for your needs.
  </p>
  <p>
    The SWC-100 Chair is designed to provide maximum comfort and support. The seat is made with HD36 foam, ensuring a plush and comfortable seating experience. You also have the option to choose between soft or hard-floor casters, depending on your flooring needs. Additionally, you can select from two choices of seat foam densities: medium (1.8 lb/ft3) or high (2.8 lb/ft3). The chair is also available with 8 position PU armrests for added convenience.
  </p>
  <p>
    Made with high-quality materials, the SWC-100 Chair is built to last. The shell base glider is constructed with cast aluminum and modified nylon PA6/PA66 coating, providing durability and stability. The shell has a thickness of 10 mm, ensuring strength and longevity. The chair is proudly made in Italy, known for its craftsmanship and attention to detail.
  </p>
  <p>
    Whether you need a chair for your home office or a professional workspace, the SWC-100 Chair is the perfect choice. Its stylish design, customizable options, and high-quality construction make it a standout piece of furniture that will enhance any space.
  </p>
  <h2>Product Dimensions</h2>
  <table>
    <tr>
      <th>Dimension</th>
      <th>Measurement (inches)</th>
    </tr>
    <tr>
      <td>Width</td>
      <td>20.87"</td>
    </tr>
    <tr>
      <td>Depth</td>
      <td>20.08"</td>
    </tr>
    <tr>
      <td>Height</td>
      <td>31.50"</td>
    </tr>
    <tr>
      <td>Seat Height</td>
      <td>17.32"</td>
    </tr>
    <tr>
      <td>Seat Depth</td>
      <td>16.14"</td>
    </tr>
  </table>
</div>

Product IDs: SWC-100, SWC-110
