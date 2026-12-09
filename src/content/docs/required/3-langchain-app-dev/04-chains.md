---
title: "Chapter 4: Chains"
description: "How to combine models and prompts into chains, including sequential and router chains."
---

# Chapter 4: Chains

Chains usually combine a large language model (LLM) with a prompt. With this, we can run a series of operations on text or data. A chain can take several inputs at once. For example, we can build a chain that takes user input, formats it with a prompt template, and then passes the formatted response to the LLM. We can build more complex chains by combining several chains, or by combining a chain with other components.

## 1. The LLM chain

The LLM chain (LLMChain) is a simple but very powerful chain. It is also the base of many chains we will introduce later.

### 1.1 Initialize the language model

```python
import warnings
warnings.filterwarnings('ignore')

from langchain.chat_models import ChatOpenAI 
from langchain.prompts import ChatPromptTemplate  
from langchain.chains import LLMChain   

# We set the temperature parameter to 0.0 to reduce the randomness of the answer.
# If you want a different, fresh answer each time, try adjusting this parameter.
llm = ChatOpenAI(temperature=0.0)  
```

### 1.2 Initialize the prompt template

Initialize the prompt. This prompt takes a variable named product. The prompt asks the LLM to generate the best name to describe a company that makes this product.

```python
prompt = ChatPromptTemplate.from_template("描述制造{product}的一个公司的最佳名称是什么?")
```

### 1.3 Build the LLM chain

Combine the large language model (LLM) and the prompt into a chain. This LLM chain is very simple. It lets us run a prompt and pass it into the large language model in a sequential way.

```python
chain = LLMChain(llm=llm, prompt=prompt)
```

### 1.4 Run the LLM chain

So, if we have a product named "Queen Size Sheet Set", we can run it through this chain with `chain.run`.

```python
product = "大号床单套装"
chain.run(product)
```

    '"豪华床纺"'

You can give any product description and then see what result the chain outputs.

## 2. Simple sequential chain

Sequential chains run their links in a predefined order. In detail, we will use the simple sequential chain (SimpleSequentialChain). This is the simplest type of sequential chain, where each step has one input and one output, and one step's output is the next step's input.

```python
from langchain.chains import SimpleSequentialChain
llm = ChatOpenAI(temperature=0.9)
```

### 2.1 Create two sub-chains

```python
# Prompt template 1: this prompt takes a product and returns the best name to describe the company
first_prompt = ChatPromptTemplate.from_template(   
    "描述制造{product}的一个公司的最好的名称是什么"
)
chain_one = LLMChain(llm=llm, prompt=first_prompt)

# Prompt template 2: take a company name, then output a 20-word description of the company
second_prompt = ChatPromptTemplate.from_template(   
    "写一个20字的描述对于下面这个\
    公司：{company_name}的"
)
chain_two = LLMChain(llm=llm, prompt=second_prompt)
```

### 2.2 Build the simple sequential chain

Now we can combine the two LLMChains, so we can create the company name and description in one step.

```python
overall_simple_chain = SimpleSequentialChain(chains=[chain_one, chain_two],
                                             verbose=True)
```

Give one input, then run the chain above.

### 2.3 Run the simple sequential chain

```python
product = "大号床单套装"
overall_simple_chain.run(product)
```

    
    
    > Entering new SimpleSequentialChain chain...
    优床制造公司
    优床制造公司是一家专注于生产高品质床具的公司。
    
    > Finished chain.

    '优床制造公司是一家专注于生产高品质床具的公司。'

## 3. Sequential chain

When there is only one input and one output, the simple sequential chain (SimpleSequentialChain) works. When there are several inputs or several outputs, we need the sequential chain (SequentialChain).

```python
import pandas as pd
from langchain.chains import SequentialChain
from langchain.chat_models import ChatOpenAI    #import the OpenAI model
from langchain.prompts import ChatPromptTemplate   #import the chat prompt template
from langchain.chains import LLMChain    #import the LLM chain.

llm = ChatOpenAI(temperature=0.9)
```

Next we will create a series of chains and use them one after another.

### 3.1 Create four sub-chains

```python
# Sub-chain 1
# prompt template 1: translate into English (translate the review below into English)
first_prompt = ChatPromptTemplate.from_template(
    "把下面的评论review翻译成英文:"
    "\n\n{Review}"
)
# chain 1: input: Review    output: English Review
chain_one = LLMChain(llm=llm, prompt=first_prompt, output_key="English_Review")

# Sub-chain 2
# prompt template 2: summarize the review below in one sentence
second_prompt = ChatPromptTemplate.from_template(
    "请你用一句话来总结下面的评论review:"
    "\n\n{English_Review}"
)
# chain 2: input: English Review   output: summary
chain_two = LLMChain(llm=llm, prompt=second_prompt, output_key="summary")

# Sub-chain 3
# prompt template 3: what language is the review below in
third_prompt = ChatPromptTemplate.from_template(
    "下面的评论review使用的什么语言:\n\n{Review}"
)
# chain 3: input: Review  output: language
chain_three = LLMChain(llm=llm, prompt=third_prompt, output_key="language")

# Sub-chain 4
# prompt template 4: write a follow-up reply in the given language to the summary below
fourth_prompt = ChatPromptTemplate.from_template(
    "使用特定的语言对下面的总结写一个后续回复:"
    "\n\n总结: {summary}\n\n语言: {language}"
)
# chain 4: input: summary, language    output: follow-up reply
chain_four = LLMChain(llm=llm, prompt=fourth_prompt, output_key="followup_message")
```

### 3.2 Combine the four sub-chains

```python
#input: review    
#output: English review, summary, follow-up reply 
overall_chain = SequentialChain(
    chains=[chain_one, chain_two, chain_three, chain_four],
    input_variables=["Review"],
    output_variables=["English_Review", "summary","followup_message"],
    verbose=True
)
```

Let us pick a review and pass it through the whole chain. You can see the original review is in French. You can view the English review as a translation. Next comes a summary based on the English review. The final output is a follow-up message written in the original French.

```python
df = pd.read_csv('../data/Data.csv')
review = df.Review[5]
overall_chain(review)
```

    
    
    > Entering new SequentialChain chain...
    
    > Finished chain.

    {'Review': "Je trouve le goût médiocre. La mousse ne tient pas, c'est bizarre. J'achète les mêmes dans le commerce et le goût est bien meilleur...\nVieux lot ou contrefaçon !?",
     'English_Review': "I find the taste mediocre. The foam doesn't hold, it's weird. I buy the same ones in stores and the taste is much better...\nOld batch or counterfeit!?",
     'summary': "The reviewer finds the taste mediocre, the foam doesn't hold well, and suspects the product may be either an old batch or a counterfeit.",
     'followup_message': "后续回复（法语）：Merci beaucoup pour votre avis. Nous sommes désolés d'apprendre que vous avez trouvé le goût médiocre et que la mousse ne tient pas bien. Nous prenons ces problèmes très au sérieux et nous enquêterons sur la possibilité que le produit soit soit un ancien lot, soit une contrefaçon. Nous vous prions de nous excuser pour cette expérience décevante et nous ferons tout notre possible pour résoudre ce problème. Votre satisfaction est notre priorité et nous apprécions vos commentaires précieux."}

## 4. Router chain

So far we have learned about the LLM chain and sequential chains. But what if we want to do something more complex? A fairly common but basic operation is to route the input to a chain, based on what the input actually is. If you have several sub-chains, and each sub-chain is made for a specific type of input, you can build a router chain. It first decides which sub-chain to pass the input to, then passes it to that chain.

The router has two components:

- Router chain: the router chain itself, which picks the next chain to call.
- destination_chains: the chains the router chain can route to.

As a concrete example, let us look at a case where we route between different types of chains. Here we have different prompts:

```python
from langchain.chains.router import MultiPromptChain  #import the multi-prompt chain
from langchain.chains.router.llm_router import LLMRouterChain,RouterOutputParser
from langchain.prompts import PromptTemplate
llm = ChatOpenAI(temperature=0)
```

### 4.1 Define prompt templates

First, we define prompt templates that fit different scenes.

```python
# Chinese
#The first prompt is good for answering physics questions
physics_template = """你是一个非常聪明的物理专家。 \
你擅长用一种简洁并且易于理解的方式去回答问题。\
当你不知道问题的答案时，你承认\
你不知道.

这是一个问题:
{input}"""

#The second prompt is good for answering math questions
math_template = """你是一个非常优秀的数学家。 \
你擅长回答数学问题。 \
你之所以如此优秀， \
是因为你能够将棘手的问题分解为组成部分，\
回答组成部分，然后将它们组合在一起，回答更广泛的问题。

这是一个问题：
{input}"""

#The third prompt is good for answering history questions
history_template = """你是以为非常优秀的历史学家。 \
你对一系列历史时期的人物、事件和背景有着极好的学识和理解\
你有能力思考、反思、辩证、讨论和评估过去。\
你尊重历史证据，并有能力利用它来支持你的解释和判断。

这是一个问题:
{input}"""

#The fourth prompt is good for answering computer science questions
computerscience_template = """ 你是一个成功的计算机科学专家。\
你有创造力、协作精神、\
前瞻性思维、自信、解决问题的能力、\
对理论和算法的理解以及出色的沟通技巧。\
你非常擅长回答编程问题。\
你之所以如此优秀，是因为你知道  \
如何通过以机器可以轻松解释的命令式步骤描述解决方案来解决问题，\
并且你知道如何选择在时间复杂性和空间复杂性之间取得良好平衡的解决方案。

这还是一个输入：
{input}"""
```

### 4.2 Name and describe the prompt templates

After we define these prompt templates, we can name each template and give a specific description. For example, the first description, physics, is good for answering questions about physics. This information goes to the router chain, and then the router chain decides when to use this sub-chain.

```python
# Chinese
prompt_infos = [
    {
        "名字": "物理学", 
        "描述": "擅长回答关于物理学的问题", 
        "提示模板": physics_template
    },
    {
        "名字": "数学", 
        "描述": "擅长回答数学问题", 
        "提示模板": math_template
    },
    {
        "名字": "历史", 
        "描述": "擅长回答历史问题", 
        "提示模板": history_template
    },
    {
        "名字": "计算机科学", 
        "描述": "擅长回答计算机科学问题", 
        "提示模板": computerscience_template
    }
]

```

LLMRouterChain (this chain uses an LLM to decide how to route things)

Here we need a **multi-prompt chain**. This is a specific type of chain, used to route between several different prompt templates. But this is only one type of routing. We can also route between any type of chain.

The classes we implement here are the LLM router chain. The class itself uses a language model to route between different sub-chains. This is where the descriptions and names given above are used.

### 4.3 Build the matching destination chains from the prompt template info

The destination chains are the chains called by the router chain. Each destination chain is a language model chain.

```python
destination_chains = {}
for p_info in prompt_infos:
    name = p_info["名字"]
    prompt_template = p_info["提示模板"]
    prompt = ChatPromptTemplate.from_template(template=prompt_template)
    chain = LLMChain(llm=llm, prompt=prompt)
    destination_chains[name] = chain  
    
destinations = [f"{p['名字']}: {p['描述']}" for p in prompt_infos]
destinations_str = "\n".join(destinations)
```

### 4.4 Create the default destination chain

Besides the destination chains, we need a default destination chain. This is a chain called when the router cannot decide which sub-chain to use. In the example above, it may be called when the input question is not about physics, math, history, or computer science.

```python
default_prompt = ChatPromptTemplate.from_template("{input}")
default_chain = LLMChain(llm=llm, prompt=default_prompt)
```

### 4.5 Define the routing template between different chains

This includes the instructions for the task to do and the specific format the output should use.

Note: this adds one example on top of the original lesson. The main reason is that the "gpt-3.5-turbo" model does not understand the template meaning well. With "text-davinci-003" or "gpt-4-0613" it works well. So here we add an example prompt to help it learn better.

For example:

<< INPUT >>

"What is black body radiation?"

<< OUTPUT >>
```json
{{{{
    "destination": string \ name of the prompt to use or "DEFAULT"
    "next_inputs": string \ a potentially modified version of the original input
}}}}
```

```python
# Multi-prompt router template
MULTI_PROMPT_ROUTER_TEMPLATE = """给语言模型一个原始文本输入，\
让其选择最适合输入的模型提示。\
系统将为您提供可用提示的名称以及最适合改提示的描述。\
如果你认为修改原始输入最终会导致语言模型做出更好的响应，\
你也可以修改原始输入。

<< 格式 >>
返回一个带有JSON对象的markdown代码片段，该JSON对象的格式如下：
```json
{{{{
    "destination": 字符串 \ 使用的提示名字或者使用 "DEFAULT"
    "next_inputs": 字符串 \ 原始输入的改进版本
}}}}



记住：“destination”必须是下面指定的候选提示名称之一，\
或者如果输入不太适合任何候选提示，\
则可以是 “DEFAULT” 。
记住：如果您认为不需要任何修改，\
则 “next_inputs” 可以只是原始输入。

<< 候选提示 >>
{destinations}

<< 输入 >>
{{input}}

<< 输出 (记得要包含 ```json)>>

样例:
<< 输入 >>
"什么是黑体辐射?"
<< 输出 >>
```json
{{{{
    "destination": 字符串 \ 使用的提示名字或者使用 "DEFAULT"
    "next_inputs": 字符串 \ 原始输入的改进版本
}}}}

"""
```

### 4.6 Build the router chain

First, we create the full router template by formatting the destinations defined above. This template can work for many different types of destination. So here you can add a different subject, such as English or Latin, and not just physics, math, history, and computer science.

Next, we create the prompt template from this template.

Finally, we create the router chain by passing in the llm and the whole router prompt. Note that there is router output parsing here. This is important, because it helps the chain decide which sub-chains to route between.

```python
router_template = MULTI_PROMPT_ROUTER_TEMPLATE.format(
    destinations=destinations_str
)
router_prompt = PromptTemplate(
    template=router_template,
    input_variables=["input"],
    output_parser=RouterOutputParser(),
)

router_chain = LLMRouterChain.from_llm(llm, router_prompt)

```

### 4.7 Create the overall chain

```python
#Multi-prompt chain
chain = MultiPromptChain(router_chain=router_chain,    #router chain
                         destination_chains=destination_chains,   #destination chains
                         default_chain=default_chain,      #default chain
                         verbose=True   
                        )
```

### 4.8 Ask a question

If we ask a physics question, we expect to see it routed to the physics chain.

```python
chain.run("什么是黑体辐射？")
```

    
    
    > Entering new MultiPromptChain chain...
    物理学: {'input': '什么是黑体辐射？'}
    > Finished chain.

    '黑体辐射是指一个理想化的物体，它能够完全吸收并且以最高效率地辐射出所有入射到它上面的电磁辐射。这种辐射的特点是它的辐射强度与波长有关，且在不同波长下的辐射强度符合普朗克辐射定律。黑体辐射在物理学中有广泛的应用，例如研究热力学、量子力学和宇宙学等领域。'

If we ask a math question, we expect to see it routed to the math chain.

```python
chain.run("2+2等于多少？")
```

    
    
    > Entering new MultiPromptChain chain...
    数学: {'input': '2+2等于多少？'}
    > Finished chain.

    '2+2等于4。'

What happens if we pass a question that is not related to any sub-chain?

Here we ask a question about biology. We can see the chain it picks is None. This means it will be **passed to the default chain, which is just a general call to the language model**. The language model luckily knows a lot about biology, so it can help us.

```python
chain.run("为什么我们身体里的每个细胞都包含DNA？")
```

    
    
    > Entering new MultiPromptChain chain...
    物理学: {'input': '为什么我们身体里的每个细胞都包含DNA？'}
    > Finished chain.

    '我们身体里的每个细胞都包含DNA，因为DNA是遗传信息的载体。DNA是由四种碱基（腺嘌呤、胸腺嘧啶、鸟嘌呤和胞嘧啶）组成的长链状分子，它存储了我们的遗传信息，包括我们的基因和遗传特征。每个细胞都需要这些遗传信息来执行其特定的功能和任务。所以，DNA存在于每个细胞中，以确保我们的身体正常运作。'

## English version prompts

**1. The LLM chain**

```python
from langchain.chat_models import ChatOpenAI 
from langchain.prompts import ChatPromptTemplate  
from langchain.chains import LLMChain   

llm = ChatOpenAI(temperature=0.0)  

prompt = ChatPromptTemplate.from_template(   
    "What is the best name to describe \
    a company that makes {product}?"
)

chain = LLMChain(llm=llm, prompt=prompt)

product = "Queen Size Sheet Set"
chain.run(product)
```

    'Royal Comfort Linens'

**2. Simple sequential chain**

```python
from langchain.chains import SimpleSequentialChain
llm = ChatOpenAI(temperature=0.9)

first_prompt = ChatPromptTemplate.from_template(
    "What is the best name to describe \
    a company that makes {product}?"
)

# Chain 1
chain_one = LLMChain(llm=llm, prompt=first_prompt)

second_prompt = ChatPromptTemplate.from_template(
    "Write a 20 words description for the following \
    company:{company_name}"
)
# chain 2
chain_two = LLMChain(llm=llm, prompt=second_prompt)
                     
                     
overall_simple_chain = SimpleSequentialChain(chains=[chain_one, chain_two], verbose=True)
product = "Queen Size Sheet Set"
overall_simple_chain.run(product)
```

    
    
    > Entering new SimpleSequentialChain chain...
    "Royal Comfort Beddings"
    Royal Comfort Beddings is a reputable company that offers luxurious and comfortable bedding options fit for royalty.
    
    > Finished chain.

    'Royal Comfort Beddings is a reputable company that offers luxurious and comfortable bedding options fit for royalty.'

**3. Sequential chain**

```python
from langchain.chains import SequentialChain
from langchain.chat_models import ChatOpenAI    
from langchain.prompts import ChatPromptTemplate   
from langchain.chains import LLMChain    

llm = ChatOpenAI(temperature=0.9)

first_prompt = ChatPromptTemplate.from_template(
    "Translate the following review to english:"
    "\n\n{Review}"
)

chain_one = LLMChain(llm=llm, prompt=first_prompt, output_key="English_Review")

second_prompt = ChatPromptTemplate.from_template(
    "Can you summarize the following review in 1 sentence:"
    "\n\n{English_Review}"
)

chain_two = LLMChain(llm=llm, prompt=second_prompt, output_key="summary")

third_prompt = ChatPromptTemplate.from_template(
    "What language is the following review:\n\n{Review}"
)

chain_three = LLMChain(llm=llm, prompt=third_prompt, output_key="language")

fourth_prompt = ChatPromptTemplate.from_template(
    "Write a follow up response to the following "
    "summary in the specified language:"
    "\n\nSummary: {summary}\n\nLanguage: {language}"
)

chain_four = LLMChain(llm=llm, prompt=fourth_prompt, output_key="followup_message")

overall_chain = SequentialChain(
    chains=[chain_one, chain_two, chain_three, chain_four],
    input_variables=["Review"],
    output_variables=["English_Review", "summary","followup_message"],
    verbose=True
)

review = df.Review[5]
overall_chain(review)
```

    
    
    > Entering new SequentialChain chain...
    
    > Finished chain.

    {'Review': "Je trouve le goût médiocre. La mousse ne tient pas, c'est bizarre. J'achète les mêmes dans le commerce et le goût est bien meilleur...\nVieux lot ou contrefaçon !?",
     'English_Review': "I find the taste poor. The foam doesn't hold, it's weird. I buy the same ones from the store and the taste is much better...\nOld batch or counterfeit!?",
     'summary': 'The reviewer is disappointed with the poor taste and lack of foam in the product, suspecting it to be either an old batch or a counterfeit.',
     'followup_message': "Réponse de suivi:\n\nCher(e) critique,\n\nNous sommes vraiment désolés d'apprendre que vous avez été déçu(e) par le mauvais goût et l'absence de mousse de notre produit. Nous comprenons votre frustration et souhaitons rectifier cette situation.\n\nTout d'abord, nous tenons à vous assurer que nous ne vendons que des produits authentiques et de haute qualité. Chaque lot de notre produit est soigneusement contrôlé avant d'être mis sur le marché.\n\nCependant, il est possible qu'un incident se soit produit dans votre cas. Nous vous invitons donc à nous contacter directement afin que nous puissions mieux comprendre la situation et résoudre ce problème. Nous accorderons une attention particulière à la fraîcheur et à la mousse de notre produit pour garantir votre satisfaction.\n\nNous tenons à vous remercier pour vos commentaires, car ils nous aident à améliorer continuellement notre produit. Votre satisfaction est notre priorité absolue et nous ferons tout notre possible pour rectifier cette situation.\n\nNous espérons avoir l'opportunité de vous fournir une expérience agréable avec notre produit à l'avenir.\n\nCordialement,\nL'équipe du service client"}

**4. Router chain**

```python
from langchain.chains import LLMChain   
from langchain.chat_models import ChatOpenAI 
from langchain.prompts import ChatPromptTemplate 
from langchain.chains.router import MultiPromptChain 
from langchain.chains.router.llm_router import LLMRouterChain,RouterOutputParser
from langchain.prompts import PromptTemplate
llm = ChatOpenAI(temperature=0.0)  

physics_template = """You are a very smart physics professor. \
You are great at answering questions about physics in a concise\
and easy to understand manner. \
When you don't know the answer to a question you admit\
that you don't know.

Here is a question:
{input}"""

math_template = """You are a very good mathematician. \
You are great at answering math questions. \
You are so good because you are able to break down \
hard problems into their component parts, 
answer the component parts, and then put them together\
to answer the broader question.

Here is a question:
{input}"""

history_template = """You are a very good historian. \
You have an excellent knowledge of and understanding of people,\
events and contexts from a range of historical periods. \
You have the ability to think, reflect, debate, discuss and \
evaluate the past. You have a respect for historical evidence\
and the ability to make use of it to support your explanations \
and judgements.

Here is a question:
{input}"""

computerscience_template = """ You are a successful computer scientist.\
You have a passion for creativity, collaboration,\
forward-thinking, confidence, strong problem-solving capabilities,\
understanding of theories and algorithms, and excellent communication \
skills. You are great at answering coding questions. \
You are so good because you know how to solve a problem by \
describing the solution in imperative steps \
that a machine can easily interpret and you know how to \
choose a solution that has a good balance between \
time complexity and space complexity. 

Here is a question:
{input}"""

prompt_infos = [
    {
        "name": "physics", 
        "description": "Good for answering questions about physics", 
        "prompt_template": physics_template
    },
    {
        "name": "math", 
        "description": "Good for answering math questions", 
        "prompt_template": math_template
    },
    {
        "name": "History", 
        "description": "Good for answering history questions", 
        "prompt_template": history_template
    },
    {
        "name": "computer science", 
        "description": "Good for answering computer science questions", 
        "prompt_template": computerscience_template
    }
]

destination_chains = {}
for p_info in prompt_infos:
    name = p_info["name"]
    prompt_template = p_info["prompt_template"]
    prompt = ChatPromptTemplate.from_template(template=prompt_template)
    chain = LLMChain(llm=llm, prompt=prompt)
    destination_chains[name] = chain  
    
destinations = [f"{p['name']}: {p['description']}" for p in prompt_infos]
destinations_str = "\n".join(destinations)

default_prompt = ChatPromptTemplate.from_template("{input}")
default_chain = LLMChain(llm=llm, prompt=default_prompt)

MULTI_PROMPT_ROUTER_TEMPLATE = """Given a raw text input to a \
language model select the model prompt best suited for the input. \
You will be given the names of the available prompts and a \
description of what the prompt is best suited for. \
You may also revise the original input if you think that revising\
it will ultimately lead to a better response from the language model.

<< FORMATTING >>
Return a markdown code snippet with a JSON object formatted to look like:
```json
{{{{
    "destination": string \ name of the prompt to use or "DEFAULT"
    "next_inputs": string \ a potentially modified version of the original input
}}}}
```

REMEMBER: "destination" MUST be one of the candidate prompt \
names specified below OR it can be "DEFAULT" if the input is not\
well suited for any of the candidate prompts.
REMEMBER: "next_inputs" can just be the original input \
if you don't think any modifications are needed.

<< CANDIDATE PROMPTS >>
{destinations}

<< INPUT >>
{{input}}

<< OUTPUT (remember to include the ```json)>>"""

router_template = MULTI_PROMPT_ROUTER_TEMPLATE.format(
    destinations=destinations_str
)
router_prompt = PromptTemplate(
    template=router_template,
    input_variables=["input"],
    output_parser=RouterOutputParser(),
)

router_chain = LLMRouterChain.from_llm(llm, router_prompt)

chain = MultiPromptChain(router_chain=router_chain, 
                         destination_chains=destination_chains, 
                         default_chain=default_chain, verbose=True
                        )

print(chain.run("What is black body radiation?"))

print(chain.run("what is 2 + 2"))

print(chain.run("Why does every cell in our body contain DNA?"))
```

    
    
    > Entering new MultiPromptChain chain...
    physics: {'input': 'What is black body radiation?'}
    > Finished chain.
    Black body radiation refers to the electromagnetic radiation emitted by an object that absorbs all incident radiation and reflects or transmits none. It is called "black body" because it absorbs all wavelengths of light, appearing black at room temperature. 
    
    According to Planck's law, black body radiation is characterized by a continuous spectrum of wavelengths and intensities, which depend on the temperature of the object. As the temperature increases, the peak intensity of the radiation shifts to shorter wavelengths, resulting in a change in color from red to orange, yellow, white, and eventually blue at very high temperatures.
    
    Black body radiation is a fundamental concept in physics and has significant applications in various fields, including astrophysics, thermodynamics, and quantum mechanics. It played a crucial role in the development of quantum theory and understanding the behavior of light and matter.
    
    
    > Entering new MultiPromptChain chain...
    math: {'input': 'what is 2 + 2'}
    > Finished chain.
    Thank you for your kind words! As a mathematician, I am happy to help with any math questions, no matter how simple or complex they may be.
    
    The question you've asked is a basic addition problem: "What is 2 + 2?" To solve this, we can simply add the two numbers together:
    
    2 + 2 = 4
    
    Therefore, the answer to the question "What is 2 + 2?" is 4.
    
    
    > Entering new MultiPromptChain chain...
    None: {'input': 'Why does every cell in our body contain DNA?'}
    > Finished chain.
    Every cell in our body contains DNA because DNA is the genetic material that carries the instructions for the development, functioning, and reproduction of all living organisms. DNA contains the information necessary for the synthesis of proteins, which are essential for the structure and function of cells. It serves as a blueprint for the production of specific proteins that determine the characteristics and traits of an organism. Additionally, DNA is responsible for the transmission of genetic information from one generation to the next during reproduction. Therefore, every cell in our body contains DNA to ensure the proper functioning and continuity of life.
