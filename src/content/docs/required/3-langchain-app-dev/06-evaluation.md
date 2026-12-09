---
title: "Chapter 6: Evaluation"
description: "How to evaluate an LLM question-answering app with test sets, debug output, and an LLM judge."
---

# Chapter 6: Evaluation

Evaluation is a key part of checking the question-answering quality of a language model. Evaluation can check how well a language model answers questions on different documents and find its weak points. You can also compare different models and choose the best system. Also, regular evaluation can check for a drop in model quality. Evaluation usually has two goals:

- Check whether the LLM app meets the acceptance standard.
- Analyze the effect of a change on the LLM app performance.

The basic idea is to use the language model itself and the chain itself to help evaluate other language models, chains, and applications. We still use the document question-answering app from the last chapter as the example. In this chapter we discuss how to handle and think about evaluation in LangChain.

## 1. Create the LLM app

First, build an LLM document question-answering app in the LangChain chain style.

```python
from langchain.chains import RetrievalQA #retrieval QA chain, retrieves over documents
from langchain.chat_models import ChatOpenAI #openai model
from langchain.document_loaders import CSVLoader #document loader, stores in csv format
from langchain.indexes import VectorstoreIndexCreator #import the vector store index creator
from langchain.vectorstores import DocArrayInMemorySearch #vector store
#Load the Chinese data
file = '../data/product_data.csv'
loader = CSVLoader(file_path=file)
data = loader.load()

#View the data
import pandas as pd
test_data = pd.read_csv(file,skiprows=0)
display(test_data.head())
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>product_name</th>
      <th>description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>全自动咖啡机</td>
      <td>规格:\n大型 - 尺寸：13.8'' x 17.3''。\n中型 - 尺寸：11.5'' ...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>电动牙刷</td>
      <td>规格:\n一般大小 - 高度：9.5''，宽度：1''。\n\n为什么我们热爱它:\n我们的...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>橙味维生素C泡腾片</td>
      <td>规格:\n每盒含有20片。\n\n为什么我们热爱它:\n我们的橙味维生素C泡腾片是快速补充维...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>无线蓝牙耳机</td>
      <td>规格:\n单个耳机尺寸：1.5'' x 1.3''。\n\n为什么我们热爱它:\n这款无线蓝...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>瑜伽垫</td>
      <td>规格:\n尺寸：24'' x 68''。\n\n为什么我们热爱它:\n我们的瑜伽垫拥有出色的...</td>
    </tr>
  </tbody>
</table>
</div>

```python
# Create the given vector store class. After creation, we call it from the loader, loading through the document loader list

index = VectorstoreIndexCreator(
    vectorstore_cls=DocArrayInMemorySearch
).from_loaders([loader])

#Create a retrieval QA chain by giving the language model, chain type, retriever, and the verbosity we want to print
llm = ChatOpenAI(temperature = 0.0)
qa = RetrievalQA.from_chain_type(
    llm=llm, 
    chain_type="stuff", 
    retriever=index.vectorstore.as_retriever(), 
    verbose=True,
    chain_type_kwargs = {
        "document_separator": "<<<<>>>>>"
    }
)
```

The main function and role of the code above were explained in the last chapter, so we do not repeat them here.

### 1.1 Set up the test data

Let us look at the information in the `data` generated after loading with the document loader CSVLoad. Here we take the ninth and tenth pieces of data in `data` and look at their main content:

The tenth piece of data:

```python
data[10]
```

    Document(page_content="product_name: 高清电视机\ndescription: 规格:\n尺寸：50''。\n\n为什么我们热爱它:\n我们的高清电视机拥有出色的画质和强大的音效，带来沉浸式的观看体验。\n\n材质与护理:\n使用干布清洁。\n\n构造:\n由塑料、金属和电子元件制成。\n\n其他特性:\n支持网络连接，可以在线观看视频。\n配备遥控器。\n在韩国制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。", metadata={'source': '../data/product_data.csv', 'row': 10})

The eleventh piece of data:

```python
data[11]
```

    Document(page_content="product_name: 旅行背包\ndescription: 规格:\n尺寸：18'' x 12'' x 6''。\n\n为什么我们热爱它:\n我们的旅行背包拥有多个实用的内外袋，轻松装下您的必需品，是短途旅行的理想选择。\n\n材质与护理:\n可以手洗，自然晾干。\n\n构造:\n由防水尼龙制成。\n\n其他特性:\n附带可调节背带和安全锁。\n在中国制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。", metadata={'source': '../data/product_data.csv', 'row': 11})

The first document above has a high-definition TV, and the second document has a travel backpack. From these details, we can create some example queries and answers.

### 1.2 Create test data by hand

Note that our document here is a csv file, so the document loader we use is CSVLoader. CSVLoader splits each row of data in a csv file. So the content we see in data[10], data[11] is the content of the tenth and eleventh pieces of data in the csv file. Next, from these two pieces of data we set two "question-answer pairs" by hand. Each "question-answer pair" holds one query and one answer:

```python
examples = [
    {
        "query": "高清电视机怎么进行护理？",
        "answer": "使用干布清洁。"
    },
    {
        "query": "旅行背包有内外袋吗？",
        "answer": "有。"
    }
]
```

### 1.3 Generate test cases with an LLM

In the earlier content, we built the test dataset by hand. For example, we created 10 questions and 10 answers by hand, then let the LLM answer the 10 questions, then compared the LLM answers with our prepared answers, and finally graded the LLM. The evaluation flow is about that. But there is a problem: we need to create the whole question set and answer set by hand, which takes a lot of time and labor. Is there a way to create many question-answer test sets automatically? Of course there is. Today we introduce the Langchain method: `QAGenerateChain`. We can use `QAGenerateChain` to create a question-answer set for our documents automatically.

Because the `PROMPT` used in the `QAGenerateChain` class is in English, we inherit from the `QAGenerateChain` class and add "请使用中文输出" (please output in Chinese) to the `PROMPT`. Below is the source code of the `QAGenerateChain` class in the `generate_chain.py` file.

```python
from langchain.evaluation.qa import QAGenerateChain #import the QA generate chain. It takes documents and creates one question-answer pair from each document

# Below is the source code from langchain.evaluation.qa.generate_prompt, with "请使用中文输出" added at the end of the template
from langchain.output_parsers.regex import RegexParser
from langchain.prompts import PromptTemplate
from langchain.base_language import BaseLanguageModel
from typing import Any

template = """You are a teacher coming up with questions to ask on a quiz. 
Given the following document, please generate a question and answer based on that document.

Example Format:
<Begin Document>
...
<End Document>
QUESTION: question here
ANSWER: answer here

These questions should be detailed and be based explicitly on information in the document. Begin!

<Begin Document>
{doc}
<End Document>
请使用中文输出
"""
output_parser = RegexParser(
    regex=r"QUESTION: (.*?)\nANSWER: (.*)", output_keys=["query", "answer"]
)
PROMPT = PromptTemplate(
    input_variables=["doc"], template=template, output_parser=output_parser
)

# Inherit from QAGenerateChain
class ChineseQAGenerateChain(QAGenerateChain):
    """LLM Chain specifically for generating examples for question answering."""

    @classmethod
    def from_llm(cls, llm: BaseLanguageModel, **kwargs: Any) -> QAGenerateChain:
        """Load QA Generate Chain from LLM."""
        return cls(llm=llm, prompt=PROMPT, **kwargs)

example_gen_chain = ChineseQAGenerateChain.from_llm(ChatOpenAI())#create this chain by passing the chat open AI language model
new_examples = example_gen_chain.apply([{"doc": t} for t in data[:5]]) 

#View the example data
new_examples 
```

    [{'qa_pairs': {'query': '这款全自动咖啡机的尺寸是多少？',
       'answer': "大型尺寸为13.8'' x 17.3''，中型尺寸为11.5'' x 15.2''。"}},
     {'qa_pairs': {'query': '这款电动牙刷的规格是什么？', 'answer': "一般大小 - 高度：9.5''，宽度：1''。"}},
     {'qa_pairs': {'query': '这种产品的名称是什么？', 'answer': '这种产品的名称是橙味维生素C泡腾片。'}},
     {'qa_pairs': {'query': '这款无线蓝牙耳机的尺寸是多少？',
       'answer': "该无线蓝牙耳机的尺寸为1.5'' x 1.3''。"}},
     {'qa_pairs': {'query': '这款瑜伽垫的尺寸是多少？', 'answer': "这款瑜伽垫的尺寸是24'' x 68''。"}}]

In the code above, we created a `QAGenerateChain`, then applied the apply method of `QAGenerateChain` to the first 5 pieces of data in data to create 5 "question-answer pairs". Because creating the question set is done automatically by an LLM, it involves token cost. So here, for the demo, we only create question sets for the first 5 pieces of data in data.

```python
new_examples[0]
```

    {'qa_pairs': {'query': '这款全自动咖啡机的尺寸是多少？',
      'answer': "大型尺寸为13.8'' x 17.3''，中型尺寸为11.5'' x 15.2''。"}}

Source data:

```python
data[0]
```

    Document(page_content="product_name: 全自动咖啡机\ndescription: 规格:\n大型 - 尺寸：13.8'' x 17.3''。\n中型 - 尺寸：11.5'' x 15.2''。\n\n为什么我们热爱它:\n这款全自动咖啡机是爱好者的理想选择。 一键操作，即可研磨豆子并沏制出您喜爱的咖啡。它的耐用性和一致性使它成为家庭和办公室的理想选择。\n\n材质与护理:\n清洁时只需轻擦。\n\n构造:\n由高品质不锈钢制成。\n\n其他特性:\n内置研磨器和滤网。\n预设多种咖啡模式。\n在中国制造。\n\n有问题？ 请随时联系我们的客户服务团队，他们会解答您的所有问题。", metadata={'source': '../data/product_data.csv', 'row': 0})

### 1.4 Combine the test set

Remember the two question sets we created by hand earlier? Now we need to merge the question set created by hand into the question set created by `QAGenerateChain`. This way the answer set has both examples created by hand and examples created automatically by the llm, which makes our test set more complete.

Next we need to let the document question-answering chain `qa` created earlier answer the questions in this test set. Let us see how the LLM answers:

```python
examples += [ v for item in new_examples for k,v in item.items()]
qa.run(examples[0]["query"])
```

    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.

    '高清电视机的护理非常简单。您只需要使用干布清洁即可。避免使用湿布或化学清洁剂，以免损坏电视机的表面。'

Here we see `qa` answered question 0: "高清电视机怎么进行护理？" (how do you care for the high-definition TV?). Question 0 here is the first question we created by hand, and the answer we created by hand is: "使用干布清洁。" (clean with a dry cloth). Here we find the question-answering chain `qa` also answers "您只需要使用干布清洁即可" (you only need to clean with a dry cloth). It just adds one extra sentence to our answer: "高清电视机的护理非常简单。您只需要使用干布清洁即可。避免使用湿布或化学清洁剂，以免损坏电视机的表面。" (Caring for the high-definition TV is very simple. You only need to clean with a dry cloth. Avoid wet cloths or chemical cleaners, so you do not damage the TV surface.)

## 2. Manual evaluation

Do you want to know how `qa` found the answer to the question? Let us turn on `debug` and see how `qa` found the answer!

```python
import langchain
langchain.debug = True

#Run the same example as above again, and you can see it starts printing more information
qa.run(examples[0]["query"])
```

    [chain/start] [1:chain:RetrievalQA] Entering Chain run with input:
    {
      "query": "高清电视机怎么进行护理？"
    }
    [chain/start] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain] Entering Chain run with input:
    [inputs]
    [chain/start] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain > 4:chain:LLMChain] Entering Chain run with input:
    {
      "question": "高清电视机怎么进行护理？",
      "context": "product_name: 高清电视机\ndescription: 规格:\n尺寸：50''。\n\n为什么我们热爱它:\n我们的高清电视机拥有出色的画质和强大的音效，带来沉浸式的观看体验。\n\n材质与护理:\n使用干布清洁。\n\n构造:\n由塑料、金属和电子元件制成。\n\n其他特性:\n支持网络连接，可以在线观看视频。\n配备遥控器。\n在韩国制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。<<<<>>>>>product_name: 空气净化器\ndescription: 规格:\n尺寸：15'' x 15'' x 20''。\n\n为什么我们热爱它:\n我们的空气净化器采用了先进的HEPA过滤技术，能有效去除空气中的微粒和异味，为您提供清新的室内环境。\n\n材质与护理:\n清洁时使用干布擦拭。\n\n构造:\n由塑料和电子元件制成。\n\n其他特性:\n三档风速，附带定时功能。\n在德国制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。<<<<>>>>>product_name: 宠物自动喂食器\ndescription: 规格:\n尺寸：14'' x 9'' x 15''。\n\n为什么我们热爱它:\n我们的宠物自动喂食器可以定时定量投放食物，让您无论在家或外出都能确保宠物的饮食。\n\n材质与护理:\n可用湿布清洁。\n\n构造:\n由塑料和电子元件制成。\n\n其他特性:\n配备LCD屏幕，操作简单。\n可以设置多次投食。\n在美国制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。<<<<>>>>>product_name: 玻璃保护膜\ndescription: 规格:\n适用于各种尺寸的手机屏幕。\n\n为什么我们热爱它:\n我们的玻璃保护膜可以有效防止手机屏幕刮伤和破裂，而且不影响触控的灵敏度。\n\n材质与护理:\n使用干布擦拭。\n\n构造:\n由高强度的玻璃材料制成。\n\n其他特性:\n安装简单，适合自行安装。\n在日本制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。"
    }
    [llm/start] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain > 4:chain:LLMChain > 5:llm:ChatOpenAI] Entering LLM run with input:
    {
      "prompts": [
        "System: Use the following pieces of context to answer the users question. \nIf you don't know the answer, just say that you don't know, don't try to make up an answer.\n----------------\nproduct_name: 高清电视机\ndescription: 规格:\n尺寸：50''。\n\n为什么我们热爱它:\n我们的高清电视机拥有出色的画质和强大的音效，带来沉浸式的观看体验。\n\n材质与护理:\n使用干布清洁。\n\n构造:\n由塑料、金属和电子元件制成。\n\n其他特性:\n支持网络连接，可以在线观看视频。\n配备遥控器。\n在韩国制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。<<<<>>>>>product_name: 空气净化器\ndescription: 规格:\n尺寸：15'' x 15'' x 20''。\n\n为什么我们热爱它:\n我们的空气净化器采用了先进的HEPA过滤技术，能有效去除空气中的微粒和异味，为您提供清新的室内环境。\n\n材质与护理:\n清洁时使用干布擦拭。\n\n构造:\n由塑料和电子元件制成。\n\n其他特性:\n三档风速，附带定时功能。\n在德国制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。<<<<>>>>>product_name: 宠物自动喂食器\ndescription: 规格:\n尺寸：14'' x 9'' x 15''。\n\n为什么我们热爱它:\n我们的宠物自动喂食器可以定时定量投放食物，让您无论在家或外出都能确保宠物的饮食。\n\n材质与护理:\n可用湿布清洁。\n\n构造:\n由塑料和电子元件制成。\n\n其他特性:\n配备LCD屏幕，操作简单。\n可以设置多次投食。\n在美国制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。<<<<>>>>>product_name: 玻璃保护膜\ndescription: 规格:\n适用于各种尺寸的手机屏幕。\n\n为什么我们热爱它:\n我们的玻璃保护膜可以有效防止手机屏幕刮伤和破裂，而且不影响触控的灵敏度。\n\n材质与护理:\n使用干布擦拭。\n\n构造:\n由高强度的玻璃材料制成。\n\n其他特性:\n安装简单，适合自行安装。\n在日本制造。\n\n有问题？请随时联系我们的客户服务团队，他们会解答您的所有问题。\nHuman: 高清电视机怎么进行护理？"
      ]
    }
    [llm/end] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain > 4:chain:LLMChain > 5:llm:ChatOpenAI] [2.86s] Exiting LLM run with output:
    {
      "generations": [
        [
          {
            "text": "高清电视机的护理非常简单。您只需要使用干布清洁即可。避免使用湿布或化学清洁剂，以免损坏电视机的表面。",
            "generation_info": {
              "finish_reason": "stop"
            },
            "message": {
              "lc": 1,
              "type": "constructor",
              "id": [
                "langchain",
                "schema",
                "messages",
                "AIMessage"
              ],
              "kwargs": {
                "content": "高清电视机的护理非常简单。您只需要使用干布清洁即可。避免使用湿布或化学清洁剂，以免损坏电视机的表面。",
                "additional_kwargs": {}
              }
            }
          }
        ]
      ],
      "llm_output": {
        "token_usage": {
          "prompt_tokens": 823,
          "completion_tokens": 58,
          "total_tokens": 881
        },
        "model_name": "gpt-3.5-turbo"
      },
      "run": null
    }
    [chain/end] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain > 4:chain:LLMChain] [2.86s] Exiting Chain run with output:
    {
      "text": "高清电视机的护理非常简单。您只需要使用干布清洁即可。避免使用湿布或化学清洁剂，以免损坏电视机的表面。"
    }
    [chain/end] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain] [2.87s] Exiting Chain run with output:
    {
      "output_text": "高清电视机的护理非常简单。您只需要使用干布清洁即可。避免使用湿布或化学清洁剂，以免损坏电视机的表面。"
    }
    [chain/end] [1:chain:RetrievalQA] [3.26s] Exiting Chain run with output:
    {
      "result": "高清电视机的护理非常简单。您只需要使用干布清洁即可。避免使用湿布或化学清洁剂，以免损坏电视机的表面。"
    }

    '高清电视机的护理非常简单。您只需要使用干布清洁即可。避免使用湿布或化学清洁剂，以免损坏电视机的表面。'

We can see it first goes deep into the retrieval QA chain, then it enters some document chains. As said above, we are using the stuff method. Now we are passing this context, and you can see this context is created from the different documents we retrieved. So, in question answering, when a wrong result is returned, the language model itself is usually not the problem. The retrieval step is the problem. A careful look at the exact content of the question and the context can help debug the cause.

Then we can go down one more level and see the exact content that enters the language model, and OpenAI itself. Here we can see the full prompt passed. We have a system message with a description of the prompt used. This is the prompt used by the question-answering chain. We can see the prompt printed: use the following pieces of context to answer the user's question.

If you do not know the answer, just say you do not know. Do not try to make up an answer. Then we see a pile of the context inserted earlier. We can also see more information about the actual return type. We do not return only one answer. There is also token usage, so we can learn about the token usage.

Because this is a fairly simple chain, we can now see the final response returned to the user through the chain. In this part we mainly explained how to view and debug a single input to this chain.

## 3. Evaluate with an LLM

Let us briefly go over the question-answering evaluation flow:

- First, we used an LLM to build the question-answering test set automatically, with questions and standard answers.

- Then the same LLM tried to answer all the questions in the test set and got responses.

- Next, we need to evaluate whether the language model answers are correct. The neat part here is that we use another LLM chain to judge, so the LLM is both a "player" and a "referee".

In detail, the first language model answers the questions. The second language model chain judges the answers. Finally we can collect the judgment results and get the performance score of the language model on this task. Note that the language model chain that answers questions and the answer judgment chain are separate, with different duties. This avoids a model's subjective judgment of its own result.

In short, a language model can automatically do the whole flow: build the test set, answer questions, and judge answers. This makes the evaluation process more intelligent and automated. We only need to provide the documents and parse the final result.

```python
langchain.debug = False

#Create predictions for all the different examples
predictions = qa.apply(examples) 

# Evaluate the prediction results. Import the QA question-answering evaluation chain and create this chain with a language model.
from langchain.evaluation.qa import QAEvalChain #import the QA question-answering evaluation chain

#Evaluate by calling chatGPT
llm = ChatOpenAI(temperature=0)
eval_chain = QAEvalChain.from_llm(llm)

#Call evaluate on this chain to run the evaluation
graded_outputs = eval_chain.evaluate(examples, predictions)
```

    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.

```python
#We pass in the examples and predictions, get a pile of graded outputs, and loop over them to print the answers
for i, eg in enumerate(examples):
    print(f"Example {i}:")
    print("Question: " + predictions[i]['query'])
    print("Real Answer: " + predictions[i]['answer'])
    print("Predicted Answer: " + predictions[i]['result'])
    print("Predicted Grade: " + graded_outputs[i]['results'])
    print()
```

    Example 0:
    Question: 高清电视机怎么进行护理？
    Real Answer: 使用干布清洁。
    Predicted Answer: 高清电视机的护理非常简单。您只需要使用干布清洁即可。避免使用湿布或化学清洁剂，以免损坏电视机的表面。
    Predicted Grade: CORRECT
    
    Example 1:
    Question: 旅行背包有内外袋吗？
    Real Answer: 有。
    Predicted Answer: 是的，旅行背包有多个实用的内外袋，可以轻松装下您的必需品。
    Predicted Grade: CORRECT
    
    Example 2:
    Question: 这款全自动咖啡机的尺寸是多少？
    Real Answer: 大型尺寸为13.8'' x 17.3''，中型尺寸为11.5'' x 15.2''。
    Predicted Answer: 这款全自动咖啡机有两种尺寸可选：
    - 大型尺寸为13.8'' x 17.3''。
    - 中型尺寸为11.5'' x 15.2''。
    Predicted Grade: CORRECT
    
    Example 3:
    Question: 这款电动牙刷的规格是什么？
    Real Answer: 一般大小 - 高度：9.5''，宽度：1''。
    Predicted Answer: 这款电动牙刷的规格是：高度为9.5英寸，宽度为1英寸。
    Predicted Grade: CORRECT
    
    Example 4:
    Question: 这种产品的名称是什么？
    Real Answer: 这种产品的名称是橙味维生素C泡腾片。
    Predicted Answer: 这种产品的名称是儿童益智玩具。
    Predicted Grade: INCORRECT
    
    Example 5:
    Question: 这款无线蓝牙耳机的尺寸是多少？
    Real Answer: 该无线蓝牙耳机的尺寸为1.5'' x 1.3''。
    Predicted Answer: 这款无线蓝牙耳机的尺寸是1.5'' x 1.3''。
    Predicted Grade: CORRECT
    
    Example 6:
    Question: 这款瑜伽垫的尺寸是多少？
    Real Answer: 这款瑜伽垫的尺寸是24'' x 68''。
    Predicted Answer: 这款瑜伽垫的尺寸是24'' x 68''。
    Predicted Grade: CORRECT
    

From the returned result above, we can see that each question in the evaluation result holds four groups: `Question`, `Real Answer`, `Predicted Answer`, and `Predicted Grade`. `Real Answer` is the answer from the question-answering test set created earlier by `QAGenerateChain`. `Predicted Answer` is the answer given by our `qa` chain. The final `Predicted Grade` is answered by the `QAEvalChain` from the code above.

In this chapter, we learned the method to evaluate LLM question-answering automatically with the LangChain framework. Unlike the traditional way of preparing the evaluation set by hand and judging each question one by one, LangChain automates the whole evaluation flow. It can automatically build a test set that holds question-answer samples, then use a language model to produce replies for the test set automatically, and finally use another model chain to judge the accuracy of each answer automatically. **This fully automatic evaluation method clearly simplifies the evaluation and optimization process of a question-answering system. A developer does not need to prepare test cases by hand, and does not need to judge correctness one by one, which greatly improves work efficiency**.

With the automatic evaluation ability of LangChain, we can quickly evaluate how well a language model answers questions on different document sets, and can keep tuning the model with no manual work. This automatic evaluation method frees up our hands and lets us iterate and optimize the question-answering system performance more efficiently.

In short, automatic evaluation is a big advantage of the LangChain framework. It will greatly lower the barrier to question-answering system development, so anyone can easily train a powerful question-answering model.

## English version prompts

**1. Create the LLM app**

```python
from langchain.chains import RetrievalQA 
from langchain.chat_models import ChatOpenAI 
from langchain.document_loaders import CSVLoader 
from langchain.indexes import VectorstoreIndexCreator 
from langchain.vectorstores import DocArrayInMemorySearch 
from langchain.evaluation.qa import QAGenerateChain 
import pandas as pd

file = '../data/OutdoorClothingCatalog_1000.csv'
loader = CSVLoader(file_path=file)
data = loader.load()

test_data = pd.read_csv(file,skiprows=0,usecols=[1,2])
display(test_data.head())

llm = ChatOpenAI(temperature = 0.0)

index = VectorstoreIndexCreator(
    vectorstore_cls=DocArrayInMemorySearch
).from_loaders([loader])

qa = RetrievalQA.from_chain_type(
    llm=llm, 
    chain_type="stuff", 
    retriever=index.vectorstore.as_retriever(), 
    verbose=True,
    chain_type_kwargs = {
        "document_separator": "<<<<>>>>>"
    }
)

print(data[10],"\n")
print(data[11],"\n")

examples = [
    {
        "query": "Do the Cozy Comfort Pullover Set have side pockets?",
        "answer": "Yes"
    },
    {
        "query": "What collection is the Ultra-Lofty 850 Stretch Down Hooded Jacket from?",
        "answer": "The DownTek collection"
    }
]

example_gen_chain = QAGenerateChain.from_llm(ChatOpenAI())

from langchain.evaluation.qa import QAGenerateChain #import the QA generate chain. It takes documents and creates one question-answer pair from each document
example_gen_chain = QAGenerateChain.from_llm(ChatOpenAI())#create this chain by passing the chat open AI language model
new_examples = example_gen_chain.apply([{"doc": t} for t in data[:5]]) 

#View the example data
print(new_examples) 

examples += [ v for item in new_examples for k,v in item.items()]
qa.run(examples[0]["query"])
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>name</th>
      <th>description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Women's Campside Oxfords</td>
      <td>This ultracomfortable lace-to-toe Oxford boast...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Recycled Waterhog Dog Mat, Chevron Weave</td>
      <td>Protect your floors from spills and splashing ...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Infant and Toddler Girls' Coastal Chill Swimsu...</td>
      <td>She'll love the bright colors, ruffles and exc...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Refresh Swimwear, V-Neck Tankini Contrasts</td>
      <td>Whether you're going for a swim or heading out...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>EcoFlex 3L Storm Pants</td>
      <td>Our new TEK O2 technology makes our four-seaso...</td>
    </tr>
  </tbody>
</table>
</div>

    page_content=": 10\nname: Cozy Comfort Pullover Set, Stripe\ndescription: Perfect for lounging, this striped knit set lives up to its name. We used ultrasoft fabric and an easy design that's as comfortable at bedtime as it is when we have to make a quick run out.\n\nSize & Fit\n- Pants are Favorite Fit: Sits lower on the waist.\n- Relaxed Fit: Our most generous fit sits farthest from the body.\n\nFabric & Care\n- In the softest blend of 63% polyester, 35% rayon and 2% spandex.\n\nAdditional Features\n- Relaxed fit top with raglan sleeves and rounded hem.\n- Pull-on pants have a wide elastic waistband and drawstring, side pockets and a modern slim leg.\n\nImported." metadata={'source': '../data/OutdoorClothingCatalog_1000.csv', 'row': 10} 
    
    page_content=': 11\nname: Ultra-Lofty 850 Stretch Down Hooded Jacket\ndescription: This technical stretch down jacket from our DownTek collection is sure to keep you warm and comfortable with its full-stretch construction providing exceptional range of motion. With a slightly fitted style that falls at the hip and best with a midweight layer, this jacket is suitable for light activity up to 20° and moderate activity up to -30°. The soft and durable 100% polyester shell offers complete windproof protection and is insulated with warm, lofty goose down. Other features include welded baffles for a no-stitch construction and excellent stretch, an adjustable hood, an interior media port and mesh stash pocket and a hem drawcord. Machine wash and dry. Imported.' metadata={'source': '../data/OutdoorClothingCatalog_1000.csv', 'row': 11} 
    
    [{'qa_pairs': {'query': "What is the description of the Women's Campside Oxfords?", 'answer': "The description of the Women's Campside Oxfords is that they are an ultracomfortable lace-to-toe Oxford made of super-soft canvas. They have thick cushioning and quality construction, providing a broken-in feel from the first time they are worn."}}, {'qa_pairs': {'query': 'What are the dimensions of the small and medium sizes of the Recycled Waterhog Dog Mat, Chevron Weave?', 'answer': 'The dimensions of the small size of the Recycled Waterhog Dog Mat, Chevron Weave are 18" x 28". The dimensions of the medium size are 22.5" x 34.5".'}}, {'qa_pairs': {'query': "What are the features of the Infant and Toddler Girls' Coastal Chill Swimsuit, Two-Piece?", 'answer': "The swimsuit has bright colors, ruffles, and exclusive whimsical prints. It is made of four-way-stretch and chlorine-resistant fabric, which keeps its shape and resists snags. The fabric is UPF 50+ rated, providing the highest rated sun protection possible by blocking 98% of the sun's harmful rays. The swimsuit also has crossover no-slip straps and a fully lined bottom for a secure fit and maximum coverage."}}, {'qa_pairs': {'query': 'What is the fabric composition of the Refresh Swimwear, V-Neck Tankini Contrasts?', 'answer': 'The Refresh Swimwear, V-Neck Tankini Contrasts is made of 82% recycled nylon and 18% Lycra® spandex for the body, and 90% recycled nylon with 10% Lycra® spandex for the lining.'}}, {'qa_pairs': {'query': 'What is the fabric composition of the EcoFlex 3L Storm Pants?', 'answer': 'The EcoFlex 3L Storm Pants are made of 100% nylon, exclusive of trim.'}}]
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.

    'Yes, the Cozy Comfort Pullover Set does have side pockets.'

**2. Manual evaluation**

```python
import langchain
langchain.debug = True

#Run the same example as above again, and you can see it starts printing more information
qa.run(examples[0]["query"])

langchain.debug = False
```

    [chain/start] [1:chain:RetrievalQA] Entering Chain run with input:
    {
      "query": "Do the Cozy Comfort Pullover Set have side pockets?"
    }
    [chain/start] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain] Entering Chain run with input:
    [inputs]
    [chain/start] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain > 4:chain:LLMChain] Entering Chain run with input:
    {
      "question": "Do the Cozy Comfort Pullover Set have side pockets?",
      "context": ": 10\nname: Cozy Comfort Pullover Set, Stripe\ndescription: Perfect for lounging, this striped knit set lives up to its name. We used ultrasoft fabric and an easy design that's as comfortable at bedtime as it is when we have to make a quick run out.\n\nSize & Fit\n- Pants are Favorite Fit: Sits lower on the waist.\n- Relaxed Fit: Our most generous fit sits farthest from the body.\n\nFabric & Care\n- In the softest blend of 63% polyester, 35% rayon and 2% spandex.\n\nAdditional Features\n- Relaxed fit top with raglan sleeves and rounded hem.\n- Pull-on pants have a wide elastic waistband and drawstring, side pockets and a modern slim leg.\n\nImported.<<<<>>>>>: 73\nname: Cozy Cuddles Knit Pullover Set\ndescription: Perfect for lounging, this knit set lives up to its name. We used ultrasoft fabric and an easy design that's as comfortable at bedtime as it is when we have to make a quick run out. \n\nSize & Fit \nPants are Favorite Fit: Sits lower on the waist. \nRelaxed Fit: Our most generous fit sits farthest from the body. \n\nFabric & Care \nIn the softest blend of 63% polyester, 35% rayon and 2% spandex.\n\nAdditional Features \nRelaxed fit top with raglan sleeves and rounded hem. \nPull-on pants have a wide elastic waistband and drawstring, side pockets and a modern slim leg. \nImported.<<<<>>>>>: 151\nname: Cozy Quilted Sweatshirt\ndescription: Our sweatshirt is an instant classic with its great quilted texture and versatile weight that easily transitions between seasons. With a traditional fit that is relaxed through the chest, sleeve, and waist, this pullover is lightweight enough to be worn most months of the year. The cotton blend fabric is super soft and comfortable, making it the perfect casual layer. To make dressing easy, this sweatshirt also features a snap placket and a heritage-inspired Mt. Katahdin logo patch. For care, machine wash and dry. Imported.<<<<>>>>>: 265\nname: Cozy Workout Vest\ndescription: For serious warmth that won't weigh you down, reach for this fleece-lined vest, which provides you with layering options whether you're inside or outdoors.\nSize & Fit\nRelaxed Fit. Falls at hip.\nFabric & Care\nSoft, textured fleece lining. Nylon shell. Machine wash and dry. \nAdditional Features \nTwo handwarmer pockets. Knit side panels stretch for a more flattering fit. Shell fabric is treated to resist water and stains. Imported."
    }
    [llm/start] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain > 4:chain:LLMChain > 5:llm:ChatOpenAI] Entering LLM run with input:
    {
      "prompts": [
        "System: Use the following pieces of context to answer the users question. \nIf you don't know the answer, just say that you don't know, don't try to make up an answer.\n----------------\n: 10\nname: Cozy Comfort Pullover Set, Stripe\ndescription: Perfect for lounging, this striped knit set lives up to its name. We used ultrasoft fabric and an easy design that's as comfortable at bedtime as it is when we have to make a quick run out.\n\nSize & Fit\n- Pants are Favorite Fit: Sits lower on the waist.\n- Relaxed Fit: Our most generous fit sits farthest from the body.\n\nFabric & Care\n- In the softest blend of 63% polyester, 35% rayon and 2% spandex.\n\nAdditional Features\n- Relaxed fit top with raglan sleeves and rounded hem.\n- Pull-on pants have a wide elastic waistband and drawstring, side pockets and a modern slim leg.\n\nImported.<<<<>>>>>: 73\nname: Cozy Cuddles Knit Pullover Set\ndescription: Perfect for lounging, this knit set lives up to its name. We used ultrasoft fabric and an easy design that's as comfortable at bedtime as it is when we have to make a quick run out. \n\nSize & Fit \nPants are Favorite Fit: Sits lower on the waist. \nRelaxed Fit: Our most generous fit sits farthest from the body. \n\nFabric & Care \nIn the softest blend of 63% polyester, 35% rayon and 2% spandex.\n\nAdditional Features \nRelaxed fit top with raglan sleeves and rounded hem. \nPull-on pants have a wide elastic waistband and drawstring, side pockets and a modern slim leg. \nImported.<<<<>>>>>: 151\nname: Cozy Quilted Sweatshirt\ndescription: Our sweatshirt is an instant classic with its great quilted texture and versatile weight that easily transitions between seasons. With a traditional fit that is relaxed through the chest, sleeve, and waist, this pullover is lightweight enough to be worn most months of the year. The cotton blend fabric is super soft and comfortable, making it the perfect casual layer. To make dressing easy, this sweatshirt also features a snap placket and a heritage-inspired Mt. Katahdin logo patch. For care, machine wash and dry. Imported.<<<<>>>>>: 265\nname: Cozy Workout Vest\ndescription: For serious warmth that won't weigh you down, reach for this fleece-lined vest, which provides you with layering options whether you're inside or outdoors.\nSize & Fit\nRelaxed Fit. Falls at hip.\nFabric & Care\nSoft, textured fleece lining. Nylon shell. Machine wash and dry. \nAdditional Features \nTwo handwarmer pockets. Knit side panels stretch for a more flattering fit. Shell fabric is treated to resist water and stains. Imported.\nHuman: Do the Cozy Comfort Pullover Set have side pockets?"
      ]
    }
    [llm/end] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain > 4:chain:LLMChain > 5:llm:ChatOpenAI] [879.746ms] Exiting LLM run with output:
    {
      "generations": [
        [
          {
            "text": "Yes, the Cozy Comfort Pullover Set does have side pockets.",
            "generation_info": {
              "finish_reason": "stop"
            },
            "message": {
              "lc": 1,
              "type": "constructor",
              "id": [
                "langchain",
                "schema",
                "messages",
                "AIMessage"
              ],
              "kwargs": {
                "content": "Yes, the Cozy Comfort Pullover Set does have side pockets.",
                "additional_kwargs": {}
              }
            }
          }
        ]
      ],
      "llm_output": {
        "token_usage": {
          "prompt_tokens": 626,
          "completion_tokens": 14,
          "total_tokens": 640
        },
        "model_name": "gpt-3.5-turbo"
      },
      "run": null
    }
    [chain/end] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain > 4:chain:LLMChain] [880.5269999999999ms] Exiting Chain run with output:
    {
      "text": "Yes, the Cozy Comfort Pullover Set does have side pockets."
    }
    [chain/end] [1:chain:RetrievalQA > 3:chain:StuffDocumentsChain] [881.4499999999999ms] Exiting Chain run with output:
    {
      "output_text": "Yes, the Cozy Comfort Pullover Set does have side pockets."
    }
    [chain/end] [1:chain:RetrievalQA] [1.21s] Exiting Chain run with output:
    {
      "result": "Yes, the Cozy Comfort Pullover Set does have side pockets."
    }

**3. Evaluate with an LLM**

```python
langchain.debug = False

#Create predictions for all the different examples
predictions = qa.apply(examples) 

# Evaluate the prediction results. Import the QA question-answering evaluation chain and create this chain with a language model.
from langchain.evaluation.qa import QAEvalChain #import the QA question-answering evaluation chain

#Evaluate by calling chatGPT
llm = ChatOpenAI(temperature=0)
eval_chain = QAEvalChain.from_llm(llm)

#Call evaluate on this chain to run the evaluation
graded_outputs = eval_chain.evaluate(examples, predictions)

#We pass in the examples and predictions, get a pile of graded outputs, and loop over them to print the answers
for i, eg in enumerate(examples):
    print(f"Example {i}:")
    print("Question: " + predictions[i]['query'])
    print("Real Answer: " + predictions[i]['answer'])
    print("Predicted Answer: " + predictions[i]['result'])
    print("Predicted Grade: " + graded_outputs[i]['results'])
    print()
```

    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    
    
    > Entering new RetrievalQA chain...
    
    > Finished chain.
    Example 0:
    Question: Do the Cozy Comfort Pullover Set have side pockets?
    Real Answer: Yes
    Predicted Answer: Yes, the Cozy Comfort Pullover Set does have side pockets.
    Predicted Grade: CORRECT
    
    Example 1:
    Question: What collection is the Ultra-Lofty 850 Stretch Down Hooded Jacket from?
    Real Answer: The DownTek collection
    Predicted Answer: The Ultra-Lofty 850 Stretch Down Hooded Jacket is from the DownTek collection.
    Predicted Grade: CORRECT
    
    Example 2:
    Question: What is the description of the Women's Campside Oxfords?
    Real Answer: The description of the Women's Campside Oxfords is that they are an ultracomfortable lace-to-toe Oxford made of super-soft canvas. They have thick cushioning and quality construction, providing a broken-in feel from the first time they are worn.
    Predicted Answer: The description of the Women's Campside Oxfords is: "This ultracomfortable lace-to-toe Oxford boasts a super-soft canvas, thick cushioning, and quality construction for a broken-in feel from the first time you put them on."
    Predicted Grade: CORRECT
    
    Example 3:
    Question: What are the dimensions of the small and medium sizes of the Recycled Waterhog Dog Mat, Chevron Weave?
    Real Answer: The dimensions of the small size of the Recycled Waterhog Dog Mat, Chevron Weave are 18" x 28". The dimensions of the medium size are 22.5" x 34.5".
    Predicted Answer: The dimensions of the small size of the Recycled Waterhog Dog Mat, Chevron Weave are 18" x 28". The dimensions of the medium size are 22.5" x 34.5".
    Predicted Grade: CORRECT
    
    Example 4:
    Question: What are the features of the Infant and Toddler Girls' Coastal Chill Swimsuit, Two-Piece?
    Real Answer: The swimsuit has bright colors, ruffles, and exclusive whimsical prints. It is made of four-way-stretch and chlorine-resistant fabric, which keeps its shape and resists snags. The fabric is UPF 50+ rated, providing the highest rated sun protection possible by blocking 98% of the sun's harmful rays. The swimsuit also has crossover no-slip straps and a fully lined bottom for a secure fit and maximum coverage.
    Predicted Answer: The features of the Infant and Toddler Girls' Coastal Chill Swimsuit, Two-Piece are:
    
    - Bright colors and ruffles
    - Exclusive whimsical prints
    - Four-way-stretch and chlorine-resistant fabric
    - UPF 50+ rated fabric for sun protection
    - Crossover no-slip straps
    - Fully lined bottom for a secure fit and maximum coverage
    - Machine washable and line dry for best results
    - Imported
    Predicted Grade: CORRECT
    
    Example 5:
    Question: What is the fabric composition of the Refresh Swimwear, V-Neck Tankini Contrasts?
    Real Answer: The Refresh Swimwear, V-Neck Tankini Contrasts is made of 82% recycled nylon and 18% Lycra® spandex for the body, and 90% recycled nylon with 10% Lycra® spandex for the lining.
    Predicted Answer: The fabric composition of the Refresh Swimwear, V-Neck Tankini Contrasts is 82% recycled nylon with 18% Lycra® spandex for the body, and 90% recycled nylon with 10% Lycra® spandex for the lining.
    Predicted Grade: CORRECT
    
    Example 6:
    Question: What is the fabric composition of the EcoFlex 3L Storm Pants?
    Real Answer: The EcoFlex 3L Storm Pants are made of 100% nylon, exclusive of trim.
    Predicted Answer: The fabric composition of the EcoFlex 3L Storm Pants is 100% nylon, exclusive of trim.
    Predicted Grade: CORRECT
