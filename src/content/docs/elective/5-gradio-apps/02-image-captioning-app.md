---
title: "Chapter 2: Image captioning app"
description: "This chapter shows how to build a Gradio image captioning app and how to connect it to a vision model."
---

## Chapter 2: Image captioning app 🖼️📝

Load the HF API key and the related Python libraries.

```python
import os
import io
import IPython.display
from PIL import Image
import base64 
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
hf_api_key = os.environ['HF_API_KEY']
```

```python
# Helper functions
import requests, json

#Image-to-text endpoint
def get_completion(inputs, parameters=None, ENDPOINT_URL=os.environ['HF_API_ITT_BASE']): 
    headers = {
      "Authorization": f"Bearer {hf_api_key}",
      "Content-Type": "application/json"
    }
    data = { "inputs": inputs }
    if parameters is not None:
        data.update({"parameters": parameters})
    response = requests.request("POST",
                                ENDPOINT_URL,
                                headers=headers,
                                data=json.dumps(data))
    return json.loads(response.content.decode("utf-8"))
```

This course uses models that need technical setup, so we use SiliconFlow as a domestic solution. The following code differs from the existing code in the project (we keep the original code). You can also run it locally.

```python
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import re
import base64
import os
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI
import imghdr
import IPython.display
from PIL import Image
from enum import Enum
```

```python
loaded = load_dotenv(find_dotenv(), override=True)
# Get the OpenAI API Key from an environment variable, or set it directly
API_KEY = os.getenv("API_KEY")

# If you use the official API, just use https://api.siliconflow.cn/v1.
BASE_URL = "https://api.siliconflow.cn/v1"

# An OpenAI instance based on openai
openai_client = OpenAI(api_key=API_KEY, base_url=BASE_URL, max_retries=3)
```

```python
# Helper functions
def image_to_base64(image_path):
    """
    Convert the image at the given path to a Base64 encoded string.

    :param image_path: the path of the image file
    :return: the Base64 encoded string of the image, or None if an exception occurs
    """
    try:
        with open(image_path, "rb") as image_file:
            # Read the contents of the image file
            image_data = image_file.read()
            # Convert the image contents to Base64 encoding
            base64_encoded = base64.b64encode(image_data).decode('utf-8')
            return base64_encoded
    except Exception as e:
        print(f"Error while converting image to Base64 encoding: {e}")
        return None

def get_image_mime_type(image_path):
    """
    Get the MIME type of the image.

    :param image_path: the path of the image file
    :return: the MIME type of the image, or 'jpeg' if it cannot be recognized
    """
    image_type = imghdr.what(image_path)
    if image_type:
        return f"image/{image_type}"
    return "image/jpeg"
```

```python
class InputImageType(Enum):
    IMAGE_URL = 'IMAGE_URL'
    IMAGE_BASE64 = 'IMAGE_BASE64'
    IMAGE_FILE = 'IMAGE_FILE'

def get_completion(input_image_type, image_input, text_input=None, model_endpoint="Qwen/Qwen2.5-VL-72B-Instruct"):
    """
    Extract text information from an image.
    :param image_input: the image input, which can be an image path or an image URL
    :param text_input: the text input
    :param model_endpoint: the model name
    """
    text_input = text_input or "请用一段文字描述这张图片。"  # "Please describe this image in one paragraph."

    image_info = {
        "type": "image_url",
        "image_url": {
            "type": "image_url",
            "image_url": {
                "url": "URL_ADDRESS",
                "detail": "auto"
            }
        }
    }

    if input_image_type == InputImageType.IMAGE_FILE:
        # An image file was passed in
        base64_image = image_to_base64(image_input)
        # Get the MIME type of the image
        mime_type = get_image_mime_type(image_input)
        image_info = {
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{base64_image}",
                "detail": "auto"
            }
        }
    if input_image_type == InputImageType.IMAGE_URL:
        # An image URL was passed in
        image_info = {
            "type": "image_url",
            "image_url": {
                "url": image_input,
                "detail": "auto"
            }
        }
    if input_image_type == InputImageType.IMAGE_BASE64:
        # The base64 encoding of an image was passed in
        image_info = {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{image_input}",
                "detail": "auto"
            }
        }

    # Build the message that contains the image information
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": text_input
                },
                image_info
            ]
        }
    ]

    response = openai_client.chat.completions.create(model=model_endpoint,
                                                     messages=messages,
                                                     n=1, temperature=0, seed=42,
                                                     presence_penalty=0, frequency_penalty=0,
                                                     max_tokens=4096
                                                     )

    return response.choices[0].message.content.strip()
```

## 1. Build an image caption app

Here we use an [Inference Endpoint](https://huggingface.co/inference-endpoints) for "Salesforce/blip-image-caption-base", a 14M parameter image captioning model.

If you run locally instead of from the API, the code needs small changes. You can look at the [Pipelines](https://huggingface.co/docs/transformers/main_classes/pipelines) documentation page.

Here the author chooses a local model. Model download address: https://huggingface.co/Salesforce/blip-image-captioning-base

```python
# Import the required libraries
from transformers import pipeline

# Create an image captioning pipeline using the pretrained model "Salesforceblip-image-captioning-base"
get_completion = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")

# Define a function to generate an image caption
def generate_image_caption(input):
    # Use the pipeline to generate an image caption
    output = get_completion(input)
    # Return the generated image caption
    return output[0]['generated_text']
```

This is a free image website (needs a little magic~): https://free-images.com/

```python
# Image URL
image_url = "https://free-images.com/sm/9596/dog_animal_greyhound_983023.jpg"
# # Display the image
display(IPython.display.Image(url=image_url))
# Create an image captioning pipeline using the pretrained model "Salesforceblip-image-captioning-base"
get_completion(image_url)
```

The following code differs from the existing code in the project (we keep the original code). You can also run it locally.

```python
# Image URL
image_url = "https://free-images.com/sm/9596/dog_animal_greyhound_983023.jpg"
# Display the image
display(IPython.display.Image(url=image_url))
content = "生成10个字以内的标题。"  # "Generate a caption in 10 characters or fewer."

print("图片描述：", get_completion(InputImageType.IMAGE_URL, image_url))  # "Image description:"
print("图片标题：", get_completion(InputImageType.IMAGE_URL, image_url, content))  # "Image caption:"
```

## 2. Image caption app with `gr.Interface()`

### 2.1 Parameter reference

- fn=captioner: this is the function that processes the input, the image caption generation function captioner.
- inputs=[gr.Image(label="Upload image", type="pil")]: this defines the input part. It uses the gr.Image widget to let the user upload an image. The label parameter sets the label of the input widget, and the type parameter sets the input type to a PIL image.
- outputs=[gr.Textbox(label="Caption")]: this defines the output part. It uses the gr.Textbox widget to show the generated image caption. The label parameter sets the label of the output widget.
- title="Image Captioning with BLIP": this is the title of the interface, shown at the top of the interface.
- description="Caption any image using the BLIP model": this is the description of the interface, which gives more information about what the interface does.
- allow_flagging="never": this disables flagging, so the option to flag inappropriate content never shows.
- examples=[...]: this gives a set of example image file names to show what the interface can do. The user can pick an image from these examples to see the generated caption.

```python
# Import the required libraries
import base64
import io

import gradio as gr
import requests
from PIL import Image
```

```python
# Convert a PIL image to a base64 encoded string
def image_to_base64_str(pil_image):
    byte_arr = io.BytesIO()
    pil_image.save(byte_arr, format='PNG')
    byte_arr = byte_arr.getvalue()
    return str(base64.b64encode(byte_arr).decode('utf-8'))

# Get an image from a URL
def get_image_from_url(image_url):
    try:
        response = requests.get(image_url)
        response.raise_for_status()
        return Image.open(io.BytesIO(response.content))
    except Exception as e:
        print(f"Failed to get the image: {e}")
        return None

# Image caption generation function, changed to support both image files and image URLs
def captioner(image, image_url, prompt):
    if image and image_url:
        return "请上传图片或输入图片URL，不要同时上传", None  # "Please upload an image or enter an image URL, not both."
    if image:
        # Handle the uploaded image file
        base64_image = image_to_base64_str(image)
        display_image = image
        result = get_completion(InputImageType.IMAGE_BASE64, base64_image, text_input=prompt)
    elif image_url:
        # Handle the image URL
        pil_image = get_image_from_url(image_url)
        if pil_image:
            display_image = pil_image
        else:
            return "无法获取图片，请检查URL", None  # "Cannot get the image, please check the URL."
        result = get_completion(InputImageType.IMAGE_URL, image_url, text_input=prompt)
    else:
        return "请上传图片或输入图片URL", None  # "Please upload an image or enter an image URL."

    return result, display_image

# Close any previous Gradio interface
gr.close_all()

# Create the Gradio interface, which takes an uploaded image and shows the caption
demo = gr.Interface(
    fn=captioner,  # Specify the function used to process the input
    inputs=[
        gr.Image(label="上传图片（Image upload）", type="pil"),
        gr.Textbox(label="图片URL（Image URL）", placeholder="请输入图片URL地址"),
        gr.Textbox(label="提示词（Prompt）", placeholder="请输入提示词")
    ],  # Input settings, which allow an image upload and an image URL
    outputs=[
        gr.Textbox(label="Caption"),
        gr.Image(label="Displayed Image", type="pil")
    ],  # Output settings, which show the generated caption and the displayed image
    title="Image Captioning with BLIP",  # Interface title
    description="Caption any image using the BLIP model",  # Interface description
    flagging_mode="never",  # Disable flagging
)

# Launch the interface in sharing mode, so other users can access it
demo.launch(share=True)
```

![image.png](/images/nb/5-gradio-apps/2-1.webp)

```python
gr.close_all()
```
