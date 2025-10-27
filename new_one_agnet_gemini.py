import pandas as pd
from numpy.ma.core import shape
from google import genai
from google.genai import types
import numpy as np

client = genai.Client(
    api_key="",
    vertexai=True, # 优先使用vertexai协议访问，稳定性更高
    http_options={
        "base_url": "https://api.openai-proxy.org/google"
    },
)

data = pd.read_excel('C:/Users/Admin/Desktop/Gemini.xlsx')

for i in range(data.index.size):
    Q = data.iloc[i,0]
    print(Q)
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=Q + "回答500字",
        config=types.GenerateContentConfig()
    )
    print(response.text)
    data.iloc[i, 1] = response.text
    data.to_excel('C:/Users/Admin/Desktop/Gemini.xlsx', index=False)



