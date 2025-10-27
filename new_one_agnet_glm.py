import pandas as pd
import os
from openai import OpenAI

#连接api
client = OpenAI(
    api_key="",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
data = pd.read_excel('C:/Users/Admin/Desktop/glm.xlsx')


for i in range(data.index.size):
    Q = data.iloc[i,0]
    print(Q)
    messages = [{"role": "user", "content": Q + "回答300-500字"}]
    completion = client.chat.completions.create(
        model="glm-4.5",
        messages=messages,
        extra_body={"enable_thinking": False},
        stream=True,
        stream_options={
            "include_usage": True
        },
    )
    # reasoning_content = ""  # 完整思考过程
    answer_content = ""  # 完整回复
    # is_answering = False  # 是否进入回复阶段
    is_answering = True  # 是否进入回复阶段
    # print("\n" + "=" * 20 + "思考过程" + "=" * 20 + "\n")
    for chunk in completion:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        # 只收集思考内容
        # if hasattr(delta, "reasoning_content") and delta.reasoning_content is not None:
        #     if not is_answering:
        #         print(delta.reasoning_content, end="", flush=True)
        #     reasoning_content += delta.reasoning_content
        # 收到content，开始进行回复
        if hasattr(delta, "content") and delta.content:
            # if not is_answering:
            #     print("\n" + "=" * 20 + "完整回复" + "=" * 20 + "\n")
            #     is_answering = True
            print(delta.content, end="", flush=True)
            answer_content += delta.content
    data.iloc[i,1] = answer_content
    # print(data.iloc[i,1])
    data.to_excel('C:/Users/Admin/Desktop/glm.xlsx', index=False)



