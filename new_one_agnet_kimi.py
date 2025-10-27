import pandas as pd
from numpy.ma.core import shape
from swarm import Swarm, Agent
# 利用OpenAI的接口（安装swarm时会自动下载），建立与ollama服务连接的客户端
from openai import OpenAI
import numpy as np

#连接api
openai_client = OpenAI(
    api_key="",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 实例化Swarm客户端
client = Swarm(openai_client)

data = pd.read_excel('C:/Users/Admin/Desktop/kimi.xlsx')

agent_bg = Agent(
    name="Agent bg",
    model="Moonshot-Kimi-K2-Instruct",
)

for i in range(data.index.size):
    Q = data.iloc[i,0]
    print(Q)

    response = client.run(
        agent=agent_bg,
        messages=[{"role": "user",
                   "content": Q}],
    )
    print("{}：{}".format(response.agent.name, response.messages[-1]["content"]))
    data.iloc[i, 1] = response.messages[-1]["content"]
    data.to_excel('C:/Users/Admin/Desktop/kimi.xlsx', index=False)



