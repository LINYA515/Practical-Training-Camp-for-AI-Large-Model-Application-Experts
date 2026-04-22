import os
import dashscope

# 从环境变量读取 API Key（你已配置，无需修改）
api_key = os.environ.get('DASHSCOPE_API_KEY')
dashscope.api_key = api_key

# 模型切换为 qwen-max
MODEL_NAME = "qwen-max"

# 封装大模型调用函数
def get_response(messages):
    response = dashscope.Generation.call(
        model=MODEL_NAME,
        messages=messages,
        result_format='message'
    )
    return response.output.choices[0].message.content

# ===================== 天气查询 =====================
# 修改这里查询不同城市
city = "北京"

# 系统提示词
system_prompt = """
你是一个专业的天气查询助手，回答简洁清晰。
格式：城市 + 天气状况 + 温度 + 简要建议
不要多余内容。
"""

# 构造对话
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"查询{city}今天的天气"}
]

# 调用并输出
result = get_response(messages)
print("天气查询结果：")
print(result)