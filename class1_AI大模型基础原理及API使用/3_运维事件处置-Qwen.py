import os
import dashscope

# ===================== 配置（环境变量读取，不动） =====================
api_key = os.environ.get('DASHSCOPE_API_KEY')
dashscope.api_key = api_key

# 模型使用你要求的 qwen-max
MODEL_NAME = "qwen-max"
# ====================================================================

# 调用大模型函数（通用、稳定）
def get_llm_analysis(messages):
    response = dashscope.Generation.call(
        model=MODEL_NAME,
        messages=messages,
        result_format='message'
    )
    return response.output.choices[0].message.content


# ===================== 你的运维告警案例 =====================
# 1. 输入真实告警信息
alarm_content = """
告警:数据库连接数超过设定阈值
时间:2024-08-03 15:30:00
"""

# 2. 系统提示词：让大模型扮演运维分析师
system_prompt = """
你是一名专业的运维事件分析师。
请根据告警信息，按照标准运维流程进行分析：

分析内容必须包含：
1. 告警对象
2. 异常模式
3. 建议获取的实时监控数据（连接数、CPU、内存等）
4. 历史数据对比分析方法
5. 潜在原因识别（程序异常、大量请求、连接泄漏等）
6. 初步处置建议

语言简洁、专业、可直接用于运维工单。
"""

# 3. 构造对话
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"请分析这条运维告警：\n{alarm_content}"}
]


# ===================== 执行分析 =====================
print("===== 运维告警智能分析结果 =====")
result = get_llm_analysis(messages)
print(result)