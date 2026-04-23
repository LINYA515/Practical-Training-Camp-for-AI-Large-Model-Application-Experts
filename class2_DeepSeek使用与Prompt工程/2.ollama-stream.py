import requests
import json


def query_ollama(prompt, model="deepseek-r1:1.5b"):
    url = "http://localhost:11434/api/generate"
    data = {
        "model": model,
        "prompt": prompt,
        "stream": True  # 开启流式响应
    }

    # 发送流式请求
    with requests.post(url, json=data, stream=True) as response:
        if response.status_code != 200:
            raise Exception(f"API 请求失败: {response.text}")

        # 逐行读取并实时输出
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line)
                print(chunk["response"], end="", flush=True)

                # 结束标记
                if chunk.get("done"):
                    print()
                    return chunk.get("response", "")


# 直接调用
response = query_ollama("你好，请介绍一下你自己。证明11+11的十六进制计算并给出过程")