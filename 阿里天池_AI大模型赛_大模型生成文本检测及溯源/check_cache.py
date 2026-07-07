"""检查服务器模型缓存并使用 roberta-large 重启"""
import paramiko, os, time

HOST, PORT, USER, PWD = "YOUR_SERVER_IP", 22, "root", "YOUR_PASSWORD"  # TODO: move to env vars
WORKDIR = "/root/autodl-tmp/ccks2026"
PY = "/root/miniconda3/bin/python"
BASE = os.path.dirname(os.path.abspath(__file__))

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PWD, timeout=15)
print("已连接")

def run(cmd):
    stdin, stdout, stderr = ssh.exec_command(cmd)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# 检查 HF 缓存
print("\n--- HF 缓存 ---")
out, _ = run("ls -la /root/.cache/huggingface/hub/ 2>/dev/null || ls -la /root/autodl-tmp/ccks2026/huggingface_cache/hub/ 2>/dev/null || echo 'no cache'")
print(out[:500])

# 检查已缓存的模型
print("\n--- 已缓存模型 ---")
out, _ = run("find /root -name 'config.json' -path '*huggingface*' 2>/dev/null | head -20")
print(out[:500] if out else "none")

# 测试 hf-mirror 网络
print("\n--- 网络测试 ---")
out, _ = run("curl -sI https://hf-mirror.com 2>&1 | head -5")
print(out)

ssh.close()
