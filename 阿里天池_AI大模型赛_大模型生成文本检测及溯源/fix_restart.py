"""检查缓存并切换到 roberta-large 启动训练"""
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

# 检查 roberta-large 是否在缓存
print("\n--- 检查 roberta-large 缓存 ---")
out, _ = run("find /root -name 'config.json' -path '*roberta*' 2>/dev/null | head -5")
if out:
    print("roberta-large 已缓存:")
    print(out)
else:
    print("roberta-large 未缓存, 需要下载")

# 更新 run.sh 使用 roberta-large
print("\n--- 用 roberta-large 启动训练 ---")
script = f"""#!/bin/bash
export HF_HOME={WORKDIR}/huggingface_cache
export HF_ENDPOINT=https://hf-mirror.com
cd {WORKDIR}
rm -f train.log
nohup {PY} -u train_predict_v2.py --model roberta-large > train.log 2>&1 &
echo "PID: $!"
"""
out, _ = run(f"cat > {WORKDIR}/run.sh << 'EOF'\n{script}\nEOF")
out, _ = run(f"chmod +x {WORKDIR}/run.sh")
out, _ = run(f"bash {WORKDIR}/run.sh")
print(out)

time.sleep(10)
print("\n--- 进程确认 ---")
out, _ = run("ps aux | grep train_predict | grep -v grep")
if out:
    parts = out.split()
    print(f"PID: {parts[1]}, CPU: {parts[2]}%")
else:
    print("WARN: 进程未启动")

print("\n--- 日志 ---")
out, _ = run(f"cat {WORKDIR}/train.log")
print(out[-1500:] if len(out) > 1500 else out)

ssh.close()
