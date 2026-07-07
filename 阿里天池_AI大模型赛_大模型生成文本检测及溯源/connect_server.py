import paramiko

host = "YOUR_SERVER_IP"
port = 22
user = "root"
password = "YOUR_PASSWORD"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(host, port=port, username=user, password=password, timeout=15)

def run(cmd):
    stdin, stdout, stderr = ssh.exec_command(cmd)
    out = stdout.read().decode()
    err = stderr.read().decode()
    return out.strip(), err.strip()

PY = "/root/miniconda3/bin/python"
WORK = "/root/autodl-tmp/ccks2026"

# 1. 安装依赖
print("=== 安装依赖 ===")
cmd = f"{PY} -m pip install transformers==4.48.3 scikit-learn tqdm -i https://pypi.tuna.tsinghua.edu.cn/simple"
out, err = run(cmd)
print(out[-500:] if len(out) > 500 else out)
if err:
    print("ERR:", err[-300:])

# 2. 设置环境变量并启动训练
print("\n=== 启动训练 ===")
script = f"""#!/bin/bash
export HF_HOME={WORK}/huggingface_cache
export HF_ENDPOINT=https://hf-mirror.com
cd {WORK}
nohup {PY} -u train_predict.py --mode train --batch_size 48 --epochs 5 > train.log 2>&1 &
echo "PID: $!"
"""
# Write script
run(f"cat > {WORK}/run.sh << 'EOF'\n{script}\nEOF")
run(f"chmod +x {WORK}/run.sh")

# Execute
out, err = run(f"bash {WORK}/run.sh")
print(out)
if err:
    print("ERR:", err)

# 3. 等几秒检查进程
import time
time.sleep(5)
print("\n=== 进程状态 ===")
out, _ = run("ps aux | grep train_predict | grep -v grep")
print(out)

print("\n=== 日志开头 ===")
out, _ = run(f"head -20 {WORK}/train.log")
print(out)

ssh.close()
