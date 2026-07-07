"""一键部署: 上传脚本+数据, 安装依赖, 启动训练"""
import paramiko, os, sys, time

HOST, PORT, USER, PWD = "YOUR_SERVER_IP", 22, "root", "YOUR_PASSWORD"  # TODO: move to env vars
WORKDIR = "/root/autodl-tmp/ccks2026"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PWD, timeout=15)
print("=== 已连接服务器 ===")

def run(cmd):
    stdin, stdout, stderr = ssh.exec_command(cmd)
    out = stdout.read().decode().strip()
    err = stderr.read().decode().strip()
    return out, err

# 1. 创建目录
print("\n--- 创建目录 ---")
out, _ = run(f"mkdir -p {WORKDIR} && echo OK")
print(out)

# 2. SFTP 上传文件
print("\n--- 上传文件 ---")
sftp = ssh.open_sftp()
base = os.path.dirname(os.path.abspath(__file__))

upload_files = [
    "train_predict_v2.py",
    "train.jsonl",
    "test_a_release.jsonl",
]
for fname in upload_files:
    local = os.path.join(base, fname)
    remote = f"{WORKDIR}/{fname}"
    if os.path.exists(local):
        size_mb = os.path.getsize(local) / 1024 / 1024
        print(f"  上传 {fname} ({size_mb:.1f} MB)...", end=" ", flush=True)
        sftp.put(local, remote)
        print("OK")
    else:
        print(f"  SKIP {fname} (本地不存在)")

sftp.close()

# 3. 安装依赖
print("\n--- 安装依赖 ---")
PY = "/root/miniconda3/bin/python"
out, err = run(f"{PY} -m pip install transformers==4.48.3 scikit-learn tqdm -i https://pypi.tuna.tsinghua.edu.cn/simple")
print(out[-300:] if len(out) > 300 else out)
if err:
    print("ERR:", err[-200:])

# 4. 设置 HF 镜像并启动训练
print("\n--- 启动训练 ---")
run_script = f"""#!/bin/bash
export HF_HOME={WORKDIR}/huggingface_cache
export HF_ENDPOINT=https://hf-mirror.com
cd {WORKDIR}
nohup {PY} -u train_predict_v2.py > train.log 2>&1 &
echo "PID: $!"
"""

out, _ = run(f"cat > {WORKDIR}/run.sh << 'EOF'\n{run_script}\nEOF")
out, _ = run(f"chmod +x {WORKDIR}/run.sh")
out, _ = run(f"bash {WORKDIR}/run.sh")
print(out)

# 5. 等待确认启动
time.sleep(5)
print("\n--- 进程确认 ---")
out, _ = run("ps aux | grep train_predict | grep -v grep")
print(out if out else "WARN: 进程未启动")

print("\n--- 日志开头 ---")
out, _ = run(f"head -30 {WORKDIR}/train.log")
print(out)

ssh.close()
print("\n=== 部署完成 ===")
