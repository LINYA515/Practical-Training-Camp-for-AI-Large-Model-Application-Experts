"""查看服务器下载和训练进度"""
import paramiko

HOST, PORT, USER, PWD = "YOUR_SERVER_IP", 22, "root", "YOUR_PASSWORD"  # TODO: move to env vars
WORKDIR = "/root/autodl-tmp/ccks2026"

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PWD, timeout=15)

def run(cmd):
    stdin, stdout, stderr = ssh.exec_command(cmd)
    return stdout.read().decode().strip()

# 进程状态
print("--- 进程 ---")
print(run("ps -o pid,stat,time,rss,cmd -p 2170 2>/dev/null || echo 'process gone'"))

# 文件大小变化（模型下载进度）
print("\n--- 缓存目录大小 ---")
print(run(f"du -sh {WORKDIR}/huggingface_cache/ 2>/dev/null"))

# 检查网络连接
print("\n--- 进程的网络连接 ---")
print(run("ss -tnp | grep 2170 2>/dev/null | head -5 || netstat -tnp 2>/dev/null | grep 2170 | head -5"))

# 实在不行看看有没有别的输出
print("\n--- log 文件大小 ---")
print(run(f"ls -la {WORKDIR}/train.log"))

ssh.close()
