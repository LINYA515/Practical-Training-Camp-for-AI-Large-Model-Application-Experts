import paramiko
HOST, PORT, USER, PWD = "YOUR_SERVER_IP", 22, "root", "YOUR_PASSWORD"  # TODO: move to env vars
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PWD, timeout=15)
def run(cmd):
    stdin, stdout, stderr = ssh.exec_command(cmd)
    return stdout.read().decode().strip()
print("=== 缓存文件 ===")
print(run("find /root/autodl-tmp/ccks2026/huggingface_cache -type f -ls 2>/dev/null | head -40"))
print("\n=== 缓存目录结构 ===")
print(run("ls -laR /root/autodl-tmp/ccks2026/huggingface_cache/hub/ 2>/dev/null | head -60"))
ssh.close()
