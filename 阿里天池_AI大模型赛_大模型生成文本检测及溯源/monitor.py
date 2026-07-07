import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import paramiko
HOST, PORT, USER, PWD = "YOUR_SERVER_IP", 22, "root", "YOUR_PASSWORD"  # TODO: move to env vars
WORKDIR = "/root/autodl-tmp/ccks2026"
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PWD, timeout=15)
def run(cmd):
    stdin, stdout, stderr = ssh.exec_command(cmd)
    return stdout.read().decode('utf-8', errors='replace').strip()
print("GPU:", run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"))
print("Proc:", run("ps -o pid,time -p 3232 2>/dev/null | tail -1 || echo 'dead'"))
print("\n=== Val ===")
print(run(f"grep -E 'Val E|Best|score=' {WORKDIR}/train.log | tail -5"))
print("\n=== Progress ===")
print(run(f"grep 'it/s' {WORKDIR}/train.log | tail -3"))
ssh.close()
