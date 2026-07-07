import paramiko
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect("YOUR_SERVER_IP", port=22, username="root", password="YOUR_PASSWORD", timeout=15)  # TODO: move to env vars
sftp = ssh.open_sftp()
# 从服务器下载 train_predict.py
sftp.get("/root/autodl-tmp/ccks2026/train_predict.py", "./train_predict.py")
print("Restored from server, size:", sftp.stat("/root/autodl-tmp/ccks2026/train_predict.py").st_size)
sftp.close()
ssh.close()
