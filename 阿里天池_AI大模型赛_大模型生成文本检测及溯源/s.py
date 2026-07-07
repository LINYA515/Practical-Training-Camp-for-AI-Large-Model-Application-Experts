import paramiko, os
ssh=paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('YOUR_SERVER_IP', port=22, username='root', password='YOUR_PASSWORD', timeout=15)  # TODO: move to env vars
sftp=ssh.open_sftp()
remote='/root/autodl-tmp/ccks2026/submit_v2.jsonl'
local=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'submit_v2.jsonl')
size=sftp.stat(remote).st_size
print(f'下载 submit_v2.jsonl ({size/1024:.0f} KB)...')
sftp.get(remote, local)
sftp.close()
ssh.close()
print(f'已保存到: {local}')
# 验证
with open(local, 'r', encoding='utf-8') as f:
    lines=f.readlines()
print(f'行数: {len(lines)}')
