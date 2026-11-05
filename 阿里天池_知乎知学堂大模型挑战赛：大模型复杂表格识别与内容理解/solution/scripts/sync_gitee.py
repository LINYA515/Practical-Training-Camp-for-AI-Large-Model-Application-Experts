"""Check privacy and staged/committed content before pushing the authorized repository."""

import argparse
import base64
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

REMOTE = "https://gitee.com/YOUR_ACCOUNT/YOUR_PRIVATE_REPOSITORY.git"
API = "https://gitee.com/api/v5/repos/YOUR_ACCOUNT/YOUR_PRIVATE_REPOSITORY"
DENIED_DIRS = {"data", "outputs", ".outputs", "cache", ".cache", ".runtime", ".venv", "__pycache__", "multimodal_table_recognition"}
DENIED_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".zip", ".pem", ".key", ".sqlite", ".sqlite3", ".db", ".jsonl", ".mp4", ".mp3"}
SECRET_PATTERNS = [re.compile(rb"sk-[A-Za-z0-9_-]{20,}"), re.compile(rb"LTAI[A-Za-z0-9]{12,}"),
                   re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
                   re.compile(rb"(?i)(?:access_token|api_key|access_key_secret|password)\s*[=:]\s*[\"']([A-Za-z0-9/+_-]{24,})[\"']")]


class SyncError(RuntimeError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def git(repo, *args, env=None):
    # Apply only to this process: the host's configured proxy/TLS backend cannot reach Gitee.
    options = ["-c", "http.proxy="]
    if os.name == "nt":
        options += ["-c", "http.sslBackend=openssl"]
    result = subprocess.run(["git", *options, "-C", str(repo), *args], capture_output=True, env=env)
    if result.returncode:
        # Git's diagnostics can contain credential helper output, so do not echo them.
        raise SyncError(f"git {args[0]} 失败（exit {result.returncode}）；在本机检查认证/分支，不把凭据粘贴到日志。")
    return result.stdout


def check_blob(path, content):
    name = PurePosixPath(path)
    if (set(x.lower() for x in name.parts) & DENIED_DIRS or name.suffix.lower() in DENIED_SUFFIXES
            or (name.stem.lower() in {"submission", "answers", "predictions", "questions"}
                and path != "table_solver/answers.py")
            or (name.name.startswith(".env") and name.name != ".env.example")):
        raise SyncError(f"拒绝上传受限文件：{path}")
    if any(pattern.search(content) for pattern in SECRET_PATTERNS):
        raise SyncError(f"发现疑似密钥：{path}；内容已隐藏。")
    for key in ("DASHSCOPE_API_KEY", "ALIBABA_CLOUD_ACCESS_KEY_ID", "ALIBABA_CLOUD_ACCESS_KEY_SECRET", "ALIBABA_CLOUD_SECURITY_TOKEN", "GITEE_ACCESS_TOKEN", "GITEE_TOKEN"):
        value = os.environ.get(key, "")
        if len(value) >= 12 and value.encode() in content:
            raise SyncError(f"发现环境凭据写入：{path}；内容已隐藏。")


def scan(repo):
    files = git(repo, "ls-files", "-z").decode().split("\0")
    for path in filter(None, files):
        content = git(repo, "show", ":" + path)
        check_blob(path, content)
    # Scan every blob reachable from HEAD, not just its final tree: past secrets also travel in a push.
    objects = git(repo, "-c", "core.quotepath=false", "rev-list", "--objects", "HEAD").decode().splitlines()
    checked = 0
    for line in objects:
        oid, _, path = line.partition(" ")
        if not path or git(repo, "cat-file", "-t", oid).strip() != b"blob":
            continue
        check_blob(path, git(repo, "cat-file", "blob", oid))
        checked += 1
    return checked


def api_request(token, method="GET", payload=None):
    headers = {"Accept": "application/json", "Authorization": "Bearer " + token}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        # Gitee documents access_token in formData for repository updates; never in URL.
        body = urllib.parse.urlencode(dict(payload, access_token=token)).encode()
    request = urllib.request.Request(API, body, headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=30) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise SyncError(f"Gitee API HTTP {exc.code}：无法验证仓库权限/私有状态；不会推送。") from None
    except (urllib.error.URLError, TimeoutError, ValueError):
        raise SyncError("Gitee API 不可用或响应无法解析；私有状态未经证实，不会推送。") from None
    if not isinstance(result, dict) or result.get("full_name") != "YOUR_ACCOUNT/YOUR_PRIVATE_REPOSITORY":
        raise SyncError("Gitee 返回的仓库身份不符。")
    return result


def ensure_private(token, make_private=False):
    if not token:
        raise SyncError("缺少 GITEE_ACCESS_TOKEN/GITEE_TOKEN，不能通过 API 验证私有状态；已有 git 登录不能替代此项检查。")
    metadata = api_request(token)
    if metadata.get("private") is not True and make_private:
        api_request(token, "PATCH", {"name": metadata["name"], "private": "true"})
        metadata = api_request(token)
    if metadata.get("private") is not True:
        raise SyncError("仓库仍为公开；先使用显式 --make-private 转私有，再重新确认。")


def push_environment(token):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("GIT_TRACE") or key.startswith("GIT_CONFIG_") or key == "GIT_CURL_VERBOSE":
            env.pop(key, None)
    # HTTPS Basic supplied only in the subprocess environment, never URL or command line.
    credential = base64.b64encode(("YOUR_ACCOUNT:" + token).encode()).decode()
    env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never", GIT_CONFIG_COUNT="2",
               GIT_CONFIG_KEY_0="http.https://gitee.com/.extraHeader", GIT_CONFIG_VALUE_0="Authorization: Basic " + credential,
               GIT_CONFIG_KEY_1="http.followRedirects", GIT_CONFIG_VALUE_1="false")
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--make-private", action="store_true", help="显式授权 PATCH 目标仓库为私有")
    parser.add_argument("--push", action="store_true", help="校验通过后推送 HEAD:master，禁止强推")
    parser.add_argument("--scan-only", action="store_true", help="仅本地扫描，不调用 Gitee API")
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        if not (repo / ".git").is_dir() or Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
            raise SyncError("必须使用 solution 的独立 Git 工作副本。")
        for operation in (("remote", "get-url", "--all", "origin"), ("remote", "get-url", "--push", "--all", "origin")):
            if git(repo, *operation).decode().splitlines() != [REMOTE]:
                raise SyncError("origin 读/写地址必须精确匹配授权仓库；禁止额外 push URL。")
        count = scan(repo)
        if args.scan_only:
            if args.push or args.make_private:
                raise SyncError("--scan-only 不能与远端写入选项并用。")
            print(json.dumps({"local_scan": "passed", "blobs_scanned": count, "pushed": False}))
            return 0
        token = os.environ.get("GITEE_ACCESS_TOKEN") or os.environ.get("GITEE_TOKEN")
        ensure_private(token, args.make_private)
        if args.push:
            if git(repo, "status", "--porcelain").strip():
                raise SyncError("工作副本有未提交变更；先审查并提交需要交付的代码，脚本不自动 git add/commit。")
            env = push_environment(token)
            sha = git(repo, "rev-parse", "HEAD").decode().strip()
            git(repo, "push", REMOTE, "HEAD:refs/heads/master", env=env)
            remote = git(repo, "ls-remote", REMOTE, "refs/heads/master", env=env).decode().split()
            if not remote or remote[0] != sha:
                raise SyncError("推送后远端 SHA 未匹配，不能认定交付完成。")
            print(json.dumps({"private": True, "pushed": True, "verified_commit": sha}))
        else:
            print(json.dumps({"private": True, "pushed": False, "blobs_scanned": count}))
        return 0
    except (SyncError, OSError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
