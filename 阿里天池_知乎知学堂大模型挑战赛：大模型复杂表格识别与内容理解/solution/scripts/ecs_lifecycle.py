"""Small, explicit ECS lifecycle tool. No cloud mutation without --execute."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid

REGION = "cn-beijing"
TASK = "tianchi-532510"


class OpsError(RuntimeError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def utcnow():
    return datetime.now(timezone.utc)


def timestamp(value):
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def sign(parameters, secret):
    quote = lambda value: urllib.parse.quote(str(value), safe="~")
    canonical = "&".join(f"{quote(k)}={quote(v)}" for k, v in sorted(parameters.items()))
    data = "POST&%2F&" + quote(canonical)
    return base64.b64encode(hmac.new((secret + "&").encode(), data.encode(), hashlib.sha1).digest()).decode()


class RPC:
    def __init__(self, service="ecs"):
        self.access_id = os.environ.get("ALIBABA_CLOUD_ACCESS_KEY_ID")
        self.secret = os.environ.get("ALIBABA_CLOUD_ACCESS_KEY_SECRET")
        self.token = os.environ.get("ALIBABA_CLOUD_SECURITY_TOKEN") or os.environ.get("ALIBABA_CLOUD_STS_TOKEN") or os.environ.get("ALIBABA_CLOUD_STSTOKEN")
        if not self.access_id or not self.secret:
            raise OpsError("缺少 ECS RAM/STS 环境凭据 ALIBABA_CLOUD_ACCESS_KEY_ID/SECRET；百炼 API Key 不能创建 ECS。")
        self.endpoint = f"https://{service}.{REGION}.aliyuncs.com/"
        self.version = "2014-05-26" if service == "ecs" else "2016-04-28"

    def call(self, action, **kwargs):
        params = dict(Action=action, Format="JSON", Version=self.version,
                      AccessKeyId=self.access_id, SignatureMethod="HMAC-SHA1",
                      SignatureVersion="1.0", SignatureNonce=str(uuid.uuid4()),
                      Timestamp=timestamp(utcnow()), RegionId=REGION)
        params.update({k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in kwargs.items()})
        if self.token:
            params["SecurityToken"] = self.token
        params["Signature"] = sign(params, self.secret)
        request = urllib.request.Request(self.endpoint, urllib.parse.urlencode(params).encode(),
                                         {"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        try:
            with opener.open(request, timeout=45) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                code = json.load(exc).get("Code", "HttpError")
            except (ValueError, AttributeError):
                code = "HttpError"
            # Never print API response bodies, request parameters or signed credentials.
            raise OpsError(f"阿里云 {action} 失败：HTTP {exc.code}, code={code}。检查 RAM 权限、余额、配额和地域。") from None
        except (urllib.error.URLError, TimeoutError):
            raise OpsError(f"阿里云 {action} 网络失败；写操作结果可能未知，保留 manifest 并查询，不要重新 prepare。") from None
        if result.get("Code"):
            raise OpsError(f"阿里云 {action} 失败：{result['Code']}")
        return result


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("task") != TASK or result.get("region") != REGION:
        raise OpsError("manifest 不属于本任务或北京地域。")
    return result


def available_values(response, resource_type, zone=None):
    values = set()
    for area in response.get("AvailableZones", {}).get("AvailableZone", []):
        if zone and area.get("ZoneId") != zone:
            continue
        for resource in area.get("AvailableResources", {}).get("AvailableResource", []):
            if resource.get("Type") == resource_type:
                values.update(v["Value"] for v in resource.get("SupportedResources", {}).get("SupportedResource", [])
                              if v.get("Status") == "Available")
    return values


def check_network(ecs, vpc, request, vpc_id, source_cidr):
    try:
        address = ipaddress.ip_network(source_cidr, strict=True)
        if address.version != 4 or address.prefixlen != 32 or not address.network_address.is_global:
            raise ValueError
    except ValueError:
        raise OpsError("SSH 来源必须是用户当前公网 IPv4 /32。") from None
    switch = vpc.call("DescribeVSwitchAttributes", VSwitchId=request["VSwitchId"])
    group = ecs.call("DescribeSecurityGroupAttribute", SecurityGroupId=request["SecurityGroupId"], Direction="ingress")
    if switch.get("VpcId") != vpc_id or group.get("VpcId") != vpc_id or switch.get("ZoneId") != request["ZoneId"]:
        raise OpsError("已有 VPC、vSwitch、安全组或可用区不一致。")
    permissions = group.get("Permissions", {}).get("Permission", [])
    allowed = [rule for rule in permissions if rule.get("Policy") == "Accept"]
    if not allowed or any(rule.get("IpProtocol") != "tcp" or rule.get("PortRange") != "22/22"
                          or rule.get("SourceCidrIp") != source_cidr
                          or rule.get("SourceGroupId") or rule.get("Ipv6SourceCidrIp") for rule in allowed):
        raise OpsError("现有安全组入方向须只放行用户公网 IPv4 /32 的 TCP 22；工具不修改已有网络规则。")


def price(ecs, request):
    keys = ("InstanceType", "ImageId", "ZoneId", "SystemDisk.Category", "SystemDisk.Size", "SystemDisk.PerformanceLevel")
    response = ecs.call("DescribePrice", ResourceType="instance", PriceUnit="Hour", Period=1,
                        InternetChargeType="PayByTraffic", InternetMaxBandwidthOut=5, SpotStrategy="NoSpot",
                        **{key: request[key] for key in keys if key in request})
    quoted = response.get("PriceInfo", {}).get("Price", {})
    if quoted.get("Currency") != "CNY" or "TradePrice" not in quoted:
        raise OpsError("未取得 CNY 实时报价，不能创建。")
    amount = Decimal(str(quoted["TradePrice"]))
    if not amount.is_finite() or amount <= 0:
        raise OpsError("实例报价异常，需人工核实；不把免费额度视为已到账。")
    return {"hourly_cny": str(amount), "quoted_at": timestamp(utcnow()), "request_id": response.get("RequestId")}


def prepare(args, ecs):
    if args.manifest.exists():
        raise OpsError("manifest 已存在；保留它以防丢失资源登记。新任务须指定不同路径。")
    types, token = [], None
    while True:
        response = ecs.call("DescribeInstanceTypes", CpuArchitecture="X86", MinimumCpuCoreCount=2,
                            MaximumCpuCoreCount=2, MinimumMemorySize=4, MaximumMemorySize=4,
                            MaxResults=100, **({"NextToken": token} if token else {}))
        types.extend(x for x in response.get("InstanceTypes", {}).get("InstanceType", [])
                     if x.get("CpuCoreCount") == 2 and x.get("MemorySize") == 4
                     and x.get("CpuArchitecture") == "X86" and not x.get("GPUAmount")
                     and not x.get("LocalStorageAmount")
                     and not x["InstanceTypeId"].startswith("ecs.t"))
        token = response.get("NextToken")
        if not token:
            break
    stock = ecs.call("DescribeAvailableResource", DestinationResource="InstanceType", ResourceType="instance",
                     InstanceChargeType="PostPaid", SpotStrategy="NoSpot", IoOptimized="optimized",
                     **({"ZoneId": args.zone_id} if args.zone_id else {}))
    available = available_values(stock, "InstanceType", args.zone_id)
    types = [x for x in types if x["InstanceTypeId"] in available]
    images, page = [], 1
    while True:
        response = ecs.call("DescribeImages", ImageOwnerAlias="system", Architecture="x86_64",
                            OSType="linux", Status="Available", PageSize=100, PageNumber=page)
        batch = response.get("Images", {}).get("Image", [])
        images.extend(x for x in batch if "ubuntu" in (x.get("ImageName", "") + x.get("ImageId", "")).lower()
                      and re.search(r"24[._ ]04", x.get("ImageName", "") + x.get("ImageId", ""))
                      and not x.get("ProductCode") and x.get("Size", 41) <= 40)
        if page * 100 >= response.get("TotalCount", len(batch)):
            break
        page += 1
    manifest = {"task": TASK, "region": REGION, "run_id": str(uuid.uuid4()), "state": "catalog",
                "catalog": {"instance_types": [x["InstanceTypeId"] for x in types],
                            "images": [{k: x.get(k) for k in ("ImageId", "ImageName", "Size")} for x in images]},
                "created_instance_ids": [], "created_disk_ids": [], "local_results_verified": False}
    missing = [key for key in ("instance_type", "image_id", "zone_id", "vpc_id", "vswitch_id",
                              "security_group_id", "ssh_source", "key_pair", "traffic_price_per_gb") if not getattr(args, key)]
    if missing:
        save(args.manifest, manifest)
        return {"state": "catalog", "manifest": str(args.manifest), "missing": missing, **manifest["catalog"]}
    if args.instance_type not in manifest["catalog"]["instance_types"] or args.image_id not in {x["ImageId"] for x in images}:
        raise OpsError("所选规格或 Ubuntu 24.04 公共镜像不在当前可用目录中。")
    request = {"InstanceType": args.instance_type, "ImageId": args.image_id, "ZoneId": args.zone_id,
               "VSwitchId": args.vswitch_id, "SecurityGroupId": args.security_group_id, "KeyPairName": args.key_pair,
               "InstanceChargeType": "PostPaid", "SpotStrategy": "NoSpot", "Amount": 1,
               "InternetChargeType": "PayByTraffic", "InternetMaxBandwidthOut": 5,
               "SystemDisk.Category": "cloud_essd", "SystemDisk.PerformanceLevel": "PL0", "SystemDisk.Size": 40,
               "DeletionProtection": False, "PasswordInherit": False, "ClientToken": manifest["run_id"],
               "Tag.1.Key": "codex-task", "Tag.1.Value": TASK, "Tag.2.Key": "codex-run", "Tag.2.Value": manifest["run_id"],
               "InstanceName": f"{TASK}-{manifest['run_id'][:8]}"}
    check_network(ecs, RPC("vpc"), request, args.vpc_id, args.ssh_source)
    disks = ecs.call("DescribeAvailableResource", DestinationResource="SystemDisk", ResourceType="instance",
                     InstanceChargeType="PostPaid", SpotStrategy="NoSpot", IoOptimized="optimized",
                     ZoneId=args.zone_id, InstanceType=args.instance_type)
    if "cloud_essd" not in available_values(disks, "SystemDisk", args.zone_id):
        raise OpsError("所选规格/可用区没有当前可售 ESSD 系统盘。")
    if not ecs.call("DescribeKeyPairs", KeyPairName=args.key_pair).get("KeyPairs", {}).get("KeyPair"):
        raise OpsError("北京地域缺少指定 SSH 密钥对；不导入私钥。")
    quote = price(ecs, request)
    rate = Decimal(args.traffic_price_per_gb)
    if not rate.is_finite() or rate <= 0:
        raise OpsError("必须提供核实后的公网流量单价，单位 CNY/GB。")
    # 5 Mbit/s for 12 h = 27 decimal GB. This is a planning reserve, not a billing cap.
    reserve = Decimal(quote["hourly_cny"]) * 13 + rate * 28
    if reserve > 30:
        raise OpsError(f"13 小时报价与 28 GB 流量的预留合计 {reserve} 元，超过基础设施 30 元预算。选择更低报价规格。")
    manifest.update(state="prepared", request=request, vpc_id=args.vpc_id, ssh_source=args.ssh_source,
                    quote=quote, traffic_price_per_gb=str(rate), infrastructure_reserve_cny=str(reserve))
    save(args.manifest, manifest)
    return {"state": "prepared", "manifest": str(args.manifest), "quote": quote, "reserve_cny": str(reserve),
            "warning": "报价与流量预留不是云平台账单硬上限；创建前和运行中须核对账单。"}


def create(args, ecs):
    manifest = load(args.manifest)
    if manifest["state"] != "prepared" or manifest.get("created_instance_ids"):
        raise OpsError("只接受 prepared 且尚未发送创建请求的 manifest；未知结果须先核查标签和 ClientToken，禁止重复创建。")
    fixed = {"InstanceChargeType": "PostPaid", "SpotStrategy": "NoSpot", "Amount": 1,
             "InternetChargeType": "PayByTraffic", "InternetMaxBandwidthOut": 5,
             "SystemDisk.Category": "cloud_essd", "SystemDisk.PerformanceLevel": "PL0", "SystemDisk.Size": 40,
             "DeletionProtection": False, "PasswordInherit": False, "ClientToken": manifest["run_id"],
             "Tag.1.Key": "codex-task", "Tag.1.Value": TASK, "Tag.2.Key": "codex-run", "Tag.2.Value": manifest["run_id"]}
    request = manifest["request"]
    allowed = set(fixed) | {"InstanceType", "ImageId", "ZoneId", "VSwitchId", "SecurityGroupId", "KeyPairName", "InstanceName"}
    if set(request) != allowed or any(request.get(key) != value for key, value in fixed.items()):
        raise OpsError("manifest 请求偏离单实例固定配置，禁止执行。")
    if (request["InstanceType"] not in manifest["catalog"]["instance_types"]
            or request["ImageId"] not in {x["ImageId"] for x in manifest["catalog"]["images"]}):
        raise OpsError("manifest 规格/镜像未经 prepare 验证。")
    reserve = Decimal(manifest["quote"]["hourly_cny"]) * 13 + Decimal(manifest["traffic_price_per_gb"]) * 28
    if not reserve.is_finite() or not 0 < reserve <= 30:
        raise OpsError("manifest 基础设施预留超预算或异常。")
    age = utcnow() - datetime.fromisoformat(manifest["quote"]["quoted_at"].replace("Z", "+00:00"))
    if age > timedelta(minutes=15) or age < timedelta(0):
        raise OpsError("报价超过 15 分钟或时间异常；对原 manifest 只读重新询价并审查，不发送创建。")
    if not args.execute:
        return {"state": "dry_run", "request": manifest["request"], "requires": "--execute; no resource created"}
    check_network(ecs, RPC("vpc"), manifest["request"], manifest["vpc_id"], manifest["ssh_source"])
    refreshed = price(ecs, manifest["request"])
    if Decimal(refreshed["hourly_cny"]) > Decimal(manifest["quote"]["hourly_cny"]):
        raise OpsError("实时价格上涨，需重新审查预算。")
    request = dict(manifest["request"], AutoReleaseTime=timestamp((utcnow() + timedelta(hours=12)).replace(second=0)))
    manifest.update(state="create_sent", request=request)
    save(args.manifest, manifest)  # Write intent before sending to preserve unknown-result evidence.
    response = ecs.call("RunInstances", **request)
    ids = response.get("InstanceIdSets", {}).get("InstanceIdSet", [])
    manifest.update(created_instance_ids=ids, create_request_id=response.get("RequestId"), state="created" if ids else "unknown")
    save(args.manifest, manifest)
    if len(ids) != 1:
        raise OpsError("创建返回异常；保留 manifest，依据本任务标签核查，禁止另起创建。")
    return {"state": "created_pending_start", "instance_ids": ids, "auto_release_time": request["AutoReleaseTime"]}


def verify(args, ecs):
    manifest = load(args.manifest)
    ids = manifest.get("created_instance_ids", [])
    if not ids:
        raise OpsError("无已登记实例；没有可验证的云资源。create_sent/unknown 状态需先人工恢复登记。")
    response = ecs.call("DescribeInstances", InstanceIds=json.dumps(ids))
    instances = response.get("Instances", {}).get("Instance", [])
    current_disks = []
    for instance in instances:
        tags = {x["TagKey"]: x["TagValue"] for x in instance.get("Tags", {}).get("Tag", [])}
        if instance["InstanceId"] not in ids or tags.get("codex-run") != manifest["run_id"] or tags.get("codex-task") != TASK:
            raise OpsError("实例标签与本任务不一致，停止。")
        if (instance.get("InstanceChargeType") != "PostPaid" or not instance.get("AutoReleaseTime")
                or instance["AutoReleaseTime"] != manifest["request"].get("AutoReleaseTime")):
            raise OpsError("实例计费方式或自动释放时间与登记不一致，先在控制台审查。")
        disks = ecs.call("DescribeDisks", InstanceId=instance["InstanceId"]).get("Disks", {}).get("Disk", [])
        if len(disks) != 1 or disks[0].get("Type") != "system" or disks[0].get("DeleteWithInstance") is not True:
            raise OpsError("发现额外磁盘或系统盘不随实例删除；禁止自动释放。")
        current_disks.extend(x["DiskId"] for x in disks)
    manifest["created_disk_ids"] = sorted(set(manifest.get("created_disk_ids", []) + current_disks))
    remaining = []
    if manifest["created_disk_ids"]:
        remaining = ecs.call("DescribeDisks", DiskIds=json.dumps(manifest["created_disk_ids"])).get("Disks", {}).get("Disk", [])
    status = {"instances": [{"id": x["InstanceId"], "status": x["Status"], "auto_release_time": x.get("AutoReleaseTime"),
                             "public_ip": x.get("PublicIpAddress", {}).get("IpAddress", [])} for x in instances],
              "remaining_disk_ids": [x["DiskId"] for x in remaining], "resource_cleanup_verified": not instances and not remaining}
    if not instances and not manifest["created_disk_ids"]:
        status["resource_cleanup_verified"] = False
        status["warning"] = "未在释放前登记系统盘，不能证明磁盘清理完成。"
    manifest["last_verification"] = status
    save(args.manifest, manifest)
    return status


def release(args, ecs):
    manifest = load(args.manifest)
    if not args.local_verified or not args.autodelete_reviewed:
        raise OpsError("释放前需 --local-verified 和 --autodelete-reviewed：已回传并核对 SHA256，且审查系统盘与自动释放设置。")
    status = verify(args, ecs)
    if not args.execute:
        return {"state": "dry_run", "would_release": [x["id"] for x in status["instances"]]}
    manifest = load(args.manifest)
    manifest["local_results_verified"] = True
    manifest["state"] = "release_sent"
    save(args.manifest, manifest)
    for instance in status["instances"]:
        ecs.call("DeleteInstance", InstanceId=instance["id"], Force=True)
    return {"state": "release_requested", "next": "重复 verify 直到实例与已登记系统盘均不存在；释放请求成功不等于无收费资源。"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "create", "verify", "release"))
    parser.add_argument("--manifest", type=Path, default=Path(".runtime/ecs.json"))
    for option in ("instance-type", "image-id", "zone-id", "vpc-id", "vswitch-id", "security-group-id", "ssh-source", "key-pair", "traffic-price-per-gb"):
        parser.add_argument("--" + option)
    for option in ("execute", "local-verified", "autodelete-reviewed"):
        parser.add_argument("--" + option, action="store_true")
    args = parser.parse_args(argv)
    try:
        client = None if args.command == "create" and not args.execute else RPC()
        result = globals()[args.command](args, client)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OpsError, OSError, ValueError, KeyError, InvalidOperation) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
