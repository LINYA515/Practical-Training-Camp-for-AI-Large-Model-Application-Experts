import argparse
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


def module(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


ecs = module("ecs_lifecycle")
gitee = module("sync_gitee")


class OpsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "ecs.json"

    def manifest(self, state="created"):
        return {"task": ecs.TASK, "region": ecs.REGION, "run_id": "unit-run", "state": state,
                "created_instance_ids": ["i-unit"] if state == "created" else [], "created_disk_ids": [],
                "request": {"AutoReleaseTime": "2030-01-01T12:00:00Z"}}

    def test_sign_sorts_parameters_and_escapes_spaces(self):
        self.assertEqual(ecs.sign({"A": "a b", "B": "*+~"}, "secret"),
                         ecs.sign({"B": "*+~", "A": "a b"}, "secret"))
        self.assertNotEqual(ecs.sign({"A": "a+b", "B": "*+~"}, "secret"),
                            ecs.sign({"A": "a b", "B": "*+~"}, "secret"))

    def test_signature_matches_official_alibaba_rpc_post_vector(self):
        # Official RPC signature reference: help.aliyun.com/zh/direct-mail/signature
        parameters = {"AccessKeyId": "testid", "AccountName": "<a%b'>", "Action": "SingleSendMail",
                      "AddressType": "1", "Format": "XML", "HtmlBody": "4", "RegionId": "cn-hangzhou",
                      "ReplyToAddress": "true", "SignatureMethod": "HMAC-SHA1",
                      "SignatureNonce": "c1b2c332-4cfb-4a0f-b8cc-ebe622aa0a5c", "SignatureVersion": "1.0",
                      "Subject": "3", "TagName": "2", "Timestamp": "2016-10-20T06:27:56Z",
                      "ToAddress": "1@test.com", "Version": "2015-11-23"}
        self.assertEqual(ecs.sign(parameters, "testsecret"), "llJfXJjBW3OacrVgxxsITgYaYm0=")

    def test_missing_ecs_credentials_do_not_use_model_key(self):
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-value"}, clear=True):
            with self.assertRaisesRegex(ecs.OpsError, "百炼"):
                ecs.RPC()

    def test_catalog_stock_filters_each_resource(self):
        response = {"AvailableZones": {"AvailableZone": [{"ZoneId": "cn-beijing-a", "AvailableResources": {
            "AvailableResource": [{"Type": "InstanceType", "SupportedResources": {"SupportedResource": [
                {"Value": "ecs.good", "Status": "Available"}, {"Value": "ecs.full", "Status": "SoldOut"}]}}]}}]}}
        self.assertEqual(ecs.available_values(response, "InstanceType", "cn-beijing-a"), {"ecs.good"})

    def test_network_rejects_public_ssh_rule(self):
        api = Mock()
        api.call.return_value = {"VpcId": "vpc-unit", "Permissions": {"Permission": [
            {"Policy": "Accept", "IpProtocol": "tcp", "PortRange": "22/22", "SourceCidrIp": "0.0.0.0/0"}]}}
        vpc = Mock()
        vpc.call.return_value = {"VpcId": "vpc-unit", "ZoneId": "cn-beijing-a"}
        with self.assertRaisesRegex(ecs.OpsError, "只放行"):
            ecs.check_network(api, vpc, {"VSwitchId": "vsw-unit", "SecurityGroupId": "sg-unit", "ZoneId": "cn-beijing-a"},
                              "vpc-unit", "8.8.8.8/32")

    def test_unknown_create_must_not_retry(self):
        ecs.save(self.path, self.manifest("create_sent"))
        api = Mock()
        with self.assertRaisesRegex(ecs.OpsError, "未知结果"):
            ecs.create(argparse.Namespace(manifest=self.path, execute=True), api)
        api.call.assert_not_called()

    def test_modified_request_cannot_create_extra_resources(self):
        manifest = self.manifest("prepared")
        manifest["request"] = {"Amount": 2}
        ecs.save(self.path, manifest)
        api = Mock()
        with self.assertRaisesRegex(ecs.OpsError, "固定配置"):
            ecs.create(argparse.Namespace(manifest=self.path, execute=True), api)
        api.call.assert_not_called()

    def test_release_requires_verified_local_results(self):
        ecs.save(self.path, self.manifest())
        api = Mock()
        with self.assertRaisesRegex(ecs.OpsError, "local-verified"):
            ecs.release(argparse.Namespace(manifest=self.path, local_verified=False, autodelete_reviewed=True, execute=True), api)
        api.call.assert_not_called()

    def test_verify_blocks_unrelated_instance(self):
        ecs.save(self.path, self.manifest())
        api = Mock()
        api.call.return_value = {"Instances": {"Instance": [{"InstanceId": "i-unrelated", "Tags": {"Tag": []}}]}}
        with self.assertRaisesRegex(ecs.OpsError, "标签"):
            ecs.verify(argparse.Namespace(manifest=self.path), api)

    def test_verify_cannot_claim_disk_cleanup_without_registration(self):
        ecs.save(self.path, self.manifest())
        api = Mock()
        api.call.return_value = {"Instances": {"Instance": []}}
        result = ecs.verify(argparse.Namespace(manifest=self.path), api)
        self.assertFalse(result["resource_cleanup_verified"])

    def test_verify_checks_registered_disk_after_instance_disappears(self):
        manifest = self.manifest()
        manifest["created_disk_ids"] = ["d-unit"]
        ecs.save(self.path, manifest)
        api = Mock()
        api.call.side_effect = [{"Instances": {"Instance": []}}, {"Disks": {"Disk": [{"DiskId": "d-unit"}]}}]
        result = ecs.verify(argparse.Namespace(manifest=self.path), api)
        self.assertFalse(result["resource_cleanup_verified"])
        self.assertEqual(result["remaining_disk_ids"], ["d-unit"])

    def test_gitee_requires_token_and_private_evidence(self):
        with self.assertRaisesRegex(gitee.SyncError, "缺少"):
            gitee.ensure_private(None)
        with patch.object(gitee, "api_request", return_value={"private": False}) as api:
            with self.assertRaisesRegex(gitee.SyncError, "仍为公开"):
                gitee.ensure_private("test-value")
            api.assert_called_once_with("test-value")

    def test_gitee_patch_requires_explicit_option_then_rechecks(self):
        with patch.object(gitee, "api_request", side_effect=[{"private": False, "name": "aliyun"}, {}, {"private": True}]) as api:
            gitee.ensure_private("test-value", make_private=True)
            self.assertEqual(api.call_args_list[1].args[1], "PATCH")
            self.assertEqual(api.call_count, 3)

    def test_sensitive_files_and_secrets_are_blocked(self):
        for path in (".env", "outputs/a.json", "data/table.txt", "submission.xlsx", "answers.json", "a.pem", "cache/page.txt", "runs.sqlite3"):
            with self.subTest(path=path), self.assertRaises(gitee.SyncError):
                gitee.check_blob(path, b"synthetic")
        with self.assertRaises(gitee.SyncError) as error:
            gitee.check_blob("config.py", ("sk-" + "x" * 32).encode())
        self.assertNotIn("x" * 32, str(error.exception))
        gitee.check_blob(".env.example", b"DASHSCOPE_API_KEY=\n")

    def test_only_actual_answer_source_has_filename_exception(self):
        path = Path(__file__).resolve().parents[1] / "table_solver" / "answers.py"
        gitee.check_blob("table_solver/answers.py", path.read_bytes())
        for forbidden in ("answers.py", "other/answers.py", "table_solver/answers.json", "table_solver/answers.csv"):
            with self.subTest(path=forbidden), self.assertRaises(gitee.SyncError):
                gitee.check_blob(forbidden, b"synthetic")
        with self.assertRaises(gitee.SyncError):
            gitee.check_blob("table_solver/answers.py", ("sk-" + "synthetic" * 4).encode())

    def test_push_env_disables_traces_and_keeps_secret_out_of_url(self):
        with patch.dict(os.environ, {"GIT_TRACE": "1", "GIT_CURL_VERBOSE": "1"}):
            env = gitee.push_environment("test-value")
        self.assertNotIn("GIT_TRACE", env)
        self.assertNotIn("GIT_CURL_VERBOSE", env)
        self.assertEqual(env["GIT_CONFIG_VALUE_1"], "false")
        self.assertNotIn("test-value", gitee.REMOTE)

    def test_gitee_api_uses_direct_connection_without_redirects(self):
        response = Mock()
        response.read.return_value = json.dumps({"full_name": "YOUR_ACCOUNT/YOUR_PRIVATE_REPOSITORY", "private": True}).encode()
        context = Mock()
        context.__enter__ = Mock(return_value=response)
        context.__exit__ = Mock(return_value=None)
        with patch.object(gitee.urllib.request, "build_opener") as builder:
            builder.return_value.open.return_value = context
            result = gitee.api_request("test-value")
        self.assertTrue(result["private"])
        self.assertEqual(builder.call_args.args[0].proxies, {})
        self.assertIsInstance(builder.call_args.args[1], gitee.NoRedirect)
        request = builder.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, gitee.API)
        self.assertNotIn("test-value", request.full_url)
        self.assertIsNone(gitee.NoRedirect().redirect_request(None, None, 302, "redirect", {}, "https://example.com"))

    def test_ecs_rpc_uses_direct_connection_without_redirects(self):
        response = Mock()
        response.read.return_value = b'{"RequestId":"unit-request"}'
        context = Mock()
        context.__enter__ = Mock(return_value=response)
        context.__exit__ = Mock(return_value=None)
        credentials = {"ALIBABA_CLOUD_ACCESS_KEY_ID": "test-id", "ALIBABA_CLOUD_ACCESS_KEY_SECRET": "test-secret"}
        with patch.dict(os.environ, credentials, clear=True), patch.object(ecs.urllib.request, "build_opener") as builder:
            builder.return_value.open.return_value = context
            result = ecs.RPC().call("DescribeInstances")
        self.assertEqual(result["RequestId"], "unit-request")
        self.assertEqual(builder.call_args.args[0].proxies, {})
        self.assertIsInstance(builder.call_args.args[1], ecs.NoRedirect)
        request = builder.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://ecs.cn-beijing.aliyuncs.com/")
        self.assertEqual(request.get_method(), "POST")
        self.assertNotIn("test-id", request.full_url)
        self.assertIn(b"Signature=", request.data)
        self.assertNotIn(b"test-secret", request.data)
        for code in (301, 302, 303, 307, 308):
            self.assertIsNone(ecs.NoRedirect().redirect_request(None, None, code, "redirect", {}, "https://example.com"))


if __name__ == "__main__":
    unittest.main()
