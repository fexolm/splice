import io
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from unittest.mock import Mock, call, mock_open, patch
from urllib.error import HTTPError

import publish


class PublishTests(unittest.TestCase):
    def setUp(self):
        manifest = mock_open(read_data=b'[workspace.package]\nversion = "0.2.0"\n')
        self.enterContext(patch.object(publish.Path, "open", manifest))
        self.enterContext(patch.dict(publish.os.environ, CARGO_REGISTRY_TOKEN="test"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.metadata = self.enterContext(patch.object(publish.subprocess, "check_output"))
        self.metadata.return_value = json.dumps({"packages": [
            {
                "name": "splice-kernel", "version": "0.2.0", "publish": ["crates-io"],
                "dependencies": [
                    {"name": "splice-core", "path": "/core", "kind": None, "req": "^0.2.0"},
                    {"name": "serde", "kind": None, "req": "^1"},
                ],
            },
            {
                "name": "splice-core", "version": "0.2.0", "publish": None,
                "dependencies": [
                    {"name": "splice-kernel", "path": "/kernel", "kind": "dev", "req": "*"},
                ],
            },
            {"name": "xtask", "version": "0.0.0", "publish": [], "dependencies": []},
        ]})
        self.cargo = self.enterContext(patch.object(publish.subprocess, "Popen"))
        self.sleep = self.enterContext(patch.object(publish.time, "sleep"))

    def test_waits_for_dependencies_and_retries_only_the_rate_limited_crate(self):
        self.cargo.return_value.__enter__.side_effect = [
            Mock(stdout=["Uploaded splice-core v0.2.0\n"], **{"wait.return_value": 0}),
            Mock(stdout=[
                "the remote server responded with an error (status 429 Too Many Requests): "
                "Please try again after Fri, 18 Jul 2025 20:00:34\n GMT\n",
            ], **{"wait.return_value": 101}),
            Mock(stdout=[], **{"wait.return_value": 0}),
        ]
        now = datetime(2025, 7, 18, 20, tzinfo=timezone.utc).timestamp()
        with (
            patch.object(publish, "published", side_effect=[False, False, True, False, False, True]),
            patch.object(publish.time, "time", return_value=now),
        ):
            self.assertEqual(publish.publish("v0.2.0"), 0)
        self.assertEqual(self.sleep.call_args_list, [call(5), call(36)])
        command = ["cargo", "publish", "--locked", "--registry", "crates-io", "-p"]
        self.assertEqual([c.args[0] for c in self.cargo.call_args_list], [
            command + ["splice-core"],
            command + ["splice-kernel"],
            command + ["splice-kernel"],
        ])

    def test_rerun_skips_a_dependency_published_by_the_previous_run(self):
        cargo = self.cargo.return_value.__enter__.return_value
        cargo.stdout = []
        cargo.wait.return_value = 0
        with patch.object(publish, "published", side_effect=[True, False, True]):
            self.assertEqual(publish.publish("v0.2.0"), 0)
        self.cargo.assert_called_once()
        self.assertEqual(self.cargo.call_args.args[0][-2:], ["-p", "splice-kernel"])

    def test_already_published_release_needs_no_upload(self):
        with patch.object(publish, "published", return_value=True):
            self.assertEqual(publish.publish("v0.2.0"), 0)
        self.cargo.assert_not_called()

    def test_cargo_permission_error_fails_without_retry(self):
        cargo = self.cargo.return_value.__enter__.return_value
        cargo.stdout = ["error: the remote server responded with an error (status 403 Forbidden)\n"]
        cargo.wait.return_value = 101
        with patch.object(publish, "published", return_value=False):
            self.assertEqual(publish.publish("v0.2.0"), 101)
        self.cargo.assert_called_once()
        self.sleep.assert_not_called()

    def test_wrong_tag_stops_before_cargo(self):
        with self.assertRaisesRegex(RuntimeError, "must match workspace version v0.2.0"):
            publish.publish("v0.3.0")
        self.metadata.assert_not_called()

    def test_sparse_index_honors_retry_after_then_reads_version(self):
        limited = HTTPError("https://index.crates.io/", 429, "", {"Retry-After": "20"}, None)
        entry = io.BytesIO(b'{"vers":"0.2.0","yanked":false}\n')
        with patch.object(publish, "urlopen", side_effect=[limited, entry]) as request:
            self.assertTrue(publish.published("splice-core", "0.2.0", float("inf")))
        self.assertEqual(request.call_args.args[0].full_url, "https://index.crates.io/sp/li/splice-core")
        self.sleep.assert_called_once_with(22)

    def test_fallback_and_retry_budget(self):
        self.assertEqual(publish.retry_delay(None), 610)
        with self.assertRaisesRegex(RuntimeError, "exceeds the two-hour retry budget"):
            publish.wait_for_rate_limit(None, publish.time.monotonic() + 600)
        self.sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
