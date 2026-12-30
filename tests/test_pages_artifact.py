import unittest
from unittest.mock import Mock
from urllib.error import URLError

from scripts.wait_for_pages_artifact import wait_for_artifact


def metadata(**changes):
    return dict(id=42, name="github-pages-2", workflow_run={"id": 99},
                expired=False, size_in_bytes=123, **{}) | changes


class PagesArtifactTest(unittest.TestCase):
    def check(self, fetch, sleep, **kwargs):
        wait_for_artifact(fetch, "42", "github-pages-2", "99", sleep,
                          attempts=3, interval=5, grace=10, **kwargs)

    def test_eventual_visibility_after_api_error_and_empty(self):
        fetch = Mock(side_effect=[URLError("not visible"), {}, metadata()])
        sleep = Mock()
        self.check(fetch, sleep)
        self.assertEqual(fetch.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [5, 5, 10])

    def test_immediate_visibility_still_waits_grace(self):
        sleep = Mock()
        self.check(Mock(return_value=metadata()), sleep)
        sleep.assert_called_once_with(10)

    def test_stale_wrong_or_invalid_artifact_never_deploys(self):
        for invalid in [
            metadata(id=41), metadata(name="github-pages-1"),
            metadata(workflow_run={"id": 98}), metadata(expired=True),
            metadata(size_in_bytes=0), {},
        ]:
            with self.subTest(invalid=invalid):
                fetch = Mock(return_value=invalid)
                sleep = Mock()
                with self.assertRaises(RuntimeError):
                    self.check(fetch, sleep)
                self.assertEqual(fetch.call_count, 3)
                self.assertEqual([c.args[0] for c in sleep.call_args_list], [5, 5])

    def test_missing_upload_id_does_not_query_api(self):
        fetch = Mock()
        with self.assertRaises(ValueError):
            wait_for_artifact(fetch, "", "github-pages-2", "99", Mock())
        fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
