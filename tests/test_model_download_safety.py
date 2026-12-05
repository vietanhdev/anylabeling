import functools
import http.server
import os
import shutil
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest.mock import MagicMock, patch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from anylabeling.services.auto_labeling.model_manager import ModelManager

MODULE = "anylabeling.services.auto_labeling.model_manager"


class _LoopbackZipServer:
    """Serve one benign model ZIP on 127.0.0.1 and record requests."""

    def __init__(self, root):
        self.serve_dir = os.path.join(root, "serve")
        os.makedirs(self.serve_dir)
        self.zip_path = os.path.join(self.serve_dir, "model.zip")
        with zipfile.ZipFile(self.zip_path, "w") as archive:
            archive.writestr(
                "model/config.yaml",
                "type: yolov8\nname: model\ndisplay_name: Model\n",
            )
            archive.writestr("model/FROM_ZIP.txt", "marker\n")
        self.requests = []
        requests = self.requests

        class Handler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, fmt, *args):
                requests.append(self.path)

        self.server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0),
            functools.partial(Handler, directory=self.serve_dir),
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/model.zip"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class ModelDownloadSafetyTestBase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.home = os.path.join(self.root, "home")
        os.makedirs(self.home)
        env = patch.dict(os.environ, {"HOME": self.home, "USERPROFILE": self.home})
        env.start()
        self.addCleanup(env.stop)

        # A user folder holding a custom model YAML and an unrelated file.
        self.user_dir = os.path.join(self.root, "user_folder")
        os.makedirs(self.user_dir)
        self.decoy = os.path.join(self.user_dir, "keep_me.txt")
        with open(self.decoy, "w", encoding="utf-8") as f:
            f.write("user data\n")

    def write_yaml(self, path, text):
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def make_manager_with_custom_model(self, yaml_text):
        config_file = self.write_yaml(
            os.path.join(self.user_dir, "custom.yaml"), yaml_text
        )
        app_config = {"custom_models": [{"config_file": config_file}]}
        with (
            patch(f"{MODULE}.get_config", return_value=app_config),
            patch(f"{MODULE}.save_config"),
        ):
            manager = ModelManager()
        index = next(
            i
            for i, model in enumerate(manager.model_configs)
            if model.get("name") == "custom"
        )
        return manager, index, config_file


class TestCustomModelCannotDownload(ModelDownloadSafetyTestBase):
    def test_custom_yaml_cannot_override_app_owned_fields(self):
        manager, index, config_file = self.make_manager_with_custom_model(
            "type: yolov8\nname: custom\ndisplay_name: Custom\n"
            "has_downloaded: false\nis_custom_model: false\n"
            "config_file: /elsewhere/config.yaml\n"
            "download_url: https://example.invalid/model.zip\n"
        )

        model_config = manager.model_configs[index]
        self.assertIs(model_config["has_downloaded"], True)
        self.assertIs(model_config["is_custom_model"], True)
        self.assertEqual(
            model_config["config_file"], os.path.normpath(os.path.abspath(config_file))
        )

    def test_custom_model_with_download_url_keeps_its_folder(self):
        server = _LoopbackZipServer(self.root)
        self.addCleanup(server.close)
        manager, index, config_file = self.make_manager_with_custom_model(
            "type: yolov8\nname: custom\ndisplay_name: Custom\n"
            f"has_downloaded: false\ndownload_url: {server.url}\n"
        )

        with patch(f"{MODULE}.ModelRegistry.get", return_value=MagicMock()):
            result = manager._load_model(index)

        self.assertTrue(os.path.isfile(self.decoy))
        self.assertTrue(os.path.isfile(config_file))
        self.assertFalse(os.path.exists(os.path.join(self.user_dir, "FROM_ZIP.txt")))
        self.assertEqual(server.requests, [])
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
