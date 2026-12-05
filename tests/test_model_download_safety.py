import functools
import http.server
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from unittest.mock import MagicMock, patch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from anylabeling.services.auto_labeling.model_manager import (
    HttpsOnlyRedirectHandler,
    ModelManager,
    download_file,
    get_models_dir,
    is_inside_dir,
)

MODULE = "anylabeling.services.auto_labeling.model_manager"

# Messages of the guards in _download_and_extract_model(), so each test
# proves the guard it is about rather than any ValueError.
CUSTOM = "Custom models cannot be downloaded"
OUTSIDE = "outside the models folder"
NOT_IN_CATALOG = "Only built-in models can be downloaded"
NOT_HTTPS = "must use https"


class _LoopbackZipServer:
    """Serve one benign model ZIP on 127.0.0.1 and record requests.

    Paths in redirects answer with a 302 to the mapped location.
    """

    def __init__(self, root, redirects=None):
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
        if redirects is None:
            redirects = {}

        class Handler(http.server.SimpleHTTPRequestHandler):
            def do_GET(self):
                if self.path in redirects:
                    self.send_response(302)
                    self.send_header("Location", redirects[self.path])
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                super().do_GET()

            def log_message(self, fmt, *args):
                requests.append(self.path)

        self.server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0),
            functools.partial(Handler, directory=self.serve_dir),
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.url = f"{self.base_url}/model.zip"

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


class ManagedModelsTestBase(ModelDownloadSafetyTestBase):
    def setUp(self):
        super().setUp()
        # Built-in models download only what the bundled catalog lists, so
        # these tests use their own catalog with a "builtin" model.
        self.catalog = [
            {
                "name": "builtin",
                "type": "yolov8",
                "display_name": "Builtin",
                "download_url": "https://example.invalid/model.zip",
            }
        ]
        catalog = patch(
            f"{MODULE}.load_model_catalog",
            side_effect=lambda: [dict(model) for model in self.catalog],
        )
        catalog.start()
        self.addCleanup(catalog.stop)
        with patch.object(ModelManager, "load_model_configs"):
            self.manager = ModelManager()
        self.models_dir = os.path.join(self.home, "anylabeling_data", "models")
        os.makedirs(self.models_dir)

    def managed_config(self, download_url):
        model_dir = os.path.join(self.models_dir, "builtin")
        os.makedirs(model_dir)
        return self.write_yaml(
            os.path.join(model_dir, "config.yaml"),
            "type: yolov8\nname: builtin\ndisplay_name: Builtin\n"
            f"has_downloaded: false\ndownload_url: {download_url}\n",
        )

    def register_in_catalog(self, folder):
        """Name folder in the test catalog, so only containment can refuse it."""
        name = os.path.relpath(folder, self.models_dir)
        self.catalog.append(
            {"name": name, "download_url": "https://example.invalid/model.zip"}
        )

    def assert_refused(self, model_config, folder, message):
        before = sorted(os.listdir(folder))
        with (
            patch(f"{MODULE}.download_file") as download,
            patch(f"{MODULE}.snapshot_download") as snapshot_download,
        ):
            with self.assertRaisesRegex(ValueError, message):
                self.manager._download_and_extract_model(model_config)
        download.assert_not_called()
        snapshot_download.assert_not_called()
        self.assertTrue(os.path.isfile(os.path.join(folder, "config.yaml")))
        self.assertEqual(sorted(os.listdir(folder)), before)


class TestDownloadAndExtractGuards(ManagedModelsTestBase):
    def test_refuses_folder_outside_models_dir(self):
        config_file = self.write_yaml(
            os.path.join(self.user_dir, "config.yaml"),
            "type: yolov8\nname: x\ndisplay_name: X\nhas_downloaded: false\n"
            "download_url: https://example.invalid/model.zip\n",
        )
        self.register_in_catalog(self.user_dir)
        for path in (
            config_file,
            os.path.join(
                self.models_dir, "..", "..", "..", "user_folder", "config.yaml"
            ),
        ):
            with self.subTest(path=path):
                self.assert_refused({"config_file": path}, self.user_dir, OUTSIDE)
                self.assertTrue(os.path.isfile(self.decoy))

    def test_refuses_sibling_folder_with_models_prefix(self):
        # A plain string-prefix check would wrongly accept "models-evil".
        sibling = os.path.join(self.home, "anylabeling_data", "models-evil")
        for folder in (sibling, os.path.join(sibling, "builtin")):
            with self.subTest(folder=folder):
                os.makedirs(folder, exist_ok=True)
                self.register_in_catalog(folder)
                config_file = self.write_yaml(
                    os.path.join(folder, "config.yaml"),
                    "name: x\nhas_downloaded: false\n"
                    "download_url: https://example.invalid/model.zip\n",
                )
                self.assert_refused({"config_file": config_file}, folder, OUTSIDE)

    def test_refuses_models_dir_itself(self):
        self.write_yaml(
            os.path.join(self.models_dir, "config.yaml"),
            "name: x\nhas_downloaded: false\n"
            "download_url: https://example.invalid/model.zip\n",
        )
        self.register_in_catalog(self.models_dir)
        self.assert_refused(
            {"config_file": os.path.join(self.models_dir, "config.yaml")},
            self.models_dir,
            OUTSIDE,
        )

    def test_refuses_symlink_out_of_models_dir(self):
        self.write_yaml(
            os.path.join(self.user_dir, "config.yaml"),
            "name: x\nhas_downloaded: false\n"
            "download_url: https://example.invalid/model.zip\n",
        )
        link = os.path.join(self.models_dir, "linked")
        try:
            os.symlink(self.user_dir, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available")
        self.register_in_catalog(link)
        self.assert_refused(
            {"config_file": os.path.join(link, "config.yaml")}, self.user_dir, OUTSIDE
        )
        self.assertTrue(os.path.isfile(self.decoy))

    def test_refuses_catalog_model_folder_symlinked_outside(self):
        # get_catalog_model() matches this folder (both sides resolve to
        # the same real path), so only the containment check refuses it.
        self.write_yaml(
            os.path.join(self.user_dir, "config.yaml"),
            "name: builtin\nhas_downloaded: false\n"
            "download_url: https://example.invalid/model.zip\n",
        )
        link = os.path.join(self.models_dir, "builtin")
        try:
            os.symlink(self.user_dir, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available")
        self.assert_refused(
            {"config_file": os.path.join(link, "config.yaml")}, self.user_dir, OUTSIDE
        )
        self.assertTrue(os.path.isfile(self.decoy))
        self.assertTrue(os.path.islink(link))

    def test_refuses_custom_model(self):
        config_file = self.managed_config("https://example.invalid/model.zip")
        self.assert_refused(
            {"config_file": config_file, "is_custom_model": True},
            os.path.dirname(config_file),
            CUSTOM,
        )

    def test_refuses_non_https_urls(self):
        server = _LoopbackZipServer(self.root)
        self.addCleanup(server.close)
        for index, url in enumerate(
            (server.url, "file://" + server.zip_path, "ftp://127.0.0.1/model.zip")
        ):
            with self.subTest(url=url):
                self.catalog.append({"name": f"builtin{index}", "download_url": url})
                model_dir = os.path.join(self.models_dir, f"builtin{index}")
                os.makedirs(model_dir)
                config_file = self.write_yaml(
                    os.path.join(model_dir, "config.yaml"),
                    "type: yolov8\nname: builtin\ndisplay_name: Builtin\n"
                    f"has_downloaded: false\ndownload_url: {url}\n",
                )
                self.assert_refused({"config_file": config_file}, model_dir, NOT_HTTPS)
        self.assertEqual(server.requests, [])

    def test_refuses_managed_folder_not_in_catalog(self):
        model_dir = os.path.join(self.models_dir, "not_in_catalog")
        os.makedirs(model_dir)
        config_file = self.write_yaml(
            os.path.join(model_dir, "config.yaml"),
            "type: yolov8\nname: builtin\ndisplay_name: X\nhas_downloaded: false\n"
            "download_url: https://example.invalid/model.zip\n",
        )
        with (
            patch(f"{MODULE}.download_file") as download,
            self.assertRaisesRegex(ValueError, NOT_IN_CATALOG),
        ):
            self.manager._download_and_extract_model({"config_file": config_file})
        download.assert_not_called()
        self.assert_refused({"config_file": config_file}, model_dir, NOT_IN_CATALOG)

    def test_malformed_config_downloads_catalog_url(self):
        config_file = self.managed_config("https://example.invalid/model.zip")
        self.write_yaml(config_file, "- not\n- a mapping\n")
        extracted = os.path.join(self.root, "tmp_extract", "model")
        os.makedirs(extracted)
        self.write_yaml(os.path.join(extracted, "config.yaml"), "name: builtin\n")

        with patch.object(self.manager, "download_zip", return_value=extracted) as dl:
            result = self.manager._download_and_extract_model(
                {"config_file": config_file}
            )

        self.assertEqual(dl.call_args.args[1], "https://example.invalid/model.zip")
        self.assertIs(result["has_downloaded"], True)

    def test_https_download_into_models_dir_still_works(self):
        config_file = self.managed_config("https://example.invalid/model.zip")
        extracted = os.path.join(self.root, "tmp_extract", "model")
        os.makedirs(extracted)
        self.write_yaml(
            os.path.join(extracted, "config.yaml"),
            "type: yolov8\nname: builtin\ndisplay_name: Builtin\nmodel_path: m.onnx\n",
        )
        self.write_yaml(os.path.join(extracted, "m.onnx"), "weights")

        with patch.object(self.manager, "download_zip", return_value=extracted) as dl:
            result = self.manager._download_and_extract_model(
                {"config_file": config_file}
            )

        dl.assert_called_once()
        self.assertEqual(dl.call_args.args[1], "https://example.invalid/model.zip")
        self.assertIs(result["has_downloaded"], True)
        self.assertEqual(result["config_file"], config_file)
        self.assertTrue(
            os.path.isfile(os.path.join(os.path.dirname(config_file), "m.onnx"))
        )


class TestModelsDirContainmentAcrossPlatforms(ManagedModelsTestBase):
    """Containment checks that depend on how each OS spells paths."""

    def assert_refused_as_outside(self, config_file, folder):
        self.assert_refused({"config_file": config_file}, folder, OUTSIDE)

    def write_outside_config(self):
        self.register_in_catalog(self.user_dir)
        return self.write_yaml(
            os.path.join(self.user_dir, "config.yaml"),
            "name: x\nhas_downloaded: false\n"
            "download_url: https://example.invalid/model.zip\n",
        )

    def assert_download_accepted(self, config_file):
        extracted = os.path.join(tempfile.mkdtemp(dir=self.root), "model")
        os.makedirs(extracted)
        self.write_yaml(os.path.join(extracted, "config.yaml"), "name: builtin\n")
        self.write_yaml(os.path.join(extracted, "FROM_ZIP.txt"), "marker\n")
        with patch.object(self.manager, "download_zip", return_value=extracted) as dl:
            result = self.manager._download_and_extract_model(
                {"config_file": config_file}
            )
        dl.assert_called_once()
        self.assertIs(result["has_downloaded"], True)
        self.assertTrue(
            os.path.isfile(os.path.join(os.path.dirname(config_file), "FROM_ZIP.txt"))
        )

    @unittest.skipUnless(os.name == "nt", "Windows paths are case-insensitive")
    def test_windows_case_insensitive_paths(self):
        # Folders that do not exist yet keep the case they are written in
        # after realpath(), so only normcase() makes these comparisons work.
        base = os.path.join(self.root, "case")
        models_dir = os.path.join(base, "anylabeling_data", "models")
        upper = os.path.join(base, "ANYLABELING_DATA", "MODELS")
        self.assertTrue(is_inside_dir(os.path.join(upper, "builtin"), models_dir))
        self.assertTrue(is_inside_dir(os.path.join(models_dir, "builtin"), upper))
        for outside in (
            upper,
            os.path.join(base, "ANYLABELING_DATA", "builtin"),
            os.path.join(base, "ANYLABELING_DATA", "MODELS-evil", "builtin"),
            os.path.join(self.root, "CASE-other", "anylabeling_data", "models", "x"),
        ):
            with self.subTest(outside=outside):
                self.assertFalse(is_inside_dir(outside, models_dir))

        # The real managed folder, addressed with different letter case.
        config_file = self.managed_config("https://example.invalid/model.zip")
        self.assert_download_accepted(config_file.upper())
        self.assertTrue(os.path.isfile(self.decoy))
        self.assert_refused_as_outside(
            self.write_outside_config().upper(), self.user_dir
        )

    def test_refuses_when_paths_have_no_common_root(self):
        # os.path.commonpath raises ValueError for paths on different
        # Windows drives; simulate that on every OS.
        config_file = self.managed_config("https://example.invalid/model.zip")
        model_dir = os.path.dirname(config_file)
        no_common_root = ValueError("Paths don't have the same drive")
        with patch(f"{MODULE}.os.path.commonpath", side_effect=no_common_root):
            self.assertFalse(is_inside_dir(model_dir, self.models_dir))
            self.assert_refused_as_outside(config_file, model_dir)
        self.assertEqual(os.listdir(model_dir), ["config.yaml"])

    @unittest.skipUnless(os.name == "nt", "drive letters exist only on Windows")
    def test_windows_other_drive_is_refused(self):
        drive = os.path.splitdrive(os.path.realpath(get_models_dir()))[0].upper()
        other = "Y:" if drive == "Z:" else "Z:"
        other_dir = other + "\\anylabeling_data\\models\\builtin"
        self.assertFalse(is_inside_dir(other_dir, get_models_dir()))
        with (
            patch(f"{MODULE}.download_file") as download,
            self.assertRaisesRegex(ValueError, OUTSIDE),
        ):
            self.manager._download_and_extract_model(
                {"config_file": other_dir + "\\config.yaml"}
            )
        download.assert_not_called()

    def test_models_dir_reached_through_symlinked_parent(self):
        # Like /var -> /private/var on macOS: HOME itself is a symlink.
        home_link = os.path.join(self.root, "home_link")
        try:
            os.symlink(self.home, home_link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available")
        env = patch.dict(os.environ, {"HOME": home_link, "USERPROFILE": home_link})
        env.start()
        self.addCleanup(env.stop)
        self.assertEqual(
            get_models_dir(), os.path.join(home_link, "anylabeling_data", "models")
        )

        real_config = self.managed_config("https://example.invalid/model.zip")
        link_config = os.path.join(
            get_models_dir(), "builtin", os.path.basename(real_config)
        )
        for config_file in (link_config, real_config):
            with self.subTest(config_file=config_file):
                self.assertTrue(
                    is_inside_dir(os.path.dirname(config_file), get_models_dir())
                )
        self.assert_download_accepted(link_config)

        self.assert_refused_as_outside(self.write_outside_config(), self.user_dir)
        self.assertFalse(is_inside_dir(home_link, get_models_dir()))
        self.assertTrue(os.path.isfile(self.decoy))


class TestLoadModelSkipsDownloadForCustomModels(ModelDownloadSafetyTestBase):
    def test_load_model_gate_alone_keeps_custom_model_out_of_download(self):
        # has_downloaded is deliberately left False here, so only the
        # is_custom_model check in _load_model() stands between this config
        # and the download step.
        with patch.object(ModelManager, "load_model_configs"):
            manager = ModelManager()
        manager.model_configs = [
            {
                "type": "yolov8",
                "name": "custom",
                "display_name": "Custom",
                "config_file": os.path.join(self.user_dir, "custom.yaml"),
                "is_custom_model": True,
                "has_downloaded": False,
            }
        ]
        with (
            patch.object(manager, "_download_and_extract_model") as download,
            patch(f"{MODULE}.ModelRegistry.get", return_value=MagicMock()),
        ):
            result = manager._load_model(0)

        download.assert_not_called()
        self.assertIsNotNone(result)
        self.assertTrue(os.path.isfile(self.decoy))


class TestDownloadFileRedirects(ModelDownloadSafetyTestBase):
    def test_refuses_redirect_to_http(self):
        redirects = {}
        server = _LoopbackZipServer(self.root, redirects)
        self.addCleanup(server.close)
        redirects["/start"] = server.url  # plain http on the same server
        target = os.path.join(self.root, "download.zip")

        with self.assertRaises(urllib.error.HTTPError) as caught:
            download_file(f"{server.base_url}/start", target)

        self.assertEqual(caught.exception.code, 302)
        self.assertIn("non-https", str(caught.exception))

        # The http target was never fetched.
        self.assertEqual(server.requests, ["/start"])

    def test_download_zip_reports_refused_redirect(self):
        redirects = {}
        server = _LoopbackZipServer(self.root, redirects)
        self.addCleanup(server.close)
        redirects["/start.zip"] = server.url
        with patch.object(ModelManager, "load_model_configs"):
            manager = ModelManager()
        statuses = []
        manager.new_model_status.connect(statuses.append)
        tmp_dir = os.path.join(self.root, "tmp")
        os.makedirs(tmp_dir)

        result = manager.download_zip(tmp_dir, f"{server.base_url}/start.zip")

        self.assertIsNone(result)
        self.assertEqual(server.requests, ["/start.zip"])
        self.assertEqual(
            statuses[-1], f"Could not download {server.base_url}/start.zip"
        )
        self.assertFalse(os.path.exists(os.path.join(tmp_dir, "extract")))

    def test_follows_redirect_to_https(self):
        request = urllib.request.Request("https://example.invalid/a.zip")
        handler = HttpsOnlyRedirectHandler()
        new_request = handler.redirect_request(
            request, None, 302, "Found", {}, "https://cdn.example.invalid/a.zip"
        )
        self.assertEqual(new_request.full_url, "https://cdn.example.invalid/a.zip")
        for target in ("http://cdn.example.invalid/a.zip", "file:///etc/passwd"):
            with self.subTest(target=target):
                with self.assertRaises(urllib.error.HTTPError):
                    handler.redirect_request(request, None, 302, "Found", {}, target)

    def test_downloads_file_and_reports_progress(self):
        server = _LoopbackZipServer(self.root)
        self.addCleanup(server.close)
        target = os.path.join(self.root, "download.zip")
        progress = []

        download_file(server.url, target, reporthook=lambda *a: progress.append(a))

        with open(server.zip_path, "rb") as expected, open(target, "rb") as actual:
            self.assertEqual(actual.read(), expected.read())
        size = os.path.getsize(server.zip_path)
        self.assertEqual(progress[0], (0, 8192, size))
        self.assertEqual(progress[-1][2], size)
        self.assertGreaterEqual(progress[-1][0] * progress[-1][1], size)


if __name__ == "__main__":
    unittest.main()
