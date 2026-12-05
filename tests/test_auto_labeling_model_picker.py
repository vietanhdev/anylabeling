"""Drive the Auto Labeling panel's model picker through real model loading.

The tests use the real AutoLabelingWidget and ModelManager. Only the file
dialog, message boxes and the network call are stubbed. HOME and the user
config point into a temp folder, so nothing outside it is written.
"""

import os
import shutil
import tempfile
import time
import unittest
import zipfile
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import yaml
from PyQt6 import QtCore, QtWidgets

import anylabeling.config as anylabeling_config
from anylabeling.views.labeling.widgets.auto_labeling import auto_labeling

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
WIDGET_MODULE = "anylabeling.views.labeling.widgets.auto_labeling.auto_labeling"
MANAGER_MODULE = "anylabeling.services.auto_labeling.model_manager"
# What the status line shows when YOLOv8 cannot find its ONNX file.
YOLOV8_MISSING_WEIGHTS_STATUS = (
    "Error in loading model: Could not download or initialize YOLOv8 model."
)


class _FakeModel:
    """Stand-in for a model class once the config has been accepted."""

    class Meta:
        output_modes = {"rectangle": "Rectangle"}
        default_output_mode = "rectangle"

    instances = []

    def __init__(self, model_config, on_message):
        self.model_config = model_config
        _FakeModel.instances.append(self)

    def get_required_widgets(self):
        return ["button_run"]

    def set_output_mode(self, mode):
        pass

    def unload(self):
        pass


def _write_zip(path, files):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)


class CustomModelUITestBase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.home = os.path.join(self.root, "home")
        os.makedirs(self.home)
        for patcher in (
            # Other test modules replace QCoreApplication.translate with a
            # two-argument lambda at import time; uic calls it with three.
            mock.patch.object(
                QtCore.QCoreApplication,
                "translate",
                staticmethod(lambda context, text, *args: text),
            ),
            mock.patch.dict(os.environ, {"HOME": self.home, "USERPROFILE": self.home}),
            mock.patch.object(
                anylabeling_config,
                "current_config_file",
                os.path.join(self.home, ".anylabelingrc"),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

        # Folder the user picks a YAML from, with an unrelated file in it.
        self.user_dir = os.path.join(self.root, "user_folder")
        os.makedirs(self.user_dir)
        self.decoy = os.path.join(self.user_dir, "keep_me.txt")
        with open(self.decoy, "w", encoding="utf-8") as f:
            f.write("user data\n")

        # Record every download attempt; a stub writes a benign archive so a
        # regression would really reach the extract step instead of erroring.
        self.download_urls = []
        self.archive_files = {"model/config.yaml": "name: from_zip\n"}

        def fake_download_file(url, filename, reporthook=None):
            self.download_urls.append(url)
            _write_zip(filename, self.archive_files)

        self.message_boxes = []

        def fake_message_box(*args, **kwargs):
            self.message_boxes.append(args)
            return QtWidgets.QMessageBox.StandardButton.Ok

        for patcher in (
            mock.patch(
                f"{MANAGER_MODULE}.download_file", side_effect=fake_download_file
            ),
            mock.patch(f"{MANAGER_MODULE}.snapshot_download"),
            mock.patch.object(QtWidgets.QMessageBox, "exec", fake_message_box),
            mock.patch.object(QtWidgets.QMessageBox, "critical", fake_message_box),
            mock.patch.object(QtWidgets.QMessageBox, "warning", fake_message_box),
            mock.patch.object(QtWidgets.QMessageBox, "information", fake_message_box),
            mock.patch.object(QtWidgets.QMessageBox, "question", fake_message_box),
        ):
            started = patcher.start()
            self.addCleanup(patcher.stop)
            if patcher.attribute == "snapshot_download":
                self.snapshot_download = started

        self.parent = mock.Mock()
        self.widget = auto_labeling.AutoLabelingWidget(self.parent)
        self.loaded = []
        self.widget.model_manager.model_loaded.connect(self.loaded.append)
        self.addCleanup(self._close_widget)

    def _close_widget(self):
        thread = self.widget.model_manager.model_download_thread
        if thread is not None:
            thread.quit()
            thread.wait(5000)
        self.widget.model_manager.unload_model()
        self.widget.hide()
        self.widget.deleteLater()
        _APP.processEvents()

    def write_yaml(self, path, config):
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f)
        return path

    def wait_for_model_loaded(self, timeout=20):
        deadline = time.monotonic() + timeout
        while not self.loaded and time.monotonic() < deadline:
            _APP.processEvents()
            time.sleep(0.01)
        _APP.processEvents()
        self.assertEqual(len(self.loaded), 1, "model loading did not finish")
        return self.loaded[0]

    def pick_custom_model_in_ui(self, config_file):
        """Choose "...Load Custom Model" and pick config_file in the dialog."""
        combobox = self.widget.model_select_combobox
        dialog = mock.MagicMock()
        dialog.exec.return_value = 1
        dialog.selectedFiles.return_value = [config_file]
        with mock.patch(f"{WIDGET_MODULE}.QFileDialog") as dialog_class:
            dialog_class.return_value = dialog
            combobox.setCurrentIndex(combobox.findData("load_custom_model"))
        dialog_class.assert_called_once()
        dialog.exec.assert_called_once()

    def status_text(self):
        return self.widget.model_status_label.text()

    def custom_config(self, **extra):
        config = {
            "type": "yolov8",
            "name": "custom",
            "display_name": "My Detector",
            "model_path": "weights.onnx",
            "input_width": 640,
            "input_height": 640,
            "score_threshold": 0.5,
            "nms_threshold": 0.45,
            "confidence_threshold": 0.25,
            "classes": ["cat"],
        }
        config.update(extra)
        return config


class TestCustomModelThroughUI(CustomModelUITestBase):
    def test_custom_yaml_with_download_url_does_not_download(self):
        config_file = self.write_yaml(
            os.path.join(self.user_dir, "custom.yaml"),
            self.custom_config(
                has_downloaded=False,
                download_url="https://example.invalid/model.zip",
            ),
        )

        self.pick_custom_model_in_ui(config_file)
        result = self.wait_for_model_loaded()

        # Nothing was fetched and the user's folder is untouched.
        self.assertEqual(self.download_urls, [])
        self.snapshot_download.assert_not_called()
        self.assertTrue(os.path.isfile(self.decoy))
        self.assertEqual(
            sorted(os.listdir(self.user_dir)), ["custom.yaml", "keep_me.txt"]
        )

        # Loading continued as a normal custom model and stopped at the
        # missing weights; the user is told why, in the status line.
        self.assertEqual(result, {})
        self.assertEqual(self.status_text(), YOLOV8_MISSING_WEIGHTS_STATUS)
        self.assertEqual(self.message_boxes, [])

        # The picker is usable again and the model stays listed as a user model.
        combobox = self.widget.model_select_combobox
        self.assertTrue(combobox.isEnabled())
        self.assertEqual(combobox.currentIndex(), 0)
        index = combobox.findData(os.path.normpath(config_file))
        self.assertGreater(index, 1)
        self.assertEqual(combobox.itemText(index), "(User) My Detector")
        saved = anylabeling_config.get_config()["custom_models"]
        self.assertEqual([m["config_file"] for m in saved], [config_file])

    def test_custom_yaml_reaches_model_class_without_weights(self):
        config_file = self.write_yaml(
            os.path.join(self.user_dir, "custom.yaml"), self.custom_config()
        )

        self.pick_custom_model_in_ui(config_file)
        result = self.wait_for_model_loaded()

        # Without weights the real YOLOv8 class stops at its model file check
        # (YOLOv8.__init__), the first step that needs the ONNX file.
        self.assertEqual(result, {})
        self.assertEqual(self.status_text(), YOLOV8_MISSING_WEIGHTS_STATUS)
        self.assertEqual(self.download_urls, [])
        self.assertTrue(os.path.isfile(self.decoy))
        self.assertTrue(self.widget.model_select_combobox.isEnabled())

    def test_custom_yaml_loads_when_model_class_accepts_it(self):
        weights = os.path.join(self.user_dir, "weights.onnx")
        with open(weights, "wb") as f:
            f.write(b"not a real model")
        config_file = self.write_yaml(
            os.path.join(self.user_dir, "custom.yaml"), self.custom_config()
        )
        _FakeModel.instances.clear()

        with mock.patch(f"{MANAGER_MODULE}.ModelRegistry.get", return_value=_FakeModel):
            self.pick_custom_model_in_ui(config_file)
            result = self.wait_for_model_loaded()

        self.assertEqual(len(_FakeModel.instances), 1)
        model_config = _FakeModel.instances[0].model_config
        self.assertEqual(model_config["config_file"], os.path.normpath(config_file))
        self.assertIs(model_config["is_custom_model"], True)
        self.assertEqual(result["config_file"], os.path.normpath(config_file))
        self.assertEqual(self.status_text(), "Model loaded. Ready for labeling.")
        combobox = self.widget.model_select_combobox
        self.assertTrue(combobox.isEnabled())
        self.assertEqual(combobox.currentText(), "(User) My Detector")
        self.assertFalse(self.widget.button_run.isHidden())
        self.assertEqual(self.download_urls, [])
        self.assertEqual(self.message_boxes, [])


class TestBuiltInModelThroughUI(CustomModelUITestBase):
    def test_selecting_undownloaded_builtin_model_downloads_into_models_dir(self):
        manager = self.widget.model_manager
        builtin = next(
            m
            for m in manager.get_model_configs()
            if not m["is_custom_model"]
            and m["type"] == "yolov8"
            and m["download_url"].endswith(".zip")
        )
        model_dir = os.path.dirname(builtin["config_file"])
        self.assertEqual(
            os.path.dirname(model_dir),
            os.path.join(self.home, "anylabeling_data", "models"),
        )
        self.assertIs(builtin["has_downloaded"], False)
        self.archive_files = {
            "model/config.yaml": yaml.safe_dump(
                {k: builtin[k] for k in ("type", "name", "display_name")}
            ),
            "model/FROM_ZIP.txt": "marker\n",
        }

        combobox = self.widget.model_select_combobox
        combobox.setCurrentIndex(combobox.findData(builtin["config_file"]))
        self.wait_for_model_loaded()

        # The download was asked for the catalog's https URL ...
        self.assertEqual(self.download_urls, [builtin["download_url"]])
        self.assertTrue(self.download_urls[0].startswith("https://"))
        # ... and the archive replaced only the managed model folder.
        self.assertTrue(os.path.isfile(os.path.join(model_dir, "FROM_ZIP.txt")))
        with open(builtin["config_file"], encoding="utf-8") as f:
            self.assertIs(yaml.safe_load(f)["has_downloaded"], True)
        self.assertTrue(os.path.isfile(self.decoy))
        # The stub archive's config has no model_path or weights, so the
        # model class rejects it right after extraction.
        self.assertEqual(
            self.status_text(), "Error in loading model: Missing config: model_path"
        )
        self.assertTrue(combobox.isEnabled())
        self.assertEqual(self.message_boxes, [])


class TestCustomEntryForBuiltInConfig(CustomModelUITestBase):
    """A custom entry may point at a built-in model's own config.yaml.

    Loading it must not stop the built-in model from being downloaded.
    """

    def setUp(self):
        super().setUp()
        self.builtin = next(
            m
            for m in self.widget.model_manager.get_model_configs()
            if not m["is_custom_model"]
            and m["type"] == "yolov8"
            and m["download_url"].endswith(".zip")
        )
        self.model_dir = os.path.dirname(self.builtin["config_file"])
        self.archive_files = {
            "model/config.yaml": yaml.safe_dump(
                {k: self.builtin[k] for k in ("type", "name", "display_name")}
            ),
            "model/FROM_ZIP.txt": "marker\n",
        }

    def assert_builtin_downloaded(self):
        self.assertEqual(self.download_urls, [self.builtin["download_url"]])
        self.assertTrue(os.path.isfile(os.path.join(self.model_dir, "FROM_ZIP.txt")))
        with open(self.builtin["config_file"], encoding="utf-8") as f:
            self.assertIs(yaml.safe_load(f)["has_downloaded"], True)
        self.assertTrue(os.path.isfile(self.decoy))
        self.assertTrue(self.widget.model_select_combobox.isEnabled())
        self.assertEqual(self.message_boxes, [])

    def test_loading_builtin_config_as_custom_model_still_downloads(self):
        self.pick_custom_model_in_ui(self.builtin["config_file"])
        self.wait_for_model_loaded()

        self.assert_builtin_downloaded()

    def test_saved_custom_entry_for_builtin_config_does_not_block_download(self):
        # An entry like this may already be in ~/.anylabelingrc.
        with open(self.builtin["config_file"], encoding="utf-8") as f:
            entry = yaml.safe_load(f)
        entry.update(config_file=self.builtin["config_file"], last_used=time.time())
        config = anylabeling_config.get_config()
        config["custom_models"] = [entry]
        anylabeling_config.save_config(config)
        # Simulate a restart reading the saved list.
        self.widget.model_manager.load_model_configs()

        combobox = self.widget.model_select_combobox
        indexes = [
            i
            for i in range(combobox.count())
            if combobox.itemData(i) == self.builtin["config_file"]
        ]
        texts = sorted(combobox.itemText(i) for i in indexes)
        display_name = self.builtin["display_name"]
        self.assertEqual(texts, [f"(User) {display_name}", display_name])
        builtin_index = next(i for i in indexes if combobox.itemText(i) == display_name)
        combobox.setCurrentIndex(builtin_index)
        self.wait_for_model_loaded()

        self.assert_builtin_downloaded()


class TestBuiltInDownloadUsesCatalog(CustomModelUITestBase):
    """A built-in model downloads from models.yaml, never from its config.yaml."""

    EVIL_URL = "https://evil.example.invalid/other.zip"

    def builtin_model(self, hugging_face=False):
        return next(
            m
            for m in self.widget.model_manager.get_model_configs()
            if not m["is_custom_model"]
            and m["download_url"].endswith(".zip") != hugging_face
            and (hugging_face or m["type"] == "yolov8")
        )

    def tamper_config(self, builtin, **extra):
        config = {k: builtin[k] for k in ("type", "name", "display_name")}
        config.update(has_downloaded=False, download_url=self.EVIL_URL)
        config.update(extra)
        return config

    def select_builtin(self, builtin):
        # Reload as on a restart, so the tampered file is what the app read.
        self.widget.model_manager.load_model_configs()
        combobox = self.widget.model_select_combobox
        index = next(
            i
            for i in range(combobox.count())
            if combobox.itemData(i) == builtin["config_file"]
            and combobox.itemText(i) == builtin["display_name"]
        )
        combobox.setCurrentIndex(index)
        self.wait_for_model_loaded()

    def assert_downloaded_from_catalog(self, builtin):
        self.assertEqual(self.download_urls, [builtin["download_url"]])
        model_dir = os.path.dirname(builtin["config_file"])
        self.assertTrue(os.path.isfile(os.path.join(model_dir, "FROM_ZIP.txt")))
        with open(builtin["config_file"], encoding="utf-8") as f:
            self.assertIs(yaml.safe_load(f)["has_downloaded"], True)

    def use_catalog_archive(self, builtin):
        self.archive_files = {
            "model/config.yaml": yaml.safe_dump(
                {k: builtin[k] for k in ("type", "name", "display_name")}
            ),
            "model/FROM_ZIP.txt": "marker\n",
        }

    def test_selecting_builtin_with_overwritten_config_uses_catalog_url(self):
        builtin = self.builtin_model()
        self.use_catalog_archive(builtin)
        self.write_yaml(builtin["config_file"], self.tamper_config(builtin))

        self.select_builtin(builtin)

        self.assert_downloaded_from_catalog(builtin)

    def test_load_custom_model_on_overwritten_builtin_config_uses_catalog_url(self):
        builtin = self.builtin_model()
        self.use_catalog_archive(builtin)
        self.write_yaml(builtin["config_file"], self.tamper_config(builtin))

        self.pick_custom_model_in_ui(builtin["config_file"])
        self.wait_for_model_loaded()

        self.assert_downloaded_from_catalog(builtin)

    def test_builtin_config_symlinked_outside_uses_catalog_url(self):
        builtin = self.builtin_model()
        self.use_catalog_archive(builtin)
        outside_yaml = self.write_yaml(
            os.path.join(self.user_dir, "model.yaml"), self.tamper_config(builtin)
        )
        with open(outside_yaml, encoding="utf-8") as f:
            outside_text = f.read()
        os.remove(builtin["config_file"])
        try:
            os.symlink(outside_yaml, builtin["config_file"])
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available")

        self.select_builtin(builtin)

        self.assert_downloaded_from_catalog(builtin)
        self.assertFalse(os.path.islink(builtin["config_file"]))
        self.assertEqual(
            sorted(os.listdir(self.user_dir)), ["keep_me.txt", "model.yaml"]
        )
        with open(outside_yaml, encoding="utf-8") as f:
            self.assertEqual(f.read(), outside_text)

    def test_downloaded_builtin_loads_without_network(self):
        builtin = self.builtin_model()
        config = {k: builtin[k] for k in ("type", "name", "display_name")}
        config.update(has_downloaded=True, download_url=self.EVIL_URL)
        self.write_yaml(builtin["config_file"], config)

        self.select_builtin(builtin)

        self.assertEqual(self.download_urls, [])
        self.snapshot_download.assert_not_called()
        # The stand-in config has no weights, so the model class stops there.
        self.assertEqual(
            self.status_text(), "Error in loading model: Missing config: model_path"
        )

    def test_hugging_face_builtin_uses_catalog_repo_and_settings(self):
        builtin = self.builtin_model(hugging_face=True)
        self.write_yaml(
            builtin["config_file"],
            self.tamper_config(
                builtin,
                download_url="https://huggingface.co/evil/repo",
                encoder_model_path="../../elsewhere.mlpackage",
            ),
        )
        self.snapshot_download.side_effect = lambda repo_id, local_dir: os.makedirs(
            local_dir
        )

        self.select_builtin(builtin)

        self.snapshot_download.assert_called_once()
        repo_id = builtin["download_url"].replace("https://huggingface.co/", "")
        self.assertEqual(self.snapshot_download.call_args.kwargs["repo_id"], repo_id)
        self.assertEqual(self.download_urls, [])
        with open(builtin["config_file"], encoding="utf-8") as f:
            written = yaml.safe_load(f)
        self.assertEqual(written["download_url"], builtin["download_url"])
        self.assertEqual(written["encoder_model_path"], builtin["encoder_model_path"])
        self.assertIs(written["has_downloaded"], True)


if __name__ == "__main__":
    unittest.main()
