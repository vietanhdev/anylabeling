"""Regression tests for Escape handling in the labeling workspace."""

import os
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from anylabeling.views.labeling.label_widget import LabelingWidget
from anylabeling.views.labeling.shape import Shape
from anylabeling.views.labeling.widgets.canvas import Canvas
from anylabeling.views.labeling.widgets.label_dialog import LabelDialog

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class MinimalLabelingWidget(LabelingWidget):
    """Exercise LabelingWidget's dialog behavior without loading the full UI."""

    def __init__(self):
        QtWidgets.QDialog.__init__(self)
        layout = QtWidgets.QVBoxLayout(self)
        self.model_selector = QtWidgets.QComboBox(self)
        self.model_selector.addItem("SAM2 Hiera-Tiny")
        layout.addWidget(self.model_selector)

    def resizeEvent(self, event):
        event.accept()

    def closeEvent(self, event):
        event.accept()


class TestLabelingWidgetEscape(unittest.TestCase):
    def tearDown(self):
        for widget in QtWidgets.QApplication.topLevelWidgets():
            widget.close()
        _APP.processEvents()

    def test_escape_from_child_does_not_hide_labeling_workspace(self):
        widget = MinimalLabelingWidget()
        widget.show()
        widget.model_selector.setFocus()
        _APP.processEvents()

        QtTest.QTest.keyClick(widget.model_selector, QtCore.Qt.Key.Key_Escape)
        _APP.processEvents()

        self.assertTrue(widget.isVisible())

    def test_cancel_rectangle_waits_for_new_click(self):
        widget = MinimalLabelingWidget()
        canvas = widget.canvas = Canvas(parent=widget)
        widget._config = {"display_label_popup": True, "auto_use_last_label": False}
        widget.unique_label_list = Mock()
        widget.unique_label_list.selectedItems.return_value = []
        widget.label_dialog = LabelDialog()
        widget.find_last_label = Mock(return_value="car")
        canvas.new_shape.connect(widget.new_shape)
        canvas.resize(100, 100)
        canvas.load_pixmap(QtGui.QPixmap(100, 100))
        existing = Shape(label="car", shape_type="rectangle")
        canvas.shapes = [existing]
        canvas.store_shapes()
        canvas.set_editing(False)
        canvas.create_mode = "rectangle"
        canvas.current = Shape(shape_type="rectangle")
        canvas.current.points = [QtCore.QPointF(1, 1), QtCore.QPointF(10, 10)]

        QtCore.QTimer.singleShot(0, widget.label_dialog.reject)
        canvas.finalise()

        self.assertIsNone(canvas.current)
        self.assertTrue(canvas.drawing())
        self.assertEqual(canvas.create_mode, "rectangle")
        self.assertEqual(canvas.shapes, [existing])
        self.assertEqual(len(canvas.shapes_backups), 1)

        pos = QtCore.QPoint(30, 40)
        QtTest.QTest.mouseMove(canvas, pos)
        self.assertIsNone(canvas.current)
        QtTest.QTest.mouseClick(canvas, QtCore.Qt.MouseButton.LeftButton, pos=pos)
        self.assertEqual(canvas.current.points, [QtCore.QPointF(pos)])

    def test_escape_still_closes_label_dialog(self):
        dialog = LabelDialog()
        dialog.show()
        dialog.edit.setFocus()
        _APP.processEvents()

        QtTest.QTest.keyClick(dialog.edit, QtCore.Qt.Key.Key_Escape)
        _APP.processEvents()

        self.assertFalse(dialog.isVisible())


if __name__ == "__main__":
    unittest.main()
