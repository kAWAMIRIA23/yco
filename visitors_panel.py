"""
PyQt5 "Visitors" panel: the unknown-visitor grid, the live returning-visitor
alert banner, and the uncertain-sightings review queue.

Kept in its own module so app.py's change stays a single "build this widget
and dock it" edit rather than an inline expansion of MainWindow. This widget
never touches the database or the worker directly -- it only emits Qt
signals for MainWindow to act on, the same pattern the rest of the app uses
(see identity_list / delete_button in app.py).
"""
import os
import time
from typing import List, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from visitor_store import UncertainSighting, VisitorRecord

_THUMB_SIZE = 48


class VisitorsPanel(QWidget):
    promote_requested = pyqtSignal(str, str)     # visitor_id, enrolled name
    merge_requested = pyqtSignal(str, str)       # from_id, into_id
    confirm_requested = pyqtSignal(int)          # sighting_id
    reject_requested = pyqtSignal(int)           # sighting_id

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._visitor_ids: List[str] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        self.alert_banner = QLabel("")
        self.alert_banner.setAlignment(Qt.AlignCenter)
        self.alert_banner.setWordWrap(True)
        self.alert_banner.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold; "
            "padding: 8px; border-radius: 6px;"
        )
        self.alert_banner.setVisible(False)
        layout.addWidget(self.alert_banner)

        layout.addWidget(self._build_visitors_group(), stretch=2)
        layout.addWidget(self._build_review_group(), stretch=1)

    def _build_visitors_group(self) -> QGroupBox:
        group = QGroupBox("Visitors")
        layout = QVBoxLayout(group)

        self.visitors_table = QTableWidget(0, 6)
        self.visitors_table.setHorizontalHeaderLabels(
            ["Thumbnail", "UNK ID", "First Seen", "Last Seen", "Visits", "Actions"]
        )
        self.visitors_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.visitors_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.visitors_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.visitors_table.verticalHeader().setVisible(False)
        layout.addWidget(self.visitors_table)

        return group

    def _build_review_group(self) -> QGroupBox:
        group = QGroupBox("Review Queue (uncertain matches)")
        layout = QVBoxLayout(group)

        self.review_table = QTableWidget(0, 4)
        self.review_table.setHorizontalHeaderLabels(["Time", "Similarity", "Camera", "Actions"])
        self.review_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.review_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.review_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.review_table.verticalHeader().setVisible(False)
        layout.addWidget(self.review_table)

        return group

    # ------------------------------------------------------------------
    # Alert banner
    # ------------------------------------------------------------------
    def show_alert(self, text: str) -> None:
        """Display (or update) the returning/new-visitor alert banner."""
        self.alert_banner.setText(text)
        self.alert_banner.setVisible(True)

    def clear_alert(self) -> None:
        """Hide the alert banner."""
        self.alert_banner.setVisible(False)

    # ------------------------------------------------------------------
    # Visitors grid
    # ------------------------------------------------------------------
    def refresh_visitors(self, visitors: List[VisitorRecord]) -> None:
        """Repaint the visitors grid from a fresh list of VisitorRecord rows."""
        self._visitor_ids = [v.id for v in visitors]
        self.visitors_table.setRowCount(0)

        for row_idx, visitor in enumerate(visitors):
            self.visitors_table.insertRow(row_idx)

            thumb_label = QLabel()
            if visitor.thumbnail_path and os.path.isfile(visitor.thumbnail_path):
                pixmap = QPixmap(visitor.thumbnail_path).scaled(
                    _THUMB_SIZE, _THUMB_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                thumb_label.setPixmap(pixmap)
            thumb_label.setAlignment(Qt.AlignCenter)
            self.visitors_table.setCellWidget(row_idx, 0, thumb_label)

            self.visitors_table.setItem(row_idx, 1, QTableWidgetItem(visitor.id))
            self.visitors_table.setItem(
                row_idx, 2, QTableWidgetItem(self._fmt(visitor.first_seen_at))
            )
            self.visitors_table.setItem(
                row_idx, 3, QTableWidgetItem(self._fmt(visitor.last_seen_at))
            )
            self.visitors_table.setItem(row_idx, 4, QTableWidgetItem(str(visitor.sighting_count)))
            self.visitors_table.setCellWidget(row_idx, 5, self._build_visitor_actions(visitor.id))

    def _build_visitor_actions(self, visitor_id: str) -> QWidget:
        actions = QWidget()
        row = QHBoxLayout(actions)
        row.setContentsMargins(0, 0, 0, 0)

        promote_btn = QPushButton("Promote")
        promote_btn.setToolTip("Promote to a known identity, carrying stored embeddings over.")
        promote_btn.clicked.connect(lambda _checked, vid=visitor_id: self._request_promote(vid))
        row.addWidget(promote_btn)

        merge_btn = QPushButton("Merge into...")
        merge_btn.clicked.connect(lambda _checked, vid=visitor_id: self._pick_merge_target(vid))
        row.addWidget(merge_btn)

        return actions

    def _request_promote(self, visitor_id: str) -> None:
        name, ok = QInputDialog.getText(self, "Promote Visitor", f"Enrolled name for {visitor_id}:")
        name = name.strip()
        if ok and name:
            self.promote_requested.emit(visitor_id, name)

    def _pick_merge_target(self, from_id: str) -> None:
        candidates = [vid for vid in self._visitor_ids if vid != from_id]
        if not candidates:
            QMessageBox.information(self, "Merge Visitor", "No other visitors available to merge into.")
            return
        target, ok = QInputDialog.getItem(
            self, "Merge Visitor", f"Merge {from_id} into:", candidates, 0, False
        )
        if ok and target:
            self.merge_requested.emit(from_id, target)

    # ------------------------------------------------------------------
    # Review queue
    # ------------------------------------------------------------------
    def refresh_review_queue(self, items: List[UncertainSighting]) -> None:
        """Repaint the review queue from a fresh list of UncertainSighting rows."""
        self.review_table.setRowCount(0)

        for row_idx, item in enumerate(items):
            self.review_table.insertRow(row_idx)
            self.review_table.setItem(
                row_idx, 0,
                QTableWidgetItem(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(item.timestamp))),
            )
            similarity_text = f"{item.similarity_score:.3f}" if item.similarity_score is not None else "--"
            self.review_table.setItem(row_idx, 1, QTableWidgetItem(similarity_text))
            self.review_table.setItem(row_idx, 2, QTableWidgetItem(item.camera_id or ""))
            self.review_table.setCellWidget(row_idx, 3, self._build_review_actions(item.sighting_id))

    def _build_review_actions(self, sighting_id: int) -> QWidget:
        actions = QWidget()
        row = QHBoxLayout(actions)
        row.setContentsMargins(0, 0, 0, 0)

        confirm_btn = QPushButton("Confirm")
        confirm_btn.clicked.connect(lambda _checked, sid=sighting_id: self.confirm_requested.emit(sid))
        row.addWidget(confirm_btn)

        reject_btn = QPushButton("Reject")
        reject_btn.clicked.connect(lambda _checked, sid=sighting_id: self.reject_requested.emit(sid))
        row.addWidget(reject_btn)

        return actions

    @staticmethod
    def _fmt(timestamp: float) -> str:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(timestamp))
