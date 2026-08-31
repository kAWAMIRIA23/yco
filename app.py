"""
Main PyQt5 window: live viewport, enrollment panel, threshold slider and
activity log. All heavy lifting happens in camera_worker.CameraWorker; this
module only paints frames and reacts to signals -- it never touches the
camera, YOLOv10 or CVLFace directly, which is what keeps the UI thread free
to hit a smooth frame rate.
"""
import torch  # noqa: F401  -- MUST precede PyQt5; see the import-order note in main.py

import sys
import time
from typing import Optional

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QCloseEvent, QColor, QImage, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import config
from camera_worker import CameraWorker, FrameResult, RecognitionEvent
from database import EmbeddingDatabase
from utils import release_gpu_memory, setup_logger
from visitor_matcher import VisitorOutcome
from visitor_store import VisitorStore
from visitors_panel import VisitorsPanel

logger = setup_logger(__name__)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        """Build the window and open the identity store. Starts no camera."""
        super().__init__()
        self.setWindowTitle(config.APP_NAME)
        self.resize(1280, 800)

        self.db = EmbeddingDatabase()
        self.visitor_store = VisitorStore()
        self.worker: Optional[CameraWorker] = None

        self._build_ui()
        self._wire_signals()
        self._refresh_identities()
        self._refresh_visitors_panel()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        """Lay out the video viewport and the side control panel."""
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter)

        splitter.addWidget(self._build_viewport())
        splitter.addWidget(self._build_side_panel())
        splitter.addWidget(self._build_visitors_panel())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 2)

    def _build_visitors_panel(self) -> QWidget:
        """Build the unknown-visitor grid, alert banner and review queue."""
        self.visitors_panel = VisitorsPanel()
        return self.visitors_panel

    def _build_viewport(self) -> QWidget:
        """Build the video label plus its source, stop and FPS controls."""
        container = QWidget()
        layout = QVBoxLayout(container)

        self.video_label = QLabel("Camera stopped")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet(
            "background-color: #111; color: #aaa; border-radius: 8px; font-size: 16px;"
        )
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.video_label, stretch=1)

        # Persistent, unmissable indicator for AUTO_REGISTER_UNKNOWN_VISITORS
        # (config.py). Visibility tracks the checkbox directly -- not
        # whether a camera happens to be running -- so turning the setting
        # on is never silent, even before Start is clicked.
        self.auto_register_banner = QLabel(
            "AUTO-REGISTRATION ACTIVE — unmatched faces are being "
            "automatically enrolled as new visitor identities"
        )
        self.auto_register_banner.setAlignment(Qt.AlignCenter)
        self.auto_register_banner.setWordWrap(True)
        self.auto_register_banner.setStyleSheet(
            "background-color: #b71c1c; color: white; font-weight: bold; "
            "padding: 6px; border-radius: 6px;"
        )
        self.auto_register_banner.setVisible(config.AUTO_REGISTER_UNKNOWN_VISITORS)
        layout.addWidget(self.auto_register_banner)

        controls = QHBoxLayout()
        self.start_button = QPushButton("Start Camera")
        self.load_video_button = QPushButton("Load Video File...")
        self.load_video_button.setToolTip(
            "Run detection against a video file instead of the live camera "
            "(detection-only test mode; enrollment is disabled)."
        )
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.source_label = QLabel("Source: none")
        self.fps_label = QLabel("FPS: --")
        controls.addWidget(self.start_button)
        controls.addWidget(self.load_video_button)
        controls.addWidget(self.stop_button)
        controls.addStretch(1)
        controls.addWidget(self.source_label)
        controls.addWidget(self.fps_label)
        layout.addLayout(controls)

        auto_register_row = QHBoxLayout()
        self.auto_register_checkbox = QCheckBox("Auto-register unknown visitors")
        self.auto_register_checkbox.setChecked(config.AUTO_REGISTER_UNKNOWN_VISITORS)
        self.auto_register_checkbox.setToolTip(
            "When enabled, a face that stays unmatched and persists for "
            f"{config.VISITOR_MIN_SIGHTING_SECONDS:.0f}s+ is automatically "
            "enrolled as a new 'Visitor_' identity. Off by default -- this "
            "changes the app's privacy posture by building biometric "
            "profiles of unrecognized people automatically. Disabled for "
            "video sources (test footage never enters the gallery)."
        )
        auto_register_row.addWidget(self.auto_register_checkbox)
        auto_register_row.addStretch(1)
        layout.addLayout(auto_register_row)

        return container

    def _build_side_panel(self) -> QWidget:
        """Stack the enrollment, identities, threshold and log groups."""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        layout.addWidget(self._build_enrollment_group())
        layout.addWidget(self._build_identities_group(), stretch=1)
        layout.addWidget(self._build_threshold_group())
        layout.addWidget(self._build_log_group(), stretch=2)

        return panel

    def _build_enrollment_group(self) -> QGroupBox:
        """Build the name field, enroll button and enrolled-count label."""
        # Kept as an attribute so the whole panel can be greyed out in video
        # mode, where enrollment is deliberately unavailable.
        self.enrollment_group = QGroupBox("Registration / Enrollment")
        group = self.enrollment_group
        form = QFormLayout(group)

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Full name")
        form.addRow("Identity:", self.name_input)

        self.enroll_button = QPushButton("Capture && Enroll")
        self.enroll_button.setEnabled(False)
        form.addRow(self.enroll_button)

        self.enrolled_count_label = QLabel(self._enrolled_count_text())
        form.addRow(self.enrolled_count_label)

        return group

    def _build_identities_group(self) -> QGroupBox:
        """Build the enrolled-identity list and its delete control."""
        group = QGroupBox("Enrolled Identities")
        layout = QVBoxLayout(group)

        self.identity_list = QListWidget()
        self.identity_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.identity_list.setAlternatingRowColors(True)
        layout.addWidget(self.identity_list)

        button_row = QHBoxLayout()
        self.delete_button = QPushButton("Delete Selected")
        self.delete_button.setEnabled(False)
        self.rename_button = QPushButton("Rename Selected")
        self.rename_button.setToolTip(
            "Relabel the selected identity (e.g. give an auto-registered "
            "'Visitor_xxxx' entry a real name) without re-capturing its "
            "embeddings."
        )
        self.rename_button.setEnabled(False)
        button_row.addWidget(self.delete_button)
        button_row.addWidget(self.rename_button)
        layout.addLayout(button_row)

        self.cleanup_button = QPushButton("Clean Up Stale Visitors...")
        self.cleanup_button.setToolTip(
            "Review auto-registered visitor identities not seen again in "
            f"{config.AUTO_REGISTERED_VISITOR_RETENTION_DAYS}+ days and "
            "optionally delete them. Never runs automatically -- deleting "
            "biometric records always requires confirmation here."
        )
        layout.addWidget(self.cleanup_button)

        return group

    def _build_threshold_group(self) -> QGroupBox:
        """Build the cosine-similarity threshold slider and its readout."""
        group = QGroupBox("Matching Threshold")
        layout = QVBoxLayout(group)

        self.threshold_slider = QSlider(Qt.Horizontal)
        lo = int(config.MIN_MATCH_THRESHOLD * 100)
        hi = int(config.MAX_MATCH_THRESHOLD * 100)
        default = int(config.DEFAULT_MATCH_THRESHOLD * 100)
        self.threshold_slider.setRange(lo, hi)
        self.threshold_slider.setValue(default)
        self.threshold_slider.setTickInterval(1)
        self.threshold_slider.setTickPosition(QSlider.TicksBelow)

        self.threshold_value_label = QLabel(f"Cosine similarity >= {default / 100:.2f}")
        layout.addWidget(self.threshold_value_label)
        layout.addWidget(self.threshold_slider)

        return group

    def _build_log_group(self) -> QGroupBox:
        """Build the read-only activity log table."""
        group = QGroupBox("Activity Log")
        layout = QVBoxLayout(group)

        self.log_table = QTableWidget(0, 4)
        self.log_table.setHorizontalHeaderLabels(["Time", "Identity", "Similarity", "Status"])
        self.log_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.log_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.log_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.log_table.verticalHeader().setVisible(False)
        layout.addWidget(self.log_table)

        return group

    def _enrolled_count_text(self, count: Optional[int] = None) -> str:
        """
        Render the enrolled-identity counter label.

        Args:
            count: Known identity count; queried from the database if omitted.

        Returns:
            The label text, e.g. "3 identities enrolled".
        """
        if count is None:
            count = len(self.db.get_all())
        return f"{count} identities enrolled"

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------
    def _wire_signals(self) -> None:
        """Connect widget signals to their slots and seed the FPS counter."""
        self.start_button.clicked.connect(self.start_camera)
        self.load_video_button.clicked.connect(self.load_video_file)
        self.stop_button.clicked.connect(self.stop_camera)
        self.enroll_button.clicked.connect(self.enroll_current_face)
        self.threshold_slider.valueChanged.connect(self.on_threshold_changed)
        self.delete_button.clicked.connect(self.delete_selected_identity)
        self.rename_button.clicked.connect(self.rename_selected_identity)
        self.cleanup_button.clicked.connect(self.cleanup_stale_visitors)
        self.identity_list.itemSelectionChanged.connect(self._on_identity_selection_changed)
        self.auto_register_checkbox.toggled.connect(self.on_auto_register_toggled)

        self.visitors_panel.promote_requested.connect(self.promote_visitor)
        self.visitors_panel.merge_requested.connect(self.merge_visitors)
        self.visitors_panel.confirm_requested.connect(self.confirm_uncertain_sighting)
        self.visitors_panel.reject_requested.connect(self.reject_uncertain_sighting)

        self._last_fps_time = time.time()
        self._frame_counter = 0

    # ------------------------------------------------------------------
    # Source lifecycle (camera or video file)
    # ------------------------------------------------------------------
    def _start_worker(self, video_path: Optional[str] = None) -> None:
        """
        Spin up a CameraWorker for the given source and connect its signals.

        Exactly one source runs at a time: a worker already exists until Stop
        has been clicked and the thread has joined, so this refuses to start a
        second one rather than fighting over the device. Camera and video mode
        share this path entirely -- only the constructor argument differs, so
        both drive the same detect -> embed -> match pipeline and the same
        signals.

        Args:
            video_path: File to play, or None for the live camera.
        """
        if self.worker is not None:
            QMessageBox.information(
                self,
                "Source Already Running",
                f"{self.worker.source_label()} is still running.\n\n"
                f"Click Stop before switching sources.",
            )
            return

        self.worker = CameraWorker(db=self.db, visitor_store=self.visitor_store, video_path=video_path)
        self.worker.set_threshold(self.threshold_slider.value() / 100.0)
        self.worker.set_auto_register(self.auto_register_checkbox.isChecked())
        self.worker.frame_ready.connect(self.on_frame_ready)
        self.worker.detection_event.connect(self.on_detection_event)
        self.worker.visitor_event.connect(self.on_visitor_event)
        self.worker.error.connect(self.on_worker_error)
        self.worker.started_capture.connect(self._on_capture_started)
        self.worker.stopped_capture.connect(self._on_capture_stopped)
        self.worker.start()

        # Lock out both source buttons immediately so a fast double-click
        # can't race a second worker onto the same device.
        self.start_button.setEnabled(False)
        self.load_video_button.setEnabled(False)
        self.source_label.setText(f"Source: {self.worker.source_label()}")

    def start_camera(self) -> None:
        """
        Start the live camera source.

        Models and the capture device are opened on the worker thread, so this
        returns immediately; failures arrive later via the `error` signal.
        """
        self._start_worker(video_path=None)

    def load_video_file(self) -> None:
        """
        Pick a video file and run the detection pipeline against it.

        A detection-only stress-test mode for crowded or blurry footage: the
        worker, models, overlay and Activity Log are identical to camera mode,
        but enrollment is disabled because building a gallery from test
        footage is not the intent. Playback stops at end of file.
        """
        if self.worker is not None:
            QMessageBox.information(
                self,
                "Source Already Running",
                f"{self.worker.source_label()} is still running.\n\n"
                f"Click Stop before loading a video file.",
            )
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Select a video file", "", config.VIDEO_FILE_FILTER
        )
        if not path:
            return  # user cancelled
        self._start_worker(video_path=path)

    def stop_camera(self) -> None:
        """
        Ask the active source to stop, then release the worker.

        Serves both the Stop button and closeEvent; safe to call when nothing
        is running.
        """
        if self.worker is None:
            return
        self.worker.stop()
        self._release_worker()

    def _release_worker(self) -> None:
        """
        Join the capture thread and drop the reference, then free GPU memory.

        Called both from stop_camera and from _on_capture_stopped, because a
        video source ends on its own at EOF -- without this, the finished
        worker would still be referenced and the next Start would be refused
        as "already running". The worker releases cv2.VideoCapture and calls
        empty_cache itself on the way out; the call here also covers a thread
        that had to be abandoned after the wait() timeout.
        """
        if self.worker is None:
            return
        if not self.worker.wait(3000):
            logger.warning("Capture thread did not stop within 3s; abandoning it")
        self.worker = None
        release_gpu_memory()

    def _on_capture_started(self) -> None:
        """
        Enable the stop control once the worker is streaming.

        Enrollment is offered for the live camera only; in video mode the whole
        panel is disabled so test footage can never be enrolled into the
        gallery (CameraWorker.request_enrollment refuses it too).
        """
        is_video = self.worker is not None and self.worker.is_video_source
        self.stop_button.setEnabled(True)
        self.enrollment_group.setEnabled(not is_video)
        self.enroll_button.setEnabled(not is_video)
        self.enrollment_group.setToolTip(
            "Enrollment is disabled for video sources (detection-only test mode)."
            if is_video else ""
        )
        self.video_label.setText("")

    def _on_capture_stopped(self) -> None:
        """
        Reset the viewport and controls to the idle state.

        Reached both by clicking Stop and by a video source hitting end of
        file, so playback ending leaves the UI exactly as a manual stop does.
        """
        self.start_button.setEnabled(True)
        self.load_video_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.enrollment_group.setEnabled(True)
        self.enrollment_group.setToolTip("")
        self.enroll_button.setEnabled(False)
        self.source_label.setText("Source: none")
        self.video_label.setText("Stopped")
        self.video_label.setPixmap(QPixmap())
        # A video that reached EOF stopped itself; drop the finished thread so
        # the next Start isn't refused as "already running".
        self._release_worker()

    def on_worker_error(self, message: str) -> None:
        """
        Surface a worker-thread failure as a dialog and reset to idle.

        Args:
            message: Human-readable failure text emitted by CameraWorker.
        """
        QMessageBox.critical(self, "Source / Model Error", message)
        # _on_capture_stopped resets the controls and releases the worker.
        self._on_capture_stopped()
        release_gpu_memory()

    def closeEvent(self, event: QCloseEvent) -> None:
        """
        Tear down the capture thread, GPU cache and database on window close.

        Args:
            event: The Qt close event, passed through to the base class.
        """
        self.stop_camera()
        release_gpu_memory()
        try:
            self.db.close()
        except Exception:  # noqa: BLE001 - never block the window from closing
            logger.exception("Error closing the identity database")
        try:
            self.visitor_store.close()
        except Exception:  # noqa: BLE001 - never block the window from closing
            logger.exception("Error closing the visitor store")
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Frame rendering
    # ------------------------------------------------------------------
    def on_frame_ready(self, result: FrameResult) -> None:
        """
        Draw boxes/labels for one frame and paint it into the viewport.

        Args:
            result: Frame plus its parallel detection/match lists, delivered
                from the worker thread via the frame_ready signal (Qt marshals
                the call onto the UI thread, which is why touching widgets
                here is safe).
        """
        try:
            frame = result.frame_bgr.copy()

            for det, match, was_scanned in zip(result.detections, result.matches, result.scanned):
                x1, y1, x2, y2 = det.box.astype(int)
                if not was_scanned:
                    # Skipped this pass by MAX_FACES_PER_INFERENCE_PASS (a
                    # crowded frame has more faces than the recognizer can
                    # embed in one pass) -- still box it so it doesn't
                    # visually disappear, just don't claim Unknown/Match for
                    # a face that was never actually checked.
                    color = config.COLOR_UNSCANNED
                    label = "..."
                else:
                    matched = match is not None
                    color = config.COLOR_MATCH if matched else config.COLOR_UNKNOWN
                    label = f"{match['name']} ({match['similarity']:.2f})" if matched else "Unknown"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            self._render_frame(frame)
            self._update_fps()
        finally:
            # Release the worker's back-pressure slot even if painting failed,
            # otherwise the preview would stall after MAX_FRAMES_IN_FLIGHT.
            # The worker may already be gone if the camera stopped while this
            # frame was still queued.
            if self.worker is not None:
                self.worker.notify_frame_consumed()

    def _render_frame(self, frame_bgr: np.ndarray) -> None:
        """
        Convert a BGR frame to a scaled QPixmap on the video label.

        Args:
            frame_bgr: Annotated BGR frame to display.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimage = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage).scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_label.setPixmap(pixmap)

    def _update_fps(self) -> None:
        """Recompute the displayed frame rate roughly once per second."""
        self._frame_counter += 1
        now = time.time()
        elapsed = now - self._last_fps_time
        if elapsed >= 1.0:
            fps = self._frame_counter / elapsed
            self.fps_label.setText(f"FPS: {fps:.1f}")
            self._frame_counter = 0
            self._last_fps_time = now

    # ------------------------------------------------------------------
    # Enrollment
    # ------------------------------------------------------------------
    def enroll_current_face(self) -> None:
        """
        Kick off a multi-shot enrollment for the name in the input field.

        The worker collects and averages several frames' embeddings, posting
        "Capturing: ..." rows to the Activity Log as it goes and a final
        "Enrolled: ..." row when it succeeds.
        """
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Enrollment", "Enter a name before enrolling.")
            return
        if self.worker is None:
            QMessageBox.warning(self, "Enrollment", "Start the camera first.")
            return
        self.worker.request_enrollment(name)
        self.name_input.clear()

    # ------------------------------------------------------------------
    # Enrolled identities list
    # ------------------------------------------------------------------
    def _refresh_identities(self) -> None:
        """
        Reload the identity list widget and counter label from the database.

        Called on startup, after an enrollment completes and after a deletion.
        Runs on the UI thread only -- worker threads reach it indirectly via
        the detection_event signal.
        """
        try:
            identities = self.db.get_all()
        except Exception as exc:  # noqa: BLE001 - a read failure must not kill the UI
            logger.exception("Could not read enrolled identities")
            QMessageBox.critical(self, "Database Error", f"Could not read identities: {exc}")
            return

        self.identity_list.clear()
        for identity in sorted(identities, key=lambda i: i.name.lower()):
            enrolled = time.strftime("%Y-%m-%d %H:%M", time.localtime(identity.enrolled_at))
            if identity.is_auto_registered:
                # Visually distinguish an auto-registered visitor entry
                # (AUTO_REGISTER_UNKNOWN_VISITORS) from a manually-enrolled
                # one, per config.COLOR_VISITOR_REGISTERED.
                item = QListWidgetItem(f"[Visitor] {identity.name}  --  enrolled {enrolled}")
                color = config.COLOR_VISITOR_REGISTERED
                item.setForeground(QColor(color[2], color[1], color[0]))
            else:
                item = QListWidgetItem(f"{identity.name}  --  enrolled {enrolled}")
            # The row id, not the name: names are not unique in the schema.
            item.setData(Qt.UserRole, identity.id)
            self.identity_list.addItem(item)

        self.enrolled_count_label.setText(self._enrolled_count_text(len(identities)))
        self._on_identity_selection_changed()

    def _on_identity_selection_changed(self) -> None:
        """Enable the delete/rename buttons only while a row is selected."""
        has_selection = self.identity_list.currentItem() is not None
        self.delete_button.setEnabled(has_selection)
        self.rename_button.setEnabled(has_selection)

    def delete_selected_identity(self) -> None:
        """
        Remove the selected identity from the gallery after confirmation.

        Deletion is immediate and irreversible, so it is gated behind a
        Yes/No dialog defaulting to No.
        """
        item = self.identity_list.currentItem()
        if item is None:
            QMessageBox.information(self, "Delete Identity", "Select an identity to delete.")
            return

        identity_id = item.data(Qt.UserRole)
        display_name = item.text().split("  --  ")[0]
        confirm = QMessageBox.question(
            self,
            "Delete Identity",
            f"Permanently delete '{display_name}' from the enrolled gallery?\n"
            f"This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        try:
            self.db.delete_identity(int(identity_id))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to delete identity id=%s", identity_id)
            QMessageBox.critical(self, "Database Error", f"Could not delete identity: {exc}")
            return

        logger.info("Deleted identity '%s' (id=%s)", display_name, identity_id)
        self._refresh_identities()

    def rename_selected_identity(self) -> None:
        """
        Relabel the selected identity, without touching its stored
        embedding -- the intended path for turning an auto-registered
        'Visitor_xxxx' entry into a real name (see
        database.EmbeddingDatabase.rename_identity, which also clears
        is_auto_registered) without requiring a fresh enrollment capture.
        """
        item = self.identity_list.currentItem()
        if item is None:
            QMessageBox.information(self, "Rename Identity", "Select an identity to rename.")
            return

        identity_id = item.data(Qt.UserRole)
        current_name = item.text().split("  --  ")[0]
        if current_name.startswith("[Visitor] "):
            current_name = current_name[len("[Visitor] "):]
        new_name, ok = QInputDialog.getText(
            self, "Rename Identity", "New name:", text=current_name
        )
        new_name = new_name.strip()
        if not ok or not new_name:
            return

        try:
            self.db.rename_identity(int(identity_id), new_name)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to rename identity id=%s", identity_id)
            QMessageBox.critical(self, "Database Error", f"Could not rename identity: {exc}")
            return

        logger.info("Renamed identity id=%s from '%s' to '%s'", identity_id, current_name, new_name)
        self._refresh_identities()

    def cleanup_stale_visitors(self) -> None:
        """
        Manual, opt-in review-and-delete flow for stale auto-registered
        visitor identities (config.AUTO_REGISTER_UNKNOWN_VISITORS).

        Never runs on its own and never deletes silently -- lists
        candidates, lets the user check the ones they actually want gone,
        then asks for one final Yes/No confirmation before deleting
        anything. Deleting biometric records should always be a deliberate,
        confirmed user action.
        """
        try:
            stale = self.db.list_stale_auto_registered(config.AUTO_REGISTERED_VISITOR_RETENTION_DAYS)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not read stale auto-registered identities")
            QMessageBox.critical(self, "Clean Up Stale Visitors", f"Could not read identities: {exc}")
            return

        if not stale:
            QMessageBox.information(
                self,
                "Clean Up Stale Visitors",
                "No auto-registered visitors are stale (not seen again in "
                f"{config.AUTO_REGISTERED_VISITOR_RETENTION_DAYS}+ days).",
            )
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Clean Up Stale Visitors")
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.addWidget(QLabel(
            f"{len(stale)} auto-registered visitor(s) not seen again in "
            f"{config.AUTO_REGISTERED_VISITOR_RETENTION_DAYS}+ days. "
            f"Check the ones to permanently delete:"
        ))

        stale_list = QListWidget()
        for identity in stale:
            last_seen = identity.last_seen_at or identity.enrolled_at
            last_seen_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(last_seen))
            row = QListWidgetItem(f"{identity.name}  --  last seen {last_seen_str}")
            row.setFlags(row.flags() | Qt.ItemIsUserCheckable)
            row.setCheckState(Qt.Unchecked)
            row.setData(Qt.UserRole, identity.id)
            stale_list.addItem(row)
        dialog_layout.addWidget(stale_list)

        button_row = QHBoxLayout()
        delete_btn = QPushButton("Delete Checked")
        cancel_btn = QPushButton("Cancel")
        button_row.addWidget(delete_btn)
        button_row.addWidget(cancel_btn)
        dialog_layout.addLayout(button_row)
        delete_btn.clicked.connect(dialog.accept)
        cancel_btn.clicked.connect(dialog.reject)

        if dialog.exec_() != QDialog.Accepted:
            return

        to_delete = [
            stale_list.item(i).data(Qt.UserRole)
            for i in range(stale_list.count())
            if stale_list.item(i).checkState() == Qt.Checked
        ]
        if not to_delete:
            return

        confirm = QMessageBox.question(
            self,
            "Clean Up Stale Visitors",
            f"Permanently delete {len(to_delete)} visitor identity(ies)? This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        deleted = 0
        for identity_id in to_delete:
            try:
                self.db.delete_identity(int(identity_id))
                deleted += 1
            except Exception:  # noqa: BLE001 - one failed delete must not abort the rest
                logger.exception("Failed to delete stale visitor identity id=%s", identity_id)

        logger.info("Deleted %d stale auto-registered visitor identity(ies)", deleted)
        self._refresh_identities()

    # ------------------------------------------------------------------
    # Unknown-visitor re-identification
    # ------------------------------------------------------------------
    def _refresh_visitors_panel(self) -> None:
        """
        Reload the visitors grid and review queue from the store.

        Called on startup and after every promote/merge/confirm/reject
        action taken from the panel, so the UI never shows stale rows.
        """
        try:
            visitors = self.visitor_store.list_visitors(status="active")
            uncertain = self.visitor_store.list_uncertain_sightings()
        except Exception:  # noqa: BLE001 - a read failure must not kill the UI
            logger.exception("Could not read visitor store")
            return
        self.visitors_panel.refresh_visitors(visitors)
        self.visitors_panel.refresh_review_queue(uncertain)

    def on_visitor_event(self, outcome: VisitorOutcome) -> None:
        """
        React to a returning/new/uncertain unknown-visitor outcome from the
        worker thread.

        Args:
            outcome: Emitted via CameraWorker.visitor_event (Qt marshals this
                onto the UI thread, so touching widgets here is safe).
        """
        if outcome.alert_text:
            self.visitors_panel.show_alert(outcome.alert_text)
        # The banner (above) updates on every live match so it never looks
        # stale; the grid/review-queue refresh below is a full SQL read plus
        # a table rebuild, so it only runs when outcome.logged says the
        # underlying data actually changed -- otherwise a visitor merely
        # standing in frame would repaint the whole panel every inference
        # pass, competing with video painting on the same UI thread.
        if outcome.logged:
            self._refresh_visitors_panel()

    def promote_visitor(self, visitor_id: str, name: str) -> None:
        """
        Promote an unknown visitor to a named known identity.

        Carries the visitor's stored embeddings over directly (see
        VisitorStore.promote_visitor) instead of requiring a fresh live
        enrollment capture.
        """
        try:
            identity_id = self.visitor_store.promote_visitor(visitor_id, name, self.db)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to promote visitor '%s'", visitor_id)
            QMessageBox.critical(self, "Promote Visitor", f"Could not promote {visitor_id}: {exc}")
            return

        logger.info("Promoted visitor '%s' to identity '%s' (id=%s)", visitor_id, name, identity_id)
        if self.worker is not None:
            self.worker.invalidate_visitor_gallery()
        self._refresh_identities()
        self._refresh_visitors_panel()

    def merge_visitors(self, from_id: str, into_id: str) -> None:
        """Fold one visitor's history into another after UI confirmation."""
        confirm = QMessageBox.question(
            self,
            "Merge Visitors",
            f"Merge {from_id} into {into_id}?\n"
            f"{from_id}'s embeddings and sightings move to {into_id}; "
            f"{from_id} is marked merged and stops matching on its own.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        try:
            self.visitor_store.merge_visitors(from_id, into_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to merge visitor '%s' into '%s'", from_id, into_id)
            QMessageBox.critical(self, "Merge Visitors", f"Could not merge: {exc}")
            return

        if self.worker is not None:
            self.worker.invalidate_visitor_gallery()
        self._refresh_visitors_panel()

    def confirm_uncertain_sighting(self, sighting_id: int) -> None:
        """
        Manually confirm a grey-band ('uncertain') sighting as a real,
        previously-unseen visitor, enrolling it from the embedding the
        sighting already carries.
        """
        try:
            pending = [
                s for s in self.visitor_store.list_uncertain_sightings() if s.sighting_id == sighting_id
            ]
            if not pending or pending[0].embedding is None:
                QMessageBox.warning(self, "Confirm Sighting", "That sighting is no longer available.")
                return
            sighting = pending[0]
            self.visitor_store.create_visitor(
                sighting.embedding, sighting.similarity_score, sighting.thumbnail_path, sighting.timestamp
            )
            self.visitor_store.resolve_uncertain_sighting(sighting_id, "confirmed")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to confirm sighting id=%s", sighting_id)
            QMessageBox.critical(self, "Confirm Sighting", f"Could not confirm: {exc}")
            return

        if self.worker is not None:
            self.worker.invalidate_visitor_gallery()
        self._refresh_visitors_panel()

    def reject_uncertain_sighting(self, sighting_id: int) -> None:
        """Manually reject a grey-band ('uncertain') sighting; no visitor is created."""
        try:
            self.visitor_store.resolve_uncertain_sighting(sighting_id, "rejected")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to reject sighting id=%s", sighting_id)
            QMessageBox.critical(self, "Reject Sighting", f"Could not reject: {exc}")
            return
        self._refresh_visitors_panel()

    # ------------------------------------------------------------------
    # Activity log
    # ------------------------------------------------------------------
    def on_detection_event(self, event: RecognitionEvent) -> None:
        """
        Prepend one row to the Activity Log, trimming it to the row cap.

        Args:
            event: Recognition, enrollment-progress or enrollment-result event
                emitted by the worker thread.
        """
        row = 0
        self.log_table.insertRow(row)

        time_str = time.strftime("%H:%M:%S", time.localtime(event.timestamp))

        # Three visually distinct event kinds, reusing the existing
        # COLOR_MATCH/COLOR_UNKNOWN color-coding pattern plus
        # COLOR_VISITOR_REGISTERED for AUTO_REGISTER_UNKNOWN_VISITORS
        # promotions -- checked first since it is a `matched=False` event
        # that must not be painted like an ordinary Unknown row.
        if event.event_type == "visitor_registered":
            status_str = "VISITOR REGISTERED"
            color_bgr = config.COLOR_VISITOR_REGISTERED
        elif event.matched:
            status_str = "MATCH"
            color_bgr = config.COLOR_MATCH
        else:
            status_str = "UNKNOWN"
            color_bgr = config.COLOR_UNKNOWN

        items = [
            QTableWidgetItem(time_str),
            QTableWidgetItem(event.name),
            QTableWidgetItem(f"{event.similarity:.3f}"),
            QTableWidgetItem(status_str),
        ]
        color = QColor(color_bgr[2], color_bgr[1], color_bgr[0])
        for col, item in enumerate(items):
            item.setForeground(color)
            self.log_table.setItem(row, col, item)

        if self.log_table.rowCount() > config.LOG_TABLE_MAX_ROWS:
            self.log_table.removeRow(self.log_table.rowCount() - 1)

        # "Capturing:" / "Enrollment failed:" rows don't change the gallery;
        # a completed manual enrollment or an auto-registration both do.
        if event.name.startswith("Enrolled:") or event.event_type == "visitor_registered":
            self._refresh_identities()

    # ------------------------------------------------------------------
    # Auto-register unknown visitors (config.AUTO_REGISTER_UNKNOWN_VISITORS)
    # ------------------------------------------------------------------
    def on_auto_register_toggled(self, checked: bool) -> None:
        """
        Push the AUTO_REGISTER_UNKNOWN_VISITORS toggle to the running worker
        (if any) and keep the persistent on-screen banner in sync.

        The banner's visibility is tied directly to this checkbox, not to
        whether a camera happens to be running, so turning the feature on is
        obvious immediately -- it is never silently active.
        """
        self.auto_register_banner.setVisible(checked)
        if self.worker is not None:
            self.worker.set_auto_register(checked)
        logger.info("Auto-register unknown visitors: %s", "ON" if checked else "OFF")

    # ------------------------------------------------------------------
    # Threshold control
    # ------------------------------------------------------------------
    def on_threshold_changed(self, raw_value: int) -> None:
        """
        Push a new match threshold to the running worker.

        Args:
            raw_value: Slider position, i.e. the threshold times 100.
        """
        value = raw_value / 100.0
        self.threshold_value_label.setText(f"Cosine similarity >= {value:.2f}")
        if self.worker is not None:
            self.worker.set_threshold(value)


def run() -> None:
    """
    Create the QApplication, show the main window and enter the event loop.

    Does not return -- terminates the process via sys.exit with the Qt event
    loop's exit code. Startup failures (an unwritable database directory, for
    instance) are reported as a QMessageBox rather than a bare traceback.
    """
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    try:
        window = MainWindow()
    except Exception as exc:  # noqa: BLE001 - last line of defence before the event loop
        logger.exception("Failed to start the application window")
        QMessageBox.critical(
            None,
            "Startup Error",
            f"{config.APP_NAME} could not start:\n\n{exc}",
        )
        sys.exit(1)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    # `python main.py` is the supported entry point -- it turns a failed torch
    # import into a dialog instead of a traceback. This path still works
    # because torch is imported at the top of this module, ahead of PyQt5.
    run()
