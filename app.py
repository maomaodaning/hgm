from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.predictor import PredictionResult, Predictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("hgm.gui")

APP_STYLESHEET = """
QMainWindow, QWidget#CentralRoot {
    background-color: #FFFFFF;
    color: #252925;
    font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
}

QLabel#TitleLabel {
    font-size: 24px;
    font-weight: 700;
    color: #252925;
    letter-spacing: 0.5px;
}

QLabel#SubtitleLabel {
    font-size: 11px;
    font-weight: 600;
    color: #858B84;
    letter-spacing: 1.8px;
}

QLabel#StatusBadge {
    background-color: #F5F6F4;
    color: #858B84;
    border: 1px solid #E5E8E3;
    border-radius: 11px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 500;
}

QLabel#StatusBadge[state="ready"] {
    background-color: #EFF7E9;
    color: #4D8636;
    border: 1px solid #C8E6B5;
}

QLabel#StatusBadge[state="busy"] {
    background-color: #F5F6F4;
    color: #252925;
    border: 1px solid #A8D98A;
}

QLabel#StatusBadge[state="error"] {
    background-color: #FDF3F2;
    color: #A44239;
    border: 1px solid #E8C1BC;
}

QFrame#InputCard {
    background-color: #F5F6F4;
    border: 1px solid #E5E8E3;
    border-radius: 12px;
}

QLabel#InputTitle {
    font-size: 13px;
    font-weight: 600;
    color: #252925;
}

QLineEdit#CharInput {
    background-color: #FFFFFF;
    color: #252925;
    border: 1.5px solid #E5E8E3;
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 24px;
    font-family: "Microsoft YaHei UI", "SimSun", "Segoe UI", sans-serif;
    selection-background-color: #A8D98A;
    selection-color: #252925;
}

QLineEdit#CharInput:focus {
    border: 1.5px solid #78B85C;
    background-color: #FFFFFF;
}

QLineEdit#CharInput:disabled {
    background-color: #F5F6F4;
    color: #858B84;
}

QPushButton#PredictButton {
    background-color: #A8D98A;
    color: #252925;
    border: 1px solid #8FCC6B;
    border-radius: 8px;
    padding: 0 20px;
    font-size: 13px;
    font-weight: 600;
    min-height: 46px;
}

QPushButton#PredictButton:hover {
    background-color: #97CF74;
    border-color: #78B85C;
}

QPushButton#PredictButton:pressed {
    background-color: #78B85C;
    color: #FFFFFF;
}

QPushButton#PredictButton:disabled {
    background-color: #E5E8E3;
    color: #858B84;
    border-color: #E5E8E3;
}

QLabel#InputHint {
    font-size: 12px;
    color: #858B84;
}

QFrame#ErrorBanner {
    background-color: #FDF3F2;
    border: 1px solid #E8C1BC;
    border-radius: 8px;
}

QLabel#ErrorText {
    color: #8E372F;
    font-size: 12.5px;
}

QFrame#MetaCard {
    background-color: #F5F6F4;
    border: 1px solid #E5E8E3;
    border-radius: 10px;
}

QLabel#MetaTitle {
    font-size: 13px;
    font-weight: 600;
    color: #252925;
}

QLabel#MetaDetail {
    font-size: 12px;
    color: #858B84;
    font-family: "Segoe UI", "SimSun", "Microsoft YaHei UI", "Segoe UI Symbol", sans-serif;
}

QLabel#SectionTitle {
    font-size: 14px;
    font-weight: 600;
    color: #252925;
}

QScrollArea#ResultsScroll {
    background-color: #FFFFFF;
    border: 1px solid #E5E8E3;
    border-radius: 12px;
}

QWidget#ResultsContainer {
    background-color: #FFFFFF;
}

QFrame#CategoryRow {
    background-color: #FFFFFF;
    border: 1px solid transparent;
    border-radius: 6px;
}

QFrame#CategoryRow[positive="true"] {
    background-color: #EFF7E9;
    border: 1px solid #D8ECCB;
}

QLabel#CategoryName {
    font-size: 12.5px;
    font-weight: 500;
    color: #252925;
}

QLabel#CategoryName[positive="true"] {
    font-weight: 700;
    color: #252925;
}

QLabel#CategoryProb {
    font-size: 12px;
    font-family: "Consolas", "Segoe UI", monospace;
    color: #858B84;
}

QLabel#CategoryProb[positive="true"] {
    font-weight: 700;
    color: #4D8636;
}

QProgressBar#CategoryBar {
    background-color: #EFF1EE;
    border: none;
    border-radius: 4px;
    min-height: 8px;
    max-height: 8px;
}

QProgressBar#CategoryBar::chunk {
    background-color: #C7CCC5;
    border-radius: 4px;
}

QProgressBar#CategoryBar[positive="true"] {
    background-color: #DFEFD5;
}

QProgressBar#CategoryBar[positive="true"]::chunk {
    background-color: #78B85C;
    border-radius: 4px;
}

QLabel#EmptyState {
    color: #858B84;
    font-size: 13px;
    padding: 36px 16px;
}
"""


class ModelLoaderWorker(QObject):
    """Loads Predictor once in a background thread on startup."""

    loaded = Signal(object)
    failed = Signal(str)

    def run(self) -> None:
        try:
            predictor = Predictor()
        except FileNotFoundError as exc:
            logger.error("Missing required artifact: %s", exc)
            self.failed.emit(str(exc))
            return
        except Exception as exc:
            logger.exception("Failed to initialize Predictor")
            self.failed.emit(f"Ошибка загрузки модели: {exc}")
            return
        self.loaded.emit(predictor)


class PredictWorker(QObject):
    """Runs inference for a single query in a background thread."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, predictor: Predictor, text: str) -> None:
        super().__init__()
        self.predictor = predictor
        self.text = text

    def run(self) -> None:
        try:
            result = self.predictor.predict(self.text)
        except ValueError as exc:
            self.failed.emit(str(exc))
            return
        except Exception as exc:
            logger.exception("Inference failed for query %r", self.text)
            self.failed.emit(f"Ошибка при выполнении предсказания: {exc}")
            return
        self.finished.emit(result)


class CategoryRowWidget(QFrame):
    """Displays one semantic category name, percentage, and proportional bar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CategoryRow")
        self.setProperty("positive", False)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 3, 10, 3)
        layout.setSpacing(10)

        self.name_label = QLabel()
        self.name_label.setObjectName("CategoryName")
        self.name_label.setFixedWidth(96)

        self.prob_label = QLabel()
        self.prob_label.setObjectName("CategoryProb")
        self.prob_label.setFixedWidth(56)
        self.prob_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.bar = QProgressBar()
        self.bar.setObjectName("CategoryBar")
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)

        layout.addWidget(self.name_label)
        layout.addWidget(self.prob_label)
        layout.addWidget(self.bar, stretch=1)

    def set_data(self, category: str, prob: float, is_positive: bool) -> None:
        self.name_label.setText(category)
        self.prob_label.setText(f"{prob * 100:5.1f}%")
        self.bar.setValue(max(0, min(1000, int(round(prob * 1000)))))

        for widget in (self, self.name_label, self.prob_label, self.bar):
            widget.setProperty("positive", is_positive)
            widget.style().unpolish(widget)
            widget.style().polish(widget)


class MainWindow(QMainWindow):
    """Main desktop window for HGM."""

    def __init__(self) -> None:
        super().__init__()
        self.predictor: Predictor | None = None
        self._loader_thread: QThread | None = None
        self._loader_worker: ModelLoaderWorker | None = None
        self._predict_thread: QThread | None = None
        self._predict_worker: PredictWorker | None = None
        self._is_predicting = False

        self.setWindowTitle("HGM — Hieroglyph Graph Model")
        self.resize(620, 880)
        self.setMinimumSize(520, 620)

        self._build_ui()
        self._set_status("Загрузка модели...", state="busy")
        self._start_model_loading()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("CentralRoot")
        self.setCentralWidget(root)

        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(24, 18, 24, 18)
        main_layout.setSpacing(11)

        # A. Header
        header_layout = QHBoxLayout()
        header_layout.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        title_label = QLabel("HGM")
        title_label.setObjectName("TitleLabel")

        subtitle_label = QLabel("HIEROGLYPH GRAPH MODEL")
        subtitle_label.setObjectName("SubtitleLabel")

        title_col.addWidget(title_label)
        title_col.addWidget(subtitle_label)

        self.status_badge = QLabel("Загрузка модели...")
        self.status_badge.setObjectName("StatusBadge")
        self.status_badge.setAlignment(Qt.AlignCenter)

        header_layout.addLayout(title_col)
        header_layout.addStretch()
        header_layout.addWidget(self.status_badge, alignment=Qt.AlignVCenter)
        main_layout.addLayout(header_layout)

        # B. Input card
        input_card = QFrame()
        input_card.setObjectName("InputCard")
        input_layout = QVBoxLayout(input_card)
        input_layout.setContentsMargins(16, 14, 16, 14)
        input_layout.setSpacing(8)

        input_label = QLabel("Введите китайский иероглиф")
        input_label.setObjectName("InputTitle")

        input_row = QHBoxLayout()
        input_row.setSpacing(10)

        self.char_input = QLineEdit()
        self.char_input.setObjectName("CharInput")
        self.char_input.setPlaceholderText("пример：水")
        self.char_input.setEnabled(False)
        self.char_input.returnPressed.connect(self._on_submit)

        self.predict_button = QPushButton("Предсказать")
        self.predict_button.setObjectName("PredictButton")
        self.predict_button.setCursor(Qt.PointingHandCursor)
        self.predict_button.setEnabled(False)
        self.predict_button.clicked.connect(self._on_submit)

        input_row.addWidget(self.char_input, stretch=1)
        input_row.addWidget(self.predict_button)

        hint_label = QLabel("Нажмите Enter для предсказания")
        hint_label.setObjectName("InputHint")

        input_layout.addWidget(input_label)
        input_layout.addLayout(input_row)
        input_layout.addWidget(hint_label)
        main_layout.addWidget(input_card)

        # Error banner (hidden by default)
        self.error_banner = QFrame()
        self.error_banner.setObjectName("ErrorBanner")
        self.error_banner.setVisible(False)
        err_layout = QHBoxLayout(self.error_banner)
        err_layout.setContentsMargins(12, 8, 12, 8)
        self.error_label = QLabel()
        self.error_label.setObjectName("ErrorText")
        self.error_label.setWordWrap(True)
        err_layout.addWidget(self.error_label)
        main_layout.addWidget(self.error_banner)

        # D. Prediction info card (hidden until first prediction)
        self.meta_card = QFrame()
        self.meta_card.setObjectName("MetaCard")
        self.meta_card.setVisible(False)
        meta_layout = QVBoxLayout(self.meta_card)
        meta_layout.setContentsMargins(14, 10, 14, 10)
        meta_layout.setSpacing(3)

        self.meta_title = QLabel()
        self.meta_title.setObjectName("MetaTitle")
        self.meta_detail = QLabel()
        self.meta_detail.setObjectName("MetaDetail")
        self.meta_detail.setWordWrap(True)

        meta_layout.addWidget(self.meta_title)
        meta_layout.addWidget(self.meta_detail)
        main_layout.addWidget(self.meta_card)

        # C. Results header + scrollable list of 20 categories
        self.results_title = QLabel("Результаты модели")
        self.results_title.setObjectName("SectionTitle")
        main_layout.addWidget(self.results_title)

        scroll_area = QScrollArea()
        scroll_area.setObjectName("ResultsScroll")
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)

        self.results_container = QWidget()
        self.results_container.setObjectName("ResultsContainer")
        self.results_layout = QVBoxLayout(self.results_container)
        self.results_layout.setContentsMargins(8, 8, 8, 8)
        self.results_layout.setSpacing(2)

        self.empty_label = QLabel(
            "Введите иероглиф или IDS-выражение выше и нажмите Enter,\n"
            "чтобы увидеть вероятности по всем 20 семантическим категориям."
        )
        self.empty_label.setObjectName("EmptyState")
        self.empty_label.setAlignment(Qt.AlignCenter)
        self.results_layout.addWidget(self.empty_label)

        self.category_rows: list[CategoryRowWidget] = []
        for _ in range(20):
            row = CategoryRowWidget(self.results_container)
            row.setVisible(False)
            self.category_rows.append(row)
            self.results_layout.addWidget(row)

        self.results_layout.addStretch()
        scroll_area.setWidget(self.results_container)
        main_layout.addWidget(scroll_area, stretch=1)

    def _set_status(self, text: str, state: str) -> None:
        self.status_badge.setText(text)
        self.status_badge.setProperty("state", state)
        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_banner.setVisible(True)

    def _clear_error(self) -> None:
        self.error_banner.setVisible(False)
        self.error_label.clear()

    def _start_model_loading(self) -> None:
        self._loader_thread = QThread(self)
        self._loader_worker = ModelLoaderWorker()
        self._loader_worker.moveToThread(self._loader_thread)

        self._loader_thread.started.connect(self._loader_worker.run)
        self._loader_worker.loaded.connect(self._on_model_loaded)
        self._loader_worker.failed.connect(self._on_model_load_failed)
        self._loader_worker.loaded.connect(self._loader_thread.quit)
        self._loader_worker.failed.connect(self._loader_thread.quit)
        self._loader_thread.finished.connect(self._loader_worker.deleteLater)
        self._loader_thread.start()

    def _on_model_loaded(self, predictor: Predictor) -> None:
        self.predictor = predictor
        self.char_input.setEnabled(True)
        self.predict_button.setEnabled(True)
        self._set_status("Модель готова", state="ready")
        self.char_input.setFocus()

    def _on_model_load_failed(self, error_message: str) -> None:
        self._set_status("Ошибка загрузки", state="error")
        self._show_error(error_message)

    def _on_submit(self) -> None:
        if self.predictor is None or self._is_predicting:
            return

        text = self.char_input.text().strip()
        if not text:
            return

        self._clear_error()
        self._is_predicting = True
        self.char_input.setEnabled(False)
        self.predict_button.setEnabled(False)
        self._set_status("Выполняется предсказание...", state="busy")

        self._predict_thread = QThread(self)
        self._predict_worker = PredictWorker(self.predictor, text)
        self._predict_worker.moveToThread(self._predict_thread)

        self._predict_thread.started.connect(self._predict_worker.run)
        self._predict_worker.finished.connect(self._on_prediction_finished)
        self._predict_worker.failed.connect(self._on_prediction_failed)
        self._predict_worker.finished.connect(self._predict_thread.quit)
        self._predict_worker.failed.connect(self._predict_thread.quit)
        self._predict_thread.finished.connect(self._predict_worker.deleteLater)
        self._predict_thread.start()

    def _restore_input_state(self) -> None:
        self._is_predicting = False
        self.char_input.setEnabled(True)
        self.predict_button.setEnabled(True)
        self.char_input.setFocus()
        self.char_input.selectAll()

    def _on_prediction_finished(self, prediction: PredictionResult) -> None:
        self.empty_label.setVisible(False)
        self.meta_card.setVisible(True)

        ids_list = ", ".join(prediction.expressions)
        self.meta_title.setText(f"Символ / запрос: {prediction.query}")
        detail_parts = [
            f"IDS-альтернатив: {len(prediction.expressions)} ({ids_list})",
            f"Порог модели: {prediction.threshold:.2f}",
            f"Время: {prediction.elapsed_ms:.1f} мс",
        ]
        if prediction.note:
            detail_parts.append(prediction.note)
        self.meta_detail.setText("  ·  ".join(detail_parts))

        for row, (category, prob) in zip(self.category_rows, prediction.results):
            is_positive = prob >= prediction.threshold
            row.set_data(category, prob, is_positive)
            row.setVisible(True)

        self._set_status("Модель готова", state="ready")
        self._restore_input_state()

    def _on_prediction_failed(self, error_message: str) -> None:
        self._set_status("Модель готова", state="ready")
        self._show_error(error_message)
        self._restore_input_state()

    def closeEvent(self, event) -> None:
        for thread in (self._loader_thread, self._predict_thread):
            if thread is not None and thread.isRunning():
                thread.quit()
                thread.wait(3000)
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(APP_STYLESHEET)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
