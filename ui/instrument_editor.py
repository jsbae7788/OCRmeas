from __future__ import annotations

from typing import Callable, List, Optional

from PyQt6.QtCore import QModelIndex, QStringListModel, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)


DEFAULT_INSTRUMENTS: List[str] = [
    "V.C",
    "M.M",
    "2차원",
    "3차원",
    "R게이지",
    "탭게이지",
    "각도기",
    "줄자",
    "육안",
]


class InstrumentComboBox(QComboBox):
    """Editable dropdown combo box with Excel-style prefix autocomplete (Korean/English/Number safe)."""

    confirmed = pyqtSignal(str)

    def __init__(self, instruments: List[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._instruments = list(instruments)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setMaxVisibleItems(14)

        self.addItems(self._instruments)
        self.setCurrentIndex(-1)

        self._model = QStringListModel(self._instruments, self)
        self._completer = QCompleter(self._model, self)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        # PopupCompletion works cleanly with Korean IME without splitting Hangul jamo
        self._completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self._completer.setFilterMode(Qt.MatchFlag.MatchStartsWith)
        self.setCompleter(self._completer)

        le = self.lineEdit()
        if le is not None:
            le.setPlaceholderText("측정기 앞글자 입력 또는 선택...")
            le.textEdited.connect(self._on_text_edited)

    def _on_text_edited(self, text: str) -> None:
        if not text:
            return
        # Refresh prefix filter and pop up matching suggestions immediately like Excel
        self._completer.setCompletionPrefix(text)
        if self._completer.completionCount() > 0:
            self._completer.complete()

    def resolve_prefix_match(self) -> str:
        """If the user typed a short prefix (e.g. '버', '마', '2', 'R') and hit Enter/Tab,
        auto-complete to the first matching instrument name."""
        raw = self.currentText().strip()
        if not raw:
            return ""
        # Exact match (case-insensitive)
        low = raw.lower()
        for inst in self._instruments:
            if inst.lower() == low:
                return inst
        # Prefix match (e.g. "버" -> "버니어", "마" -> "마이크로미터", "2" -> "2차원측정기", "r" -> "R게이지")
        for inst in self._instruments:
            if inst.lower().startswith(low):
                return inst
        return raw

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Tab):
            popup = self._completer.popup()
            if popup is not None and popup.isVisible():
                idx = popup.currentIndex()
                if idx.isValid():
                    chosen = str(idx.data())
                    self.setEditText(chosen)
                    popup.hide()
                else:
                    chosen = self.resolve_prefix_match()
                    self.setEditText(chosen)
                    popup.hide()
            else:
                chosen = self.resolve_prefix_match()
                self.setEditText(chosen)
            self.confirmed.emit(self.currentText())
        super().keyPressEvent(event)


class InstrumentComboDelegate(QStyledItemDelegate):
    """Table delegate providing dropdown + Excel-style prefix autocomplete in the text-box column."""

    def __init__(
        self,
        get_instruments: Callable[[], List[str]],
        on_custom_instrument: Optional[Callable[[str], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._get_instruments = get_instruments
        self._on_custom_instrument = on_custom_instrument

    def createEditor(self, parent: QWidget, option, index: QModelIndex) -> QWidget:
        combo = InstrumentComboBox(self._get_instruments(), parent)
        combo.activated.connect(lambda _idx, c=combo: self._commit_and_close(c))
        combo.confirmed.connect(lambda _txt, c=combo: self._commit_and_close(c))
        return combo

    def _commit_and_close(self, editor: InstrumentComboBox) -> None:
        self.commitData.emit(editor)
        self.closeEditor.emit(editor, QStyledItemDelegate.EndEditHint.NoHint)

    def setEditorData(self, editor: QWidget, index: QModelIndex) -> None:
        if isinstance(editor, InstrumentComboBox):
            current = str(index.data(Qt.ItemDataRole.EditRole) or "")
            editor.setEditText(current)
            le = editor.lineEdit()
            if le is not None:
                le.selectAll()
                le.setFocus()

    def setModelData(self, editor: QWidget, model, index: QModelIndex) -> None:
        if isinstance(editor, InstrumentComboBox):
            value = editor.resolve_prefix_match()
            model.setData(index, value, Qt.ItemDataRole.EditRole)
            if value and self._on_custom_instrument is not None:
                self._on_custom_instrument(value)

    def updateEditorGeometry(self, editor: QWidget, option, index: QModelIndex) -> None:
        editor.setGeometry(option.rect)


class InstrumentInputDialog(QDialog):
    """Popup dialog used when double-clicking a text box directly on the drawing canvas."""

    def __init__(
        self,
        box_id: int,
        current_text: str,
        instruments: List[str],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"글상자 #{box_id} 측정기 입력")
        self.setMinimumWidth(340)

        layout = QVBoxLayout(self)
        lbl = QLabel("측정기 명칭을 선택하거나 앞글자를 입력하세요 (예: V, M, 2, 3, R, 탭, 각, 줄, 육):")
        lbl.setWordWrap(True)
        layout.addWidget(lbl)

        self.combo = InstrumentComboBox(instruments, self)
        self.combo.setEditText(current_text)
        le = self.combo.lineEdit()
        if le is not None:
            le.selectAll()
        self.combo.confirmed.connect(lambda _t: self.accept())
        layout.addWidget(self.combo)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_text(self) -> str:
        return self.combo.resolve_prefix_match()
