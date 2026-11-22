"""Lightweight Qt charts for analysis counts and saved model metrics."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget


class Chart(QWidget):
    def __init__(self, title: str):
        super().__init__()
        self.title = title
        self.items: list[tuple[str, float]] = []
        self.bound: float | None = None
        self.line = False
        self.setMinimumHeight(146)
        self.setAccessibleName(title)

    def set_title(self, title: str) -> None:
        self.title = title
        self.setAccessibleName(title)
        self.update()

    def bars(self, items: list[tuple[str, int | float]], *, bound: int | float | None = None) -> None:
        self.items = [(name, float(value)) for name, value in items]
        self.bound = bound
        self.line = False
        self.update()

    def trend(self, values: list[tuple[int, int]]) -> None:
        self.items = [(str(run), float(anomalies)) for run, anomalies in values]
        self.bound = None
        self.line = True
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        try:
            self._draw(painter)
        finally:
            painter.end()

    def _draw(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#1c2331"))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0, 0, -1, -1), 8, 8)
        painter.setPen(QColor("#e6ebf5"))
        title_font = painter.font()
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.drawText(QRectF(12, 5, self.width() - 24, 22), Qt.AlignmentFlag.AlignCenter, self.title)
        if not self.items:
            return
        title_font.setBold(False)
        painter.setFont(title_font)

        top, bottom = 37, self.height() - 26
        scale = self.bound or max(1.0, max(value for _, value in self.items))
        label = f"{scale:g}"
        left = max(42, painter.fontMetrics().horizontalAdvance(label) + 17)
        right = self.width() - 12
        if right <= left or bottom <= top:
            return
        painter.setPen(QColor("#8393ab"))
        painter.drawLine(QPointF(left, top), QPointF(left, bottom))
        painter.drawLine(QPointF(left, bottom), QPointF(right, bottom))
        painter.drawText(QRectF(3, top - 8, left - 9, 16), Qt.AlignmentFlag.AlignRight, label)
        painter.drawText(QRectF(3, bottom - 8, left - 9, 16), Qt.AlignmentFlag.AlignRight, "0")

        step = (right - left) / len(self.items)
        previous = None
        blue = QColor("#74a7fa")
        for index, (name, value) in enumerate(self.items):
            x = left + step * (index + 0.5)
            y = bottom - (bottom - top) * value / scale
            point = QPointF(x, y)
            if self.line:
                painter.setPen(QPen(blue, 2))
                if previous is not None:
                    painter.drawLine(previous, point)
                painter.setBrush(blue)
                painter.drawEllipse(point, 2.5, 2.5)
                previous = point
            elif value:
                painter.fillRect(QRectF(x - step * 0.29, y, step * 0.58, bottom - y), blue)
            if not self.line or index in (0, len(self.items) - 1):
                painter.setPen(QColor("#c1cce0"))
                painter.drawText(QRectF(x - 28, bottom + 3, 56, 18),
                                 Qt.AlignmentFlag.AlignCenter, name)
