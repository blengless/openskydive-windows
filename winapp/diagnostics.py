"""Small, local diagnostic timeline. Never serialize prompts, actions or exceptions."""
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog, QMessageBox,
                               QPlainTextEdit, QVBoxLayout)
from winapp.relay import config_path
from winapp.settings import button, label, row


class Timeline:
    limit = 1024 * 1024

    def __init__(self, folder=None):
        self.folder = folder or config_path().parent / 'logs'
        self.files = [self.folder / name for name in ('events.jsonl','events.1.jsonl','events.2.jsonl')]
        self.session = uuid4().hex[:10]
        self.task = None
        self.step = 0
        self.last_task = None
        self.last_step = 0
        self.failed = False
        self.record('启动', version='v0.1.0 Preview')

    def begin(self, scope, speed, auto, strict):
        self.task = uuid4().hex[:10]
        self.step = 0
        self.record('任务开始', scope=scope, speed=speed, auto=auto, strict=strict)

    def finish(self):
        if self.task:
            self.last_task, self.last_step = self.task, self.step
        self.task, self.step = None, 0

    def record(self, event, **fields):
        item = dict(time=datetime.now().astimezone().isoformat(timespec='milliseconds'),
                    session=self.session, task=self.task, step=self.step, event=event, **fields)
        if event == '我的反馈' and not self.task:
            item.update(task=self.last_task, step=self.last_step)
        path = self.files[0]
        try:
            self.folder.mkdir(exist_ok=True, parents=True)
            if path.exists() and path.stat().st_size >= self.limit:
                for src, dst in reversed(list(zip(self.files, self.files[1:]))):
                    if src.exists():
                        src.replace(dst)
            with path.open('a',encoding='utf8') as stream:
                stream.write(json.dumps(item,ensure_ascii=False)+'\n')
            self.failed = False
        except OSError:
            self.failed = True
        return not self.failed

    def lines(self):
        for path in reversed(self.files):
            if path.exists():
                yield from path.read_text('utf8',errors='replace').splitlines()

    def clear(self):
        for path in self.files:
            path.unlink(missing_ok=True)
        self.last_task, self.last_step = None, 0


class LogDialog(QDialog):
    def __init__(self, log):
        super().__init__()
        self.log = log
        self.setWindowTitle('OpenSkydive · 日志与反馈')
        self.setWindowFlag(Qt.WindowStaysOnTopHint,True)
        self.setWindowModality(Qt.ApplicationModal)
        self.resize(720, 520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22,20,22,20)
        layout.setSpacing(12)
        layout.addWidget(label('最近 300 条事件 · 只保存在本机。导出包含全部留存事件及你写的反馈。'))
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        layout.addWidget(self.view,1)
        self.note = QPlainTextEdit()
        self.note.setMaximumHeight(90)
        self.note.setPlaceholderText('记录刚才的问题，例如：我说的是“打开画图”，却打开了计算器。请勿填写密钥。')
        layout.addWidget(self.note)
        self.message = label('')
        layout.addWidget(self.message)
        layout.addLayout(row(button('打开目录', self.open_folder),button('复制',self.copy),
                             button('导出',self.export),button('清空',self.clear),
                             button('记录反馈',self.save_note,'main')))
        self.refresh()
        self.note.setFocus()

    def refresh(self):
        from collections import deque
        rows = []
        try:
            for line in deque(self.log.lines(), maxlen=300):
                try:
                    data = json.loads(line)
                    time = data.pop('time')[5:23].replace('T',' ')
                    task = data.pop('task') or '—'
                    step = data.pop('step')
                    data.pop('session')
                    event = data.pop('event')
                    fields = '  '.join(f'{key}={value}' for key,value in data.items())
                    rows.append(f'{time}  {task} / {step}  {event}  {fields}')
                except (ValueError,TypeError,KeyError,AttributeError):
                    continue
        except OSError:
            self.message.setText('无法读取日志目录。')
        self.view.setPlainText('\n'.join(rows))
        self.view.moveCursor(QTextCursor.End)
        if self.log.failed:
            self.message.setText('无法写入日志，请检查磁盘和目录权限。')
        elif not self.message.text():
            task = self.log.task or self.log.last_task
            self.message.setText('反馈将关联任务 '+task if task else '反馈将关联本次启动。')

    def save_note(self):
        text = self.note.toPlainText().strip()
        if not 1 <= len(text) <= 2000:
            self.message.setText('请填写 1 至 2000 字的反馈。')
        elif self.log.record('我的反馈',note=text):
            self.note.clear()
            self.message.setText('反馈已保存在本机。')
            self.refresh()
        else:
            self.message.setText('保存失败，请检查磁盘和目录权限。')

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.log.folder)))

    def copy(self):
        QApplication.clipboard().setText(self.view.textCursor().selectedText().replace('\u2029','\n') or self.view.toPlainText())
        self.message.setText('已复制到剪贴板。')

    def export(self):
        path,_ = QFileDialog.getSaveFileName(self,'导出日志','OpenSkydive.jsonl','事件日志 (*.jsonl)')
        if path:
            try:
                if Path(path).resolve() in [p.resolve() for p in self.log.files]:
                    self.message.setText('请另选位置，不能覆盖运行日志。')
                    return
                Path(path).write_text(''.join(line+'\n' for line in self.log.lines()),encoding='utf8')
                self.message.setText('日志已导出。')
            except OSError:
                self.message.setText('导出失败，请换一个可写目录。')

    def clear(self):
        if QMessageBox.question(self,'清空日志','删除本地运行日志和所有反馈？') == QMessageBox.Yes:
            try:
                self.log.clear()
                self.message.setText('已清空。')
                self.refresh()
            except OSError:
                self.message.setText('清空失败，请检查目录权限。')
