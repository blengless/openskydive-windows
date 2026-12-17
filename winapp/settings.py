"""Windows provider editor, model picker and per-session access settings."""
from copy import deepcopy
from time import monotonic
from uuid import uuid4
from urllib.parse import urlsplit

from PIL import Image, ImageDraw
from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QLineEdit,QListWidget,
    QListWidgetItem,QCheckBox,QFormLayout,QComboBox,QSpinBox,QPlainTextEdit,QPushButton,
    QTabWidget,QWidget,QMessageBox,QApplication,QMenu,QFrame,QToolButton)
from openskydive.backends.base import encode_jpeg
from winapp.relay import Profile,complete,models
from winapp.desktop import MODES,windows

STYLE='''
QWidget {color:#192539; font: 10pt 'Microsoft YaHei UI';}
QDialog, QWidget#page {background:#f7f9fc;}
QLabel#title {font-size:16pt; font-weight:650; letter-spacing:-.5px;}
QLabel#hint {font-size:9pt;color:#53657c;}
QLineEdit,QComboBox,QSpinBox,QPlainTextEdit,QListWidget {background:white; border:1px solid #d6dfeb; padding:6px; border-radius:7px; selection-background-color:#c3dbff; selection-color:#183254;}
QLineEdit:focus,QComboBox:focus,QPlainTextEdit:focus {border:1px solid #2e71db;}
QPushButton {background:white; border:1px solid #d5dfed; border-radius:8px;padding:6px 11px;}
QPushButton:hover {background:#e5efff;border-color:#9bb6e2;}
QPushButton#main {background:#205bcb;color:white;border:1px solid #205bcb;font-weight:600;}
QPushButton#main:hover {background:#1645a1;}
QPushButton#danger {color:#af283c;background:#fff2f1;border-color:#ffd8d4;}
QPushButton:disabled {color:#98a5b9;background:#eef1f6;border:1px solid #e2e7ee;}
QListWidget {outline:none;padding:3px;}
QListWidget::item {padding:6px 5px;border-radius:6px;}
QListWidget::item:selected {background:#e1edff;color:#174a9e;}
QListWidget::item:hover {background:#eef4fc;}
QTabWidget::pane {border:0;}
QTabBar::tab {padding:9px 14px;color:#596b82;}
QTabBar::tab:selected {color:#1959bc;border-bottom:2px solid #1959bc;font-weight:bold;}
QCheckBox {spacing:6px;}
QToolTip,QMenu {background:white;color:#1a2b43;border:1px solid #d5dfed;padding:5px;}
QMenu::item {padding:7px 16px;}
QMenu::item:selected {background:#e1edff;color:#174a9e;}
'''


def label(text,style='hint'):
    w=QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(style)
    w.setWordWrap(True)
    return w


def button(text, fn, style=''):
    b=QPushButton(text)
    b.setObjectName(style)
    b.setCursor(Qt.PointingHandCursor)
    b.setAutoDefault(False)
    b.clicked.connect(lambda:fn())
    return b


def row(*items):
    layout=QHBoxLayout()
    layout.setSpacing(7)
    for w in items:
        if w is None:
            layout.addStretch()
        else:
            layout.addWidget(w)
    return layout


def line(placeholder=''):
    w=QLineEdit()
    w.setPlaceholderText(placeholder)
    w.setClearButtonEnabled(True)
    return w


def spin(n,low,high,unit=''):
    s=QSpinBox()
    s.setRange(low,high)
    s.setValue(n)
    s.setSuffix(unit)
    return s


def checked_list(widget,text,value,checked):
    item=QListWidgetItem(text)
    item.setData(Qt.UserRole,value)
    item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
    widget.addItem(item)
    return item


def checked(widget):
    return [widget.item(i).data(Qt.UserRole) for i in range(widget.count()) if widget.item(i).checkState()==Qt.Checked]


PROVIDER_STYLE = """
QDialog#settings, QWidget#providers {background:#f4f6f9;}
QWidget#settings QLabel {font:10pt 'Microsoft YaHei UI';color:#2b3545;}
QWidget#settings QLabel#heading {font-size:15pt;font-weight:600;color:#152033;}
QWidget#settings QLabel#section {font-size:11pt;font-weight:600;color:#18263b;}
QWidget#settings QLabel#hint {font-size:9pt;color:#58697f;}
QWidget#settings QLabel#error {font-size:9pt;color:#a72631;}
QWidget#settings QPushButton {padding:7px 13px;border-radius:8px;}
QWidget#settings QPushButton#flat {border:0;background:transparent;color:#245ab1;padding:6px 5px;}
QWidget#settings QPushButton#flat:hover {background:#eff4fd;}
QWidget#settings QPushButton#quiet {border:0;background:transparent;color:#5a6575;padding:6px 8px;}
QWidget#settings QPushButton#quiet:hover {background:#e8edf4;}
QWidget#settings QPushButton#quiet:disabled {color:#a1adbd;}
QWidget#settings QLineEdit {border:1px solid #d7dfe9;border-radius:8px;padding:8px 10px;background:#fbfcfe;}
QWidget#settings QLineEdit:focus {border-color:#4982de;background:white;}
QWidget#settings QLineEdit:disabled {color:#73849b;background:#f6f8fa;}
QWidget#settings QTabBar::tab {background:transparent;padding:10px 13px;color:#526077;}
QWidget#settings QTabBar::tab:selected {color:#1e59bd;border-bottom:2px solid #2563cf;}
QWidget#settings QTabWidget::pane {background:transparent;border:0;border-top:1px solid #dee4ec;}
QWidget#settings QFrame#card {background:white;border:1px solid #dfe5ed;border-radius:14px;}
QWidget#settings QFrame#rule {background:#e7ecf2;border:none;}
QWidget#settings QListWidget#sidebar {background:transparent;border:0;padding:0;}
QWidget#settings QListWidget#sidebar::item {padding:10px 8px;border-radius:7px;}
QWidget#settings QListWidget#sidebar::item:selected {background:#e1ebfa;color:#174a9e;}
QWidget#settings QListWidget#sidebar::item:hover:!selected {background:#e9eef6;}
QWidget#settings QToolButton {background:transparent;border:0;color:#576980;padding:3px;}
QWidget#settings QToolButton:hover {color:#225dc0;}
"""


class Settings(QDialog):
    def __init__(self,cfg,jobs):
        super().__init__()
        self.cfg=deepcopy(cfg)
        self.jobs=jobs
        self.request=None
        self.serial=0
        self.current=None
        self.setWindowTitle('OpenSkydive  ·  设置')
        self.setObjectName('settings')
        self.setStyleSheet(PROVIDER_STYLE)
        self.full_height=min(714,QApplication.primaryScreen().availableGeometry().height()-60)
        self.resize(828 if cfg.profiles else 558,self.full_height if cfg.profiles else 457)
        body=QVBoxLayout(self)
        body.setContentsMargins(22,8,22,16)
        body.setSpacing(10)
        tabs=QTabWidget()
        tabs.setDocumentMode(True)
        body.addWidget(tabs,1)
        panel=QWidget()
        panel.setObjectName('providers')
        tabs.addTab(panel,'供应商与模型')
        grid=QHBoxLayout(panel)
        grid.setContentsMargins(0,14,0,2)
        grid.setSpacing(17)
        self.sidebar=QWidget()
        self.sidebar.setFixedWidth(185)
        left=QVBoxLayout(self.sidebar)
        left.setContentsMargins(0,4,0,0)
        left.setSpacing(11)
        grid.addWidget(self.sidebar)
        left.addWidget(label('我的供应商','section'))
        self.list=QListWidget()
        self.list.setObjectName('sidebar')
        left.addWidget(self.list,1)
        left.addWidget(button('＋  添加供应商',self.add))
        left.addLayout(row(button('复制',self.copy,'quiet'),None,button('移除',self.remove,'quiet')))
        self.right=QFrame()
        self.right.setObjectName('card')
        grid.addWidget(self.right,1)
        edit=QVBoxLayout(self.right)
        edit.setContentsMargins(24,18,24,17)
        edit.setSpacing(10)
        self.heading=label('连接模型服务','heading')
        self.enabled=QCheckBox('启用')
        edit.addLayout(row(self.heading,None,self.enabled))
        self.name=line('可选，默认使用服务域名')
        self.url=line('https://example.com/v1')
        self.key=line('输入服务商提供的密钥')
        self.key.setEchoMode(QLineEdit.Password)
        form=QFormLayout()
        form.setVerticalSpacing(9)
        form.setHorizontalSpacing(16)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.addRow('服务地址',self.url)
        form.addRow('API Key',self.key)
        form.addRow('显示名称',self.name)
        edit.addLayout(form)
        self.advanced=QToolButton()
        self.advanced.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.advanced.setText(' 高级设置')
        self.advanced.setCheckable(True)
        self.advanced.setCursor(Qt.PointingHandCursor)
        self.advanced.setArrowType(Qt.RightArrow)
        self.advanced.setIconSize(QSize(11,11))
        self.get=button('获取模型列表',self.fetch,'main')
        edit.addLayout(row(self.advanced,None,self.get))
        self.extra=QWidget()
        extra=QHBoxLayout(self.extra)
        extra.setContentsMargins(0,0,0,0)
        self.proto=QComboBox()
        self.proto.addItem('自动适配','auto')
        for protocol in ['Chat Completions','Responses','Realtime']:
            self.proto.addItem(protocol,protocol)
        self.timeout=spin(45,5,180,' 秒')
        extra.addLayout(row(QLabel('接口协议'),self.proto,None,QLabel('超时'),self.timeout))
        self.extra.hide()
        self.advanced.toggled.connect(self.toggle_advanced)
        edit.addWidget(self.extra)
        self.message=label('')
        edit.addWidget(self.message)
        divider=QFrame()
        divider.setObjectName('rule')
        divider.setFixedHeight(1)
        edit.addWidget(divider)
        self.model_heading=label('常用模型','section')
        self.manual_toggle=button('＋ 手动添加',self.toggle_manual,'flat')
        edit.addLayout(row(self.model_heading,None,self.manual_toggle))
        self.manual_box=QWidget()
        self.manual=line('模型 ID，多个用逗号分隔')
        self.manual.returnPressed.connect(self.insert)
        manual_layout=row(self.manual,button('加入',self.insert))
        manual_layout.setContentsMargins(0,0,0,0)
        self.manual_box.setLayout(manual_layout)
        edit.addWidget(self.manual_box)
        self.filter=line('搜索模型')
        edit.addWidget(self.filter)
        self.model_list=QListWidget()
        self.model_list.setMinimumHeight(65)
        edit.addWidget(self.model_list,1)
        self.empty=label('没有模型列表？可直接输入支持图片的模型名称。')
        edit.addWidget(self.empty)
        self.empty_space=QWidget()
        edit.addWidget(self.empty_space,1)
        self.choose=button('设为默认',self.set_default)
        self.test=button('测试模型',self.probe)
        self.test.setToolTip('只发送一张蓝色圆形测试图，不读取桌面')
        self.actions=QWidget()
        actions=row(self.choose,self.test,None)
        actions.setContentsMargins(0,0,0,0)
        self.actions.setLayout(actions)
        edit.addWidget(self.actions)
        self.filter.textChanged.connect(self.search)
        self.list.currentRowChanged.connect(self.select)
        self.name.textChanged.connect(self.name_changed)
        self.url.textChanged.connect(lambda:self.name_changed(self.name.text()))
        self.model_list.itemDoubleClicked.connect(lambda item:self.set_default())
        self.model_list.itemChanged.connect(self.update_default)
        other=QWidget()
        tabs.addTab(other,'操作与接管')
        f=QFormLayout(other)
        f.setVerticalSpacing(16)
        self.strict=QCheckBox('逐步确认（关闭后，完整桌面直接执行）')
        self.strict.setChecked(cfg.strict)
        self.desktop_auto=QCheckBox('轻移鼠标不中断，接管后自动重新观察并继续')
        self.desktop_auto.setChecked(cfg.desktop_auto)
        self.auto=QCheckBox('未启用上项时，移动鼠标暂停后自动继续（含窗口模式）')
        self.auto.setChecked(cfg.auto_resume)
        self.delay=spin(cfg.delay,2,30,' 秒')
        def refresh_delay():
            self.delay.setEnabled(self.auto.isChecked() or self.desktop_auto.isChecked())
        for item in (self.auto,self.desktop_auto):
            item.toggled.connect(refresh_delay)
        refresh_delay()
        self.speed=QComboBox()
        for text,value in [('平稳 · 光标停在目标处',1600),('慢速 · 光标停在目标处',800),('即时 · 点击后归位',0)]:
            self.speed.addItem(text,value)
        self.speed.setCurrentIndex(self.speed.findData(cfg.speed))
        self.steps=spin(cfg.max_steps,1,80,' 步')
        self.instructions=QPlainTextEdit(cfg.instructions)
        self.instructions.setPlaceholderText('例如：请用中文回答，优先用快捷键操作。')
        self.microphone=QComboBox()
        self.microphone.addItem('Windows 默认输入设备','')
        try:
            import sounddevice as sd
            for d in sd.query_devices():
                if d['max_input_channels'] and sd.query_hostapis(d['hostapi'])['name']=='Windows WASAPI':
                    self.microphone.addItem(d['name'],d['name'])
        except (ImportError,OSError,RuntimeError):
            pass
        self.microphone.setCurrentIndex(max(0,self.microphone.findData(cfg.microphone)))
        self.engine=QComboBox()
        self.engine.addItem('SenseVoice · 中文优先，本地整句识别','sensevoice')
        self.engine.addItem('Vosk · 轻量，本地流式听写','vosk')
        self.engine.setCurrentIndex(max(0,self.engine.findData(cfg.voice_engine)))
        f.addRow('语音识别',self.engine)
        self.try_voice=button('试音',self.preview_voice,'quiet')
        self.preview=None
        self.mic_hint=label('试音仅显示识别文字，不会执行任务。')
        self.mic_hint.setTextFormat(Qt.PlainText)
        self.mic_hint.setMaximumHeight(46)
        f.addRow('麦克风',row(self.microphone,self.try_voice))
        f.addRow('',self.mic_hint)
        f.addRow('完整桌面',self.desktop_auto)
        f.addRow('操作确认', self.strict)
        if jobs is not None:
            mcp = jobs.desktop.available
            status = '优先用 agent-desktop 操作控件' if mcp else '未找到 agent-desktop，使用屏幕操作'
            f.addRow('桌面操作',label(status))
        f.addRow('鼠标接管',self.auto)
        f.addRow('静止时间',self.delay)
        f.addRow('鼠标速度',self.speed)
        f.addRow('单次上限',self.steps)
        f.addRow('个人偏好', self.instructions)
        f.addRow(label('Ctrl + Alt + V 开关连续语音，Ctrl + Alt + Space 收起或展开。双击 Esc 结束任务。\n本地听写只向模型发送识别出的文字，麦克风需要主动开启。'))
        self.default_label=label('')
        footer=row(self.default_label,button('取消',self.reject),button('保存设置',self.save,'main'))
        footer.setStretch(0,1)
        body.addLayout(footer)
        self.refresh(next((i for i,p in enumerate(self.cfg.profiles) if p.id==cfg.provider),0))

    def preview_voice(self):
        if self.preview is not None:
            self.end_preview()
            return
        from winapp.voice import Voice
        self.preview=Voice()
        self.preview.setParent(self)
        self.preview.heard.connect(lambda text:self.mic_hint.setText('识别到：'+text))
        self.preview.review.connect(lambda text:self.mic_hint.setText('不确定：'+text))
        self.preview.partial.connect(self.mic_hint.setText)
        self.preview.notify.connect(self.mic_hint.setText)
        self.preview.active.connect(self.preview_active)
        self.microphone.setEnabled(False)
        self.engine.setEnabled(False)
        self.try_voice.setText('结束试音')
        self.preview.toggle(self.microphone.currentData() or None,self.engine.currentData())

    def preview_active(self, active):
        if not active and self.preview is not None:
            self.end_preview()

    def end_preview(self):
        if self.preview is not None:
            voice,self.preview=self.preview,None
            voice.stop()
            voice.deleteLater()
        self.microphone.setEnabled(True)
        self.engine.setEnabled(True)
        self.try_voice.setText('试音')

    def refresh(self,index):
        self.current=None
        self.sidebar.setVisible(bool(self.cfg.profiles))
        self.list.blockSignals(True)
        self.list.clear()
        for p in self.cfg.profiles:
            self.list.addItem(p.name or '新供应商')
        self.list.blockSignals(False)
        if self.cfg.profiles:
            self.list.setCurrentRow(max(0,min(index,len(self.cfg.profiles)-1)))
        else:
            self.select_draft(Profile())
            self.resize(558,457)
        self.show_default()

    def show_default(self):
        p=self.cfg.active()
        self.default_label.setText(('默认：'+p.name+'  /  '+self.cfg.model) if p else '密钥由当前 Windows 账户加密保存')

    def cancel_request(self):
        self.serial+=1
        if self.request:
            self.request.cancel()
            self.request=None
        self.get.setEnabled(True)
        self.test.setEnabled(True)

    def sync(self):
        p=self.current
        if p is None:
            return
        p.name=self.name.text().strip() or self.domain()
        new_url=self.url.text().strip()
        if p.secret and not self.key.isModified() and p.url.rstrip('/')!=new_url.rstrip('/'):
            p.secret=''
            self.key.clear()
            self.key.setPlaceholderText('地址已变更，请重新输入密钥')
        p.url=new_url
        p.protocol=self.proto.currentData()
        p.models=checked(self.model_list)
        p.enabled=self.enabled.isChecked()
        p.timeout=self.timeout.value()
        if self.key.isModified():
            p.set_key(self.key.text().strip())
            self.key.setModified(False)
        self.cfg.select_valid()

    def select(self,index):
        if index<0:
            return
        self.cancel_request()
        self.sync()
        self.select_draft(self.cfg.profiles[index])

    def select_draft(self,p):
        self.current=p
        self.heading.setText('连接模型服务' if not p.url else '连接设置')
        self.advanced.setChecked(False)
        self.manual_box.hide()
        self.manual_toggle.setText('＋ 手动添加')
        self.name.setText(p.name)
        self.enabled.setChecked(p.enabled)
        self.enabled.setVisible(bool(self.cfg.profiles))
        self.url.setText(p.url)
        self.key.clear()
        self.key.setModified(False)
        self.key.setPlaceholderText('已加密保存 · 留空保持原密钥' if p.secret else '输入 API Key，本地服务可留空')
        self.proto.setCurrentIndex(max(0,self.proto.findData(p.protocol)))
        self.timeout.setValue(p.timeout)
        self.manual.clear()
        self.filter.clear()
        self.populate(p.models)
        self.show_default()
        self.feedback('')

    def feedback(self,text,error=False):
        self.message.setObjectName('error' if error else 'hint')
        self.message.style().polish(self.message)
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def domain(self):
        try:
            return urlsplit(self.url.text().strip()).hostname or ''
        except ValueError:
            return ''

    def name_changed(self,text):
        if self.list.currentItem():
            self.list.currentItem().setText(text.strip() or self.domain() or '新供应商')

    def update_default(self, item):
        if self.current and self.current.id==self.cfg.provider and item.text()==self.cfg.model and item.checkState()!=Qt.Checked:
            self.cfg.provider,self.cfg.model='',''
            self.show_default()

    def toggle_advanced(self,opened):
        self.advanced.setArrowType(Qt.DownArrow if opened else Qt.RightArrow)
        self.extra.setVisible(opened)

    def toggle_manual(self):
        opened=self.manual_box.isHidden()
        self.manual_box.setVisible(opened)
        self.manual_toggle.setText('收起' if opened else '＋ 手动添加')
        if opened:
            self.manual.setFocus()

    def model_state(self):
        n=self.model_list.count()
        self.filter.setVisible(n>6)
        self.empty.setVisible(not n)
        self.model_list.setVisible(bool(n))
        self.actions.setVisible(bool(n))
        self.empty_space.setVisible(not n)
        self.model_heading.setText('模型' if not n else f'可用模型  ·  {n}')

    def attach_draft(self):
        if not self.cfg.profiles and self.current and self.current.url:
            self.cfg.profiles.append(self.current)
            self.heading.setText('连接设置')
            self.list.blockSignals(True)
            self.list.addItem(self.current.name or '新供应商')
            self.list.setCurrentRow(0)
            self.list.blockSignals(False)
            self.resize(828,self.full_height)
            self.enabled.show()
            self.sidebar.show()

    def add(self,profile=None):
        self.cancel_request()
        self.sync()
        self.attach_draft()
        self.cfg.profiles.append(profile or Profile())
        self.refresh(len(self.cfg.profiles)-1)
        self.url.setFocus()

    def copy(self):
        if self.current:
            self.sync()
            p=deepcopy(self.current)
            p.id=uuid4().hex
            p.name+=' 副本'
            p.secret=''
            self.add(p)

    def remove(self):
        if self.current and QMessageBox.question(self,'移除供应商','从列表移除此供应商和它的模型？')==QMessageBox.Yes:
            self.cancel_request()
            i=self.list.currentRow()
            self.cfg.profiles.pop(i)
            self.cfg.select_valid()
            self.refresh(i)

    def search(self,text):
        for i in range(self.model_list.count()):
            item=self.model_list.item(i)
            item.setHidden(text.lower() not in item.text().lower())

    def populate(self,ids):
        self.filter.clear()
        self.model_list.clear()
        pick=0
        for i,k in enumerate(dict.fromkeys(ids)):
            checked_list(self.model_list,k,k,k in self.current.models)
            if self.current.id==self.cfg.provider and k==self.cfg.model:
                pick=i
        self.model_list.setCurrentRow(pick)
        self.search(self.filter.text())
        self.model_state()

    def insert(self):
        self.filter.clear()
        for k in self.manual.text().replace('，',',').split(','):
            k=k.strip()
            if k:
                matches=self.model_list.findItems(k,Qt.MatchExactly)
                item=matches[0] if matches else checked_list(self.model_list,k,k,True)
                item.setCheckState(Qt.Checked)
                self.model_list.setCurrentItem(item)
        self.manual.clear()
        self.sync()
        self.attach_draft()
        self.model_state()
        if not self.cfg.active() and self.enabled.isChecked() and self.model_list.currentItem():
            self.set_default()

    def set_default(self):
        item=self.model_list.currentItem()
        if not item or item.isHidden() or not self.enabled.isChecked():
            self.feedback('请启用供应商并选中一行模型。')
            return
        item.setCheckState(Qt.Checked)
        self.sync()
        self.attach_draft()
        self.cfg.provider,self.cfg.model=self.current.id,item.text()
        self.show_default()

    def send(self,probe):
        self.sync()
        p=deepcopy(self.current)
        try:
            p.base()
        except ValueError as exc:
            self.feedback(str(exc),True)
            return
        if probe:
            item=self.model_list.currentItem()
            if not item or item.isHidden():
                self.feedback('请先选中要测试的模型。')
                return
            img=Image.new('RGB',(180,110),'white')
            ImageDraw.Draw(img).ellipse((55,20,125,90),fill='blue')
            coro=complete(p,item.text(),'请按图回答。','用中文简短说出图形和颜色',encode_jpeg(img))
        else:
            coro=models(p)
        self.cancel_request()
        start=monotonic()
        self.get.setEnabled(False)
        self.test.setEnabled(False)
        self.feedback('正在连接 '+p.name+'…')
        serial=self.serial
        def received(result,error):
            if serial!=self.serial:
                return
            self.cancel_request()
            if not self.isVisible() or self.current.id!=p.id:
                return
            self.sync()
            if self.current.url!=p.url or self.current.protocol!=p.protocol:
                self.feedback('地址或协议已改变，请重新测试。')
                return
            if error:
                self.feedback(error,True)
            elif probe:
                self.feedback(f'{monotonic()-start:.1f} 秒 · 预期蓝色圆形 · 返回：{result[:90]}')
            else:
                self.attach_draft()
                self.populate(self.current.models+result)
                self.feedback(f'获取 {len(result)} 个模型 · 勾选加入，双击设为默认。')
        self.request=self.jobs.run(coro,received)

    def fetch(self):
        self.send(False)

    def probe(self):
        self.send(True)

    def save(self):
        if self.current and self.manual.text().strip():
            self.insert()
        self.sync()
        self.attach_draft()
        if not self.cfg.profiles and (self.name.text() or self.key.text() or self.model_list.count()):
            self.feedback('请填写服务地址。',True)
            return
        try:
            for i,p in enumerate(self.cfg.profiles):
                if not p.name:
                    raise ValueError('请填写名称。')
                p.base()
        except ValueError as exc:
            self.list.setCurrentRow(i)
            QMessageBox.information(self,'检查供应商',str(exc))
            return
        first=next((p for p in self.cfg.profiles if p.enabled and p.models),None)
        if not self.cfg.active() and first:
            QMessageBox.information(self,'选择模型','请明确选择一个默认模型，避免自动切换站点。')
            return
        self.cfg.instructions=self.instructions.toPlainText().strip()
        self.cfg.auto_resume=self.auto.isChecked()
        self.cfg.delay=self.delay.value()
        self.cfg.strict=self.strict.isChecked()
        self.cfg.microphone=self.microphone.currentData()
        self.cfg.voice_engine=self.engine.currentData()
        self.cfg.desktop_auto=self.desktop_auto.isChecked()
        self.cfg.speed=self.speed.currentData()
        self.cfg.max_steps=self.steps.value()
        try:
            self.cfg.save()
        except OSError as exc:
            QMessageBox.warning(self,'保存失败',str(exc))
            return
        self.accept()

    def done(self,code):
        self.end_preview()
        self.cancel_request()
        super().done(code)


class Target(QDialog):
    def __init__(self,mode,targets,custom):
        super().__init__()
        self.setWindowTitle('授权范围')
        self.resize(510,430)
        layout=QVBoxLayout(self)
        layout.addWidget(label('让助手看到什么？','title'))
        self.mode=QComboBox()
        self.mode.addItems(MODES)
        self.mode.setCurrentIndex(mode)
        layout.addWidget(self.mode)
        self.desc=label('')
        layout.addWidget(self.desc)
        self.list=QListWidget()
        layout.addWidget(self.list,1)
        self.options=[QCheckBox(k) for k in ['鼠标','键盘','终端']]
        for w in self.options:
            w.setChecked(w.text() in custom)
        layout.addLayout(row(*self.options,None))
        self.mode.currentIndexChanged.connect(self.refresh)
        self.targets=targets
        self.refresh()
        layout.addLayout(row(button('刷新窗口',self.refresh),None,button('取消',self.reject),button('应用范围',self.save,'main')))

    def refresh(self):
        m=self.mode.currentIndex()
        self.desc.setText(['仅向所选模型发送一个窗口的画面，可回答、圈选，不能点击或输入。','只能查看与操作选定的一个窗口。','勾选允许切换的应用窗口，每次只发送一个窗口。','共享主屏幕，允许跨窗口点击、输入和直接启动应用。默认不逐步确认，包括发送和删除。双击 Esc 停止。','勾选窗口及可用输入方式。「终端」只允许与终端窗口交互，不提供直接执行命令的接口。'][m])
        for w in self.options:
            w.setVisible(m==4)
        self.list.clear()
        self.list.setEnabled(m!=3)
        if m==3:
            return
        for h,title in windows():
            if m in (2,4):
                checked_list(self.list,title,h,h in self.targets)
            else:
                item=QListWidgetItem(title)
                item.setData(Qt.UserRole,h)
                self.list.addItem(item)
                if h in self.targets:
                    self.list.setCurrentItem(item)

    def save(self):
        m=self.mode.currentIndex()
        item=self.list.currentItem()
        self.targets=checked(self.list) if m in (2,4) else ([item.data(Qt.UserRole)] if item else [])
        if m!=3 and not self.targets:
            self.desc.setText('请选择至少一个可见窗口。')
            return
        self.custom={w.text() for w in self.options if w.isChecked()} if m==4 else set()
        self.accept()
