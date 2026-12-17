"""Small native HUD controls. Icons are drawn at the current screen DPI."""
from math import sin

from PySide6.QtCore import Qt, QPointF, QRectF, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QLinearGradient
from PySide6.QtWidgets import QPushButton, QLabel, QFrame, QVBoxLayout, QHBoxLayout, QLineEdit


class Glyph(QPushButton):
    def __init__(self, kind, tip, action, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.lit = False
        self.volume = 0
        self.phase = 0
        self.setFixedSize(34, 34)
        self.setCursor(Qt.PointingHandCursor)
        self.setAutoDefault(False)
        self.setFocusPolicy(Qt.TabFocus)
        self.tip(tip)
        self.clicked.connect(lambda: action())
        self.clock = QTimer(self)
        self.clock.setInterval(42)
        self.clock.timeout.connect(self.pulse)

    def tip(self, text):
        self.setAccessibleName(text)
        self.setToolTip(text)

    def pulse(self):
        self.phase += .36
        self.volume *= .90
        self.update()

    def listening(self, on):
        self.lit = on
        self.tip('关闭麦克风' if on else '开启连续语音')
        if on:
            self.clock.start()
        else:
            self.clock.stop()
            self.volume = 0
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(17,17)
        over = self.underMouse() or self.hasFocus()
        color = QColor('#f9fafc' if over else '#c8cbd3')
        bg = QColor('#3b3e45' if over else '#00000000')
        if self.kind == 'mic':
            bg = QColor('#adf2d6' if self.lit else '#ffffff' if over else '#f3f4f6')
            color = QColor('#132825' if self.lit else '#24262b')
        elif self.kind == 'stop':
            bg, color = QColor('#5c3239' if over else '#452d32'), QColor('#ffa6a8')
        elif self.kind == 'send':
            bg, color = QColor('#f8fafc'), QColor('#17181c')
        if self.isDown():
            p.scale(.93,.93)
        p.setPen(Qt.NoPen)
        p.setBrush(bg)
        p.drawEllipse(QPointF(0,0),16.5,16.5)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(color,1.65,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin))
        def stroke(x,y,u,v):
            p.drawLine(QPointF(x,y),QPointF(u,v))
        if self.kind == 'mic':
            if self.lit:
                p.setPen(QPen(color,2.3,Qt.SolidLine,Qt.RoundCap))
                for i in range(-2,3):
                    h = 1.3 + (.8+sin(self.phase+i)*.5) + self.volume*(6-abs(i)*1.35)*(1+.42*sin(self.phase*2+i))
                    stroke(i*3.65,-h,i*3.65,h)
            else:
                p.drawRoundedRect(QRectF(-3.4,-9,6.8,12.3),3.4,3.4)
                p.drawArc(QRectF(-6.65,-6.5,13.3,13),180*16,180*16)
                stroke(0,6.5,0,9)
        elif self.kind == 'keyboard':
            p.drawRoundedRect(QRectF(-10,-6.8,20,13.6),2.5,2.5)
            for i in range(-2,3):
                for y in (-3,0):
                    p.drawPoint(QPointF(3.25*i,y))
            stroke(-4.3,3.2,4.3,3.2)
        elif self.kind == 'more':
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            for x in (-6,0,6):
                p.drawEllipse(QPointF(x,0),1.65,1.65)
        elif self.kind == 'stop':
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawRoundedRect(QRectF(-5.7,-5.7,11.4,11.4),2,2)
        elif self.kind == 'pause':
            p.setPen(QPen(color,3,Qt.SolidLine,Qt.RoundCap))
            stroke(-3.5,-5.7,-3.5,5.7)
            stroke(3.5,-5.7,3.5,5.7)
        elif self.kind == 'play':
            p.setBrush(color)
            p.drawPolygon([QPointF(-4.5,-7),QPointF(6.5,0),QPointF(-4.5,7)])
        elif self.kind == 'send':
            stroke(0,7,0,-7)
            stroke(-6,-1,0,-7)
            stroke(6,-1,0,-7)
        elif self.kind == 'close':
            stroke(-5,-5,5,5)
            stroke(-5,5,5,-5)
        p.end()


class Grip(QLabel):
    def __init__(self):
        super().__init__()
        self.setCursor(Qt.SizeAllCursor)
        self.setToolTip('拖动浮条')
        self.setFixedSize(15,30)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor('#84868f'),2.1,Qt.SolidLine,Qt.RoundCap))
        for x in (5,9):
            for y in (11,15,19):
                p.drawPoint(x,y)
        p.end()

    def mousePressEvent(self,event):
        if event.button()==Qt.LeftButton:
            self.window().windowHandle().startSystemMove()


class Capsule(QFrame):
    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        area=QRectF(self.rect()).adjusted(.6,.6,-.6,-.6)
        shade=QLinearGradient(0,0,0,self.height())
        shade.setColorAt(0,QColor('#292a30'))
        shade.setColorAt(1,QColor('#191a1f'))
        p.setPen(QPen(QColor('#484952'),1))
        p.setBrush(shade)
        p.drawRoundedRect(area,24,24)
        p.end()


def make_bar(hud):
    # Keep the action strip stationary when a caption appears underneath.
    hud.setAttribute(Qt.WA_ShowWithoutActivating)
    box=QVBoxLayout(hud)
    box.setContentsMargins(0,0,0,0)
    box.setSpacing(6)
    hud.bar=Capsule()
    hud.bar.setFixedHeight(50)
    line=QHBoxLayout(hud.bar)
    line.setContentsMargins(8,8,9,8)
    line.setSpacing(4)
    box.addWidget(hud.bar,0,Qt.AlignHCenter)
    hud.mic=Glyph('mic','开启连续语音',hud.toggle_mic)
    line.addWidget(hud.mic)
    hud.scope_button=QPushButton()
    hud.scope_button.setCursor(Qt.PointingHandCursor)
    hud.scope_button.setStyleSheet('QPushButton {background:transparent;border:none;color:#f6f6f8;font:500 10pt "Microsoft YaHei UI";padding:4px 7px;border-radius:9px;} QPushButton:hover {background:#3c3e47;} QPushButton:disabled {color:#c5cbd6;}')
    hud.scope_button.clicked.connect(lambda:hud.access())
    line.addWidget(hud.scope_button)
    hud.input=QLineEdit()
    hud.input.setPlaceholderText('输入任务，按回车发送')
    hud.input.setFixedWidth(236)
    hud.input.setStyleSheet('QLineEdit{background:transparent;border:none;color:#fafafa;padding:2px 6px;selection-color:white;selection-background-color:#426b97;}')
    hud.input.returnPressed.connect(hud.submit)
    hud.input.hide()
    line.addWidget(hud.input)
    hud.go=Glyph('send','发送文字指令',hud.submit)
    hud.go.hide()
    hud.input.textChanged.connect(hud.draft_changed)
    line.addWidget(hud.go)
    hud.hold=Glyph('pause','暂停任务',hud.pause)
    line.addWidget(hud.hold)
    hud.allow=QPushButton('允许这一步')
    hud.allow.setCursor(Qt.PointingHandCursor)
    hud.allow.setFixedHeight(30)
    hud.allow.setStyleSheet('QPushButton {color:#17211d;background:#c0f4df;border:0;border-radius:15px;padding:6px 12px;} QPushButton:hover {background:white;}')
    hud.allow.clicked.connect(hud.controller.approve)
    line.addWidget(hud.allow)
    hud.stop=Glyph('stop','停止任务并结束聆听 · 双击 Esc',hud.terminate)
    line.addWidget(hud.stop)
    line.addWidget(Grip())
    hud.keyboard=Glyph('keyboard','切换到文字输入',hud.toggle_typing)
    hud.more=Glyph('more','授权范围、模型与设置',hud.show_more)
    line.addWidget(hud.keyboard)
    line.addWidget(hud.more)
    for key in ('transcript','hint'):
        w=QLabel()
        w.setTextFormat(Qt.PlainText)
        w.setAlignment(Qt.AlignCenter)
        w.setWordWrap(True)
        w.setMaximumWidth(430)
        w.setTextInteractionFlags(Qt.TextSelectableByMouse)
        color='#baf7dd' if key=='transcript' else '#f5f6fa'
        w.setStyleSheet('background:rgba(27,29,35,247);border:1px solid #41444e;border-radius:13px;color:'+color+';padding:6px 13px;font:10pt "Microsoft YaHei UI";')
        w.hide()
        box.addWidget(w,0,Qt.AlignHCenter)
        setattr(hud,key,w)
