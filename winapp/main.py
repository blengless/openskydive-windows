"""OpenSkydive Windows entry point."""
import ctypes
from ctypes import wintypes
import os
import re
import sys
from pathlib import Path

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, QLockFile
from PySide6.QtGui import QPainter, QPen, QColor, QIcon, QPixmap, QFont, QCursor
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QMenu, QFrame, QSystemTrayIcon, QMessageBox, QDialog, QPushButton, QSizePolicy)
import win32gui as gui
from winapp.relay import Config, config_path
from winapp.desktop import Scope, MODES, pid, user32
from winapp.engine import Jobs, Controller
from winapp.launch import parse_launch
from winapp.voice import Voice
from winapp.diagnostics import LogDialog
from winapp.capsule import make_bar
from winapp.settings import Settings, Target, STYLE, label, button, line, row


def logo():
    pm=QPixmap(64,64)
    pm.fill(Qt.transparent)
    p=QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor('#2463d8'))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(0,0,64,64,18,18)
    p.setPen(QPen(QColor('white'),5,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin))
    p.drawPolyline([QPoint(12,26),QPoint(32,14),QPoint(52,26),QPoint(32,38),QPoint(12,26)])
    p.drawPolyline([QPoint(12,39),QPoint(32,51),QPoint(52,39)])
    p.end()
    return QIcon(pm)


class Mark(QWidget):
    def __init__(self):
        super().__init__(None,Qt.Tool|Qt.FramelessWindowHint|Qt.WindowStaysOnTopHint|Qt.WindowTransparentForInput|Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.timer=QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.hide)

    def display(self,act):
        self.hide()
        if not act:
            return
        screen=QApplication.primaryScreen()
        for s in QApplication.screens():
            r=s.geometry()
            if QRect(r.topLeft(),r.size()*s.devicePixelRatio()).contains(QPoint(act.x or 0,act.y or 0)):
                screen=s
                break
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        self.act=act
        self.show()
        user32.SetWindowDisplayAffinity(ctypes.c_void_p(int(self.winId())),0x11)
        self.update()
        self.timer.start(380 if act.type!='annotate' else 6500)

    def paintEvent(self,event):
        import math
        a=self.act
        s=self.devicePixelRatioF()
        x,y=round(((a.x or 0)-self.x())/s),round(((a.y or 0)-self.y())/s)
        tx=round((a.to_x-self.x())/s) if a.to_x is not None else x+110
        ty=round((a.to_y-self.y())/s) if a.to_y is not None else y+55
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor('#1466ff'),4,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin))
        if a.type!='annotate':
            point=QPoint(tx,ty) if a.type=='drag' else QPoint(x,y)
            p.setPen(QPen(QColor(255,255,255,225),6))
            p.drawEllipse(point,17,17)
            p.setPen(QPen(QColor('#1670f6'),3))
            p.setBrush(QColor(45,130,255,38))
            p.drawEllipse(point,17,17)
            p.end()
            return
        if a.shape=='circle':
            p.drawEllipse(QPoint(x,y),37,37)
        elif a.shape=='arrow':
            p.drawLine(x,y,tx,ty)
            angle=math.atan2(ty-y,tx-x)
            for d in [-.48,.48]:
                p.drawLine(tx,ty,tx-round(18*math.cos(angle+d)),ty-round(18*math.sin(angle+d)))
        elif a.shape in ('rect','highlight'):
            if a.shape=='highlight':
                p.setBrush(QColor(60,136,255,65))
            p.drawRoundedRect(QRect(QPoint(x,y),QPoint(tx,ty)).normalized(),8,8)
        if a.text:
            p.setFont(QFont('Microsoft YaHei UI',11))
            text=p.fontMetrics().elidedText(a.text,Qt.ElideRight,420)
            w=p.fontMetrics().horizontalAdvance(text)+28
            box=QRect(max(4,min(self.width()-w-4,x-w//2)),y-88 if y>100 else y+43,w,36)
            p.setBrush(QColor('#135cd5'))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(box,12,12)
            p.setPen(QColor('white'))
            p.drawText(box,Qt.AlignCenter,text)
        p.end()


class Hud(QWidget):
    def __init__(self,cfg):
        super().__init__(None,Qt.FramelessWindowHint|Qt.WindowStaysOnTopHint|Qt.Tool)
        self.setWindowTitle('OpenSkydive')
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.cfg=cfg
        self.mode,self.targets,self.custom=1,[],set()
        self.identities={}
        self.previous=0
        self.follow()
        self.settings_dialog=None
        self.access_dialog=None
        self.jobs=Jobs()
        self.controller=Controller(self.jobs)
        self.log_dialog=None
        self.voice=Voice(self.controller.log)
        self.overlay=Mark()
        self.typing=False
        self.ready_layout=False
        self.caption_timer=QTimer(self)
        self.caption_timer.setSingleShot(True)
        self.caption_timer.timeout.connect(self.dismiss_caption)
        self.speech_timer=QTimer(self)
        self.speech_timer.setSingleShot(True)
        self.speech_timer.timeout.connect(self.dismiss_speech)
        make_bar(self)
        self.controller.status.connect(self.say)
        self.controller.changed.connect(self.state)
        self.controller.marked.connect(self.overlay.display)
        self.controller.pointed.connect(self.overlay.display)
        self.controller.emergency.connect(self.voice.stop)
        self.controller.emergency.connect(self.dismiss_speech)
        self.voice.volume.connect(self.meter)
        self.voice.partial.connect(self.partial)
        self.voice.heard.connect(self.spoken)
        self.voice.notify.connect(self.voice_notice)
        self.voice.review.connect(self.review)
        self.voice.active.connect(self.mic_status)
        self.tray=QSystemTrayIcon(QApplication.windowIcon(),self)
        self.tray.setToolTip('OpenSkydive · v0.1.0 Preview · Ctrl + Alt + Space')
        menu=QMenu(self)
        menu.addAction('显示或收起',self.toggle)
        menu.addAction('开启 / 关闭语音',self.summon)
        self.tray_settings=menu.addAction('设置')
        self.tray_settings.triggered.connect(lambda:QTimer.singleShot(0,self.configure))
        menu.addAction('日志与反馈',self.show_logs)
        menu.addAction('立即停止',self.terminate)
        menu.addSeparator()
        menu.addAction('退出 OpenSkydive',QApplication.quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda reason:self.toggle() if reason==QSystemTrayIcon.Trigger else None)
        self.tray.show()
        self.hotkey=bool(user32.RegisterHotKey(ctypes.c_void_p(int(self.winId())),77,0x4003,0x20))
        user32.SetWindowDisplayAffinity(ctypes.c_void_p(int(self.winId())),0x11)
        self.voice_key=bool(user32.RegisterHotKey(ctypes.c_void_p(int(self.winId())),78,0x4003,0x56))
        self.mic.tip('连续语音 · Ctrl + Alt + V' if self.voice_key else '连续语音')
        self.update_labels()
        self.state('idle')
        if cfg.active():
            self.say('点麦克风或按 Ctrl + Alt + V，开启连续语音' if self.voice_key else '点麦克风，开启连续语音')
        if not self.hotkey:
            self.say('唤醒快捷键已被占用，请通过托盘图标显示悬浮栏。')
        self.track=QTimer(self)
        self.track.timeout.connect(self.follow)
        self.track.start(160)
        area=QApplication.primaryScreen().availableGeometry()
        self.adjustSize()
        self.move(area.center().x()-self.width()//2,area.top()+15)
        self.ready_layout=True

    def follow(self):
        h=gui.GetForegroundWindow()
        if h and gui.IsWindow(h) and gui.IsWindowVisible(h) and not gui.IsIconic(h) and pid(h)!=os.getpid() and gui.GetClassName(h) not in ('Shell_TrayWnd','NotifyIconOverflowWindow','#32768'):
            self.previous=h

    def nativeEvent(self,kind,msg):
        m=wintypes.MSG.from_address(int(msg))
        if m.message==0x312 and m.wParam==78:
            QTimer.singleShot(0,self.summon)
            return True,0
        if m.message==0x312 and m.wParam==77:
            self.toggle()
            return True,0
        return super().nativeEvent(kind,msg)

    def summon(self):
        if self.settings_dialog or self.access_dialog or self.log_dialog:
            return
        self.show()
        self.raise_()
        self.toggle_mic()

    def toggle(self):
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.raise_()
            self.fit()

    def fit(self):
        if not self.ready_layout:
            return
        before=self.x()+self.width()//2
        area=self.screen().availableGeometry()
        self.layout().activate()
        self.adjustSize()
        self.move(max(area.left(),min(before-self.width()//2,area.right()-self.width()+1)),
                  max(area.top(),min(self.y(),area.bottom()-self.height()+1)))

    def toggle_typing(self):
        self.typing=not self.typing
        self.input.setVisible(self.typing)
        self.scope_button.setVisible(not self.typing)
        self.keyboard.kind='close' if self.typing else 'keyboard'
        self.keyboard.tip('收起输入框' if self.typing else '切换到文字输入')
        self.keyboard.update()
        self.draft_changed(self.input.text())
        if self.typing:
            self.activateWindow()
            self.input.setFocus()

    def draft_changed(self,text):
        self.go.setVisible(self.typing and bool(text.strip()))
        self.fit()

    def show_more(self):
        menu=QMenu(self)
        menu.addAction('授权范围 · '+MODES[self.mode],self.access).setEnabled(self.controller.state=='idle')
        p=self.cfg.active()
        text=(p.name+' / '+self.cfg.model) if p else '添加中转站'
        menu.addAction('模型 · '+text,self.pick_model).setEnabled(self.controller.state=='idle')
        menu.addAction('设置',self.configure)
        menu.addAction('日志与反馈',self.show_logs)
        menu.addSeparator()
        menu.addAction('收起到托盘',self.hide)
        menu.exec(self.more.mapToGlobal(QPoint(-70,41)))
        menu.deleteLater()

    def dismiss_caption(self):
        self.hint.hide()
        self.fit()

    def dismiss_speech(self):
        self.transcript.hide()
        self.fit()

    def caption(self,w,text):
        text=str(text)
        metrics=w.fontMetrics()
        width=min(430,max(110, max((metrics.horizontalAdvance(t) for t in text.splitlines()),default=0)+36))
        available=width-30
        bounds=metrics.boundingRect(QRect(0,0,available,10000),Qt.TextWrapAnywhere|Qt.AlignCenter,text)
        w.setFixedSize(width,max(34,bounds.height()+17))
        w.setText(text)
        w.setToolTip(text)
        w.show()

    def say(self,text):
        self.caption_timer.stop()
        self.caption(self.hint,text[:1800])
        if self.controller.state=='idle':
            self.caption_timer.start(max(4100,min(34000,120*len(text))))
        self.fit()

    def state(self,state):
        self.hold.setVisible(state in ('running','paused'))
        self.hold.kind='play' if state=='paused' else 'pause'
        self.hold.tip('继续任务' if state=='paused' else '暂停任务')
        self.hold.update()
        self.stop.setVisible(state!='idle' or self.voice.wanted)
        self.allow.setVisible(state=='confirm')
        self.scope_button.setEnabled(state=='idle')
        self.update_labels(state)
        if state in ('confirm','paused') and not self.isVisible():
            self.show()
        self.fit()

    def update_labels(self,state=None):
        state=state or self.controller.state
        text=MODES[self.mode] if self.targets or self.mode==3 else '选择窗口'
        tip=text
        if self.targets and self.mode!=3 and gui.IsWindow(self.targets[0]):
            tip+=' · '+gui.GetWindowText(self.targets[0])
        self.scope_button.setToolTip(tip)
        state_name={'running':'执行中','paused':'已暂停','confirm':'请确认'}.get(state)
        if self.voice.wanted and not state_name:
            state_name='聆听中' if self.voice.ready else '启动中'
        self.scope_button.setText(state_name or text)
        self.fit()

    def show_logs(self):
        if self.settings_dialog or self.access_dialog:
            return
        if self.log_dialog is not None:
            self.log_dialog.raise_()
            self.log_dialog.activateWindow()
            return
        if self.controller.state!='idle':
            self.controller.pause('正在记录反馈 · 关闭后点「继续」重新观察。',cause='打开日志')
        self.voice.stop()
        self.dismiss_speech()
        d=self.log_dialog=LogDialog(self.controller.log)
        def closed(result):
            self.log_dialog=None
            d.deleteLater()
        d.finished.connect(closed)
        d.show()
        user32.SetWindowDisplayAffinity(ctypes.c_void_p(int(d.winId())),0x11)
        d.raise_()
        d.activateWindow()

    def configure(self):
        if self.log_dialog is not None:
            self.log_dialog.raise_()
            return
        if self.settings_dialog is not None:
            self.settings_dialog.showNormal()
            self.settings_dialog.raise_()
            self.settings_dialog.activateWindow()
            return
        if self.access_dialog is not None:
            self.access_dialog.reject()
        if self.controller.state!='idle':
            self.controller.pause('设置已打开，任务暂停。点击「继续」将沿用本次任务的模型。',cause='打开设置')
        self.voice.stop()
        self.transcript.hide()
        self.controller.clear_context()
        d=Settings(self.cfg,self.jobs)
        self.settings_dialog=d
        d.setWindowFlag(Qt.WindowStaysOnTopHint,True)
        d.setWindowModality(Qt.ApplicationModal)
        def closed(result):
            self.settings_dialog=None
            if result==QDialog.Accepted:
                self.cfg=d.cfg
                self.update_labels()
                self.say('设置已保存，下一次任务生效。' if self.controller.state=='idle' else '任务已暂停 · 继续沿用原模型，停止后新设置生效。')
            elif self.controller.state=='paused':
                self.say('任务已暂停 · 点击「继续」重新观察桌面。')
            d.deleteLater()
        d.finished.connect(closed)
        d.show()
        d.raise_()
        d.activateWindow()

    def access(self):
        if self.voice.wanted:
            self.voice.stop()
            self.dismiss_speech()
        if self.access_dialog is not None:
            self.access_dialog.raise_()
            return False
        d=Target(self.mode,self.targets,self.custom)
        self.access_dialog=d
        try:
            if d.exec()!=QDialog.Accepted:
                return False
            self.mode,self.custom=d.mode.currentIndex(),d.custom
            self.targets=[] if self.mode==3 else d.targets
            self.identities={h:pid(h) for h in self.targets if gui.IsWindow(h)}
            self.update_labels()
            self.controller.clear_context()
            self.say('已授权：'+self.scope_button.toolTip())
            return True
        finally:
            self.access_dialog=None
            d.deleteLater()

    def pick_model(self):
        if not self.cfg.active():
            self.configure()
            return
        menu=QMenu(self)
        for p in self.cfg.profiles:
            if not p.enabled or not p.models:
                continue
            sub=menu.addMenu(p.name)
            for model in p.models:
                item=sub.addAction(model)
                item.setCheckable(True)
                item.setChecked((p.id,model)==(self.cfg.provider,self.cfg.model))
                item.triggered.connect(lambda checked,uid=p.id,m=model:self.switch(uid,m))
        menu.exec(QCursor.pos())
        menu.deleteLater()

    def switch(self,uid,model):
        self.cfg.provider,self.cfg.model=uid,model
        self.cfg.save()
        self.update_labels()
        self.controller.clear_context()
        self.say('下一次任务使用 '+self.cfg.active().name+' / '+model)

    def terminate(self):
        self.voice.stop()
        self.transcript.hide()
        self.controller.stop()

    def pause(self):
        if self.controller.state=='paused':
            self.controller.resume()
        else:
            self.controller.pause()

    def mic_status(self,on):
        self.mic.listening(on)
        self.stop.setVisible(self.controller.state!='idle' or self.voice.wanted)
        self.update_labels()

    def meter(self,volume):
        self.mic.volume=volume

    def toggle_mic(self):
        if not self.voice.wanted:
            if not self.targets and self.mode!=3 and not self.access():
                return
            if self.typing:
                self.toggle_typing()
            self.dismiss_speech()
            if self.controller.state=='idle':
                self.dismiss_caption()
        self.voice.toggle(self.cfg.microphone or None,self.cfg.voice_engine)
        self.stop.setVisible(self.controller.state!='idle' or self.voice.wanted)
        self.update_labels()
        if not self.voice.wanted:
            self.controller.clear_context()
            self.dismiss_speech()
            if self.controller.state=='idle':
                self.say('麦克风已关闭')

    def voice_notice(self,text):
        self.caption(self.transcript,text[:220])
        self.speech_timer.start(3000 if self.voice.wanted else 6800)
        self.fit()

    def partial(self,text):
        if (self.controller.state=='running' or self.controller.auto_at) and not self.controller.autonomous():
            self.controller.pause('已暂停，正在听你的新要求…',cause='语音片段')
        if self.controller.state=='idle':
            self.dismiss_caption()
        self.voice_notice(text)

    def review(self,text):
        if (self.controller.state=='running' or self.controller.auto_at) and not self.controller.autonomous():
            self.controller.pause('没听清，已暂停。',cause='听写不确定')
        self.voice_notice('没听准「'+text+'」· 请再说一遍')

    def spoken(self,text):
        s=re.sub(r'[\s，。！？,.!?]','',text)
        if not s:
            return
        self.voice_notice(text)
        if s in ('停止','停下','取消','停止任务','结束任务','结束聆听','关闭麦克风'):
            self.terminate()
        elif s in ('暂停','等一下','等一等','先停一下','暂停一下'):
            self.controller.pause('已暂停 · 说“继续”或直接改口',cause='语音暂停')
        elif s in ('继续','继续执行'):
            if self.controller.state=='paused':
                self.controller.resume()
        elif self.controller.state=='confirm':
            self.voice_notice('等待手动确认 · 也可说“取消”')
        else:
            self.submit(text)

    def submit(self,text=None):
        typed=text is None
        text=(self.input.text() if typed else text).strip()
        if self.settings_dialog is not None:
            return
        if not text:
            self.input.setFocus()
            self.say('输入指令，例如「圈出工具栏中的保存按钮」。')
            return
        if self.controller.state!='idle':
            if typed:
                self.input.clear()
                if self.typing:
                    self.toggle_typing()
            self.controller.revise(text)
            return
        if self.mode!=3 and (not self.targets or any(not gui.IsWindow(h) or pid(h)!=self.identities.get(h) for h in self.targets)):
            if not self.access():
                return
        try:
            scope=Scope(self.mode,self.targets,self.custom)
            scope.previous=self.previous
            if not self.cfg.active() and not (scope.mode==3 and parse_launch(text)[0]):
                if typed and not self.typing:
                    self.toggle_typing()
                self.configure()
                return
        except Exception as exc:
            self.say(str(exc))
            return
        if typed:
            self.input.clear()
            if self.typing:
                self.toggle_typing()
        self.overlay.hide()
        self.controller.start(self.cfg,scope,text)

    def closeEvent(self,event):
        event.ignore()
        self.hide()

    def shutdown(self):
        self.voice.stop()
        self.controller.close()
        self.jobs.close()
        self.tray.hide()
        user32.UnregisterHotKey(ctypes.c_void_p(int(self.winId())),77)
        user32.UnregisterHotKey(ctypes.c_void_p(int(self.winId())),78)


def main():
    if len(sys.argv)==3 and sys.argv[1]=='--check-app':
        from winapp.launch import apps, key
        from win32com.shell import shell
        apps.warm()
        if not apps.ready.wait(15) or apps.failed:
            return 3
        entry=apps.entries.get(key(sys.argv[2]))
        if not entry:
            return 2
        try:
            shell.SHParseDisplayName('shell:AppsFolder\\'+entry[1],0)
        except Exception:
            return 3
        return 0
    if len(sys.argv) in (4,5) and sys.argv[1]=='--check-voice':
        from winapp.voice import check_recording
        try:
            return 0 if check_recording(*sys.argv[2:]) else 2
        except Exception:
            return 3
    app=QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    app.setWindowIcon(logo())
    path=config_path()
    path.parent.mkdir(parents=True,exist_ok=True)
    lock=QLockFile(str(path.with_suffix('.lock')))
    if not lock.tryLock(100):
        QMessageBox.information(None,'OpenSkydive','程序已启动，请按 Ctrl + Alt + Space 或点击托盘图标。')
        return 0
    try:
        cfg=Config.load()
    except (ValueError,TypeError,OSError) as exc:
        QMessageBox.critical(None,'无法读取配置',str(exc))
        return 1
    hud=Hud(cfg)
    app.aboutToQuit.connect(hud.shutdown)
    hud.show()
    if not cfg.profiles:
        QTimer.singleShot(240,hud.configure)
    return app.exec()


if __name__=='__main__':
    sys.exit(main())
