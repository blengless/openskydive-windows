from pathlib import Path
import sys
import os
import subprocess
import asyncio
import base64
import time
import json
import tempfile
from io import BytesIO

import pytest
if sys.platform!='win32':
    pytest.skip('Windows only',allow_module_level=True)
pytest.importorskip('PySide6')
from PIL import Image
from aiohttp import web
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from winapp.main import Hud,logo,STYLE
from winapp.relay import Profile,Config,models,complete,RelayError,system_proxy,RelayPool
from winapp.desktop import Scope,Frame,gui,windows,pid
from winapp.agent_desktop import AgentDesktop, find_agent_desktop
from winapp.settings import Settings
from openskydive.actions import Action


def test_relay_profiles(tmp_path):
    p=Profile(name='one',url='https://example.test/v1/',models=['same'])
    p.set_key('local-test-token')
    other=Profile(name='two',url='https://example.test',models=['same'])
    cfg=Config([p,other],p.id,'same')
    path=tmp_path/'config.json'
    cfg.save(path)
    assert 'local-test-token' not in path.read_text('utf8')
    restored=Config.load(path)
    assert restored.active().key()=='local-test-token'
    assert restored.active().endpoint()=='https://example.test/v1/chat/completions'
    restored.profiles.pop(0)
    assert not restored.active()
    restored.provider=other.id
    assert restored.active().key()==''


def test_relay_transports():
    async def run():
        paths=[]
        transports=[]
        async def receive(req):
            assert req.headers.get('Authorization')=='Bearer relay-test'
            paths.append(req.path)
            transports.append(req.transport)
            if req.path.endswith('/models'):
                return web.json_response({'data':[{'id':'same'}]})
            if req.path.endswith('/realtime'):
                ws=web.WebSocketResponse()
                await ws.prepare(req)
                assert req.query['model']=='same'
                data=await ws.receive_json()
                assert data['type']=='session.update'
                items=[]
                while (data:=await ws.receive_json())['type']=='conversation.item.create':
                    items.append(data['item'])
                assert data['type']=='response.create'
                reply='websocket' if len(items)==2 else 'websocket text'
                await ws.send_json({'type':'response.output_text.done','text':reply})
                await ws.close()
                return ws
            body=await req.json()
            if body['model']=='denied':
                return web.Response(status=401)
            if body['model']=='only-responses' and req.path.endswith('/chat/completions'):
                return web.json_response({'error':{'code':'unsupported_endpoint'}},status=400)
            assert body['model'] in ('same','only-responses')
            if req.path.endswith('/responses'):
                content=body['input'][0]['content']
                if len(content)==1:
                    assert content==[{'type':'input_text','text':'t'}]
                    return web.json_response({'output_text':'responses text'})
                assert content[1]['image_url'].startswith('data:image/jpeg;')
                return web.Response(content_type='text/event-stream',text='data: {"type":"response.output_text.delta","delta":"response"}\n\ndata: [DONE]\n\n')
            content=body['messages'][1]['content']
            if content=='t':
                return web.json_response({'choices':[{'message':{'content':'chat text'}}]})
            assert content[1]['image_url']['url'].startswith('data:image/jpeg;')
            return web.json_response({'choices':[{'message':{'content':'chat'}}]})
        server=web.Application()
        server.router.add_route('*','/{op:.*}',receive)
        runner=web.AppRunner(server)
        await runner.setup()
        site=web.TCPSite(runner,'127.0.0.1',0)
        await site.start()
        try:
            p=Profile(url=f'http://127.0.0.1:{runner.addresses[0][1]}',timeout=4)
            p.set_key('relay-test')
            assert await models(p)==['same']
            for protocol,expected in [('Chat Completions','chat'),('Responses','response'),('Realtime','websocket')]:
                p.protocol=protocol
                assert await complete(p,'same','s','t',b'image')==expected
            assert paths==['/v1/models','/v1/chat/completions','/v1/responses','/v1/realtime']
            for protocol,expected in [('Chat Completions','chat text'),('Responses','responses text'),('Realtime','websocket text')]:
                p.protocol=protocol
                assert await complete(p,'same','s','t',None)==expected
            p.protocol='auto'
            paths.clear()
            assert await complete(p,'only-responses','s','t',b'image')=='response'
            assert paths==['/v1/chat/completions','/v1/responses']
            paths.clear()
            with pytest.raises(RelayError,match='401'):
                await complete(p,'denied','s','t',b'image')
            assert paths==['/v1/chat/completions']
            pool=RelayPool()
            try:
                paths.clear()
                for _ in range(2):
                    assert await complete(p,'only-responses','s','t',b'image',pool)=='response'
                assert paths==['/v1/chat/completions','/v1/responses','/v1/responses']
                assert transports[-1] is transports[-2]
            finally:
                await pool.close()
            p.url+='/v1/responses'
            assert await complete(p,'same','s','t',b'image')=='response'
        finally:
            await runner.cleanup()
    asyncio.run(run())


def test_windows_proxy_selection(monkeypatch):
    proxy='http://127.0.0.1:9869'
    monkeypatch.setattr('winapp.relay.getproxies',lambda:{'https':proxy})
    monkeypatch.setattr('winapp.relay.proxy_bypass',lambda name:name=='internal.test')
    assert system_proxy('https://example.test/v1/models')==proxy
    assert system_proxy('wss://example.test/v1/realtime')==proxy
    for url in ['https://internal.test', 'https://localhost:1234', 'https://127.0.0.1:3216', 'https://[::1]/v1']:
        assert system_proxy(url) is None


def test_window_guards(monkeypatch):
    scope=Scope(3,[])
    scope.mode=0
    frame=Frame(7,(20,20,2580,1460),b'',(1280,720))
    act=frame.action({'type':'click','x':600,'y':100})
    assert (act.x,act.y)==(1220,220)
    with pytest.raises(ValueError):
        scope.guard(frame,act,False)
    scope.mode=1
    monkeypatch.setattr(gui,'GetForegroundWindow',lambda:7)
    monkeypatch.setattr('winapp.desktop.pid',lambda _:90001)
    monkeypatch.setattr(scope,'valid',lambda _:True)
    monkeypatch.setattr(gui,'GetWindowRect',lambda _:frame.rect)
    monkeypatch.setattr(gui,'WindowFromPoint',lambda _:9)
    monkeypatch.setattr('winapp.desktop.user32.GetAncestor',lambda *_:9)
    with pytest.raises(ValueError,match='遮挡'):
        scope.guard(frame,act,False)
    with pytest.raises(ValueError):
        frame.action({'type':'click','x':1281,'y':100})


@pytest.mark.skipif(os.getenv('SKYDIVE_UI_TEST')!='1',reason='Uses an isolated test window on a Windows desktop')
def test_windows_loop(tmp_path,monkeypatch):
    app=QApplication.instance() or QApplication([])
    app.setStyle('Fusion')
    app.setWindowIcon(logo())
    app.setStyleSheet(STYLE)
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path))
    monkeypatch.setattr(AgentDesktop,'available',False)
    hud=Hud(Config())
    hud.show()
    callback_errors=[]
    def wait(predicate):
        end=time.monotonic()+7
        while not predicate() and time.monotonic()<end:
            app.processEvents()
            time.sleep(.015)
        assert predicate(),(hud.hint.text(),hud.controller.state,callback_errors)
    title='OpenSkydive.LocalTest.'+str(os.getpid())
    code='''from PySide6.QtWidgets import QApplication,QWidget,QPushButton,QVBoxLayout
import sys
app=QApplication([])
w=QWidget();w.setWindowTitle(sys.argv[1]);b=QPushButton('LOCAL TEST ONLY');b.setStyleSheet('background:#219a62;color:white;');lay=QVBoxLayout(w);lay.addWidget(b);b.setMinimumHeight(130);w.setGeometry(185,285,360,180);b.clicked.connect(lambda:w.setWindowTitle('clicked.'+sys.argv[1]));w.show();app.exec()'''
    target=subprocess.Popen([sys.executable,'-c',code,title],creationflags=subprocess.CREATE_NO_WINDOW)
    events=[]
    async def launch():
        async def respond(req):
            if req.method=='GET':
                return web.json_response({'data':[{'id':'local-vision'}]})
            body=await req.json()
            entry=body['messages'][1]['content']
            prompt=entry[0]['text']
            img=Image.open(BytesIO(base64.b64decode(entry[1]['image_url']['url'].split(',')[-1])))
            w,h=img.size
            events.append((prompt,(w,h)))
            if w==180:
                reply={'type':'done','text':'blue circle'}
            elif 'SLOW' in prompt and '改成 MARK' not in prompt:
                await asyncio.sleep(.7)
                reply={'type':'done','text':'too late'}
            elif 'BATCH_TEST' in prompt:
                if "'type': 'type'" in prompt:
                    reply={'type':'done','text':'batch ok'}
                else:
                    reply={'type':'click','x':w//2,'y':h//2,'label':'提交','then':[
                        {'type':'key','keys':'ctrl+a'},{'type':'type','text':'TEST ONLY'},{'type':'key','keys':'enter'}]}
            elif 'MARK' in prompt:
                reply={'type':'annotate','shape':'circle','x':w//2,'y':h//2,'text':'local mark'}
            elif "'type': 'click'" in prompt:
                reply={'type':'done','text':'verified'}
            else:
                reply={'type':'click','x':w//2,'y':h//2,'label':'LOCAL TEST ONLY'}
            return web.json_response({'choices':[{'message':{'content':json.dumps(reply)}}]})
        server=web.Application()
        server.router.add_route('*','/{op:.*}',respond)
        runner=web.AppRunner(server)
        await runner.setup()
        site=web.TCPSite(runner,'127.0.0.1',0)
        await site.start()
        return runner
    runner=asyncio.run_coroutine_threadsafe(launch(),hud.jobs.loop).result(3)
    try:
        wait(lambda:any(t==title for h,t in windows()))
        h=next(h for h,t in windows() if t==title)
        edit=Settings(hud.cfg,hud.jobs)
        edit.show()
        assert edit.sidebar.isHidden() and edit.extra.isHidden()
        assert not edit.url.text() and not edit.key.text()
        edit.url.setText(f'http://127.0.0.1:{runner.addresses[0][1]}')
        edit.fetch()
        wait(lambda:edit.model_list.count()==1)
        edit.set_default()
        edit.probe()
        wait(lambda:'blue circle' in edit.message.text())
        edit.strict.setChecked(True)
        edit.save()
        hud.cfg=Config.load()
        assert hud.cfg.active().name=='127.0.0.1' and hud.cfg.active().protocol=='auto'
        hud.targets=[h]
        hud.identities={h:pid(h)}
        monkeypatch.setattr(hud,"access",lambda:pytest.fail("incorrect target identity"))
        hud.mode=0
        hud.update_labels()
        hud.submit('MARK')
        wait(lambda:hud.overlay.isVisible())
        assert 300<=events[-1][1][0]<500
        hud.submit('SLOW')
        wait(lambda:'SLOW' in events[-1][0])
        hud.terminate()
        QTest.qWait(950)
        assert hud.controller.state=='idle' and 'too late' not in hud.hint.text()
        hud.submit('CLICK')
        wait(lambda:hud.controller.state=='paused')
        assert gui.GetWindowText(h)==title
        hud.terminate()
        hud.mode=1
        # Windows can deny focus to a background test runner. Activate only our
        # own test window via its blank margin, after verifying the hit target.
        if gui.GetForegroundWindow()!=h:
            import win32api,win32con
            gui.SetWindowPos(h,win32con.HWND_TOPMOST,0,0,0,0,win32con.SWP_NOMOVE|win32con.SWP_NOSIZE)
            point=gui.ClientToScreen(h,(4,4))
            win32api.SetCursorPos(point)
            assert gui.WindowFromPoint(point)==h
            win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN,0,0)
            win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP,0,0)
            wait(lambda:gui.GetForegroundWindow()==h)
            gui.SetWindowPos(h,win32con.HWND_NOTOPMOST,0,0,0,0,win32con.SWP_NOMOVE|win32con.SWP_NOSIZE)
        hud.submit('CLICK')
        wait(lambda:hud.controller.state=='confirm')
        assert gui.GetWindowText(h)==title
        hud.controller.approve()
        wait(lambda:hud.hint.text()=='verified')
        assert gui.GetWindowText(h)=='clicked.'+title
        assert hud.go.isHidden()
        hud.mode=3
        hud.targets=[]
        hud.update_labels()
        hud.previous=h
        assert hud.more.isVisible() and hud.input.isHidden()
        hud.hide()
        hud.tray_settings.trigger()
        wait(lambda:hud.settings_dialog is not None and hud.settings_dialog.isVisible())
        first=hud.settings_dialog
        hud.tray_settings.trigger()
        QTest.qWait(80)
        assert hud.settings_dialog is first
        first.reject()
        hud.show()
        # The mock sees only the test window rendered on a synthetic primary display.
        from winapp.desktop import window_image
        x,y,r,b=gui.GetWindowRect(h)
        canvas=Image.new('RGB',(r+x,b+y),'white')
        canvas.paste(window_image(h,r-x,b-y),(x,y))
        async def desktop_frame():
            return canvas.copy()
        monkeypatch.setattr(hud.controller.runtime,'capture',desktop_frame)
        hud.keyboard.click()
        hud.input.setText('SLOW')
        assert hud.go.isVisible()
        hud.go.click()
        wait(lambda:hud.controller.state=='running')
        hud.hide()
        hud.tray_settings.trigger()
        wait(lambda:hud.settings_dialog is not None and hud.settings_dialog.isVisible())
        assert hud.controller.state=='paused' and hud.controller.auto_at is None
        hud.settings_dialog.reject()
        hud.terminate()
        hud.previous=h
        hud.keyboard.click()
        hud.input.setText('CLICK DESKTOP')
        hud.go.click()
        wait(lambda:hud.controller.state=='confirm')
        pending=hud.controller.pending[1]
        import ctypes
        from winapp.desktop import user32
        assert user32.GetAncestor(ctypes.c_void_p(gui.WindowFromPoint((pending.x,pending.y))),2)==h
        pointers=[]
        hud.controller.pointed.connect(pointers.append)
        hud.allow.click()
        wait(lambda:hud.hint.text()=='verified')
        assert pointers[-1].type=='click'
        assert hud.controller.runtime._cursor_pos_win()==(pending.x,pending.y)
        assert gui.GetWindowText(h)=='clicked.'+title
        calls=[]
        monkeypatch.setattr('winapp.engine.launch_app',calls.append)
        hud.spoken('请打开记事本')
        assert hud.controller.state=='confirm' and not calls
        hud.allow.click()
        assert calls==['记事本'] and hud.controller.state=='idle'
        hud.review('打开计算器')
        assert not hud.input.text() and hud.go.isHidden() and calls==['记事本']
        hud.input.clear()
        hud.controller.cfg.strict=False
        hud.cfg.strict=False
        hud.spoken('打开计算器')
        assert calls==['记事本','计算器']
        # Use the real guard and controller with a fake injector: no real typing.
        with monkeypatch.context() as m:
            from openskydive.backends.base import ActionResult
            from winapp.launch import apps
            m.setattr(apps,'entries',{'测试程序':('测试程序','localtest')})
            actions=[]
            def inject(action,*args):
                actions.append(action.type)
                return ActionResult(True,'ok')
            m.setattr(hud.controller.runtime,'_execute_sync',inject)
            events.clear()
            hud.spoken('请帮我用终端打开测试程序')
            assert calls[-1]=='测试程序' and not events and hud.controller.state=='idle'
            hud.previous=h
            hud.spoken('打开测试程序，然后 BATCH_TEST')
            wait(lambda:hud.hint.text()=='batch ok')
            assert calls.count('测试程序')==2 and actions==['click','key','type','key']
            assert len(events)==2
            assert all('open_app' in data[0] for data in events)
            actions.clear()
            hud.controller.clear_context()
            hud.spoken('BATCH_TEST')
            wait(lambda:actions==['click'])
            hud.terminate()
            QTest.qWait(170)
            assert actions==['click']
        calls.pop()
        calls.pop()
        # Keep the microphone session active across a retry, interruption, and a follow-up.
        def fake_stream(device,stopped,emit,engine):
            emit('ready','模拟麦克风')
            stopped.wait(12)
        monkeypatch.setattr('winapp.voice.listen',fake_stream)
        hud.configure()
        dialog=hud.settings_dialog
        dialog.try_voice.click()
        wait(lambda:dialog.preview.ready)
        dialog.preview.event.emit(dialog.preview.token,'text','打开画图')
        assert '打开画图' in dialog.mic_hint.text() and calls[-1]=='计算器'
        dialog.reject()
        assert dialog.preview is None
        hud.mic.click()
        wait(lambda:hud.voice.ready)
        token=hud.voice.token
        def phrase(kind,text):
            hud.voice.event.emit(token,kind,text)
        phrase('review','打开画图')
        assert hud.voice.wanted and hud.input.isHidden() and hud.go.isHidden()
        phrase('text','打开记事本')
        assert calls[-1]=='记事本' and hud.voice.wanted
        events.clear()
        phrase('text','SLOW')
        wait(lambda:len(events)==1)
        phrase('partial','改成')
        assert hud.controller.state=='running'
        phrase('text','改成 MARK')
        wait(lambda:len(events)==2)
        assert '改成 MARK' in events[-1][0]
        wait(lambda:hud.overlay.isVisible())
        QTest.qWait(850)
        assert hud.hint.text()=='local mark' and hud.voice.wanted
        with monkeypatch.context() as m:
            runtime=hud.controller.runtime
            m.setattr(runtime,'physical_mouse_seq',lambda:10)
            m.setattr(runtime,'button_seq',lambda:5)
            hud.previous=h
            hud.submit('SLOW')
            m.setattr(runtime,'physical_mouse_seq',lambda:21)
            hud.controller.tick()
            assert hud.controller.state=='running'
            m.setattr(runtime,'button_seq',lambda:6)
            hud.controller.tick()
            assert hud.controller.state=='paused' and hud.controller.auto_at
            hud.controller.auto_at=time.monotonic()-1
            hud.controller.tick()
            assert hud.controller.state=='running'
            hud.pause()
            assert hud.controller.state=='paused' and not hud.controller.auto_at
        phrase('text','停止')
        assert not hud.voice.wanted and hud.controller.state=='idle'
        phrase('text','打开计算器')
        assert calls[-1]=='记事本'
        hud.mic.click()
        wait(lambda:hud.voice.ready)
        token=hud.voice.token
        phrase('text','MARK')
        wait(lambda:hud.overlay.isVisible())
        assert hud.voice.wanted
        phrase('text','再指一次')
        wait(lambda:'再指一次' in events[-1][0])
        assert 'local mark' in events[-1][0]
        assert 'SLOW' not in events[-1][0]
        hud.terminate()
        hud.show_logs()
        assert hud.log_dialog.isVisible()
        hud.log_dialog.note.setPlainText('本次测试反馈')
        hud.log_dialog.save_note()
        records=list(map(json.loads,hud.controller.log.lines()))
        assert records[-1]['note']=='本次测试反馈' and records[-1]['task']
        assert all(key not in str(records) for key in ['MARK','SLOW','127.0.0.1','模拟麦克风','记事本','LOCAL TEST ONLY'])
        hud.log_dialog.close()

    finally:
        asyncio.run_coroutine_threadsafe(runner.cleanup(),hud.jobs.loop).result(3)
        hud.shutdown()
        if target.poll() is None and "h" in locals() and gui.IsWindow(h) and gui.GetWindowText(h).endswith(title):
            gui.PostMessage(h,0x10,0,0)
        else:
            target.terminate()
        target.wait(timeout=3)


def test_legacy_settings_and_log_retention(tmp_path):
    from winapp.diagnostics import Timeline
    path=tmp_path/'config.json'
    path.write_text(json.dumps({'profiles':[], 'speed':0, 'auto_resume':False}))
    cfg=Config.load(path)
    assert cfg.desktop_auto and cfg.speed>0 and not cfg.auto_resume
    cfg.speed=0
    cfg.desktop_auto=False
    cfg.save(path)
    assert not Config.load(path).desktop_auto and Config.load(path).speed==0
    log=Timeline(tmp_path/'logs')
    log.limit=1
    for i in range(6):
        log.record('我的反馈',note=str(i))
    assert [json.loads(line)['note'] for line in log.lines()]==['3','4','5']
    log.clear()
    assert not list(log.lines())


def test_full_desktop_grant_and_target_checks(monkeypatch):
    scope=Scope(3,[])
    frame=Frame(10,(0,0,800,600),b'',(800,600))
    monkeypatch.setattr(gui,'GetForegroundWindow',lambda:10)
    monkeypatch.setattr(gui,'GetWindowText',lambda h:'系统设置')
    monkeypatch.setattr(gui,'GetClassName',lambda h:'TestWindow')
    monkeypatch.setattr('winapp.desktop.pid',lambda h:os.getpid()+1)
    monkeypatch.setattr(gui,'WindowFromPoint',lambda _:10)
    monkeypatch.setattr('winapp.desktop.user32.GetAncestor',lambda *_:10)
    for act in [Action('type',text='内容'),Action('key',keys='enter'),Action('click',x=10,y=15,label='提交'),
                Action('drag',x=12,y=15,to_x=50,to_y=50)]:
        assert not scope.guard(frame,act,False)
        assert scope.guard(frame,act,True)
    with pytest.raises(ValueError,match='安全策略'):
        scope.guard(frame,Action('type',text='format c:'),False)
    monkeypatch.setattr(gui,'GetForegroundWindow',lambda:12)
    with pytest.raises(ValueError,match='焦点'):
        scope.guard(frame,Action('key',keys='enter'),False)


def test_installed_app_dispatch(monkeypatch):
    from winapp.launch import apps,launch_app,parse_launch
    monkeypatch.setattr(apps,'entries',{'微信':('微信','ExampleApp!Main')})
    sent=[]
    monkeypatch.setattr(os,'startfile',sent.append)
    name,remaining=parse_launch('麻烦帮我把微信打开，然后搜索联系人。')
    assert remaining=='搜索联系人'
    launch_app(apps.resolve(name))
    assert sent==[r'shell:AppsFolder\ExampleApp!Main']
    assert apps.resolve(parse_launch('打开一下计算器吧')[0])=='计算器'
    assert apps.resolve('微信 & something') is None
    with pytest.raises(FileNotFoundError):
        launch_app('unregistered.exe --arg')
    assert parse_launch('不要打开微信')[0] is None


def test_batch_loses_focus(monkeypatch):
    from types import SimpleNamespace
    from winapp.engine import Controller
    events=[]
    controller=SimpleNamespace(runtime=SimpleNamespace(button_seq=lambda:9),buttons=9,
        autonomous=lambda:True,tail=[Action('type',text='test')],
        log=SimpleNamespace(record=events.append),step=lambda:events.append('new frame'),
        perform=lambda:pytest.fail('stale input must not run'))
    monkeypatch.setattr(gui,'GetForegroundWindow',lambda:22)
    Controller.continue_input(controller,Frame(11,(0,0,320,240),b'',(320,240)))
    assert controller.tail==[] and events[-1]=='new frame'


@pytest.mark.skipif(os.getenv('SKYDIVE_MCP_TEST')!='1' or not find_agent_desktop(),
                    reason='Requires the installed agent-desktop and an isolated Windows test window')
def test_mcp_controller_reads_and_clicks_authorized_window(tmp_path,monkeypatch):
    from winapp.engine import Controller, Jobs

    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path))
    app=QApplication.instance() or QApplication([])
    title=f'OpenSkydive MCP Test {os.getpid()}'
    code='''from PySide6.QtWidgets import QApplication,QWidget,QPushButton,QVBoxLayout
import sys
app=QApplication([])
window=QWidget()
window.setWindowTitle(sys.argv[1])
button=QPushButton('MCP test target')
layout=QVBoxLayout(window)
layout.addWidget(button)
button.clicked.connect(lambda:window.setWindowTitle(sys.argv[1]+' clicked'))
window.show()
app.exec()
'''
    fixture_env=dict(os.environ,QT_QPA_PLATFORM='windows')
    target=subprocess.Popen([sys.executable,'-c',code,title],env=fixture_env,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    jobs=Jobs()
    controller=Controller(jobs)
    controller.watch.stop()
    statuses=[]
    controller.status.connect(statuses.append)
    clicks=[]

    async def planner(profile,model,system,prompt,jpeg,pool):
        assert jpeg is None
        if title+' clicked' in prompt:
            return json.dumps({'type':'done','text':'verified by MCP'})
        assert 'MCP test target' in prompt
        controls=json.loads(prompt.split('当前窗口及控件：',1)[1])['controls']
        alias=next(c['id'] for c in controls if c['name']=='MCP test target')
        clicks.append(alias)
        return json.dumps({'type':'control','id':alias,'operation':'click','label':'测试按钮'})

    def wait(predicate):
        end=time.monotonic()+12
        while not predicate() and time.monotonic()<end:
            app.processEvents()
            time.sleep(.015)
        assert predicate(),statuses

    monkeypatch.setattr('winapp.engine.complete',planner)
    monkeypatch.setattr(Scope,'capture',lambda *a,**kw:pytest.fail('MCP task must not take a screenshot'))
    try:
        wait(lambda:any(t==title for _,t in windows()))
        hwnd=next(h for h,t in windows() if t==title)
        # Pin the foreground check to the dedicated fixture for deterministic
        # headless tests. Window identity and actual MCP delivery remain real.
        monkeypatch.setattr(gui,'GetForegroundWindow',lambda:hwnd)
        monkeypatch.setattr(controller.runtime,'mouse_button_down',lambda:False)
        monkeypatch.setattr(controller.runtime,'button_seq',lambda:0)
        monkeypatch.setattr(controller.runtime,'physical_mouse_seq',lambda:0)
        profile=Profile(url='http://127.0.0.1:12345/v1',models=['test'])
        scope=Scope(1,[hwnd])
        controller.start(Config([profile],profile.id,'test',strict=True),scope,'点一下测试按钮')
        wait(lambda:controller.state=='confirm')
        assert gui.GetWindowText(hwnd)==title
        controller.approve()
        wait(lambda:'verified by MCP' in statuses)
        assert gui.GetWindowText(hwnd)==title+' clicked'
        assert len(clicks)==1
        assert any('"event": "MCP 执行控件"' in line for line in controller.log.lines())
    finally:
        controller.close()
        jobs.close()
        target.terminate()
        target.wait(timeout=5)
