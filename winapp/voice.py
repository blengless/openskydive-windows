"""Offline Chinese dictation. Audio stays in memory on this computer."""
import json
import queue
import re
import sys
import threading
from array import array
from collections import deque
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QObject, Signal

MODEL_DIR = 'vosk-model-small-cn-0.22'


ROOT = Path(sys._MEIPASS) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[1] / 'build'


class SenseVoice:
    """Stateful microphone resampling and speech boundaries, then offline recognition."""
    def __init__(self, rate):
        import sherpa_onnx as so
        self.rate = rate
        self.state = None
        self.recent = deque()
        self.cursor = 6400
        self.asr = so.OfflineRecognizer.from_sense_voice(
            model=str(ROOT / 'sensevoice' / 'model.int8.onnx'),
            tokens=str(ROOT / 'sensevoice' / 'tokens.txt'),
            language='zh', use_itn=True, num_threads=3)
        config = so.VadModelConfig()
        config.silero_vad.model = str(ROOT / 'silero_vad.onnx')
        config.silero_vad.min_silence_duration = .55
        config.silero_vad.min_speech_duration = .18
        config.silero_vad.max_speech_duration = 25
        self.vad = so.VoiceActivityDetector(config, buffer_size_in_seconds=35)
        # Prime the detector so an utterance starting in the first callback has pre-roll.
        self.vad.accept_waveform([0.] * 6400)
        self.speaking = False
        self.truncated = False

    def feed(self, block):
        import audioop
        import numpy as np
        if self.rate != 16000:
            block, self.state = audioop.ratecv(block, 2, 1, self.rate, 16000, self.state)
        samples = np.frombuffer(block, dtype='<i2').astype(np.float32) / 32768.
        self.recent.append((self.cursor, samples))
        self.cursor += len(samples)
        while self.recent and self.cursor - self.recent[0][0] > 30 * 16000:
            self.recent.popleft()
        self.vad.accept_waveform(samples)
        if self.vad.empty():
            if not self.speaking and self.vad.is_speech_detected():
                self.speaking = True
                return 'speech', ''
            return 'partial', ''
        # Preserve quiet initial consonants that precede the VAD threshold.
        segment = self.vad.front
        start = max(0, segment.start - 4800)
        end = segment.start + len(segment.samples)
        samples = np.concatenate([part[max(0,start-offset):end-offset]
                                  for offset,part in self.recent
                                  if offset < end and offset+len(part)>start])
        self.vad.pop()
        self.speaking = False
        stream = self.asr.create_stream()
        stream.accept_waveform(16000, samples)
        self.asr.decode_stream(stream)
        text = re.sub(r'<\|[^|]+\|>', '', stream.result.text).strip(' ，。！？,.!?')
        too_long = len(samples) >= 24 * 16000
        review = self.truncated or too_long or len(text) < 2 or bool(re.fullmatch('[啊嗯哦哎呃哈呀唉]+', text))
        self.truncated = too_long
        return ('review' if review else 'text'), text


def recognizer(rate, engine='sensevoice'):
    if engine == 'sensevoice':
        return SenseVoice(rate)
    import vosk
    vosk.SetLogLevel(-1)
    model = vosk.Model(str(ROOT / MODEL_DIR))
    decoder = vosk.KaldiRecognizer(model, rate)
    decoder.SetWords(True)
    return decoder


def decode(decoder, block):
    if isinstance(decoder, SenseVoice):
        return decoder.feed(block)
    if not decoder.AcceptWaveform(block):
        text = json.loads(decoder.PartialResult()).get('partial', '')
        return 'partial', text.replace(' ', '')
    result = json.loads(decoder.Result())
    words = result.get('result') or []
    score = sum(w['conf'] for w in words) / max(len(words), 1)
    text = re.sub(r'(?<=[\u3400-\u9fff]) +| +(?=[\u3400-\u9fff])', '', result.get('text','')).strip()
    return ('text' if score >= .72 else 'review'), text


def check_recording(path, expected, engine='sensevoice'):
    """Run packaged recognition without opening a microphone or dispatching tasks."""
    import wave
    import sounddevice as sd
    sd.query_devices()
    with wave.open(path, 'rb') as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            return False
        rate = source.getframerate()
        decoder = recognizer(rate, engine)
        size = rate // 10
        for i in range(source.getnframes() // size + 24):
            block = source.readframes(size) or bytes(2 * size)
            kind, text = decode(decoder, block)
            if kind == 'text' and text == expected:
                return True
    return False


def listen(device, stopped, emit, engine='sensevoice'):
    import sounddevice as sd
    try:
        if device:
            device = next(d['index'] for d in sd.query_devices() if d['name']==device and d['max_input_channels'] and sd.query_hostapis(d['hostapi'])['name']=='Windows WASAPI')
        info = sd.query_devices(device, 'input')
        rate = int(info['default_samplerate'])
        name = info['name']
    except Exception:
        emit('error', '找不到输入设备，请在「设置 → 操作与接管」选择麦克风。')
        return
    try:
        decoder = recognizer(rate, engine)
    except Exception:
        emit('error', '本地语音模型加载失败，请在「设置 → 操作与接管」切换识别引擎，或检查 _internal 文件夹。')
        return
    if stopped.is_set():
        return
    blocks = queue.Queue(maxsize=32)
    overflow = threading.Event()
    def on_audio(data, frames, time, status):
        if blocks.full() or status.input_overflow:
            overflow.set()
        else:
            blocks.put_nowait(bytes(data))
    try:
        with sd.RawInputStream(samplerate=rate, device=device, channels=1, dtype='int16',
                               blocksize=rate//10, callback=on_audio):
            emit('ready', name)
            silence = monotonic()
            speaking = False
            previous = ''
            while not stopped.is_set():
                try:
                    block = blocks.get(timeout=1.2)
                except queue.Empty:
                    emit('error', '麦克风没有返回音频，请检查设备连接后重试。')
                    return
                peak = max(map(abs, array('h', block)), default=0)
                emit('volume', min(1., peak / 7500))
                loud = peak > 420
                if loud:
                    if not speaking:
                        emit('status', '收到声音，正在识别…')
                    silence = monotonic()
                    speaking = True
                elif monotonic()-silence > 6:
                    emit('status', '未检测到声音 · 请检查静音开关或在设置中更换麦克风')
                    silence = monotonic()
                    speaking = False
                start = monotonic()
                kind, text = decode(decoder, block)
                if overflow.is_set():
                    emit('error', '录音丢帧，已放弃不完整的指令。请重新开启麦克风。')
                    return
                if kind == 'speech':
                    emit('speech', '')
                elif kind == 'partial':
                    if text and text != previous:
                        emit('partial', text)
                    previous = text
                else:
                    emit('decoded', (kind, round(1000*(monotonic()-start)), len(text)))
                    if text:
                        emit(kind, text)
                    elif speaking:
                        emit('status', '听到了声音，但没听清，请再说一次。')
                    previous = ''
                    speaking = False
                    silence = monotonic()
    except Exception:
        emit('error','无法读取麦克风，请在 Windows 允许桌面应用访问麦克风，或在设置中更换输入设备。')


class Voice(QObject):
    heard = Signal(str)
    review = Signal(str)
    notify = Signal(str)
    active = Signal(bool)
    volume = Signal(float)
    partial = Signal(str)
    event = Signal(object, str, object)

    def __init__(self, log=None):
        super().__init__()
        self.record = log.record if log else lambda *args, **kwargs: None
        self.wanted = self.ready = False
        self.token = None
        self.event.connect(self.receive)

    def toggle(self, device=None, engine='sensevoice'):
        if self.wanted:
            self.stop()
            return
        self.wanted = True
        self.engine = engine
        self.notify.emit('正在加载 ' + ('SenseVoice' if engine=='sensevoice' else 'Vosk') + '…')
        token = self.token = threading.Event()
        def run():
            def emit(kind, text):
                if not token.is_set():
                    self.event.emit(token, kind, text)
            try:
                listen(device, token, emit, engine)
            except Exception:
                emit('error', '语音组件未能启动，请检查音频设备及完整安装目录。')
        threading.Thread(target=run, name='ChineseDictation', daemon=True).start()

    def receive(self, token, kind, text):
        if token is not self.token or not self.wanted:
            return
        if kind == 'decoded':
            result, duration, length = text
            self.record('听写完成', engine=self.engine, result=result, ms=duration, length=length)
            return
        if kind == 'speech':
            self.notify.emit('正在听…')
            return
        if kind == 'ready':
            self.record('麦克风就绪', engine=self.engine)
            self.ready = True
            self.active.emit(True)
            self.notify.emit('正在聆听 · '+text)
        elif kind == 'volume':
            self.volume.emit(text)
        elif kind == 'partial':
            self.partial.emit(text)
        elif kind == 'text':
            self.heard.emit(text)
        elif kind == 'review':
            if text in ('暂停','等一下','停止','停下','取消'):
                self.heard.emit(text)
            else:
                self.review.emit(text)
        else:
            if kind == 'error':
                self.record('语音错误', engine=self.engine, reason=text.split('，')[0])
                self.stop()
            self.notify.emit(text)

    def stop(self):
        if self.token:
            self.token.set()
            self.token = None
        self.wanted = self.ready = False
        self.active.emit(False)
