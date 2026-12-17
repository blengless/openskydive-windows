"""Fetch the pinned CPU models for Windows packaging."""
import hashlib
from pathlib import Path
import shutil
import tarfile
import zipfile
from urllib.request import urlopen

BUILD = Path(__file__).resolve().parents[1] / 'build'
BASE = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/'
NAME = 'sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'


def fetch(url, name, digest):
    path = BUILD / name
    source = path if path.exists() else path.with_suffix('.part')
    if source != path:
        with urlopen(url,timeout=90) as response,source.open('wb') as dst:
            shutil.copyfileobj(response,dst)
    with source.open('rb') as data:
        if hashlib.file_digest(data,'sha256').hexdigest() != digest:
            raise ValueError(f'Checksum mismatch: {source}')
    if source != path:
        source.replace(path)
    return path


def main():
    target = BUILD / 'sensevoice'
    target.mkdir(exist_ok=True,parents=True)
    vosk = 'vosk-model-small-cn-0.22'
    legacy = fetch('https://alphacephei.com/vosk/models/'+vosk+'.zip','vosk-cn.zip',
                   '3af8b0e7e0f835ae9d414ce5df580237a3cfb08d586c9fbbb0f7ff29ad5b14ba')
    with zipfile.ZipFile(legacy) as model:
        model.extractall(BUILD)
    archive = fetch(BASE+NAME+'.tar.bz2','sensevoice.tar.bz2','7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e')
    fetch(BASE+'silero_vad.onnx','silero_vad.onnx','9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6')
    missing = {'model.int8.onnx','tokens.txt','LICENSE','README.md'}
    with tarfile.open(archive,'r|bz2') as data:
        for entry in data:
            name = Path(entry.name).name
            if name in missing and entry.isfile():
                with data.extractfile(entry) as source,(target/name).open('wb') as dst:
                    shutil.copyfileobj(source,dst)
                missing.remove(name)
    if missing:
        raise ValueError(f'Missing SenseVoice files: {missing}')


if __name__=='__main__':
    main()
