"""Fetch a pinned official checkpoint separately, preserving original files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shutil
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
REPO = 'InternRobotics/InternVLA-N1-DualVLN'
PINNED_REVISION = 'a698a9e898b4001621a319e1bc89f02ec715cc86'
DEST = ROOT / 'checkpoints/InternVLA-N1-DualVLN-verified'


def api(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def digest(path, kind):
    h = hashlib.sha256() if kind == 'lfs' else hashlib.sha1()
    if kind != 'lfs':
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch_ranges(item, revision, expected):
    """Four bounded HTTP ranges per shard, assembled only after SHA256 checks."""
    name = item['path']
    folder = DEST / '.ranges' / name
    folder.mkdir(parents=True, exist_ok=True)
    partial = DEST / (name + '.part')
    prefix_size = partial.stat().st_size if partial.exists() else 0
    block_size = 64 * 1024 * 1024
    count = (item['size'] + block_size - 1) // block_size

    def block(number):
        start = number * block_size
        end = min(start + block_size, item['size']) - 1
        needed = end - start + 1
        path = folder / f'{number:04d}.chunk'
        if path.exists() and path.stat().st_size == needed:
            return
        if end < prefix_size:
            with partial.open('rb') as source:
                source.seek(start)
                path.write_bytes(source.read(needed))
            if path.stat().st_size == needed:
                return
        for attempt in range(6):
            try:
                url = f'https://huggingface.co/{REPO}/resolve/{revision}/{name}?download=true&nonce={time.time_ns()}'
                tmp = path.with_suffix('.pending')
                offset = tmp.stat().st_size if tmp.exists() else 0
                if offset == needed:
                    tmp.replace(path)
                    return
                if offset > needed:
                    tmp.unlink()
                    offset = 0
                request_start = start + offset
                req = urllib.request.Request(url, headers={'Range': f'bytes={request_start}-{end}'})
                with urllib.request.urlopen(req, timeout=90) as response:
                    expected_range = f'bytes {request_start}-{end}/{item["size"]}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected_range:
                        raise RuntimeError('Server did not honor the requested byte range')
                    with tmp.open('ab' if offset else 'wb') as stream:
                        shutil.copyfileobj(response, stream, length=4 * 1024 * 1024)
                if tmp.stat().st_size != needed:
                    raise RuntimeError('Incomplete byte range')
                tmp.replace(path)
                print(f'RANGE {name} {number + 1}/{count}', flush=True)
                return
            except Exception as exc:
                detail = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                print(f'RANGE RETRY {name} {number + 1}: {detail}', flush=True)
                if attempt == 5:
                    raise
                time.sleep(3)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(block, range(count)))
    assembled = DEST / (name + '.assembled')
    h = hashlib.sha256()
    with assembled.open('wb') as out:
        for number in range(count):
            with (folder / f'{number:04d}.chunk').open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(chunk)
                    out.write(chunk)
    if h.hexdigest() != expected:
        assembled.unlink()
        raise RuntimeError(f'Assembled checkpoint hash mismatch: {name}')
    assembled.replace(DEST / name)
    shutil.rmtree(folder)
    partial.unlink(missing_ok=True)
    print(f'VERIFIED {name}', flush=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest_path = DEST / 'download-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        revision = PINNED_REVISION
        files = api(f'https://huggingface.co/api/models/{REPO}/tree/{revision}')
        files = [f for f in files if f['type'] == 'file' and f['path'].endswith(('.json', '.txt', '.safetensors'))]
        manifest = {'repo': REPO, 'revision': revision, 'files': files}
        manifest_path.write_text(json.dumps(manifest, indent=2))
    revision = manifest['revision']

    def fetch(item):
        name = item['path']
        target = DEST / name
        expected = item.get('lfs', {}).get('oid', item['oid'])
        kind = 'lfs' if 'lfs' in item else 'git'
        if target.is_file() and target.stat().st_size == item['size'] and digest(target, kind) == expected:
            print(f'VERIFIED existing {name}', flush=True)
            return
        original = ROOT / 'checkpoints/InternVLA-N1-DualVLN' / name
        if original.is_file() and original.stat().st_size == item['size'] and digest(original, kind) == expected:
            shutil.copy2(original, target)
            target.with_name(target.name + '.part').unlink(missing_ok=True)
            print(f'VERIFIED reused original {name}', flush=True)
            return
        if kind == 'lfs':
            fetch_ranges(item, revision, expected)
            return
        partial = target.with_name(target.name + '.part')
        for attempt in range(4):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                url = f'https://huggingface.co/{REPO}/resolve/{revision}/{name}?download=true&nonce={time.time_ns()}'
                req = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
                with urllib.request.urlopen(req, timeout=90) as response:
                    if offset and response.status != 206:
                        offset = 0
                    written = offset
                    report = written // (128 * 1024 * 1024)
                    with partial.open('ab' if offset else 'wb') as stream:
                        while True:
                            chunk = response.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            stream.write(chunk)
                            written += len(chunk)
                            if written // (128 * 1024 * 1024) > report:
                                report = written // (128 * 1024 * 1024)
                                print(f'DOWNLOAD {name}: {written / 1024**3:.2f}/{item["size"] / 1024**3:.2f} GiB', flush=True)
                if partial.stat().st_size != item['size'] or digest(partial, kind) != expected:
                    partial.unlink()
                    raise RuntimeError(f'Checkpoint hash mismatch: {name}')
                partial.replace(target)
                print(f'VERIFIED {name}', flush=True)
                return
            except Exception as exc:
                print(f'RETRY {name}: {type(exc).__name__}, attempt {attempt + 1}/4', flush=True)
                if attempt == 3:
                    raise
                time.sleep(3)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, manifest['files']))
    (DEST / '.verified.json').write_text(json.dumps({'repo': REPO, 'revision': revision, 'verified': True}, indent=2))
    print('All official checkpoint files verified; originals preserved.', flush=True)


if __name__ == '__main__':
    main()
