"""Restore missing HF snapshot links from existing, hash-verified local blobs."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'checkpoints/huggingface/hub/models--IDEA-Research--grounding-dino-tiny'
REVISION = 'a2bb814dd30d776dcf7e30523b00659f4f141c71'
FILES = {
    'added_tokens.json': 'f84095a3e2962f44bdd2f865e4333c35ae95d73f',
    'config.json': '521abd71ae4ca275a31ea98bc68bd3e41450188c',
    'model.safetensors': '1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3',
    'preprocessor_config.json': '5cb45d963917ed130ce46a93204b349cbec21131',
    'special_tokens_map.json': 'a8b3208c2884c4efb86e49300fdd3dc877220cdf',
    'tokenizer.json': '688882a79f44442ddc1f60d70334a7ff5df0fb47',
    'tokenizer_config.json': 'ed97a84add5f9b2091e756765ad3ba087a345e17',
    'vocab.txt': 'fb140275c155a9c7c5a3b3e0e77a9e839594a938',
}


def main():
    # Validate every blob before changing the snapshot.
    for name, digest in FILES.items():
        blob = CACHE / 'blobs' / digest
        hasher = hashlib.sha256() if len(digest) == 64 else hashlib.sha1()
        if len(digest) == 40:
            hasher.update(f'blob {blob.stat().st_size}\0'.encode())
        with blob.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                hasher.update(chunk)
        if hasher.hexdigest() != digest:
            raise RuntimeError(f'Hash mismatch: {name}')
    snapshot = CACHE / 'snapshots' / REVISION
    snapshot.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = snapshot / name
        if target.exists():
            if target.resolve() != (CACHE / 'blobs' / digest).resolve():
                raise RuntimeError(f'Refusing to replace existing file: {target}')
        else:
            if target.is_symlink():
                raise RuntimeError(f'Refusing to replace broken link: {target}')
            target.symlink_to(Path('../../blobs') / digest)
        print(f'OK {name}')


if __name__ == '__main__':
    main()
