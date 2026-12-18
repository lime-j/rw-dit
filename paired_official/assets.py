"""Download and verify frozen SD-VAE-ft-MSE and DINOv2-B teacher assets for SiT+REPA."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(path.suffix + '.partial')
        with urllib.request.urlopen(url, timeout=60) as src, temp.open('wb') as dst:
            shutil.copyfileobj(src, dst, 8 << 20)
        temp.replace(path)
    return path


def prepare(root: Path):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import HfApi, hf_hub_download

    repo = 'stabilityai/sd-vae-ft-mse'
    revision = HfApi().model_info(repo).sha
    for name in ('config.json', 'diffusion_pytorch_model.safetensors'):
        source = hf_hub_download(repo, name, revision=revision, cache_dir=root / 'hf-cache')
        target = root / 'vae' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)

    teacher = root / 'dinov2'
    if not teacher.exists():
        subprocess.run(
            [
                'git',
                'clone',
                '--depth',
                '1',
                'https://github.com/facebookresearch/dinov2.git',
                str(teacher),
            ],
            check=True,
        )
    commit = subprocess.check_output(
        ['git', '-C', str(teacher), 'rev-parse', 'HEAD'], text=True
    ).strip()
    weight = download(
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth',
        root / 'dinov2_vitb14_pretrain.pth',
    )

    records = {}
    paths = [
        root / 'vae/config.json',
        root / 'vae/diffusion_pytorch_model.safetensors',
        weight,
    ]
    paths.extend(
        p
        for p in teacher.rglob('*')
        if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts
    )
    for p in sorted(paths):
        records[str(p.relative_to(root))] = dict(
            size=p.stat().st_size, sha256=_sha256_file(p)
        )

    lock = dict(
        vae_repo=repo,
        vae_revision=revision,
        dinov2_commit=commit,
        files=records,
    )
    (root / 'assets.json').write_text(json.dumps(lock, indent=2) + '\n')
    print(
        json.dumps(
            dict(
                assets=str(root),
                vae_revision=revision,
                dinov2_commit=commit,
                files=len(records),
            )
        ),
        flush=True,
    )


def verify(root: Path):
    root = Path(root)
    lock = json.loads((root / 'assets.json').read_text())
    for name, rec in lock['files'].items():
        p = root / name
        if p.stat().st_size != rec['size'] or _sha256_file(p) != rec['sha256']:
            raise RuntimeError(f'Asset checksum mismatch: {name}')
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'verify'])
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.root)
    else:
        print(json.dumps(verify(args.root)))


if __name__ == '__main__':
    main()
