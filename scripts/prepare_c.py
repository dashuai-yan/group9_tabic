"""Install only the five TALENT tasks and the original v1 checkpoint, validating SHA-256."""
import argparse
import hashlib
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from run_c import E2, SHA, WEIGHT

ZIP_HASH = '9de7e892fa887b17cd83e51d1e57809ce73a614f9fa4c758274a2dcc57fb43a1'


def checked(path, expected):
    with open(path,'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected digest for {path}')
    return Path(path)


def copy_checked(path, data):
    if path.exists():
        if path.read_bytes()!=data:
            raise FileExistsError(f'{path} differs from the verified source. Refusing to overwrite.')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip',type=Path,help='existing benchmark_dataset.zip')
    p.add_argument('--weight',type=Path,help='existing original v1 weight')
    args=p.parse_args()
    target=Path('models')/WEIGHT
    model=args.weight or (target if target.exists() else hf_hub_download(
        'jingang/TabICL', WEIGHT, revision='4dcd344ece2c00be9e831fdd35bed57b5ad83e19'))
    copy_checked(target,checked(model,SHA).read_bytes())
    source=args.zip or hf_hub_download('LAMDA-Tabular/TALENT','benchmark_dataset.zip',
        repo_type='dataset',revision='7bd276bcb7f6b4c0998025855528bd76bd88f13d')
    with zipfile.ZipFile(checked(source,ZIP_HASH)) as z:
        for name in E2:
            for part in ['train','val','test']:
                for pref in ['y','N','C']:
                    fname=f'{pref}_{part}.npy'
                    key=f'data/{name}/{fname}'
                    if key in z.namelist() or pref=='y':
                        copy_checked(Path('data/benchmark_dataset')/name/fname,z.read(key))
            copy_checked(Path('data/benchmark_dataset')/name/'info.json',z.read(f'data/{name}/info.json'))
            print(name,'verified')
