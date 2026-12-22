#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 - <<'PY'
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path.cwd()
out = root / 'foresightpool_moe_colab_bundle.zip'
include = [Path('README.md'), Path('requirements.txt'), Path('requirements-colab.txt'),
           Path('make_colab_bundle.sh'), *sorted(Path('configs').glob('*.yaml')),
           *sorted(Path('notebooks').glob('*.ipynb')),
           *sorted(Path('src').glob('*.py')),
           *sorted(Path('tests').glob('*.py')),
           *sorted(Path('verify').glob('*.py'))]
with ZipFile(out, 'w', compression=ZIP_DEFLATED, compresslevel=9) as z:
    for path in include:
        z.write(path, path.as_posix())
print(f'{out.name}: {out.stat().st_size} bytes')
PY
sha256sum foresightpool_moe_colab_bundle.zip
