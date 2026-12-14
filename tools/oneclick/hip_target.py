"""HIP targets with a native SVD Wave32 path. Keep in sync with hip_unsloth_wmma.hpp."""
import importlib.util
from pathlib import Path
import re
import sys

ARCHS = ('gfx1100', 'gfx1101', 'gfx1102', 'gfx1103', 'gfx1150', 'gfx1151', 'gfx1200', 'gfx1201')


def load_setup(root):
    sys.path.insert(0, str(root / 'terminal'))
    spec = importlib.util.spec_from_file_location('strata_setup_1m', root / 'terminal/setup.py')
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    return setup


def detect(setup):
    # Share the installer's PCI ID/name mapping on Windows and KFD probe on Linux.
    cards = [g for g in setup.amd_gpus() if g['arch'] in ARCHS]
    if not cards:
        raise SystemExit('No supported RDNA 3/3.5/4 GPU detected. Try --backend hip --hip-arch gfx1100 for RX 7900.')
    # Windows WMI alone may report at most 4 GiB. Check capacity again with strata-device.
    eligible = [g for g in cards if g['vram_gb'] >= 15]
    return min(eligible or cards, key=setup.amd_rank)['arch']


def configure_sdk(env, root, lab, arch):
    env.pop('STRATA_ROCM_KEEP', None)
    default = lab / 'Strata/.rocm-win'
    sdk = Path(env.get('ROCM_VENV') or (default if default.is_dir() else root / '.rocm-win'))
    env['ROCM_VENV'] = str(sdk)
    stamp = sdk / 'strata-rocm.txt'
    if stamp.is_file():
        fields = stamp.read_text(encoding='utf-8').split()
        if len(fields) == 2 and 'device-' + arch in fields[1].split(','):
            env['STRATA_ROCM_KEEP'] = '1'


def device_match(block, arch):
    match = re.search(r'^device (\d+):([^\n]+)\n\s*arch (gfx\d+)(?::[^,]*)?, ([0-9.]+) GiB', block)
    if match and match[3] in ARCHS and (not arch or arch == match[3]):
        return int(match[1]), match[2].strip(), float(match[4])
    return None
