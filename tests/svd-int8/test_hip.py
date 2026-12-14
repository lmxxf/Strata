"""Offline Wave32 layout contract and one-click target selection."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/oneclick'))
import hip_target as hip


class Wave32(unittest.TestCase):
    def test_load_madd_store(self):
        # Exact integer FP16 operands, nonzero FP32 accumulator and padded
        # strides make row/column swaps and out-of-tile writes observable.
        rng = np.random.default_rng(391)
        a = rng.integers(-8, 9, (16, 24)).astype(np.float16)
        b = rng.integers(-8, 9, (16, 32)).astype(np.float16)
        c = np.arange(16 * 20, dtype=np.float32).reshape(16, 20)
        ref = c.copy()
        for i in range(16):
            for j in range(16):
                ref[i, j] += sum(float(a[i, k]) * float(b[k, j]) for k in range(16))
        for rdna3 in (True, False):
            width = 16 if rdna3 else 8
            x = np.empty((32, width), np.float16)
            y = np.empty_like(x)
            acc = np.empty((32, 8), np.float32)
            out = c.copy()
            out[:, :16] = np.nan
            for lane in range(32):
                hi, col = divmod(lane, 16)
                first = 0 if rdna3 else hi * 8
                x[lane] = a[col, first:first+width]
                y[lane] = b[first:first+width, col]
                for i in range(8):
                    row = 2*i + hi if rdna3 else 8*hi + i
                    acc[lane, i] = c[row, col]
            if rdna3:
                np.testing.assert_array_equal(x[:16], x[16:])
                np.testing.assert_array_equal(y[:16], y[16:])
            for lane in range(32):
                hi, col = divmod(lane, 16)
                for i in range(8):
                    row = 2*i + hi if rdna3 else 8*hi + i
                    for k in range(16):
                        bank = hi if rdna3 else k // 8
                        acc[lane, i] += x[16*bank+row, k%width] * y[16*bank+col, k%width]
                    out[row, col] = acc[lane, i]
            np.testing.assert_array_equal(out, ref)


class Launcher(unittest.TestCase):
    def test_installer_mapping(self):
        setup = hip.load_setup(ROOT)
        for model, arch in [('RX 7900 XTX', 'gfx1100'), ('RX 7900 XT', 'gfx1100'),
                            ('PRO W7800', 'gfx1100'), ('RX 7800 XT', 'gfx1101'),
                            ('RX 7700 XT', 'gfx1101'), ('RX 7600 XT', 'gfx1102'),
                            ('8060S', 'gfx1151'), ('RX 9060 XT', 'gfx1200'),
                            ('RX 9070 XT', 'gfx1201'), ('AI PRO R9700', 'gfx1201')]:
            self.assertEqual(setup.win_amd_arch(None, 'AMD Radeon '+model), arch)
        cards = [dict(arch='gfx1103', index=0, vram_gb=2, uma=True),
                 dict(arch='gfx1100', index=1, vram_gb=24)]
        with patch.object(setup, 'amd_gpus', return_value=cards):
            self.assertEqual(hip.detect(setup), 'gfx1100')

    def test_probe_respects_build(self):
        for arch in hip.ARCHS:
            block = f'device 1: Radeon\n  arch {arch}, 23.9 GiB, wave32\n'
            self.assertEqual(hip.device_match(block, arch), (1, 'Radeon', 23.9))
            if arch != 'gfx1201':
                self.assertIsNone(hip.device_match(block, 'gfx1201'))
        self.assertIsNone(hip.device_match('device 0: X\n  arch gfx1030, 16.0 GiB', None))

    def test_sdk_arch_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            lab = Path(tmp)
            sdk = lab / 'Strata/.rocm-win'
            sdk.mkdir(parents=True)
            env = {'STRATA_ROCM_KEEP': '1'}
            for extras, keep in [('', False), ('device-gfx1201', False),
                                 ('device-gfx11001', False), ('device-gfx1100,device-gfx1201', True)]:
                (sdk / 'strata-rocm.txt').write_text('10.2 libraries,devel,'+extras)
                hip.configure_sdk(env, lab, lab, 'gfx1100')
                self.assertEqual(env.get('STRATA_ROCM_KEEP') == '1', keep)
