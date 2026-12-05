"""Standalone Rust export unit/end-to-end checks against the local deterministic CPU reference."""
from __future__ import annotations

import base64
import pathlib
import tempfile
import re
import subprocess
import sys
import unittest

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import eval as ev
import qaia_infer as qi
import qaia_models as qm
import synth_data as sd
from export_rust import WORDS, render

WEIGHTS = ROOT / "weights/params.json"
# Statement Sample 1, including the trailing generator matrix.
SAMPLE = b"""14 7 1 6.0
0 1 1 1 1 1 1 1 0 0 0 0 0 0
1 0 1 1 1 1 1 0 1 0 0 0 0 0
1 1 0 1 1 1 1 0 0 1 0 0 0 0
1 1 1 0 1 1 1 0 0 0 1 0 0 0
1 1 1 1 0 1 1 0 0 0 0 1 0 0
1 1 1 1 1 0 1 0 0 0 0 0 1 0
1 1 1 1 1 1 0 0 0 0 0 0 0 1
-1.0 -1.0 -1.0 -1.0 -1.0 -1.0 -1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0
1 0 0 0 0 0 0 0 1 1 1 1 1 1
0 1 0 0 0 0 0 1 0 1 1 1 1 1
0 0 1 0 0 0 0 1 1 0 1 1 1 1
0 0 0 1 0 0 0 1 1 1 0 1 1 1
0 0 0 0 1 0 0 1 1 1 1 0 1 1
0 0 0 0 0 1 0 1 1 1 1 1 0 1
0 0 0 0 0 0 1 1 1 1 1 1 1 0
"""
SAMPLE_ANS = b"1 1 1 1 1 1 1 0 0 0 0 0 0 0"


def rust_output(exe: pathlib.Path, data: bytes) -> bytes:
    proc = subprocess.run([exe], input=data, capture_output=True, check=True, timeout=120)
    if proc.stderr:
        raise AssertionError(proc.stderr.decode(errors="replace"))
    return proc.stdout


class HalfConversionTests(unittest.TestCase):
    def test_rust_all_binary16_bit_patterns(self):
        source = (ROOT / 'src/qaia_decoder.rs').read_text(encoding='utf-8')
        function = source.split('fn half_to_f32(', 1)[1].split('\n}\n', 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp)
            expected = np.arange(65536, dtype='<u2').view('<f2').astype('<f4')
            (path / 'expected.bin').write_bytes(expected.tobytes())
            (path / 'half.rs').write_text('fn half_to_f32(' + function + '\n}\n' + r"""
fn main() {
    let expected = include_bytes!("expected.bin");
    for word in 0..=u16::MAX {
        let i = usize::from(word) * 4;
        assert_eq!(half_to_f32(word).to_bits(),
                   u32::from_le_bytes(expected[i..i + 4].try_into().unwrap()), "0x{word:04x}");
    }
}
""", encoding='utf-8')
            subprocess.run(['rustc', '--edition=2024', '-O', '-Dwarnings', 'half.rs', '-o', 'half.exe'], cwd=path, check=True)
            subprocess.run([path / 'half.exe'], check=True)


class RustExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.temp = pathlib.Path(tmp.name)
        cls.exe = cls.temp / "main.exe"
        cls.weights = WEIGHTS
        cls.source_path = ROOT / "submission/main.rs"
        if qi.loads_params(WEIGHTS.read_text(encoding="utf-8"))["schema_version"] != qi.SCHEMA[0]:
            cls.weights = ROOT / "weights/params_v11_candidate.json"
            cls.source_path = ROOT / "submission/main_v11_candidate.rs"
            if not cls.weights.exists() or not cls.source_path.exists():
                raise unittest.SkipTest("v11 weights and standalone source have not been exported")
        subprocess.run(
            ["rustc", "--edition=2024", "-O", "-Dwarnings", cls.source_path, "-o", cls.exe],
            cwd=ROOT, check=True,
        )

    def test_embedded_schedule_bits_and_source_size(self) -> None:
        source = self.source_path.read_bytes()
        self.assertEqual(source, render(self.weights).encode("utf-8"))
        self.assertLess(len(source), 524_288)
        doc = qi.loads_params(self.weights.read_text(encoding="utf-8"))
        configs = doc['configs']
        generated = re.findall(rb'Config \{ n: (\d+), k: (\d+), band: "([a-z0-9]+)", high: (true|false), encoded: "([^"]+)"', source)
        self.assertEqual(len(generated), 64)
        for (n, k, band, high, rust), config in zip(generated, configs, strict=True):
            self.assertEqual((int(n), int(k), band.decode(), high == b'true'),
                             (config['N'], config['K'], config['band'], config['snr_band'] == 'high'))
            bits = np.frombuffer(base64.b64decode(rust.replace(bytes((92, 10)), b''), validate=True), dtype='<u2')
            params = qi.normalize_config(config)
            fields = qi.PARAM_FIELDS + qi.SCALAR_FIELDS
            expected = np.concatenate([np.ravel(params[name]) for name in fields]).astype('<f2').view('<u2')
            self.assertEqual(bits.size, WORDS)
            np.testing.assert_array_equal(bits, expected)

    def test_statement_sample(self) -> None:
        for raw in (SAMPLE, SAMPLE.replace(b"\n", b"\r\n")):
            self.assertEqual(rust_output(self.exe, raw), SAMPLE_ANS + b"\n")
        n, k, b, snr, H, llr, _ = ev.parse_input_text(SAMPLE.decode())
        graph = qm.SparseParityGraph.from_H(H, torch.device("cpu"))
        weights = qi.load_config(self.weights, n, k, np.count_nonzero(H) / len(H), snr)
        python = qi.decode(torch.as_tensor(llr, dtype=torch.float32), graph, weights, snr=snr)
        np.testing.assert_array_equal(python.numpy(), ev.parse_bits_text(SAMPLE_ANS.decode(), b, n))
        print("Sample 1: " + rust_output(self.exe, SAMPLE).decode().strip(), flush=True)

    def test_missing_or_nonfinite_snr_uses_neutral_schedule(self) -> None:
        n, k, b = 648, 324, 24
        data = sd.sample_batch(n, 0.5, b, 6.2, np.random.default_rng(54114), d_info=8)
        H = data["H"]
        llr = np.round(data["llr"], 6)
        rows = [*(" ".join(map(str, row)) for row in H),
                *(" ".join(f"{v:.6f}" for v in row) for row in llr)]
        graph = qm.SparseParityGraph.from_H(H, torch.device("cpu"))
        for snr in (None, float("nan"), float("inf"), 6.2, 6.75, 7.1):
            p = qi.load_config(self.weights, n, k, np.count_nonzero(H) / len(H), snr)
            header = f"{n} {k} {b}" if snr is None else f"{n} {k} {b} {snr}"
            raw = "\n".join([header, *rows]).encode()
            pred = ev.parse_bits_text(rust_output(self.exe, raw).decode(), b, n)
            expected = qi.decode(torch.from_numpy(llr.astype(np.float32)), graph, p, S=6, snr=snr)
            np.testing.assert_array_equal(pred, expected.numpy())


class EnsembleExportTests(unittest.TestCase):
    def test_heterogeneous_and_rescue_with_simd_tail(self):
        from task6 import encode_h_llr

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        n, k, batch = 648, 324, 17
        rng = np.random.default_rng(13865)
        raw = qi.loads_params((ROOT / 'weights/params_v9.json').read_text(encoding='utf-8'))
        raw['schema_version'] = qi.SCHEMA[0]
        for c in raw['configs']:
            c['params'] = qi.normalize_config(c)
        fixtures = []
        for snr in (6.2, 7.1):
            data = sd.sample_batch(n, .5, batch, snr, rng, d_info=6)
            h, llr = data['H'], data['llr'].astype(np.float32)
            route = qi.choose_config(n, k, np.count_nonzero(h) / len(h), snr)
            match = next(c for c in raw['configs'] if (c['N'], c['K'], c['band'], c['snr_band']) == route)
            match['params'].update(n_info_blocks=int(route[2][2:])-1, ensemble_mode=1 if snr < 6.75 else 2,
                                   cons_alpha=.25, use_ladder=1., qam_sel=1., sigma_r=.12,
                                   kappa_opp=.55*match['params']['kappa_gate'],
                                   qam_lsb=[.04]*50, qam_msb=[.01]*50)
            fixtures.append((snr, h, llr))
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp)
            weights, source, exe = (path / f for f in ('params.json', 'main.rs', 'main.exe'))
            weights.write_text(qi.dumps_compact(raw), encoding='utf-8')
            source.write_bytes(render(weights).encode('utf-8'))
            subprocess.run(['rustc', '--edition=2024', '-O', '-Dwarnings', source, '-o', exe], check=True)
            for index, (snr, h, llr) in enumerate(fixtures):
                graph = qm.SparseParityGraph.from_H(h, torch.device('cpu'))
                for header in (snr, None) if index == 0 else (snr,):
                    p = qi.load_config(weights, n, k, np.count_nonzero(h)/len(h), header)
                    string = encode_h_llr(n, k, 'NaN' if header is None else header, h, llr)
                    rust = ev.parse_bits_text(rust_output(exe, string).decode(), batch, n)
                    reference = qi.decode(torch.from_numpy(llr), graph, p, snr=header)
                    np.testing.assert_array_equal(rust, reference.numpy())


if __name__ == "__main__":
    unittest.main()
