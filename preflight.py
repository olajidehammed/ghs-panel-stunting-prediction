"""Check public source integrity and, optionally, private input presence."""
from pathlib import Path
import argparse, hashlib, ast, sys, zipfile
R = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--code-only', action='store_true')
args = parser.parse_args()
for line in (R/'SOURCE_SHA256.txt').read_text().splitlines():
    expected, rel = line.split('  ', 1)
    p = R/rel
    assert p.is_file(), f'Missing source: {rel}'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == expected, f'Source changed: {rel}'
    ast.parse(p.read_text(), filename=rel)
print('PASS: seven public archived Python scripts match source hashes and parse.')
if args.code_only:
    sys.exit(0)
required = ['NGA_2010_GHSP-W1_v03_M_CSV.zip', 'files/GHSP_W2_W3_bundle.zip', 'GHS_Phase11_Results.zip', 'GHS_Phase11_Execution_Package.zip', 'GHS_Phase9_Adjudication.csv', 'phase14/frozen_region_model.csv', 'phase16/make_reference.py']
missing = [p for p in required if not (R/p).is_file()]
if missing:
    print('Missing private inputs: ' + ', '.join(missing))
    sys.exit(1)
reference = R/'phase16/make_reference.py'
assert hashlib.sha256(reference.read_bytes()).hexdigest() == '3ab76b5238c2cac29d383c848c2013af8bf2df5aac746b6a24969f65b63374fa', 'Original private reference script mismatch'
ast.parse(reference.read_text())
expected_members = {'GHS_Phase11_Results.zip': ['GHS_Phase11_WHO_Reference_Manifest.csv', 'GHS_Phase11_Corrected_Zscores.csv', 'GHS_Phase11_Primary_Outcome_Labels.csv'] + [f'WHO_daily_tables/{i}_{s}.xlsx' for i in ('haz','waz') for s in (1,2)], 'GHS_Phase11_Execution_Package.zip': ['GHS_Phase11_Baseline_Source_Extract.csv']}
for rel, members in expected_members.items():
    with zipfile.ZipFile(R/rel) as z:
        assert set(members).issubset(z.namelist()), f'Missing ZIP members in {rel}'
with zipfile.ZipFile(R/'files/GHSP_W2_W3_bundle.zip') as z:
    for w in (2,3):
        assert any(f'W{w}' in n for n in z.namelist()), f'Wave {w} archive absent'
print('PASS: required private input paths and selected archive members present. Input version equivalence is not established by presence checks.')
