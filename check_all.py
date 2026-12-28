"""Verify the frozen Jelly files on the official MNIST test split using independent C.

The default path requires only Python 3 and a C11 compiler. With --jelly PATH,
also evaluate all the programs in the Jelly interpreter and compare to NumPy.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
URL = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
FILES = (
    ('t10k-images-idx3-ubyte.gz', '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6'),
    ('t10k-labels-idx1-ubyte.gz', 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'),
)
LOCK = '5a15665329c07f3a764d81cfdbc19b8d6645fbcc5a4248966ee47a7f80c812fb'
STUDIES = [('six', [80,81,82,83]), ('.', [84,85,86]), ('reuse', [101,103])]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_data(data, fetch, scratch):
    files = []
    for name, sha in FILES:
        path = data / name
        if not path.exists() and fetch:
            with urllib.request.urlopen(URL + name, timeout=60) as response:
                body = response.read()
            require(digest(body) == sha, 'Download checksum mismatch for ' + name)
            data.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        if not path.exists():
            raise FileNotFoundError(f'{path} is missing. Use --download or --data PATH.')
        raw = path.read_bytes()
        require(digest(raw) == sha, 'Archive checksum mismatch for ' + name)
        target = scratch / path.stem
        target.write_bytes(gzip.decompress(raw))
        files.append(target)
    labels = files[1].read_bytes()
    require(len(labels) == 10008 and struct.unpack('>II', labels[:8]) == (2049, 10000), 'Bad labels')
    return files, labels[8:]


def check_study(study, sizes, locked, args, tmp, files, labels):
    folder = ROOT / study
    meta = json.loads((folder / 'frozen.json').read_text())
    report = json.loads((folder / 'results.json').read_text())
    require(report['data_sha256'] == dict(FILES) and report['images'] == len(labels), 'Data mismatch')
    require(report['jelly_commit'] == meta['jelly_commit'], 'Interpreter version mismatch')
    require(set(report['entries']) == set(meta['entries']) == set(map(str,sizes)), 'Missing entry')
    binary = tmp / ('check-' + folder.name)
    subprocess.run([os.environ.get('CC','cc'), '-std=c11', '-O3', 'check.c', '-o', binary, '-lm'],
                   cwd=folder, check=True)
    correct = {}
    for n in sizes:
        code = f'digit{n}.jelly'
        answers = f'predictions{n}.bin'
        program = (folder / code).read_bytes()
        row = report['entries'][str(n)]
        identity = meta['entries'][str(n)]
        require(n == len(program) == row['bytes'] == identity['bytes'], f'Bad size for {n}')
        require(digest(program) == row['program_sha256'] == identity['sha256'], f'Bad hash for {n}')
        if study != '.':
            require(locked[n] == dict(identity, study=study, code_page_hex=program.hex()), f'Program {n} changed')
        pred = (folder / answers).read_bytes()
        require(len(pred) == len(labels) and max(pred) < 10, 'Invalid predictions')
        require(digest(pred) == row['predictions_sha256'], f'Saved predictions changed for {n}')
        subprocess.run([binary, code, *files, answers], cwd=folder, check=True)
        matrix = [[0] * 10 for _ in range(10)]
        for truth, guess in zip(labels, pred):
            matrix[truth][guess] += 1
        flags = [x == y for x,y in zip(labels, pred)]
        require(matrix == row['confusion'] and sum(flags) == row['correct'], f'Report mismatch for {n}')
        require(row['accuracy'] == sum(flags) / len(labels), f'Wrong accuracy for {n}')
        correct[n] = flags
    if args.jelly:
        subprocess.run([sys.executable, 'verify.py', '--data', args.data.resolve(),
                        '--jelly', args.jelly.resolve(), '--workers', str(args.workers)],
                       cwd=folder, check=True)
    return correct


def check_compact(args, tmp, files, labels):
    folder = ROOT / 'compact_loop'
    lock = (folder / 'locked.json').read_bytes()
    require(digest(lock) == '9114e27758dbf3f1356107d2e152e8f8aabacd97a8a0bf1167017449bf5fad89',
            'Compact pre-test comparison changed')
    meta = json.loads(lock)['entries']
    report = json.loads((folder / 'results.json').read_text())['test']
    require(report['count'] == len(labels), 'Incorrect test count')
    binary = tmp / 'check-compact'
    subprocess.run([os.environ.get('CC','cc'), '-std=c11', '-O3', 'check.c', '-o', binary, '-lm'],
                   cwd=folder, check=True)
    pixels = files[0].read_bytes()
    require(struct.unpack('>4I',pixels[:16]) == (2051,len(labels),28,28), 'Bad images')
    flags = []
    guesses = []
    for n in (79,86):
        code = folder / f'digit{n}.jelly'
        program = code.read_bytes()
        row = report['entries'][str(n)]
        expected = meta[str(n)]
        require(len(program) == n and digest(program) == expected['sha256']
                and program.hex() == expected['hex'], f'Bad compact program {n}')
        pred = subprocess.run([binary,code],input=pixels[16:],stdout=subprocess.PIPE,check=True).stdout
        require(len(pred) == len(labels) and max(pred)<10 and digest(pred)==row['predictions_sha256']
                and pred==(folder/f'predictions{n}.bin').read_bytes(), 'Different compact predictions')
        ok = [a==b for a,b in zip(labels,pred)]
        require(sum(ok)==row['correct'], 'Wrong compact score')
        print(f'compact_loop/{code.name}  {sum(ok)} / {len(labels)}, all predictions matched')
        flags.append(ok)
        guesses.append(pred)
    counts = dict(corrected=sum(b and not a for a,b in zip(*flags)),
                  new_mistakes=sum(a and not b for a,b in zip(*flags)),
                  changed=sum(a!=b for a,b in zip(*guesses)))
    require(counts==report['separate_control_to_two_pass'], 'Compact comparison mismatch')
    if args.jelly:
        subprocess.run([sys.executable, 'verify.py', '--data', args.data.resolve(),
                        '--jelly', args.jelly.resolve(), '--workers', str(args.workers)],
                       cwd=folder, check=True)
    return len(flags)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT / 'data', help='directory of MNIST .gz files')
    p.add_argument('--download', action='store_true', help='fetch the two test archives if missing')
    p.add_argument('--jelly', type=Path, help='also run Jelly and NumPy, using this interpreter checkout')
    p.add_argument('--workers', type=int, default=4, help='interpreter processes')
    args = p.parse_args()
    require(args.workers > 0, 'Use a positive number of workers')
    lock = (ROOT / 'comparison.json').read_bytes()
    require(digest(lock) == LOCK, 'Pre-test comparison has changed')
    frozen = {row['bytes']: row for row in json.loads(lock)['programs']}
    require(set(frozen) == {80,81,82,83,101,103}, 'Missing locked program')
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory).resolve()
        files, labels = read_data(args.data, args.download, tmp)
        results = {}
        for study, sizes in STUDIES:
            results.update(check_study(study, sizes, frozen, args, tmp, files, labels))
        compact = check_compact(args,tmp,files,labels)
    for a,b in [(80,85), (101,103)]:
        fixed = sum(y and not x for x,y in zip(results[a], results[b]))
        lost = sum(x and not y for x,y in zip(results[a], results[b]))
        print(f'{a} to {b} bytes, {fixed} corrected, {lost} newly missed, {fixed-lost:+} net')
    print(f'{(len(results)+compact)*len(labels):,} predictions checked.')


if __name__ == '__main__':
    main()
