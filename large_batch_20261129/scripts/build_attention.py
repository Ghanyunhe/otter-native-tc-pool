"""Compile B64 row-grid attention by expanding only the frozen PTX parameter block."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
FROZEN = PROJECT.parent / 'native_batch_continuous_20261128'
ROW_BYTES = 464
MAX_BATCH = 64
PARAMETER_BYTES = ROW_BYTES * MAX_BATCH
FLAGS = ['-arch=sm_80', '-O3', '--fmad=true', '-v']
ENTRIES = {'forward': 'forward_fixed_rows', 'combine': 'combine_exact_fixed_rows'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expand_parameters(text, entry):
    """The instruction body is byte-identical; only one parameter extent changes."""
    if text.count('.entry '+entry+'(') != 1 or '\n{' not in text:
        raise ValueError('unexpected frozen attention entry')
    header, body = text.split('\n{', 1)
    pattern = r'(\.param \.align 8 \.b8 \w+)\[7424\]'
    if len(re.findall(pattern, header)) != 1:
        raise ValueError('expected one frozen B16 parameter block')
    if ('mul.wide.u32 %batch_offset, %batch_row, 464;' not in body
            or 'mov.u32 %batch_row, %ctaid.z;' not in body):
        raise ValueError('frozen independent-row address calculation missing')
    expanded = re.sub(pattern, lambda m: m.group(1)+f'[{PARAMETER_BYTES}]', header)
    result = expanded+'\n{'+body
    if result.split('\n{', 1)[1] != body:
        raise AssertionError('attention instruction body changed')
    return result


def write_record(directory, record):
    temporary = directory/'build.json.tmp'
    temporary.write_text(json.dumps(record, indent=2)+'\n')
    temporary.replace(directory/'build.json')


def build(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    frozen_meta = FROZEN/'build/kernels16/build.json'
    meta = json.loads(frozen_meta.read_text())
    version = subprocess.run(['/usr/local/cuda/bin/ptxas', '--version'], capture_output=True,
                             text=True, check=True, timeout=15).stdout
    record = dict(status='building', max_batch=MAX_BATCH, row_parameter_bytes=ROW_BYTES,
                  parameter_bytes=PARAMETER_BYTES, gpu_execution=False, flags=FLAGS,
                  compiler_version=version, frozen_manifest=str(frozen_meta),
                  frozen_manifest_sha256=digest(frozen_meta), records={})
    write_record(directory, record)
    for name, entry in ENTRIES.items():
        source = FROZEN/'build/kernels16'/(name+'.ptx')
        if digest(source) != meta[name]['ptx_sha256'] or meta[name]['parameter_bytes'] != 7424:
            raise ValueError('frozen PTX/build identity mismatch: '+name)
        original = source.read_text()
        ptx, binary = directory/(name+'.ptx'), directory/(name+'.cubin')
        ptx.write_text(expand_parameters(original, entry))
        argv = ['/usr/local/cuda/bin/ptxas', *FLAGS, str(ptx), '-o', str(binary)]
        started = time.monotonic()
        item = dict(frozen_source=str(source), frozen_sha256=digest(source),
                    ptx_sha256=digest(ptx), entry=entry, command=argv,
                    dynamic_shared=meta[name]['dynamic_shared'],
                    instruction_body_sha256=hashlib.sha256(original.split('\n{',1)[1].encode()).hexdigest(),
                    arithmetic_change=False)
        record['records'][name] = item
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=300)
            stdout, stderr, code = result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired as error:
            decode = lambda v: v.decode(errors='replace') if isinstance(v,bytes) else (v or '')
            stdout, stderr, code = decode(error.stdout), decode(error.stderr), None
        (directory/(name+'.stdout')).write_text(stdout)
        (directory/(name+'.stderr')).write_text(stderr)
        item.update(returncode=code, compile_seconds=time.monotonic()-started)
        if code != 0:
            record['status'] = 'compile_timeout' if code is None else 'compile_failed'
            if binary.exists():
                binary.rename(directory/(name+'.partial.cubin'))
            write_record(directory, record)
            raise RuntimeError('attention compile failed; retained logs in '+str(directory))
        item['cubin_sha256'] = digest(binary)
        write_record(directory, record)
    record['status'] = 'compiled'
    write_record(directory, record)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=STAGE/'build/attention64')
    args=parser.parse_args()
    print(json.dumps(build(args.output)))


if __name__ == '__main__':
    main()
