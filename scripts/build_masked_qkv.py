"""Compile the isolated masked QKV with the frozen native arithmetic flags."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

FLAGS = ['-O3', '-std=c++17', '-arch=sm_80', '--fmad=false', '--ftz=false',
         '--prec-div=true', '--prec-sqrt=true', '-Xcompiler', '-fPIC', '-shared']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transform(text):
    edits = [('BF* gates, int64_t capacity', 'BF* gates, const int32_t* active, int64_t capacity', 2),
             ('if (threadIdx.x == 0) {', 'if (threadIdx.x == 0 && active[batch] != 0) {', 1),
             ('raw_key,rotated_q,gates,capacity);', 'raw_key,rotated_q,gates,active,capacity);', 1),
             ('qkv_fused', 'masked_qkv_fused', 2), ('qkv_launch', 'masked_qkv_launch', 1),
             ('qkv_abi_version', 'masked_qkv_abi_version', 1),
             ('qkv_error_string', 'masked_qkv_error_string', 1)]
    for before, after, count in edits:
        if text.count(before) != count:
            raise ValueError('frozen QKV source shape changed: '+before)
        text = text.replace(before, after)
    return '// Only persistent KV stores are gated; Q/gate arithmetic is unchanged.\n'+text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--compile', action='store_true', help='CPU compiler only; never runs CUDA kernels')
    a = p.parse_args()
    root = a.root.resolve()
    source = root.parent/'native_batch_continuous_20261128/src/cuda/qkv.cu'
    build_flags_source = root.parent/'native_batch_continuous_20261128/src/build.py'
    frozen_build = build_flags_source.read_text()
    if any(repr(flag) not in frozen_build for flag in FLAGS):
        raise ValueError('frozen compiler flags changed')
    directory = root/'raw/.masked-build'
    directory.mkdir(parents=True, exist_ok=True)
    generated = directory/'qkv_masked.cu'
    text = transform(source.read_text())
    if generated.exists() and generated.read_text() != text:
        raise ValueError('existing generated source differs; preserve prior build in a new directory')
    generated.write_text(text)
    record = dict(status='source_prepared', frozen_source=str(source), frozen_sha256=digest(source),
                  frozen_build_source=str(build_flags_source), frozen_build_sha256=digest(build_flags_source),
                  generated_source=str(generated), generated_sha256=digest(generated), flags=FLAGS,
                  gpu_execution=False)
    if a.compile:
        binary = directory/'qkv_masked.so'
        if binary.exists():
            raise FileExistsError('preserve existing binary; use its verified build receipt')
        argv = ['/usr/local/cuda/bin/nvcc', *FLAGS, str(generated), '-o', str(binary)]
        start = time.perf_counter()
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired as exc:
            def decoded(value):
                return value.decode(errors='replace') if isinstance(value, bytes) else (value or '')
            (directory/'compile.stdout').write_text(decoded(exc.stdout))
            (directory/'compile.stderr').write_text(decoded(exc.stderr))
            if binary.exists():
                binary.rename(directory/('qkv_masked.partial.'+str(time.time_ns())+'.so'))
            record.update(argv=argv, returncode=None, seconds=time.perf_counter()-start,
                          status='compile_timeout')
            (directory/'build.json').write_text(json.dumps(record,indent=2)+'\n')
            raise
        (directory/'compile.stdout').write_text(proc.stdout)
        (directory/'compile.stderr').write_text(proc.stderr)
        record.update(argv=argv, returncode=proc.returncode, seconds=time.perf_counter()-start,
                      status='compiled' if proc.returncode == 0 else 'compile_failed')
        if proc.returncode == 0:
            record.update(binary=str(binary), binary_sha256=digest(binary))
        (directory/'build.json').write_text(json.dumps(record,indent=2)+'\n')
        if proc.returncode:
            raise RuntimeError('masked QKV compile failed; see preserved stderr')
    else:
        (directory/'source.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
