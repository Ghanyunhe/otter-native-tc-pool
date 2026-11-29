"""Bind the precompiled native artifacts that Python-only manifests omit."""
import json
from pathlib import Path
from launch_diagnosis import ACCEPTED, MODEL_ROOT, file_digest, persist_manifest


def artifact_paths():
    suffixes = {'.so', '.cubin', '.ptx', '.json'}
    paths = set()
    for folder in (ACCEPTED.parent/'build', MODEL_ROOT/'model', MODEL_ROOT/'lib'):
        paths.update(p for p in folder.rglob('*') if p.is_file() and p.suffix in suffixes)
    required = [ACCEPTED.parent/'build/kernels16'/name
                for name in ('forward.cubin','combine.cubin','build.json')]
    required += [MODEL_ROOT/'lib/otter-native-simulator.so', MODEL_ROOT/'lib/build_identity.json']
    if any(not p.is_file() for p in required):
        raise FileNotFoundError('required native execution artifact missing')
    return sorted(paths)


def bind_artifacts(env):
    artifacts = {str(path): file_digest(path) for path in artifact_paths()}
    for key in ('OTTER_DIAGNOSIS_MANIFEST_FILE', 'OTTER_DIAGNOSIS_INPUTS_FILE'):
        manifest = json.loads(Path(env[key]).read_text())
        manifest.update(artifacts)
        env[key] = str(persist_manifest(manifest))
    return artifacts
