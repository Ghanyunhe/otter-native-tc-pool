"""Read-only local experiment observer, invoked by the original observer proxy."""
import json
from pathlib import Path
import sys
import time


def terminal_ok(terminal, resource):
    return (terminal.get('returncode') == 0 and terminal.get('source_unchanged') is True
            and terminal.get('inputs_unchanged') is True
            and resource.get('attribution_proven') is True
            and resource.get('samples', 0) > 0 and not resource.get('errors'))


def observe(directory, parent, starttime):
    from launch_diagnosis import accepted
    output = Path(directory)
    with (output / 'local-observer.jsonl').open('x') as log:
        deadline = time.monotonic() + 1750
        while time.monotonic() < deadline:
            identity = accepted.proc_identity(parent)
            if identity['starttime'] != starttime:
                raise RuntimeError('collector identity changed')
            log.write(json.dumps({'monotonic': time.monotonic(), 'collector': identity}) + '\n')
            log.flush()
            receipt = output / 'collect-terminal.json'
            if receipt.is_file():
                terminal = json.loads(receipt.read_text())
                resource = json.loads((output / 'resource-summary.json').read_text())
                if not terminal_ok(terminal, resource):
                    raise RuntimeError('collector/resource verification failed')
                return 0
            time.sleep(0.25)
    raise TimeoutError('observer deadline')


if __name__ == '__main__':
    if len(sys.argv) != 5 or sys.argv[1] != 'observe':
        raise SystemExit('observe DIRECTORY COLLECTOR_PID STARTTIME required')
    raise SystemExit(observe(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))
