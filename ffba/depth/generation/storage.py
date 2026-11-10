"""Content-bound stage manifests for the manual global-depth pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import traceback


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


class FileHasher:
    """Read each unchanged file once per invocation, not once per stage.

    The memo is process-local and keyed by inode, size, mtime and ctime. A new
    invocation always hashes content again, including all reused stage outputs.
    """

    def __init__(self):
        self.memo = {}

    def __call__(self, path):
        path = Path(path)
        before = path.stat()
        key = (str(path.absolute()), before.st_dev, before.st_ino, before.st_size,
               before.st_mtime_ns, before.st_ctime_ns)
        if key not in self.memo:
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            after = path.stat()
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise RuntimeError(f'File changed while hashing: {path}')
            self.memo[key] = digest
        return self.memo[key]


class QualityFailure(RuntimeError):
    """A valid computation failed the configured geometric quality contract."""


class StageStore:
    def __init__(self, output, identity, hasher):
        self.output = Path(output).resolve()
        self.path = self.output / 'manifest.json'
        self.hasher = hasher
        identity = dict(identity, output_root=str(self.output))
        digest = fingerprint(identity)
        if self.path.exists():
            self.manifest = json.loads(self.path.read_text())
            if self.manifest['fingerprint'] != digest:
                raise ValueError('Inputs/configuration/implementation/checkpoint changed; use a new output directory')
            if self.manifest['status'] in ('failed', 'quality_failed') or any(
                    row['status'] != 'completed' for row in self.manifest['stages'].values()):
                raise ValueError('An incomplete or failed stage exists; retain diagnostics and use a new output directory')
        else:
            if self.output.exists() and any(self.output.iterdir()):
                raise ValueError('Global-depth output must be new or contain a matching manifest.json')
            self.manifest = dict(version=1, fingerprint=digest, identity=identity,
                                 created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                 status='ready', stages={})
            write_json(self.path, self.manifest)

    def stage(self, name, function, extra_paths=()):
        previous = self.manifest['stages'].get(name)
        if previous is not None:
            for relative, expected in previous['files_sha256'].items():
                path = self.output / relative
                if not path.is_file() or self.hasher(path) != expected:
                    raise ValueError(f'Cached stage output is missing or changed: {path}')
            print(f'[GLOBAL-DEPTH] cached {name}', flush=True)
            return previous['result']
        folder = self.output / 'stages' / name
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f'Incomplete stage directory {folder}; use a new output directory')
        folder.mkdir(parents=True, exist_ok=True)
        row = dict(status='running')
        self.manifest['stages'][name] = row
        self.manifest['status'] = 'running'
        write_json(self.path, self.manifest)
        started = time.time()
        print(f'[GLOBAL-DEPTH] start {name}', flush=True)
        try:
            result = function(folder)
            owned = list(folder.rglob('*'))
            for path in extra_paths:
                path = Path(path)
                owned.extend(path.rglob('*') if path.is_dir() else [path])
            hashes = {str(path.relative_to(self.output)): self.hasher(path)
                      for path in sorted(set(owned)) if path.is_file()}
            row.update(status='completed', seconds=time.time() - started,
                       files_sha256=hashes, result=result)
            self.manifest['status'] = 'ready'
            write_json(self.path, self.manifest)
            print(f'[GLOBAL-DEPTH] complete {name}', flush=True)
            return result
        except Exception as exc:
            row.update(status='failed', error=str(exc), seconds=time.time() - started,
                       traceback=traceback.format_exc())
            self.manifest['status'] = 'quality_failed' if isinstance(exc, QualityFailure) else 'failed'
            write_json(self.path, self.manifest)
            raise

    def complete(self, summary):
        self.manifest['status'] = 'completed'
        self.manifest['summary'] = summary
        write_json(self.path, self.manifest)
