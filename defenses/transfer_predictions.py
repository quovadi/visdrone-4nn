"""Linear diagnostic CSV writes with an atomically committed byte-prefix pointer.

A partial append may survive a failure, but readers only trust the last fsynced,
SHA-verified prefix. This is diagnostic recovery, NEVER batch-level resume.
"""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from training.checkpoint import write_json

LAYOUT = 'committed-csv-prefix-v1'
PARTIAL = 'predictions.partial.csv'
POINTER = 'diagnostic_prefix.json'


class DiagnosticPrefix:
    def __init__(self, run, fields):
        self.run, self.fields = Path(run), tuple(fields)
        self.rows, self.bytes = 0, 0
        self.digest = hashlib.sha256()
        self.stream = (self.run/PARTIAL).open('xb')
        try:
            self._commit([], header=True)
        except BaseException:
            self.stream.close()
            raise

    def _commit(self, rows, header=False):
        text = io.StringIO(newline='')
        writer = csv.DictWriter(text, fieldnames=self.fields)
        if header: writer.writeheader()
        writer.writerows(rows)
        payload = text.getvalue().encode('utf-8')
        digest = self.digest.copy(); digest.update(payload)
        self.stream.write(payload); self.stream.flush(); os.fsync(self.stream.fileno())
        record = {'layout': LAYOUT, 'file': PARTIAL, 'fields': list(self.fields),
                  'rows': self.rows+len(rows), 'bytes': self.bytes+len(payload), 'sha256': digest.hexdigest()}
        # A failed pointer write leaves the OLD committed prefix authoritative.
        write_json(self.run/POINTER, record)
        self.digest, self.rows, self.bytes = digest, record['rows'], record['bytes']

    def append(self, rows):
        if not rows: raise ValueError('Diagnostic batch must be nonempty')
        self._commit(rows)

    def close(self):
        self.stream.close()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()


def read_prefix(run, fields, *, require_eof=False):
    """Verify/return only committed rows; ignore an uncommitted tail on failed runs.

    Final artifact readers use require_eof=True to reject any extra tail. No code
    restores a writer/hash state or resumes inference within a failed cell.
    """
    run = Path(run)
    record = json.loads((run/POINTER).read_text())
    if (record.get('layout') != LAYOUT or record.get('file') != PARTIAL or record.get('fields') != list(fields)
            or type(record.get('rows')) is not int or record['rows'] < 0
            or type(record.get('bytes')) is not int or record['bytes'] < 1):
        raise ValueError('Invalid diagnostic-prefix pointer')
    with (run/PARTIAL).open('rb') as stream:
        payload = stream.read(record['bytes'])
        tail = stream.read(1)
    if len(payload) != record['bytes'] or hashlib.sha256(payload).hexdigest() != record['sha256']:
        raise ValueError('Diagnostic committed-prefix SHA/length mismatch')
    if require_eof and tail:
        raise ValueError('Uncommitted diagnostic tail in completed artifact')
    reader = csv.DictReader(io.StringIO(payload.decode('utf-8'), newline=''))
    if reader.fieldnames != list(fields): raise ValueError('Diagnostic CSV schema mismatch')
    rows = list(reader)
    if len(rows) != record['rows'] or any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('Diagnostic prefix row coverage mismatch')
    return rows
