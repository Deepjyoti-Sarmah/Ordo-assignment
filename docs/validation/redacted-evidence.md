# Redacted evidence gate (synthetic only)

Run `python3 -m unittest tests/test_redacted_export.py -v`. The generated before/after PPM fixtures model one logical image; the reviewed image replaces face/person regions with conspicuous solid colors. Approval binds the reviewed derivative's SHA-256 digest. The exporter rejects identical source/derivative bytes, duplicate JSON keys, unsafe identifiers, overlapping roots, and existing output; it stages publication and uses only the validated derivative ID plus `.ppm` for its output name.

This is an approval gate, not an automatic privacy guarantee. Synthetic masks do not validate real media or mask quality. A human must inspect and approve each exact derivative locally; detector output is not proof of redaction. Keep restricted sources and review materials outside export and version control.
