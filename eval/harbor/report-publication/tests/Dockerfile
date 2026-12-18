FROM python:3.12.8-slim-bookworm@sha256:8859bd6ca943079262c27e38b7119cdacede77c463139a15651dd340087a6cc9

COPY test.sh /tests/test.sh
COPY verify_report.py /tests/verify_report.py
RUN chmod 0555 /tests/test.sh /tests/verify_report.py
