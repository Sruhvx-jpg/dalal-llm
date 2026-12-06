#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Error: Local virtual environment not found at ${PYTHON_BIN}" >&2
  exit 1
fi

CMD="${1:-help}"
shift || true

case "${CMD}" in
  update)
    "${PYTHON_BIN}" "${ROOT_DIR}/cli.py" collect "$@"
    "${PYTHON_BIN}" "${ROOT_DIR}/cli.py" curate "$@"
    "${PYTHON_BIN}" "${ROOT_DIR}/cli.py" predict "$@"
    ;;
  run-all)
    "${PYTHON_BIN}" "${ROOT_DIR}/cli.py" run-all "$@"
    ;;
  web)
    "${PYTHON_BIN}" "${ROOT_DIR}/cli.py" web "$@"
    ;;
  test)
    (cd "${ROOT_DIR}/src/web" && go test -v ./...)
    "${PYTHON_BIN}" -m pytest -v "${ROOT_DIR}/tests/test_pipeline.py" "$@"
    ;;
  *)
    echo "Usage: ./run.sh {update|run-all|web|test} [extra cli args]"
    exit 1
    ;;
esac
