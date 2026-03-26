#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LATEX_DIR="${ROOT_DIR}/latex"
BUILD_DIR="${LATEX_DIR}/.build"
TEX_FILE="acl_latex.tex"

# TinyTeX preference order: repo-local -> user-local -> shared scratch.
if [ -x "${ROOT_DIR}/.tinytex/bin/x86_64-linux/pdflatex" ]; then
  export PATH="${ROOT_DIR}/.tinytex/bin/x86_64-linux:${PATH}"
elif [ -x "${HOME}/.TinyTeX/bin/x86_64-linux/pdflatex" ]; then
  export PATH="${HOME}/.TinyTeX/bin/x86_64-linux:${PATH}"
elif [ -x "/scratch/${USER}/tinytex/bin/x86_64-linux/pdflatex" ]; then
  export PATH="/scratch/${USER}/tinytex/bin/x86_64-linux:${PATH}"
fi

for bin in xelatex bibtex; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    echo "ERROR: ${bin} is not available in PATH."
    exit 1
  fi
done

mkdir -p "${BUILD_DIR}"
pushd "${LATEX_DIR}" >/dev/null

xelatex -interaction=nonstopmode -halt-on-error -output-directory="${BUILD_DIR}" "${TEX_FILE}"
(
  cd "${BUILD_DIR}"
  BSTINPUTS=".:..:${LATEX_DIR}:${BSTINPUTS:-}" \
  BIBINPUTS=".:..:${LATEX_DIR}:${BIBINPUTS:-}" \
  bibtex acl_latex
)
xelatex -interaction=nonstopmode -halt-on-error -output-directory="${BUILD_DIR}" "${TEX_FILE}"
xelatex -interaction=nonstopmode -halt-on-error -output-directory="${BUILD_DIR}" "${TEX_FILE}"

cp "${BUILD_DIR}/acl_latex.pdf" "${LATEX_DIR}/acl_latex.pdf"
echo "Built PDF: ${LATEX_DIR}/acl_latex.pdf"

popd >/dev/null
