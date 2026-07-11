#!/usr/bin/env bash
# =============================================================================
# setup.sh — RAG Chatbot API — one-shot environment setup
# =============================================================================
set -euo pipefail

# ── Colours ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; RESET='\033[0m'

info()    { echo -e "${CYAN}[INFO]${RESET}  $*"; }
success() { echo -e "${GREEN}[OK]${RESET}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${RESET}  $*"; }
error()   { echo -e "${RED}[ERROR]${RESET} $*" >&2; exit 1; }

# ── Config ────────────────────────────────────────────────────────────────────
REQUIRED_PYTHON="python3.11"
VENV_DIR="venv"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
KNOWLEDGE_DIR="knowledge"
SAMPLE_DOC="${KNOWLEDGE_DIR}/data.txt"

echo -e "\n${BOLD}╔══════════════════════════════════════════╗"
echo -e "║       RAG Chatbot API — Setup Script     ║"
echo -e "╚══════════════════════════════════════════╝${RESET}\n"

# ── 1. Check Python 3.11 ─────────────────────────────────────────────────────
info "Checking for ${REQUIRED_PYTHON}..."
if ! command -v "${REQUIRED_PYTHON}" &>/dev/null; then
    error "${REQUIRED_PYTHON} not found. Install it with:\n\n  sudo apt install python3.11 python3.11-venv\n"
fi
PY_VER=$("${REQUIRED_PYTHON}" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
success "Found Python ${PY_VER} at $(command -v ${REQUIRED_PYTHON})"

# ── 2. Check uv ──────────────────────────────────────────────────────────────
info "Checking for uv..."
if ! command -v uv &>/dev/null; then
    warn "uv not found — falling back to pip (slower)."
    USE_UV=false
else
    success "Found uv at $(command -v uv)"
    USE_UV=true
fi

# ── 3. Create / reuse venv ───────────────────────────────────────────────────
if [[ -d "${VENV_DIR}" ]]; then
    EXISTING_PY=$("${VENV_DIR}/bin/python" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "unknown")
    if [[ "${EXISTING_PY}" == "${PY_VER}" ]]; then
        info "Reusing existing venv (Python ${EXISTING_PY})."
    else
        warn "Existing venv uses Python ${EXISTING_PY}, expected ${PY_VER}. Recreating..."
        rm -rf "${VENV_DIR}"
        "${REQUIRED_PYTHON}" -m venv "${VENV_DIR}"
        success "Virtual environment created with Python ${PY_VER}."
    fi
else
    info "Creating virtual environment..."
    "${REQUIRED_PYTHON}" -m venv "${VENV_DIR}"
    success "Virtual environment created with Python ${PY_VER}."
fi

PIP="${VENV_DIR}/bin/pip"

# ── 4. Upgrade pip ───────────────────────────────────────────────────────────
info "Upgrading pip..."
"${PIP}" install --quiet --upgrade pip
success "pip upgraded."

# ── 5. Install CPU-only PyTorch FIRST (avoids ~2.5 GB CUDA download) ─────────
info "Installing CPU-only PyTorch (skips NVIDIA CUDA libraries)..."
if [[ "${USE_UV}" == true ]]; then
    uv pip install --python "${VENV_DIR}/bin/python" \
        torch --index-url "${TORCH_INDEX}"
else
    "${PIP}" install torch --index-url "${TORCH_INDEX}"
fi
success "PyTorch (CPU) installed."

# ── 6. Install remaining requirements ────────────────────────────────────────
info "Installing remaining dependencies from requirements.txt..."
if [[ "${USE_UV}" == true ]]; then
    uv pip install --python "${VENV_DIR}/bin/python" -r requirements.txt
else
    "${PIP}" install -r requirements.txt
fi
success "All dependencies installed."

# ── 7. Create knowledge directory & sample doc if missing ────────────────────
if [[ ! -d "${KNOWLEDGE_DIR}" ]]; then
    mkdir -p "${KNOWLEDGE_DIR}"
    success "Created '${KNOWLEDGE_DIR}/' directory."
fi

if [[ ! -f "${SAMPLE_DOC}" ]]; then
    warn "No sample document found at '${SAMPLE_DOC}'. Creating a placeholder..."
    cat > "${SAMPLE_DOC}" <<'EOF'
# Sample Documentation

Add your documentation content here.
The chatbot will only answer questions based on this file.

## Example Section
This is an example section. Replace this file with your actual documentation.
EOF
    success "Placeholder created at '${SAMPLE_DOC}'."
fi

# ── 8. Check for GROQ_API_KEY ────────────────────────────────────────────────
echo ""
if [[ -z "${GROQ_API_KEY:-}" ]]; then
    warn "GROQ_API_KEY is not set in your environment."
    echo -e "  Get a free key at: ${CYAN}https://console.groq.com${RESET}"
    echo -e "  Then export it:    ${BOLD}export GROQ_API_KEY=\"gsk_...\"${RESET}\n"
else
    success "GROQ_API_KEY is set."
fi

# ── 9. Done ──────────────────────────────────────────────────────────────────
echo -e "${BOLD}${GREEN}"
echo "  ╔══════════════════════════════════════════╗"
echo "  ║           Setup complete! ✓              ║"
echo "  ╚══════════════════════════════════════════╝"
echo -e "${RESET}"
echo -e "  Start the server:\n"
echo -e "    ${BOLD}export GROQ_API_KEY=\"gsk_...\"${RESET}"
echo -e "    ${BOLD}${VENV_DIR}/bin/uvicorn main:app --reload${RESET}\n"
echo -e "  Test it:\n"
echo -e "    ${BOLD}curl -s -X POST http://localhost:8000/chat \\"
echo -e "      -H 'Content-Type: application/json' \\"
echo -e "      -d '{\"user_id\":\"u1\",\"message\":\"What is this?\",\"data_path\":\"./knowledge/data.txt\"}' \\"
echo -e "      | python3 -m json.tool${RESET}\n"
echo -e "  API docs: ${CYAN}http://localhost:8000/docs${RESET}\n"
