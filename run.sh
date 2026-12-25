#!/bin/bash
# =============================================================================
# Automated Setup and Training Pipeline - Linux/Mac
# =============================================================================

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo "================================================================================"
echo "THERMAL FACE DETECTION - AUTOMATED PIPELINE"
echo "================================================================================"
echo ""

PYTHON_CMD="python3"

# 1. Install uv automatically if it isn't installed
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.cargo/env
fi

# 2. Tell uv to fetch Python 3.11 and create the .venv.
#    --allow-existing REUSES an environment that is already there. Without it
#    `uv venv` prompts and *replaces* the venv when a terminal is attached
#    (destroying every installed dependency) and hard-errors when one is not,
#    which `set -e` turns into an aborted run. Either way the script could not
#    be run twice.
uv venv --python 3.11 --allow-existing .venv

# 3. Activate the environment and pin every later stage to its interpreter, so
#    no step can silently execute against system Python. uv owns this venv
#    end to end (CLAUDE.md §3.1) — creating a second one over the top with
#    stdlib `python -m venv` only re-stamps pyvenv.cfg.
source .venv/bin/activate
PYTHON_CMD=".venv/bin/python"
echo -e "${GREEN}✓${NC} Python 3 found: $($PYTHON_CMD --version)"

export NO_ALBUMENTATIONS_UPDATE=1

# Resolve this invocation's run id, mirroring Python's precedence exactly:
# --resume > UBENCH_RUN_ID > fresh timestamp (UB-14). A resumed run MUST reuse
# the resumed id here too — otherwise the shell writes console/setup/extract
# logs into a fresh orphan logs/<ts> while Python writes the run's real
# artifacts into logs/<resumed-id>, and the closing message points at the
# empty dir (UB-34).
resolve_run_id() {
    local prev="" arg
    for arg in "$@"; do
        case "$arg" in
            --resume=*)
                printf '%s' "${arg#--resume=}"
                return 0
                ;;
        esac
        if [ "$prev" = "--resume" ]; then
            printf '%s' "$arg"
            return 0
        fi
        prev="$arg"
    done
    # An id exported by the caller names the run (UB-41).
    if [ -n "${UBENCH_RUN_ID:-}" ]; then
        printf '%s' "$UBENCH_RUN_ID"
        return 0
    fi
    date +"%Y-%m-%d_%H-%M-%S"
}

RUN_TIMESTAMP=$(resolve_run_id "$@")
export UBENCH_RUN_ID="${RUN_TIMESTAMP}"
RUN_LOG_DIR="logs/${RUN_TIMESTAMP}"
mkdir -p "${RUN_LOG_DIR}"
echo -e "${GREEN}✓${NC} Run ID: ${RUN_TIMESTAMP}"

# Function to extract data
run_extract() {
    echo ""
    echo "================================================================================"
    echo "STEP 2: DATA EXTRACTION"
    echo "================================================================================"
    echo ""

    $PYTHON_CMD -m codes.extract_data 2>&1 | tee -a "${RUN_LOG_DIR}/extract.log"

    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        echo -e "${RED}ERROR: Data extraction failed!${NC}"
        exit 1
    fi
}

# Function to run setup
run_setup() {
    echo ""
    echo "================================================================================"
    echo "STEP 1: ENVIRONMENT SETUP"
    echo "================================================================================"
    echo ""

    $PYTHON_CMD -m codes.setup 2>&1 | tee -a "${RUN_LOG_DIR}/setup.log"

    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        echo -e "${RED}ERROR: Setup failed!${NC}"
        exit 1
    fi
}

# Function to run pipeline
run_pipeline() {
    echo ""
    echo "================================================================================"
    echo "STEP 3: RUNNING TRAINING PIPELINE"
    echo "================================================================================"
    echo ""
    
    # Pass all arguments to the pipeline. Python's TeeLogger owns
    # ${RUN_LOG_DIR}/pipeline.log (same dir now that the run id is shared);
    # the shell captures its own view in console.log so two writers never
    # share one file.
    $PYTHON_CMD -m codes.main_pipeline "$@" 2>&1 | tee -a "${RUN_LOG_DIR}/console.log"
    
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        echo -e "${RED}ERROR: Pipeline failed!${NC}"
        exit 1
    fi
}

# Main execution
main() {
    # Parse flags
    SKIP_SETUP=false
    SKIP_EXTRACT=false
    PIPELINE_ARGS=()
    
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --skip-setup)
                SKIP_SETUP=true
                shift
                ;;
            --skip-extract)
                SKIP_EXTRACT=true
                shift
                ;;
            *)
                PIPELINE_ARGS+=("$1")
                shift
                ;;
        esac
    done
    
    # Run setup FIRST: it installs the dependencies from the lockfile. Data
    # extraction imports pandas (codes.generate_boxes_polygons), so running it
    # before setup dies with ModuleNotFoundError on any environment that is not
    # already provisioned. SetupManager.run() orders this the same way
    # (install at its step 4, extract at its step 7).
    if [ "$SKIP_SETUP" = false ]; then
        run_setup
    else
        echo -e "${YELLOW}Skipping setup (--skip-setup flag detected)${NC}"
    fi

    # Run data extraction unless skipped. Idempotent: extract_all_data() skips
    # ZIPs already unpacked and annotations already generated, so the pass
    # setup itself made is simply confirmed here.
    if [ "$SKIP_EXTRACT" = false ]; then
        run_extract
    else
        echo -e "${YELLOW}Skipping data extraction (--skip-extract flag detected)${NC}"
    fi
    
    # Run pipeline with remaining arguments
    run_pipeline "${PIPELINE_ARGS[@]}"
    
    echo ""
    echo "================================================================================"
    echo -e "${GREEN}✓✓✓ PIPELINE COMPLETED SUCCESSFULLY ✓✓✓${NC}"
    echo "================================================================================"
    echo ""
    echo "Run ID: ${RUN_TIMESTAMP}"
    echo "Results are available in timestamped subdirectories:"
    echo "  - outputs/<timestamp>/models/   (trained model weights)"
    echo "  - outputs/<timestamp>/plots/    (training curves and comparisons)"
    echo "  - logs/<timestamp>/             (training logs and metrics)"
    echo ""
    echo "Full console log: ${RUN_LOG_DIR}/pipeline.log"
    echo ""
    echo "================================================================================"
}

# Show usage if --help is requested
if [ "$1" == "--help" ] || [ "$1" == "-h" ]; then
    echo "Usage: ./run.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --skip-setup              Skip environment setup (use if already set up)"
    echo "  --skip-extract            Skip data extraction from ZIP files"
    echo "  --models MODEL [MODEL...] Train only specific models (unet, transunet, swin)"
    echo "  --skip-benchmark          Skip benchmarking after training"
    echo "  --epochs N                Number of training epochs (default: from codes/config.yaml)"
    echo "  --fail-fast               Abort on the first model/fold training failure"
    echo "  --resume RUN_ID           Reuse outputs/<RUN_ID> and logs/<RUN_ID> and continue"
    echo "                            from its checkpoints (overrides this script's run id)"
    echo "  --folds N [N...]          Train only these folds (requires --skip-benchmark)"
    echo "  --help, -h                Show this help message"
    echo ""
    echo "Examples:"
    echo "  ./run.sh                                  # Full pipeline with setup"
    echo "  ./run.sh --skip-setup                     # Run without setup"
    echo "  ./run.sh --skip-extract --skip-setup      # Skip extraction and setup"
    echo "  ./run.sh --models unet                    # Train only U-Net"
    echo "  ./run.sh --models transunet swin          # Train TransUNet and Swin-UNet++"
    echo "  ./run.sh --skip-benchmark                 # Train all, skip benchmark"
    echo "  ./run.sh --epochs 50                      # Train for 50 epochs"
    echo "  ./run.sh --skip-setup --models unet       # Quick U-Net training"
    echo ""
    exit 0
fi

# Run main function
main "$@"
