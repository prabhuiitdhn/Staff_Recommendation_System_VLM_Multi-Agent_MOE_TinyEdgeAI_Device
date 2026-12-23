#!/usr/bin/env bash
# =============================================================================================================
#  onnx_to_flexibin.sh  -  ONNX  ->  flexibin  (Ambarella CVflow ADK), for the three SmolVLM graphs
#
#      vision_encoder.onnx        ->  vision_encoder.flexibin
#      embed_tokens.onnx          ->  embed_tokens.flexibin
#      decoder_model_merged.onnx  ->  decoder_model_merged.flexibin
#
#  Single file, no dependencies besides the ADK toolchain itself. NEVER RUN OR TESTED in the authoring environment (no SDK
#  there): it was written from the toolchain's per-network configuration parameters (USR_*) and has to be run on a machine
#  where the Ambarella SDK / cvtools are installed. Requires bash 4+ (associative arrays), GNU find and make.
#
#  FLOW (per model)
#    1. preflight   check ADK / framework folders, tools, ONNX files (and that input shapes are STATIC)
#    2. configure   generate <work>/<model>/Makefile.in from the variables below
#    3. build       make <targets>   (parser -> DRA quantisation -> vas compile -> FlexiDAG superdag generation)
#    4. collect     copy the produced .flexibin (+ io/shape json) to <out>, write a sha256 manifest
#    5. (optional)  scp the flexibins to the board
#
#  QUICK START
#    export ADK_PATH=/path/to/adk                  # ADK folder of your SDK install
#    export FWK_DIR=/path/to/cvflow/framework      # CVflow framework folder for your chip + OS (rtos / linux / qnx)
#    export CVAPI_VER=7                            # CVAPI version that framework uses
#    export ONNX_DIR=/path/to/onnx                 # holds the three .onnx files
#    ./onnx_to_flexibin.sh --dry-run               # print everything, run nothing
#    ./onnx_to_flexibin.sh                         # convert all three
#    ./onnx_to_flexibin.sh --only decoder          # convert one (vision | embed | decoder)
#    ./onnx_to_flexibin.sh --list-targets          # show the ADK make targets (make help)
#
#  ASSUMPTIONS (each one is a variable you can override from the environment)
#    * The ADK build rules live in a top-level Makefile (ADK_MAKEFILE) that reads the generated Makefile.in. The only
#      build targets confirmed by the configuration template are `preproc` and `gen_sdg`; if your ADK produces the
#      flexibin with other targets, set MAKE_TARGETS.
#    * The flexibin is written somewhere under the work folder; collect_one() searches for *.flexibin.
#    * The ONNX graphs are already STATIC-shape (1 token per decoder run, fixed KV window). Dynamic dims are reported
#      by the preflight check; fix them with GRAPH_SURGERY_* or re-export.
#    * Quantisation defaults to fp16 for activations and coefficients (safest for a decoder); override per model.
# =============================================================================================================
set -euo pipefail

# ---------------------------------------------------------------------------------------------- REQUIRED
ADK_PATH="${ADK_PATH:-}"           # ADK folder (USR_ADK_PATH)
FWK_DIR="${FWK_DIR:-}"             # CVflow framework folder (USR_BUB_FWK_DIR); differs per chip and per OS
CVAPI_VER="${CVAPI_VER:-}"         # CVAPI version of that framework (USR_BUB_FWK_CVAPI_VER), e.g. 7
ONNX_DIR="${ONNX_DIR:-}"           # folder with vision_encoder.onnx, embed_tokens.onnx, decoder_model_merged.onnx

# ---------------------------------------------------------------------------------------------- OPTIONAL
OUT_DIR="${OUT_DIR:-$PWD/flexibin_out}"             # final flexibins + manifest + log (current directory by default)
WORK_DIR="${WORK_DIR:-$PWD/flexibin_work}"          # per-model scratch folders (safe to delete afterwards)
ADK_ENV_SCRIPT="${ADK_ENV_SCRIPT:-}"                 # optional script to `source` first (tool PATH / licences / python env)
ADK_MAKEFILE="${ADK_MAKEFILE:-$ADK_PATH/Makefile}"   # ASSUMPTION: top-level ADK rules file
ADK_TEMPLATE_DIR="${ADK_TEMPLATE_DIR:-}"             # optional ADK example project; its Makefile* files are copied into each work folder
MAKE_TARGETS="${MAKE_TARGETS:-preproc gen_sdg}"      # ASSUMPTION: see header
MAKE_JOBS="${MAKE_JOBS:-1}"
BOARD_DEST="${BOARD_DEST:-}"                         # e.g. root@192.168.1.10:/mnt/sd/vlm   (used by --push)

# Per-network configuration (USR_* parameters of the ADK's Makefile.in)
DRA_MODE="${DRA_MODE:-2}"                            # 2 = dynamic range analysis v2, 3 = v3 (slower, more analysis)
DRA_OPT="${DRA_OPT:-act-force-fp16,coeff-force-fp16}"   # default for all three; override DRA_OPT_VISION / _EMBED / _DECODER
PARSER_GENERAL_OPT="${PARSER_GENERAL_OPT:-}"         # e.g. "-sb sideband.json -gpu"
VAS_OPT="${VAS_OPT:-}"                               # extra `vas` compiler options (see `vas -h`)
CVTASK_GEN_OPT="${CVTASK_GEN_OPT:-}"                 # extra superdag_gen options
SUPERDAG_TYPE="${SUPERDAG_TYPE:-7}"                  # 7 = plain mode: FlexiDAG input/output are raw data buffers (what the wrapper uses)
BATCH_SIZE="${BATCH_SIZE:-1}"
OUTPUT_FP32="${OUTPUT_FP32:-1}"                      # 1 = force all outputs to float32 (the wrapper reads logits / KV as float32)
HEADER_FLAG="${HEADER_FLAG:-0}"                      # 0 = output buffers carry data only, no header
FLEXIDAG_PRIORITY="${FLEXIDAG_PRIORITY:-}"           # lower = higher priority; empty = ADK default
PROTECTION_PW="${PROTECTION_PW:-}"                   # non-empty = obfuscated DAG; the application must then pass the secret
METADATA_NAME="${METADATA_NAME:-}"                   # optional flexibin metadata key + file (set both or none)
METADATA_FILE="${METADATA_FILE:-}"
EXTRA_MAKEFILE_VARS="${EXTRA_MAKEFILE_VARS:-}"       # raw lines appended to Makefile.in (e.g. "USR_TEST_INPUT_CF = 0")
STRICT_STATIC="${STRICT_STATIC:-1}"                  # 1 = fail on a dynamic ONNX input dimension (needs python3 + onnx)

# Optional calibration data (folder of .bin inputs for dynamic range analysis), per model; empty = none
CALIB_DIR_VISION="${CALIB_DIR_VISION:-}"
CALIB_DIR_EMBED="${CALIB_DIR_EMBED:-}"
CALIB_DIR_DECODER="${CALIB_DIR_DECODER:-}"
DRA_OPT_VISION="${DRA_OPT_VISION:-$DRA_OPT}"
DRA_OPT_EMBED="${DRA_OPT_EMBED:-$DRA_OPT}"
DRA_OPT_DECODER="${DRA_OPT_DECODER:-$DRA_OPT}"

# Optional ADK graph surgery per model (fix input dims, cut the graph)
GRAPH_SURGERY_VISION_FLAG="${GRAPH_SURGERY_VISION_FLAG:-}";   GRAPH_SURGERY_VISION_OPT="${GRAPH_SURGERY_VISION_OPT:-}"
GRAPH_SURGERY_EMBED_FLAG="${GRAPH_SURGERY_EMBED_FLAG:-}";     GRAPH_SURGERY_EMBED_OPT="${GRAPH_SURGERY_EMBED_OPT:-}"
GRAPH_SURGERY_DECODER_FLAG="${GRAPH_SURGERY_DECODER_FLAG:-}"; GRAPH_SURGERY_DECODER_OPT="${GRAPH_SURGERY_DECODER_OPT:-}"

# Model table:  key | onnx file | network name = flexibin component name (ADK limit: 22 characters)
MODELS=(
  "vision|vision_encoder.onnx|vlm_vision_encoder"
  "embed|embed_tokens.onnx|vlm_embed_tokens"
  "decoder|decoder_model_merged.onnx|vlm_decoder_merged"
)
declare -A FLEXIBIN_NAMES=([vision]=vision_encoder.flexibin [embed]=embed_tokens.flexibin [decoder]=decoder_model_merged.flexibin)

DRY_RUN=0; ONLY=""; DO_PUSH=0; DO_CLEAN=0; LIST_TARGETS=0; LOG_FILE=/dev/null

# ---------------------------------------------------------------------------------------------- helpers
ts()      { date '+%H:%M:%S'; }
log()     { printf '[%s] %s\n' "$(ts)" "$*" | tee -a "$LOG_FILE"; }
die()     { printf '[%s] ERROR: %s\n' "$(ts)" "$1" >&2; exit "${2:-1}"; }
run()     { log "+ $*"; if [[ $DRY_RUN -eq 0 ]]; then "$@"; fi; }
usage()   { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit 0; }
upper()   { printf '%s' "$1" | tr '[:lower:]' '[:upper:]'; }
getvar()  { local name; name="$2_$(upper "$1")"; printf '%s' "${!name:-}"; }   # getvar decoder DRA_OPT -> $DRA_OPT_DECODER

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -h|--help)      usage ;;
      --dry-run)      DRY_RUN=1 ;;
      --only)         ONLY="${2:?--only needs vision|embed|decoder}"; shift ;;
      --push)         DO_PUSH=1 ;;
      --clean)        DO_CLEAN=1 ;;
      --list-targets) LIST_TARGETS=1 ;;
      *) die "unknown option: $1 (try --help)" ;;
    esac
    shift
  done
}

# ---------------------------------------------------------------------------------------------- 1. preflight
# Static-shape guard: the flexibin is one static graph, so a dynamic dim in an ONNX input is almost always a mistake.
check_static() {
  [[ "$STRICT_STATIC" == "1" ]] || return 0
  command -v python3 >/dev/null || { log "note: python3 not found, skipping the static-shape check"; return 0; }
  python3 - "$1" <<'PY' || die "dynamic input dimension in $1 (use GRAPH_SURGERY_* or re-export; STRICT_STATIC=0 ignores this)"
import sys
try:
    import onnx
except ImportError:
    print("note: python package 'onnx' not installed, skipping the static-shape check")
    sys.exit(0)
m = onnx.load(sys.argv[1], load_external_data=False)
init = {i.name for i in m.graph.initializer}
bad = []
for i in m.graph.input:
    if i.name in init:
        continue
    dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?") for d in i.type.tensor_type.shape.dim]
    print(f"  input {i.name}: {dims}")
    if any((not isinstance(d, int)) or d <= 0 for d in dims):
        bad.append(i.name)
sys.exit(1 if bad else 0)
PY
}

preflight() {
  log "== preflight"
  [[ -n "$ADK_PATH"  ]] || die "ADK_PATH is not set"
  [[ -n "$FWK_DIR"   ]] || die "FWK_DIR is not set (CVflow framework folder for your chip + OS)"
  [[ -n "$CVAPI_VER" ]] || die "CVAPI_VER is not set (e.g. 7)"
  [[ -n "$ONNX_DIR"  ]] || die "ONNX_DIR is not set"
  if [[ -n "$METADATA_NAME" || -n "$METADATA_FILE" ]]; then
    [[ -n "$METADATA_NAME" && -n "$METADATA_FILE" ]] || die "set METADATA_NAME and METADATA_FILE together"
  fi
  if [[ $DRY_RUN -eq 0 ]]; then
    [[ -d "$ADK_PATH" ]] || die "ADK_PATH does not exist: $ADK_PATH"
    [[ -d "$FWK_DIR"  ]] || die "FWK_DIR does not exist: $FWK_DIR"
    [[ -f "$ADK_MAKEFILE" || -n "$ADK_TEMPLATE_DIR" ]] || die "no ADK rules file at $ADK_MAKEFILE (set ADK_MAKEFILE or ADK_TEMPLATE_DIR)"
    command -v make >/dev/null || die "make not found in PATH"
  fi
  if [[ -n "$ADK_ENV_SCRIPT" ]]; then
    [[ $DRY_RUN -eq 1 || -f "$ADK_ENV_SCRIPT" ]] || die "ADK_ENV_SCRIPT not found: $ADK_ENV_SCRIPT"
    log "sourcing $ADK_ENV_SCRIPT"
    if [[ $DRY_RUN -eq 0 ]]; then source "$ADK_ENV_SCRIPT"; fi
  fi
  local entry key onnx net
  for entry in "${MODELS[@]}"; do
    IFS='|' read -r key onnx net <<<"$entry"
    if [[ -n "$ONLY" && "$ONLY" != "$key" ]]; then continue; fi
    [[ ${#net} -le 22 ]] || die "network name '$net' is longer than 22 characters"
    if [[ $DRY_RUN -eq 0 ]]; then
      [[ -f "$ONNX_DIR/$onnx" ]] || die "missing ONNX file: $ONNX_DIR/$onnx"
      check_static "$ONNX_DIR/$onnx"
    fi
  done
}

# ---------------------------------------------------------------------------------------------- 2. configure
write_makefile_in() {   # $1 key  $2 onnx path  $3 network  $4 work dir
  local key="$1" onnx="$2" net="$3" wd="$4" dra_opt calib gs_flag="" gs_opt=""
  dra_opt="$(getvar "$key" DRA_OPT)"
  calib="$(getvar "$key" CALIB_DIR)"
  case "$key" in
    vision)  gs_flag="$GRAPH_SURGERY_VISION_FLAG";  gs_opt="$GRAPH_SURGERY_VISION_OPT" ;;
    embed)   gs_flag="$GRAPH_SURGERY_EMBED_FLAG";   gs_opt="$GRAPH_SURGERY_EMBED_OPT" ;;
    decoder) gs_flag="$GRAPH_SURGERY_DECODER_FLAG"; gs_opt="$GRAPH_SURGERY_DECODER_OPT" ;;
  esac
  log "generating $wd/Makefile.in"
  if [[ $DRY_RUN -eq 1 ]]; then return 0; fi
  cat > "$wd/Makefile.in" <<EOF
# generated by onnx_to_flexibin.sh for '$key' - change the script variables instead of editing this file
USR_ADK_PATH                  = $ADK_PATH
USR_NETWORK                   = $net
USR_PARSER_ENV                = onnx
USR_ONNX_FILE                 = $onnx
USR_JSON_PREPOST_PROC_FILE    =
USR_GRAPH_SURGERY_FLAG        = $gs_flag
USR_GRAPH_SURGERY_OPT         = $gs_opt
USR_DRA_MODE                  = $DRA_MODE
USR_DRA_OPT                   = $dra_opt
USR_PARSER_GENERAL_OPT        = $PARSER_GENERAL_OPT
USR_VAS_OPT                   = $VAS_OPT
USR_CVTASK_GEN_OPT            = $CVTASK_GEN_OPT
USR_TEST_INPUT_DRA_DIR        = $calib
USR_BUB_FWK_DIR               = $FWK_DIR
USR_BUB_FWK_CVAPI_VER         = $CVAPI_VER
USR_FLEXIDAG_PRIORITY         = $FLEXIDAG_PRIORITY
USR_OUTPUT_FP32_FLAG          = $OUTPUT_FP32
USR_HEADER_FLAG               = $HEADER_FLAG
USR_BATCH_SIZE                = $BATCH_SIZE
USR_SUPERDAG_TYPE             = $SUPERDAG_TYPE
USR_PROTECTION_PW             = $PROTECTION_PW
USR_FLEXIDAG_METADATA_NAME    = $METADATA_NAME
USR_FLEXIDAG_METADATA_FILE    = $METADATA_FILE
$EXTRA_MAKEFILE_VARS

define cnn_preprocess
	@echo "no preprocess actions !!"
endef

define cnn_postprocess
endef

include Makefile.internal_cfg
EOF
}

# ---------------------------------------------------------------------------------------------- 3. build
build_one() {   # $1 key  $2 onnx file name  $3 network
  local key="$1" onnx="$ONNX_DIR/$2" net="$3" wd="$WORK_DIR/$1" f
  log "== [$key] $2 -> ${FLEXIBIN_NAMES[$key]}   (network $net)"
  run mkdir -p "$wd"
  if [[ -n "$ADK_TEMPLATE_DIR" ]]; then
    for f in "$ADK_TEMPLATE_DIR"/Makefile*; do
      if [[ -e "$f" ]]; then run cp -n "$f" "$wd/"; fi
    done
  fi
  write_makefile_in "$key" "$onnx" "$net" "$wd"
  if [[ $DRY_RUN -eq 0 ]]; then touch "$wd/.build_start"; fi
  local mk=(make -C "$wd" -j "$MAKE_JOBS")
  if [[ ! -f "$wd/Makefile" ]]; then mk+=(-f "$ADK_MAKEFILE"); fi
  # shellcheck disable=SC2086
  run "${mk[@]}" $MAKE_TARGETS 2>&1 | tee -a "$LOG_FILE"
  [[ ${PIPESTATUS[0]} -eq 0 ]] || die "make failed for '$key' (see $LOG_FILE)" 2
}

# ---------------------------------------------------------------------------------------------- 4. collect
collect_one() {   # $1 key
  local key="$1" wd="$WORK_DIR/$1" found j
  log "collecting $key"
  if [[ $DRY_RUN -eq 1 ]]; then
    log "+ find $wd -name '*.flexibin' -newer $wd/.build_start  ->  $OUT_DIR/${FLEXIBIN_NAMES[$key]}"
    return 0
  fi
  found="$(find "$wd" -name '*.flexibin' -newer "$wd/.build_start" -printf '%s %p\n' 2>/dev/null | sort -rn | head -n1 | cut -d' ' -f2-)"
  [[ -n "$found" ]] || die "no .flexibin produced under $wd - check MAKE_TARGETS and the make log (try --list-targets)" 3
  cp -f "$found" "$OUT_DIR/${FLEXIBIN_NAMES[$key]}"
  # io / shape descriptions next to the flexibin: use them to verify the tensor order in amba_config.yaml
  for j in "$(dirname "$found")"/*.json; do
    if [[ -f "$j" ]]; then cp -f "$j" "$OUT_DIR/${key}_$(basename "$j")"; fi
  done
  log "  -> $OUT_DIR/${FLEXIBIN_NAMES[$key]}  ($(du -h "$OUT_DIR/${FLEXIBIN_NAMES[$key]}" | cut -f1))"
}

manifest() {
  if [[ $DRY_RUN -eq 1 ]]; then log "== dry run finished (nothing was executed)"; return 0; fi
  (cd "$OUT_DIR" && sha256sum ./*.flexibin > MANIFEST.sha256)
  log "== done. outputs in $OUT_DIR"
  log "amba/amba_config.yaml -> paths: (board locations of the files you push)"
  local entry key
  for entry in "${MODELS[@]}"; do
    IFS='|' read -r key _ _ <<<"$entry"
    if [[ -n "$ONLY" && "$ONLY" != "$key" ]]; then continue; fi
    log "   ${key}_flexibin: /mnt/sd/vlm/${FLEXIBIN_NAMES[$key]}"
  done
}

push() {
  [[ $DO_PUSH -eq 1 ]] || return 0
  [[ -n "$BOARD_DEST" ]] || die "--push needs BOARD_DEST=user@host:/path"
  run scp "$OUT_DIR"/*.flexibin "$BOARD_DEST/"
}

# ---------------------------------------------------------------------------------------------- main
main() {
  parse_args "$@"
  if [[ $DRY_RUN -eq 0 ]]; then         # a dry run writes nothing to disk
    mkdir -p "$OUT_DIR"
    LOG_FILE="$OUT_DIR/convert.log"
    : > "$LOG_FILE"
  fi
  log "onnx_to_flexibin.sh  dry_run=$DRY_RUN only=${ONLY:-all}"
  preflight
  if [[ $LIST_TARGETS -eq 1 ]]; then
    log "listing ADK targets (make help)"
    run make -f "$ADK_MAKEFILE" help
    exit 0
  fi
  if [[ $DO_CLEAN -eq 1 ]]; then run rm -rf "$WORK_DIR"; fi
  local entry key onnx net
  for entry in "${MODELS[@]}"; do
    IFS='|' read -r key onnx net <<<"$entry"
    if [[ -n "$ONLY" && "$ONLY" != "$key" ]]; then continue; fi
    build_one "$key" "$onnx" "$net"
    collect_one "$key"
  done
  manifest
  push
}
main "$@"
