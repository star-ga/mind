#!/usr/bin/env sh
# MIND compiler (mindc) installer — downloads a pre-built binary from the
# GitHub Releases page, verifies its SHA-256, and installs it on PATH.
#
#   curl --proto '=https' --tlsv1.2 -fsSL https://mindlang.dev/install.sh | sh
#   curl --proto '=https' --tlsv1.2 -fsSL https://mindlang.dev/install.sh | MIND_VERSION=v0.10.9 sh
#
# Set an override on sh (right of the pipe). On curl it never reaches this script.
#
# No Rust toolchain required. Asset scheme matches .github/workflows/release.yml:
#   mindc-linux-x64.tar.gz / mindc-linux-arm64.tar.gz
#   mindc-linux-x64-musl.tar.gz   (musl systems, for example Alpine Linux; from v0.10.9)
#   mindc-macos-x64.tar.gz / mindc-macos-arm64.tar.gz
#   mindc-windows-x64.zip   (Windows users: use install.ps1 instead)
# Each asset has a sibling <asset>.sha256 sidecar.
#
# Environment overrides:
#   MIND_INSTALL_DIR   target dir (default: /usr/local/bin or ~/.local/bin)
#   MIND_VERSION       pin a specific tag (default: latest release)
#   MIND_DRY_RUN=1     print what would happen, write nothing
#   MIND_ALLOW_UNVERIFIED=1  install even when the release has no .sha256 file
#                      (HTTP 404; default: stop and install nothing)

set -eu

# The whole script is one function, called on the last line: a download that
# stops part way defines nothing or part of main and runs no command.
main() {
    REPO="star-ga/mind"
    DRY_RUN="${MIND_DRY_RUN:-0}"

    info()  { printf '\033[0;36m[INFO]\033[0m %s\n' "$1"; }
    ok()    { printf '\033[0;32m[OK]\033[0m %s\n' "$1"; }
    warn()  { printf '\033[0;33m[WARN]\033[0m %s\n' "$1" >&2; }
    err()   { printf '\033[0;31m[ERROR]\033[0m %s\n' "$1" >&2; exit 1; }
    is_sha256() {
        case "$1" in ""|*[!0-9a-f]*) return 1 ;; esac
        [ "${#1}" -eq 64 ]
    }

    # -- Detect OS + arch -> release.yml asset name ---------------------------
    os_raw="$(uname -s)"
    arch_raw="$(uname -m)"

    case "$os_raw" in
        Linux)  os="linux" ;;
        Darwin) os="macos" ;;
        *) err "unsupported OS '$os_raw' -- Windows users run install.ps1" ;;
    esac

    case "$arch_raw" in
        x86_64|amd64)  arch="x64" ;;
        aarch64|arm64) arch="arm64" ;;
        *) err "unsupported architecture '$arch_raw'" ;;
    esac

    # The glibc file does not start on a musl system. There, `ldd --version` names musl.
    if [ "$os" = linux ] && ldd --version 2>&1 | grep -qi musl; then
        [ "$arch" = x64 ] || err "no pre-built musl binary for '$arch_raw' -- build from source"
        arch="x64-musl"
    fi

    asset="mindc-${os}-${arch}.tar.gz"

    # -- Resolve the release tag ----------------------------------------------
    # Each request of this script, and each redirect of it, is https with TLS 1.2 or newer.
    if [ -n "${MIND_VERSION:-}" ]; then
        tag="$MIND_VERSION"
        info "Using pinned version: $tag"
    else
        info "Fetching latest release tag from GitHub..."
        tag="$(
            curl --proto '=https' --tlsv1.2 -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
            | grep '"tag_name"' | head -1 | sed -E 's/.*"tag_name": *"([^"]+)".*/\1/'
        )"
        [ -n "$tag" ] || err "could not resolve latest release tag"
        info "Latest release: $tag"
    fi

    # The tag goes into a URL path: refuse anything that is not a plain tag name (install.ps1 has the same rule).
    ( LC_ALL=C; case "$tag" in [!A-Za-z0-9]*|*[!A-Za-z0-9._-]*) exit 1 ;; esac ) || err "invalid release tag: $tag"

    base="https://github.com/${REPO}/releases/download/${tag}"
    asset_url="${base}/${asset}"
    sha_url="${asset_url}.sha256"

    # -- Choose install dir ---------------------------------------------------
    if [ -n "${MIND_INSTALL_DIR:-}" ]; then
        install_dir="$MIND_INSTALL_DIR"
    elif [ -w /usr/local/bin ] 2>/dev/null; then
        install_dir="/usr/local/bin"
    else
        install_dir="${HOME}/.local/bin"
    fi

    info "Detected: OS=${os} ARCH=${arch} asset=${asset}"
    info "Asset URL : ${asset_url}"
    info "Install to: ${install_dir}/mindc"

    if [ "$DRY_RUN" = "1" ]; then
        printf '\n[dry-run] Would download: %s\n' "$asset_url"
        printf '[dry-run] Would verify  : %s\n' "$sha_url"
        printf '[dry-run] Would install : %s/mindc\n' "$install_dir"
        printf '[dry-run] No files written.\n'
        exit 0
    fi

    # -- Download + verify + extract ------------------------------------------
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT

    info "Downloading $asset ..."
    curl --proto '=https' --tlsv1.2 -fsSL "$asset_url" -o "${tmp}/${asset}" || err "download failed: $asset_url"

    info "Verifying SHA-256 ..."
    # The HTTP status of the checksum request. MIND_ALLOW_UNVERIFIED=1 passes only a 404 (the release has no .sha256
    # file); a network error or any other status stops the install, so a blocked request never skips the check.
    sha_status="$(curl --proto '=https' --tlsv1.2 -sSL -o "${tmp}/${asset}.sha256" -w '%{http_code}' "$sha_url" 2>/dev/null)" || sha_status="000"
    if [ "$sha_status" = "200" ]; then
        # Both values must be 64 hex digits before they are compared.
        expected="$(awk 'NR == 1 {print $1}' "${tmp}/${asset}.sha256")"
        is_sha256 "$expected" || err "the checksum file for $asset does not start with a SHA-256 hash"
        if command -v sha256sum >/dev/null 2>&1; then
            actual="$(sha256sum "${tmp}/${asset}" | awk '{print $1}')"
        elif command -v shasum >/dev/null 2>&1; then
            actual="$(shasum -a 256 "${tmp}/${asset}" | awk '{print $1}')"
        else
            err "no sha256sum or shasum on PATH, so the download cannot be checked; nothing was installed."
        fi
        is_sha256 "$actual" || err "could not compute the SHA-256 of ${asset}; nothing was installed."
        [ "$expected" = "$actual" ] || err "SHA-256 mismatch (expected $expected, got $actual)"
        ok "SHA-256 verified"
        info "The checksum shows that the download is whole. To check its origin: gh attestation verify (https://github.com/star-ga/mind/blob/main/docs/install.md)"
    elif [ "$sha_status" = "404" ] && [ "${MIND_ALLOW_UNVERIFIED:-0}" = "1" ]; then
        warn "the release has no .sha256 file for this asset (HTTP 404) -- installing unverified (MIND_ALLOW_UNVERIFIED=1)"
    elif [ "$sha_status" = "404" ]; then
        err "the release has no ${asset}.sha256 file (HTTP 404); nothing was installed. Set MIND_ALLOW_UNVERIFIED=1 to install a release that has no checksum file."
    else
        err "could not fetch ${sha_url} (HTTP status ${sha_status}); nothing was installed."
    fi

    info "Extracting ..."
    tar -xzf "${tmp}/${asset}" -C "$tmp" || err "extraction failed"

    # The archive holds the 'mindc' binary, std/, stdlib_manifest.txt and SHA256SUMS.
    # This script installs only the binary.
    [ -f "${tmp}/mindc" ] || err "expected 'mindc' inside ${asset} but it was not found"

    [ ! -d "${install_dir}/mindc" ] || err "${install_dir}/mindc is a directory; mindc ${tag} is not installed."
    # The success line below stands for a file that was written: each step that fails stops here.
    mkdir -p "$install_dir" && install -m 0755 "${tmp}/mindc" "${install_dir}/mindc" 2>/dev/null \
        || { cp "${tmp}/mindc" "${install_dir}/mindc" && chmod 0755 "${install_dir}/mindc"; } \
        || err "could not write ${install_dir}/mindc; mindc ${tag} is not installed."

    ok "mindc ${tag} installed to ${install_dir}/mindc"

    case ":${PATH}:" in
        *":${install_dir}:"*) ;;
        *) info "Add ${install_dir} to your PATH:  export PATH=\"${install_dir}:\$PATH\"" ;;
    esac

    "${install_dir}/mindc" --version 2>/dev/null || true
}

main "$@"
