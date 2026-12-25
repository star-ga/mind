// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Host guard for the runtime-JIT executable entry wrapper.

use crate::diagnostics::capability::FallbackReason;
use crate::diagnostics::refusal::CodedRefusal;
use crate::diagnostics::toolchain::with_cause;

/// Refuse before generating the Unix-only entry wrapper on Windows, naming the cause.
///
/// `reason` is the cause already established by source/native compilation. It
/// must cross this boundary unchanged: a source failure remains a real failure,
/// while missing native support or tools remains a host-capability refusal.
pub(super) fn require_supported(
    is_entry: bool,
    reason: FallbackReason,
) -> Result<(), CodedRefusal> {
    require_supported_on_host(is_entry, reason, cfg!(target_os = "windows"))
}

fn require_supported_on_host(
    is_entry: bool,
    reason: FallbackReason,
    windows_host: bool,
) -> Result<(), CodedRefusal> {
    if is_entry && windows_host {
        let message = "runtime-JIT executable entry wrappers require Unix dynamic-loader APIs \
                       and are unavailable on Windows; refusing before C generation";
        return Err(CodedRefusal::new(reason, with_cause(message, reason)));
    }
    Ok(())
}

/// Lower `module` for the best-effort MIC embed; `None` when lowering refuses.
/// Pass 1 records a refusal (no panic text) and drops its IR; pass 2 is the
/// unchanged lowering, so no emitted byte moves. The sink needs `std-surface`.
pub(super) fn lower_unless_refused(module: &crate::ast::Module) -> Option<crate::ir::IRModule> {
    // This path does not write out a `trait`, an `impl` or a closure, and lowering has no arm for
    // one: it would stop with a panic message after the refusal that was reported.
    use crate::ast::Node;
    let raw = |n: &Node| {
        matches!(
            n,
            Node::TraitDef { .. } | Node::ImplBlock { .. } | Node::Closure(..)
        )
    };
    let any = |item| crate::type_checker::nerve_walk::any(item, &raw);
    if module.items.iter().any(any) {
        return None;
    }
    #[cfg(feature = "std-surface")]
    {
        let probe = crate::type_checker::lowering_refusals::collect_with(|| {
            let _ = crate::eval::lower_to_ir(module);
        });
        if probe.iter().any(|r| !r.warns()) {
            return None;
        }
    }
    crate::eval::lower_to_ir(module).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_entry_refusal_preserves_the_established_cause() {
        for reason in [
            FallbackReason::NoNativeBackend,
            FallbackReason::NativeToolchainAbsent,
            FallbackReason::SourceNotNativelyCompilable,
        ] {
            let refusal = require_supported_on_host(true, reason, true).unwrap_err();
            assert_eq!(refusal.reason(), reason);
        }
    }

    #[test]
    fn real_source_failure_stays_non_capability() {
        let refusal =
            require_supported_on_host(true, FallbackReason::SourceNotNativelyCompilable, true)
                .unwrap_err();
        assert!(!refusal.reason().is_capability());
    }

    #[test]
    fn supported_entry_and_non_entry_paths_continue() {
        assert!(require_supported_on_host(true, FallbackReason::NoNativeBackend, false).is_ok());
        assert!(require_supported_on_host(false, FallbackReason::NoNativeBackend, true).is_ok());
    }

    /// The cause sentence each refusal must end with, in literal text: the missing
    /// feature, the hint for a missing tool, or nothing for a source failure.
    fn cause_of(reason: FallbackReason) -> String {
        #[cfg(feature = "mlir-build")]
        if reason == FallbackReason::NativeToolchainAbsent {
            if let Err(crate::eval::mlir_build::BuildError::ToolMissing(tool)) =
                crate::eval::mlir_build::resolve_tools()
            {
                let hint = crate::diagnostics::toolchain::missing_tool_hint(tool);
                return format!(" ({hint})");
            }
        }
        match reason {
            FallbackReason::NoNativeBackend => {
                " (built without the `mlir-build` feature: no native backend)".to_string()
            }
            _ => String::new(),
        }
    }

    #[test]
    fn the_windows_entry_refusal_names_the_cause_of_its_reason() {
        const WINDOWS: &str = "runtime-JIT executable entry wrappers require Unix \
                               dynamic-loader APIs and are unavailable on Windows; \
                               refusing before C generation";
        for reason in FallbackReason::ALL {
            let refusal = require_supported_on_host(true, reason, true).unwrap_err();
            assert_eq!(refusal.message(), format!("{WINDOWS}{}", cause_of(reason)));
            assert_eq!(refusal.reason(), reason);
        }
        let source =
            require_supported_on_host(true, FallbackReason::SourceNotNativelyCompilable, true)
                .unwrap_err();
        assert!(
            !source.message().contains("mlir-build"),
            "{}",
            source.message()
        );
    }

    #[test]
    fn the_link_refusal_keeps_its_bytes_for_each_reason() {
        use crate::diagnostics::toolchain::fallback_link_refusal;
        const LINK: &str = "public CPU executable requires every source module to compile \
                            natively; refusing to link a runtime-JIT fallback object";
        for reason in FallbackReason::ALL {
            assert_eq!(
                fallback_link_refusal(reason),
                format!("{LINK}{}", cause_of(reason))
            );
        }
    }
}
