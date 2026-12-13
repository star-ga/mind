//! The string-table collection pass of the v0x04 encoder. Moved verbatim out of `encode.rs`: a pure move, no change of behavior.

use super::*;

pub(super) fn collect_strings(
    module: &IRModule,
    bundle: &CanonicalModuleTypes,
) -> Result<BTreeSet<String>, Mic3EncodeError> {
    let mut strings = BTreeSet::new();
    strings.extend(module.exports.iter().cloned());
    for schema in bundle.schema_registry().schemas() {
        strings.insert(schema.identity().owner().to_string());
        strings.insert(schema.identity().name().to_string());
        for field in schema.fields() {
            strings.insert(field.name().to_string());
        }
    }
    for identity in bundle.functions().keys() {
        strings.insert(identity.owner().to_string());
        strings.insert(identity.name().to_string());
    }
    collect_instr_strings(&module.instrs, &mut strings, 0)?;
    Ok(strings)
}

pub(super) fn collect_instr_strings(
    instructions: &[Instr],
    strings: &mut BTreeSet<String>,
    depth: usize,
) -> Result<(), Mic3EncodeError> {
    if depth >= MAX_INSTR_DEPTH && !instructions.is_empty() {
        return Err(Mic3EncodeError::V04ResourceLimit(
            "instruction nesting exceeds depth 256".to_string(),
        ));
    }
    for instruction in instructions {
        match instruction {
            Instr::FnDef {
                name, params, body, ..
            } => {
                strings.insert(name.clone());
                strings.extend(params.iter().map(|(name, _)| name.clone()));
                collect_instr_strings(body, strings, depth + 1)?;
            }
            Instr::Call { name, .. } | Instr::Param { name, .. } => {
                strings.insert(name.clone());
            }
            _ => {}
        }
    }
    Ok(())
}
