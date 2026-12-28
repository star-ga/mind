// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use std::collections::BTreeMap;

use super::*;

/// The height of the tree at `link`, when each node is balanced and its height is right.
fn checked<V>(link: &Link<V>) -> u8 {
    let Some(node) = link else { return 0 };
    let (left, right) = (checked(&node.left), checked(&node.right));
    assert!(left.abs_diff(right) < 2, "{left} beside {right}");
    assert_eq!(node.height, 1 + left.max(right));
    node.height
}

/// A list of numbers that is the same in each run.
fn numbers(count: usize) -> impl Iterator<Item = usize> {
    let next = |n: &usize| {
        Some(
            n.wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695),
        )
    };
    std::iter::successors(Some(7), next)
        .map(|n| n >> 40)
        .take(count)
}

#[test]
fn it_holds_what_a_map_of_the_library_holds() {
    let (mut own, mut other) = (ScopeMap::default(), BTreeMap::new());
    let mut kept = Vec::new();
    for (step, n) in numbers(6000).enumerate() {
        let name = format!("v{}", n % 700);
        match n % 5 {
            0 | 1 => assert_eq!(own.remove(&name), other.remove(&name)),
            2 => {
                own.insert_new(&name, step);
                other.entry(name).or_insert(step);
            }
            _ => assert_eq!(own.insert(name.clone(), step), other.insert(name, step)),
        }
        assert_eq!((own.len(), own.is_empty()), (other.len(), other.is_empty()));
        if step % 500 == 0 {
            kept.push((own.clone(), other.clone()));
            own.retain(|_, step| step % 3 != 0);
            other.retain(|_, step| *step % 3 != 0);
        }
    }
    kept.push((own, other));
    for (own, other) in &kept {
        checked(&own.root);
        assert!(
            own.iter().eq(other.iter()),
            "a later change reached a clone"
        );
        assert!(own.keys().eq(other.keys()) && own.values().eq(other.values()));
        for n in 0..700 {
            let name = format!("v{n}");
            assert_eq!(own.get(&name), other.get(&name), "{name}");
        }
    }
}

/// The names of a program can come in each order; the recursion follows the height.
#[test]
fn sorted_names_give_a_low_tree() {
    let name = |n: usize| format!("{n:06}");
    let up: ScopeMap<usize> = (0..20_000).map(|n| (name(n), n)).collect();
    let down: ScopeMap<usize> = (0..20_000).rev().map(|n| (name(n), n)).collect();
    assert!(checked(&up.root) <= 20 && checked(&down.root) <= 20);
    assert_eq!(up, down);
}

#[test]
fn a_clone_is_the_same_table_until_one_changes() {
    let first: ScopeMap<i64> = [("a".to_string(), 1), ("b".to_string(), 2)]
        .into_iter()
        .collect();
    let mut second = first.clone();
    assert!(first.is_same(&second) && ScopeMap::<i64>::default().is_same(&ScopeMap::default()));
    second.insert("b".to_string(), 2);
    assert!(!first.is_same(&second) && first == second);
    second.remove("a");
    assert_eq!((first.get("a"), second.get("a")), (Some(&1), None));
    assert_eq!(
        format!("{first:?} {second:?}"),
        r#"{"a": 1, "b": 2} {"b": 2}"#
    );
}
