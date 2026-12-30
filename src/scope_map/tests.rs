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

/// The list becomes a tree with one name more than it holds, and a clone keeps its list.
#[test]
fn a_table_grows_from_its_list_to_a_tree() {
    let name = |n: usize| format!("n{}", n * 7 % 101);
    let (mut own, mut other) = (ScopeMap::default(), BTreeMap::new());
    let mut kept = Vec::new();
    for n in 0..FEW + 4 {
        kept.push((own.clone(), other.clone()));
        assert_eq!(own.insert(name(n), n), other.insert(name(n), n));
        assert_eq!(own.insert(name(n / 2), n), other.insert(name(n / 2), n));
        assert_eq!(own.few.is_some(), n < FEW, "{n}");
        assert_eq!(own.root.is_some(), n >= FEW, "{n}");
        checked(&own.root);
    }
    for n in 0..FEW + 4 {
        assert_eq!(own.remove(&name(n)), other.remove(&name(n)));
        assert_eq!(own.remove(&name(n)), None);
        kept.push((own.clone(), other.clone()));
    }
    assert!(own.is_empty() && own == ScopeMap::default() && own.is_same(&ScopeMap::default()));
    for (own, other) in &kept {
        assert!(own.len() == other.len() && own.iter().eq(other.iter()));
        assert!((0..FEW + 4).all(|n| own.get(&name(n)) == other.get(&name(n))));
    }
}

/// The number in front of a name has the order of the text, for each length around eight bytes.
#[test]
fn the_order_of_the_list_is_the_order_of_the_text() {
    let names = [
        "",
        "a",
        "a_",
        "aa",
        "abcdefg",
        "abcdefgh",
        "abcdefgh1",
        "abcdefgh2",
        "abcdefgi",
        "b",
        "é",
        "éa",
        "名前",
        "\u{0}",
        "a\u{0}",
        "abcdefgh\u{0}",
    ];
    let mut own = ScopeMap::default();
    let mut other = BTreeMap::new();
    for (n, name) in names.iter().enumerate() {
        assert_eq!(own.insert(name.to_string(), n), None, "{name:?}");
        other.insert(name.to_string(), n);
        assert!(own.iter().eq(other.iter()), "{name:?}");
    }
    assert!(
        names
            .iter()
            .enumerate()
            .all(|(n, name)| own.get(name) == Some(&n))
    );
    assert_eq!(
        (own.get("abcdefgh3"), own.get("abcdefg\u{0}")),
        (None, None)
    );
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

/// Many tables that share blocks, each changed while the others live: no change reaches another
/// one. The names have one start in common, or are short, or are not ASCII.
#[test]
fn small_tables_that_share_their_names_stay_apart() {
    let names = [
        "",
        "a",
        "ab",
        "abc",
        "abcdefgh",
        "abcdefg",
        "abcdefghi",
        "abcdefghj",
        "abcdefgh0",
        "b",
        "a\0",
        "\u{e9}t\u{e9}",
        "zz",
        "index",
        "indexes",
    ];
    let mut tables = vec![(ScopeMap::default(), BTreeMap::new())];
    for (step, n) in numbers(60_000).enumerate() {
        let at = n / 64 % tables.len();
        let name = names[n % names.len()];
        let (own, other) = &mut tables[at];
        match n / 1024 % 8 {
            0 => {
                let copy = (own.clone(), other.clone());
                if tables.len() < 24 {
                    tables.push(copy);
                } else {
                    tables[n / 4096 % 24] = copy;
                }
            }
            1 | 2 => assert_eq!(own.remove(name), other.remove(name)),
            3 => {
                own.insert_new(name, step);
                other.entry(name.to_string()).or_insert(step);
            }
            _ => assert_eq!(
                own.insert(name.to_string(), step),
                other.insert(name.to_string(), step)
            ),
        }
        let (own, other) = &tables[at];
        assert!(own.len() == other.len() && own.iter().eq(other.iter()));
        assert!(names.iter().all(|&n| own.get(n) == other.get(n)));
        if step % 1000 == 0 {
            let equal = |(own, other): &(ScopeMap<_>, BTreeMap<_, _>)| own.iter().eq(other.iter());
            assert!(tables.iter().all(equal), "a change reached another table");
        }
    }
}

/// The same names bound again and again, each time in a copy: the blocks that no name stands in
/// go away, and nothing else does.
#[test]
fn old_blocks_go_away() {
    let value = std::rc::Rc::new(());
    let mut own = ScopeMap::default();
    for step in 0..10_000 {
        let mut next = own.clone();
        next.insert(format!("n{}", step % FEW), value.clone());
        own = next;
    }
    assert_eq!(own.len(), FEW);
    let held = std::rc::Rc::strong_count(&value);
    assert!(
        held <= 6 * (FEW + 2) + 1,
        "{held} values are held for {FEW} names"
    );
    drop(own);
    assert_eq!(std::rc::Rc::strong_count(&value), 1);
}

/// A name costs no memory request of its own: the full short form has two blocks.
#[test]
fn names_share_blocks() {
    let own: ScopeMap<usize> = (0..FEW).map(|n| (format!("n{n}"), n)).collect();
    assert_eq!(own.few.as_ref().map(|few| few.blocks()), Some(2));
}

#[test]
fn a_head_is_the_first_eight_bytes() {
    let slow = |name: &str| {
        let byte = |at| u64::from(*name.as_bytes().get(at).unwrap_or(&0));
        (0..8).fold(0, |all, at| all << 8 | byte(at))
    };
    for len in 0..=12 {
        let name = &"abcdefghijkl"[..len];
        assert_eq!(head(name), slow(name), "{name}");
    }
}
