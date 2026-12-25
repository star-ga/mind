// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The address of a git dependency: the transports git may use for it, and its user info, which
//! no message shows. MIND replacement: the RFC 0008 pure-MIND dependency orchestrator.

use crate::diagnostics::release_notice;

/// Transports git may use for each address; no `git-remote-<name>` helper is one of them.
const CHECKED: &str = "https:ssh:file";

/// The `GIT_ALLOW_PROTOCOL` value for `url`. An `http://` or `git://` address adds its own
/// transport only, so an `https://` address cannot lead to one of them.
pub(super) fn transports(url: &str) -> String {
    match unchecked_transport(url) {
        Some(scheme) => format!("{CHECKED}:{scheme}"),
        None => CHECKED.to_string(),
    }
}

/// The transport of `url` when nothing proves on the way who answers.
fn unchecked_transport(url: &str) -> Option<&'static str> {
    ["http", "git"].into_iter().find(|s| {
        url.strip_prefix(s)
            .is_some_and(|rest| rest.starts_with("://"))
    })
}

/// The user info of `url`: the text before the last `@` of its host part. The login name of an
/// `ssh://` address (`git@`) is no secret and is `None`; with a password it is user info.
fn user_info(url: &str) -> Option<&str> {
    let (scheme, rest) = url.strip_prefix("git+").unwrap_or(url).split_once("://")?;
    let (info, _) = rest.split('/').next()?.rsplit_once('@')?;
    (!scheme.eq_ignore_ascii_case("ssh") || info.contains(':')).then_some(info)
}

/// `text` without the user info of `url` (an address, or a `Mind.lock` source).
pub(super) fn hide(url: &str, text: &str) -> String {
    match user_info(url) {
        Some(info) => text.replace(&format!("{info}@"), ""),
        None => text.to_string(),
    }
}

/// The error text of a git run for `url`. The words of git can hold a part of the user info in
/// another spelling, so with user info they are left out.
pub(super) fn git_error(url: &str, error: &anyhow::Error) -> String {
    match user_info(url) {
        Some(_) => "git failed; its words are left out, because the address holds user info".into(),
        None => error.to_string(),
    }
}

/// Warn about the address of the dependency `name` when release 0.11 refuses it.
pub(super) fn warn(name: &str, url: &str) {
    for (code, text) in notices(name, url) {
        release_notice::warn("deps", code, &text);
    }
}

fn notices(name: &str, url: &str) -> Vec<(&'static str, String)> {
    let place = format!("git dependency {name:?} ({})", hide(url, url));
    let mut found = Vec::new();
    if let Some(scheme) = unchecked_transport(url) {
        let text = format!("{place} uses {scheme}://, which does not prove who answers");
        found.push(("deps.unchecked_transport", text));
    }
    if user_info(url).is_some() {
        let text = format!(
            "{place} has user info in its address, which Mind.lock keeps as plain text; use a \
             git credential helper"
        );
        found.push(("deps.address_user_info", text));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(url: &str) -> Vec<&'static str> {
        notices("d", url)
            .into_iter()
            .map(|(code, _)| code)
            .collect()
    }

    #[test]
    fn each_address_has_the_warnings_that_fit() {
        let (plain, info) = ("deps.unchecked_transport", "deps.address_user_info");
        for (url, want) in [
            ("https://h/o/r", vec![]),
            ("https://h/o@v/r", vec![]),
            ("git@h:o/r", vec![]),
            ("ssh://git@h/o/r", vec![]),
            ("file:///x", vec![]),
            ("http://h/o/r", vec![plain]),
            ("git://h/o/r", vec![plain]),
            ("https://tok@h/o/r", vec![info]),
            ("HTTPS://u:p@h/o/r", vec![info]),
            ("ssh://u:p@h/o/r", vec![info]),
            ("http://u:p@w@h", vec![plain, info]),
        ] {
            assert_eq!(codes(url), want, "{url}");
        }
    }

    #[test]
    fn no_text_shows_the_user_info() {
        let url = "http://user:s3@cr3t@h/o/r";
        for (_, text) in notices("d", url) {
            assert!(text.contains("http://h/o/r"), "{text}");
            assert!(!text.contains("s3") && !text.contains("user:"), "{text}");
        }
        let words = anyhow::anyhow!("could not read the password of user%3As3 at h");
        assert!(!git_error(url, &words).contains("s3"));
        assert!(git_error("https://h/o/r", &words).contains("could not read"));
        assert_eq!(hide(url, "/c/git/user:s3@cr3t@h/o/r"), "/c/git/h/o/r");
    }

    #[test]
    fn an_address_adds_its_own_transport_only() {
        for (url, want) in [
            ("https://h/o/r", "https:ssh:file"),
            ("http://h/o/r", "https:ssh:file:http"),
            ("git://h/o/r", "https:ssh:file:git"),
            ("poc::anything", "https:ssh:file"),
            ("http::anything", "https:ssh:file"),
            ("ftp://h/o/r", "https:ssh:file"),
        ] {
            assert_eq!(transports(url), want, "{url}");
        }
    }
}
