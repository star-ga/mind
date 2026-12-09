fn build(dir: &Path, s: &Scope, a: &Keys) -> Vec<Art> {
    let mut arts = Vec::new();
    let mut add = |form, prog: &str, body: &[u8], bytes: Vec<u8>, args: Vec<String>, stride| {
        assert_eq!(
            &bytes[..body.len()],
            body,
            "{form} {prog}: body is the plain twin"
        );
        arts.push(Art {
            form,
            prog: prog.to_string(),
            offsets: offsets(&bytes, body.len(), stride),
            body_len: body.len(),
            bytes,
            args,
        });
    };
    let o = |n: String| dir.join(n);
    let ev = |src: &str, n: String, extra: &[&str], env: &[(&str, String)]| {
        emit(src, "--emit-evidence", &o(n), extra, env)
    };
    for &i in &s.p {
        let src = P[i];
        let prev = o(format!("f2-{}.mic3", (i + 11) % 12));
        if !prev.exists() {
            ev(
                P[(i + 11) % 12],
                format!("f2-{}.mic3", (i + 11) % 12),
                &[],
                &[],
            );
        }
        let body = emit(src, "--emit-mic3", &o(format!("f1-{i}.mic3")), &[], &[]);
        let parent = ["--evidence-parent", prev.to_str().unwrap()];
        let n = i.to_string();
        let app = [
            "--evidence-attr",
            &format!("org.example.build_id={n}"),
            "--evidence-attr",
            &format!("org.example.ci.run=h5-{n}"),
        ]
        .map(String::from);
        let app: Vec<&str> = app.iter().map(String::as_str).collect();
        let none = Vec::new();
        add("f1", src, &body, body.clone(), none.clone(), false);
        add(
            "f2",
            src,
            &body,
            ev(src, format!("f2-{i}.mic3"), &[], &[]),
            none.clone(),
            false,
        );
        add(
            "f5",
            src,
            &body,
            ev(src, format!("f5-{i}.mic3"), &parent, &[]),
            none.clone(),
            false,
        );
        add(
            "f7",
            src,
            &body,
            ev(src, format!("f7-{i}.mic3"), &app, &[]),
            none.clone(),
            false,
        );
        if s.signed_p.contains(&i) {
            add(
                "f3",
                src,
                &body,
                ev(src, format!("f3-{i}.mic3"), &[], &a.env),
                pin(a),
                false,
            );
        }
        if s.sup_p.contains(&i) {
            add(
                "f5s",
                src,
                &body,
                ev(src, format!("f5s-{i}.mic3"), &parent, &a.env),
                pin(a),
                true,
            );
            add(
                "f7s",
                src,
                &body,
                ev(src, format!("f7s-{i}.mic3"), &app, &a.env),
                pin(a),
                true,
            );
        }
    }
    for (j, src) in C.iter().enumerate() {
        let body = emit(src, "--emit-mic3", &o(format!("c1-{j}.mic3")), &[], &[]);
        add(
            "f6",
            src,
            &body,
            ev(src, format!("f6-{j}.mic3"), &[], &[]),
            Vec::new(),
            false,
        );
        if s.sup_c.contains(&j) {
            add(
                "f6s",
                src,
                &body,
                ev(src, format!("f6s-{j}.mic3"), &[], &a.env),
                pin(a),
                true,
            );
        }
    }
    arts
}

fn report(path: &Path, args: &[String]) -> (Option<i32>, String) {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = verify(path, &args);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (
        out.status.code(),
        text.replace(path.to_str().unwrap(), "<A>"),
    )
}

/// The `--json` report. Application keys and receipt counts are printed only here.
fn json_report(path: &Path, args: &[String]) -> String {
    let mut args = args.to_vec();
    args.push("--json".to_string());
    report(path, &args).1
}

fn class_of(key: &[u8]) -> String {
    let k = String::from_utf8_lossy(key);
    match k.as_ref() {
        "evidence_chain.substrate" => "substrate".into(),
        "evidence_chain.toolchain" => "toolchain".into(),
        "evidence_chain.parent" => "parent".into(),
        "evidence_chain.collapse_receipts" => "receipt".into(),
        r if r.starts_with("evidence_chain.") || r.starts_with("signature.") => r.into(),
        _ => "app".into(),
    }
}

/// The decoded difference of an accepted change: field classes it touched.
fn classes(art: &Art, orig: &[Entry], changed: &[u8], off: usize) -> Vec<String> {
    if off < art.body_len {
        return vec!["body".into()];
    }
    let Some(map) = parse_map(changed, art.body_len) else {
        return vec!["unparsed".into()];
    };
    let mut seen: BTreeMap<String, ()> = BTreeMap::new();
    for e in orig.iter().chain(map.iter()) {
        let a = orig.iter().find(|x| x.key == e.key).map(|x| &x.val);
        let b = map.iter().find(|x| x.key == e.key).map(|x| &x.val);
        if a != b {
            seen.insert(class_of(&e.key), ());
        }
    }
    if seen.is_empty() {
        return vec!["none".into()];
    }
    seen.into_keys().collect()
}

/// The violations of `rows` under the listed set `listed`.
fn violations(rows: &[Accepted], listed: &[&str]) -> Vec<String> {
    let mut bad = Vec::new();
    for r in rows {
        let why = match r.form {
            "f1" if !r.unattested => Some("plain change accepted without `attested: no`"),
            "f1" => None,
            f if f.ends_with('s') || f == "f3" => Some("signed + pinned change accepted"),
            _ if r.classes.iter().any(|c| !listed.contains(&c.as_str())) => {
                Some("change outside the listed fields accepted")
            }
            _ if r.same_report && r.classes != ["receipt"] => {
                Some("accepted with a report identical to the original")
            }
            _ => None,
        };
        if let Some(why) = why {
            bad.push(format!(
                "{} {} off {} xor {:#04x} {:?}: {why}",
                r.form, r.prog, r.off, r.xor, r.classes
            ));
        }
    }
    bad
}

fn run(arts: &[Art], dir: &Path) -> (Vec<Accepted>, Vec<usize>) {
    let jobs: Vec<(usize, usize, u8)> = arts
        .iter()
        .enumerate()
        .flat_map(|(k, a)| {
            a.offsets
                .iter()
                .flat_map(move |&o| [(k, o, 0x01), (k, o, 0xFF)])
        })
        .collect();
    let origs: Vec<(Vec<Entry>, String, String)> = arts
        .iter()
        .enumerate()
        .map(|(k, a)| {
            let p = dir.join(format!("orig-{k}.mic3"));
            std::fs::write(&p, &a.bytes).unwrap();
            let (rc, text) = report(&p, &a.args);
            assert_eq!(
                rc,
                Some(0),
                "control: unchanged {} {} must verify\n{text}",
                a.form,
                a.prog
            );
            let map = if a.form == "f1" {
                Vec::new()
            } else {
                parse_map(&a.bytes, a.body_len).unwrap()
            };
            (map, text, json_report(&p, &a.args))
        })
        .collect();
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
    let results: Vec<(Vec<Accepted>, Vec<usize>, Vec<String>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..workers)
            .map(|w| {
                let (jobs, next, origs) = (&jobs, &next, &origs);
                sc.spawn(move || {
                    let path: PathBuf = dir.join(format!("w{w}.mic3"));
                    let (mut acc, mut runs, mut odd) =
                        (Vec::new(), vec![0usize; arts.len()], Vec::new());
                    while let Some(&(k, off, xor)) = jobs.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        let a = &arts[k];
                        let mut b = a.bytes.clone();
                        b[off] ^= xor;
                        std::fs::write(&path, &b).unwrap();
                        let (rc, text) = report(&path, &a.args);
                        runs[k] += 1;
                        match rc {
                            Some(1) => {}
                            Some(0) => acc.push(Accepted {
                                form: a.form,
                                prog: a.prog.clone(),
                                off,
                                xor,
                                classes: if a.form == "f1" {
                                    vec!["plain".into()]
                                } else {
                                    classes(a, &origs[k].0, &b, off)
                                },
                                same_report: text == origs[k].1
                                    && json_report(&path, &a.args) == origs[k].2,
                                unattested: text.contains("attested:         no"),
                            }),
                            other => odd.push(format!(
                                "{} {} off {off}: exit {other:?}\n{text}",
                                a.form, a.prog
                            )),
                        }
                    }
                    (acc, runs, odd)
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("sweep worker"))
            .collect()
    });
    let mut acc = Vec::new();
    let mut runs = vec![0usize; arts.len()];
    for (a, r, odd) in results {
        assert!(
            odd.is_empty(),
            "verify exited neither 0 nor 1: {}",
            odd.join("\n")
        );
        acc.extend(a);
        runs.iter_mut().zip(r).for_each(|(x, y)| *x += y);
    }
    (acc, runs)
}
