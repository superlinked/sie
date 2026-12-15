use super::*;

#[test]
fn a_path_under_the_bound_is_extended_whole() {
    let path = "é".repeat(250);
    assert_eq!(
        extended_path(&path, |path| format!("{path}.abc")),
        Some(format!("{path}.abc"))
    );
}

#[test]
fn a_path_past_the_bound_is_cut_after_256_characters() {
    let path = "é".repeat(250);
    let joined = extended_path(&path, |path| format!("{path}.{}", "k".repeat(64)));
    assert_eq!(joined, Some(format!("{path}.kkkkk…")));
}

#[test]
fn a_cut_path_is_not_extended() {
    let cut = format!("{}…", "k".repeat(256));
    let mut joins = 0;
    assert_eq!(
        extended_path(&cut, |path| {
            joins += 1;
            format!("{path}.a")
        }),
        None
    );
    assert_eq!(joins, 0, "nothing is built past the bound");
}

#[test]
fn a_path_of_256_characters_keeps_every_character() {
    let path = "é".repeat(256);
    assert_eq!(path_tail(&path), path);
    assert_eq!(extended_path("", |_| path.clone()), Some(path));
}

#[test]
fn a_longer_path_keeps_its_last_256_characters() {
    let path = format!("{}{}", "a".repeat(100), "é".repeat(256));
    assert_eq!(path_tail(&path), format!("…{}", "é".repeat(256)));
}
