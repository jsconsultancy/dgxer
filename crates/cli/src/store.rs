//! Where recipes come from: the built-in set compiled into `dgxer`, and the user's recipe directory
//! `${XDG_CONFIG_HOME:-~/.config}/dgxer/recipes/`. A user recipe with a built-in's name shadows the built-in.
//!
//! Three built-in recipes have an old and a new name ([`RENAMED`]). The old name is the recipe's key: it is what
//! [`RecipeFile::name`] and [`Resolved::name`] hold and what every file that dgxer writes says (run records, locks, logs,
//! settings files, units), so that a release before v1.11 finds them after a rollback. [`Names`] turns what a user types
//! into the key, and the key into the name that people see.

use crate::recipe::{RecipeFile, Resolved, merge};
use anyhow::{Context, Result, anyhow, bail};
use std::path::{Path, PathBuf};
use toml::Value;

/// The built-in recipes: (name, file text). The files live in the repository's `recipes/` directory.
pub const BUILTIN: &[(&str, &str)] = &[
    ("qwen4-nvfp4", include_str!("../../../recipes/qwen4-nvfp4.toml")),
    ("qwen38-fp4local", include_str!("../../../recipes/qwen38-fp4local.toml")),
    ("qwen4-nvfp4-1m", include_str!("../../../recipes/qwen4-nvfp4-1m.toml")),
    ("qwen4-bf16", include_str!("../../../recipes/qwen4-bf16.toml")),
    ("qwen4-fp4local", include_str!("../../../recipes/qwen4-fp4local.toml")),
    ("qwen38-nvfp4", include_str!("../../../recipes/qwen38-nvfp4.toml")),
];

/// The built-in recipes with a name from before v1.11: (old name, new name). Both work everywhere.
pub const RENAMED: &[(&str, &str)] = &[("qwen4", "qwen4-nvfp4"), ("qwen4-1m", "qwen4-nvfp4-1m"), ("qwen38", "qwen38-fp4local")];

/// The first release that knows the new names.
pub const RENAMED_IN: (u64, u64, u64) = (1, 11, 0);

/// The key of the recipe used when none is named.
pub const DEFAULT_RECIPE: &str = "qwen4";

/// The key of the built-in recipe `name`, whatever files the user has.
pub fn builtin_key(name: &str) -> &str {
    RENAMED.iter().find(|(_, new)| *new == name).map_or(name, |(old, _)| old)
}

/// The new name of the built-in recipe with this key, whatever files the user has.
pub fn builtin_shown(key: &str) -> &str {
    RENAMED.iter().find(|(old, _)| *old == key).map_or(key, |(_, new)| new)
}

/// Which of the [`RENAMED`] names the user has given to a recipe file of their own. Such a name means that file. It is
/// read from the file names alone, so `dgxer stop` works beside a recipe that does not parse.
#[derive(Debug, Clone, Default)]
pub struct Names {
    own: Vec<&'static str>,
}

impl Names {
    pub fn load(user: Option<&Path>) -> Names {
        let there = |n: &&'static str| user.is_some_and(|d| d.join(format!("{n}.toml")).is_file());
        Names { own: RENAMED.iter().flat_map(|(old, new)| [*old, *new]).filter(there).collect() }
    }

    /// The key of the recipe that a user calls `name`.
    pub fn key<'a>(&self, name: &'a str) -> &'a str {
        if self.own.contains(&name) { name } else { builtin_key(name) }
    }

    /// The name that people see for `key`: a built-in's new name, unless the user has a file with its old or new name.
    pub fn shown<'a>(&self, key: &'a str) -> &'a str {
        let new = builtin_shown(key);
        if self.own.iter().any(|n| *n == key || *n == new) { key } else { new }
    }

    /// The built-in recipes that go by their old name because the user has a recipe with the new one: (old, new).
    pub fn taken(&self) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
        RENAMED.iter().copied().filter(|(old, new)| self.own.contains(new) && !self.own.contains(old))
    }
}

/// The [`Names`] of the user who runs this command.
pub fn names() -> Names {
    Names::load(user_dir().as_deref())
}

/// The user's recipe directory: `$XDG_CONFIG_HOME/dgxer/recipes`, else `$HOME/.config/dgxer/recipes`.
pub fn user_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("dgxer").join("recipes"))
}

/// The `*.toml` files in `dir`, sorted.
fn toml_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .collect();
    paths.sort();
    Ok(paths)
}

/// One listed recipe.
#[derive(Debug, Clone)]
pub struct Entry {
    pub file: RecipeFile,
    /// The recipe shadows a built-in of the same name.
    pub shadows_builtin: bool,
}

/// Every recipe that can be named: built-ins first, then user recipes, which replace a built-in of the same name.
#[derive(Debug, Clone)]
pub struct Store {
    pub entries: Vec<Entry>,
    pub names: Names,
}

/// Puts the key in the place of a built-in recipe's own name and of its parent's.
fn to_key(f: &mut RecipeFile) {
    f.name = builtin_key(&f.name).to_string();
    let Some(t) = f.table.get_mut("recipe").and_then(Value::as_table_mut) else { return };
    for k in ["name", "extends"] {
        if let Some(Value::String(s)) = t.get_mut(k) {
            *s = builtin_key(s).to_string();
        }
    }
}

impl Store {
    /// Loads the built-ins and the recipes in `user` (a missing directory holds none). Every `*.toml` file there
    /// must parse and be named after its recipe.
    pub fn load(user: Option<&Path>) -> Result<Store> {
        let builtin: Vec<(String, String)> = BUILTIN.iter().map(|(n, t)| (n.to_string(), t.to_string())).collect();
        Self::load_with(&builtin, user)
    }

    /// As [`load`](Self::load), with the built-ins read from another source tree's `recipes/` directory instead of
    /// the ones compiled in (`dgxer update` compares two installed releases).
    pub fn load_tree(recipes: &Path, user: Option<&Path>) -> Result<Store> {
        let mut builtin = Vec::new();
        for p in toml_files(recipes)? {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
            builtin.push((stem, std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?));
        }
        if builtin.is_empty() {
            bail!("{} holds no recipe", recipes.display());
        }
        Self::load_with(&builtin, user)
    }

    fn load_with(builtin: &[(String, String)], user: Option<&Path>) -> Result<Store> {
        let mut entries: Vec<Entry> = Vec::new();
        for (name, text) in builtin {
            let mut f = RecipeFile::parse(text, "built-in", Some(name))?;
            to_key(&mut f);
            entries.push(Entry { file: f, shadows_builtin: false });
        }
        if let Some(dir) = user
            && dir.is_dir()
        {
            for p in toml_files(dir)? {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
                let text = std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
                let f = RecipeFile::parse(&text, &p.display().to_string(), Some(&stem))?;
                if let Some(i) = entries.iter().position(|e| e.file.name == f.name) {
                    entries[i] = Entry { file: f, shadows_builtin: true };
                } else {
                    entries.push(Entry { file: f, shadows_builtin: false });
                }
            }
        }
        Ok(Store { entries, names: Names::load(user) })
    }

    /// The recipe that a user calls `name`.
    pub fn find(&self, name: &str) -> Option<&RecipeFile> {
        let key = self.names.key(name);
        self.entries.iter().find(|e| e.file.name == key).map(|e| &e.file)
    }

    /// The user's recipes that extend a built-in by its new name, which a release before v1.11 does not know: (the
    /// file, the new name, the old name).
    pub fn extends_new_names(&self) -> Vec<(&str, &str, &str)> {
        let own = self.entries.iter().map(|e| &e.file).filter(|f| f.from != "built-in");
        own.filter_map(|f| f.extends().map(|p| (f.from.as_str(), p, self.names.key(p)))).filter(|(_, given, key)| given != key).collect()
    }

    /// Resolves recipe `name`: follows `extends` to the root, then merges root first.
    pub fn resolve(&self, name: &str) -> Result<Resolved> {
        let first = self.find(name).ok_or_else(|| anyhow!("no recipe named {name} (dgxer recipe list shows them)"))?;
        self.resolve_file(first)
    }

    /// Resolves a recipe file that may not be in the store (`dgxer recipe validate FILE`); its parents come from
    /// the store.
    pub fn resolve_file(&self, file: &RecipeFile) -> Result<Resolved> {
        let mut chain: Vec<&RecipeFile> = vec![file];
        let mut cur = file;
        while let Some(parent) = cur.extends() {
            let key = self.names.key(parent);
            if chain.iter().any(|f| f.name == key || f.name == parent) {
                let names: Vec<&str> = chain.iter().rev().map(|f| f.name.as_str()).collect();
                bail!("recipe {}: extends cycle: {} -> {parent}", file.name, names.join(" -> "));
            }
            cur = self.find(parent).ok_or_else(|| anyhow!("recipe {}: extends {parent}, which does not exist", cur.name))?;
            chain.push(cur);
        }
        chain.reverse();
        let mut r = merge(&chain)?;
        // A file from elsewhere has the name that stands in it.
        if self.find(&file.name).is_some_and(|f| f.from == file.from) {
            r.shown = self.names.shown(&r.name).to_string();
        }
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_parse_resolve_and_cross_check() {
        let s = Store::load(None).unwrap();
        for (name, _) in BUILTIN {
            let r = s.resolve(name).unwrap();
            r.check_cross().unwrap();
            assert_eq!((r.name.as_str(), r.shown.as_str()), (builtin_key(name), *name));
        }
        let bf = s.resolve("qwen4-bf16").unwrap();
        assert!(bf.experimental());
        assert_eq!(bf.chain, vec!["qwen4", "qwen4-bf16"]);
        assert_eq!(bf.str("prepare", "dense"), Some("bf16"));
        assert!(!s.resolve("qwen4").unwrap().experimental());
    }

    /// qwen4-1m is qwen4 with three serve settings changed: the same weights directory, checkpoint and build.
    #[test]
    fn the_1m_recipe_changes_three_serve_settings_only() {
        let s = Store::load(None).unwrap();
        let (base, long) = (s.resolve("qwen4").unwrap(), s.resolve("qwen4-1m").unwrap());
        for (k, v) in [("max_model_len", 1_048_576), ("kv_tokens", 1_200_000), ("prefill_quantum_ms", 500)] {
            assert_eq!(long.get("serve", k), Some(&toml::Value::Integer(v)), "{k}");
        }
        // The default recipe leaves the pacing off, and its context is unchanged.
        assert_eq!(base.get("serve", "prefill_quantum_ms"), None);
        assert_eq!(base.get("serve", "max_model_len"), Some(&toml::Value::Integer(262_144)));
        let own = toml::from_str::<toml::Table>(BUILTIN.iter().find(|b| b.0 == "qwen4-nvfp4-1m").unwrap().1).unwrap();
        assert_eq!(own.keys().collect::<Vec<_>>(), ["recipe", "serve"]);
        assert_eq!(own["serve"].as_table().unwrap().len(), 3);
    }

    /// The second checkpoint of each model changes the checkpoint and its weights directory only: the same build and
    /// the same serve settings. Every built-in recipe names the newest revision of its group.
    #[test]
    fn the_second_checkpoints_change_only_the_checkpoint() {
        let s = Store::load(None).unwrap();
        for (name, base) in [("qwen4-fp4local", "qwen4"), ("qwen38-nvfp4", "qwen38")] {
            let (r, b) = (s.resolve(name).unwrap(), s.resolve(base).unwrap());
            assert_eq!(r.serve(), b.serve(), "{name}: serve settings");
            assert_eq!(r.family().unwrap(), b.family().unwrap());
            for k in ["checkpoint", "out"] {
                assert_ne!(r.str("prepare", k), b.str("prepare", k), "{name}: prepare.{k}");
            }
            assert!(!r.accepts_revision(b.str("model", "revision").unwrap()));
        }
        for (name, _) in BUILTIN {
            let r = s.resolve(name).unwrap();
            let own = (r.str("model", "repo").unwrap(), r.str("model", "revision").unwrap());
            assert_eq!(crate::recipe::revision_group(own.1).unwrap()[0], own, "{name}");
        }
    }

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dgxer-store-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn user_recipes_shadow_and_extend() {
        let d = scratch("shadow");
        std::fs::write(d.join("qwen38.toml"), copy_of("qwen38", 131072)).unwrap();
        std::fs::write(d.join("long.toml"), "[recipe]\nname = \"long\"\nextends = \"qwen4\"\n[serve]\nkv_tokens = 1200000\n").unwrap();
        let s = Store::load(Some(&d)).unwrap();
        let e = s.entries.iter().find(|e| e.file.name == "qwen38").unwrap();
        assert!(e.shadows_builtin);
        assert_eq!(s.resolve("qwen38").unwrap().get("serve", "max_model_len"), Some(&toml::Value::Integer(131072)));
        let long = s.resolve("long").unwrap();
        assert_eq!(long.get("serve", "kv_tokens"), Some(&toml::Value::Integer(1_200_000)));
        assert_eq!(long.str("model", "family"), Some("qwen4"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The text of a built-in recipe that has no parent, under `name` and with another context.
    fn copy_of(name: &str, context: u32) -> String {
        let text = BUILTIN.iter().find(|b| b.0 == builtin_shown(builtin_key(name))).unwrap().1;
        let t = text.replace(&format!("name = \"{}\"", builtin_shown(builtin_key(name))), &format!("name = \"{name}\""));
        t.replace("max_model_len = 262144", &format!("max_model_len = {context}"))
    }

    fn context(s: &Store, name: &str) -> i64 {
        s.resolve(name).unwrap().get("serve", "max_model_len").unwrap().as_integer().unwrap()
    }

    /// The old and the new name are one recipe: the same key, settings, lock and chain.
    #[test]
    fn both_names_are_one_recipe() {
        let s = Store::load(None).unwrap();
        assert_eq!(s.entries.len(), BUILTIN.len());
        for (old, new) in RENAMED {
            let (a, b) = (s.resolve(old).unwrap(), s.resolve(new).unwrap());
            assert_eq!((a.name.as_str(), b.name.as_str(), a.shown.as_str(), b.shown.as_str()), (*old, *old, *new, *new));
            assert_eq!((&a.chain, &a.tables), (&b.chain, &b.tables));
            assert_eq!(a.str("recipe", "name"), Some(*old));
        }
        // The key of a recipe that a renamed one is the parent of is the old name too.
        assert_eq!(s.resolve("qwen4-nvfp4-1m").unwrap().chain, ["qwen4", "qwen4-1m"]);
        assert_eq!(s.resolve("qwen4-fp4local").unwrap().str("recipe", "extends"), Some("qwen4"));
        assert_eq!(s.resolve("qwen4-fp4local").unwrap().shown, "qwen4-fp4local");
    }

    /// The fingerprints that v1.10 and the first builds of v1.11 have for the built-in recipes. A lock file, an image and
    /// prepared weights are compared with them, so new names must not change one.
    #[test]
    fn the_new_names_change_no_fingerprint_and_no_file() {
        let s = Store::load(None).unwrap();
        let d = scratch("old-names");
        for (name, text) in BUILTIN {
            let mut t = text.to_string();
            for (old, new) in RENAMED {
                t = t.replace(&format!("name = \"{new}\"\n"), &format!("name = \"{old}\"\n")).replace(&format!("extends = \"{new}\"\n"), &format!("extends = \"{old}\"\n"));
            }
            std::fs::write(d.join(format!("{}.toml", builtin_key(name))), t).unwrap();
        }
        // A release from before the new names, as `dgxer update` reads it.
        let before = Store::load_tree(&d, None).unwrap();
        for (name, _) in BUILTIN {
            let (a, b) = (s.resolve(name).unwrap(), before.resolve(builtin_key(name)).unwrap());
            assert_eq!(a.tables, b.tables, "{name}");
            let lock = |r: &Resolved| crate::lock::lock_text(r, &Default::default()).unwrap();
            assert_eq!(lock(&a), lock(&b), "{name}");
        }
        let _ = std::fs::remove_dir_all(&d);
        // The first 16 digits of each fingerprint, as the dgxer of v1.10 prints them (`dgxer recipe lock`).
        for (key, build, prepare, start) in [
            ("qwen4", "a742caaa5b7ef083", "3279bbc08bc508c8", "75232594731aa328"),
            ("qwen4-1m", "a742caaa5b7ef083", "3279bbc08bc508c8", "d0d29fb93bbf8bd3"),
            ("qwen4-bf16", "a742caaa5b7ef083", "fa6f24d672cae1af", "fb852f74f0e862e1"),
            ("qwen4-fp4local", "a742caaa5b7ef083", "d8cede9c4210af7a", "75232594731aa328"),
            ("qwen38", "1ac997a523a59fea", "f244d5ac0a5c0efa", "31c41c923b020cc4"),
            ("qwen38-nvfp4", "1ac997a523a59fea", "08a86f7a7da9adae", "31c41c923b020cc4"),
        ] {
            let r = s.resolve(key).unwrap();
            for (stage, want) in [("build", build), ("prepare", prepare), ("start", start)] {
                assert_eq!(crate::lock::fingerprint(&r, stage, &[]).get(..16), Some(want), "{key}: {stage}");
            }
        }
    }

    /// A user's file with an old name replaces the built-in recipe under both names.
    #[test]
    fn a_users_file_with_an_old_name_shadows_under_both_names() {
        let d = scratch("old-own");
        std::fs::write(d.join("qwen4.toml"), copy_of("qwen4", 131072)).unwrap();
        std::fs::write(d.join("mine.toml"), "[recipe]\nname = \"mine\"\nextends = \"qwen4-nvfp4\"\n").unwrap();
        let s = Store::load(Some(&d)).unwrap();
        assert_eq!(s.entries.len(), BUILTIN.len() + 1);
        assert!(s.entries.iter().find(|e| e.file.name == "qwen4").unwrap().shadows_builtin);
        for n in ["qwen4", "qwen4-nvfp4", "mine", "qwen4-fp4local"] {
            assert_eq!(context(&s, n), 131072, "{n}");
        }
        // It is shown by the name that its owner gave it.
        assert_eq!(s.resolve("qwen4-nvfp4").unwrap().shown, "qwen4");
        assert_eq!(s.resolve("qwen38").unwrap().shown, "qwen38-fp4local");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A user's file that had a new name before dgxer did stays what it was, and changes no built-in recipe.
    #[test]
    fn a_users_file_with_a_new_name_is_its_own_recipe() {
        let d = scratch("new-own");
        std::fs::write(d.join("qwen4-nvfp4.toml"), "[recipe]\nname = \"qwen4-nvfp4\"\nextends = \"qwen4\"\n[serve]\nmax_model_len = 65536\n").unwrap();
        std::fs::write(d.join("mine.toml"), "[recipe]\nname = \"mine\"\nextends = \"qwen4-nvfp4\"\n").unwrap();
        let s = Store::load(Some(&d)).unwrap();
        assert_eq!(s.entries.len(), BUILTIN.len() + 2);
        assert!(s.entries.iter().all(|e| !e.shadows_builtin));
        for (n, want) in [("qwen4-nvfp4", 65536), ("mine", 65536), ("qwen4", 262144), (DEFAULT_RECIPE, 262144), ("qwen4-fp4local", 262144), ("qwen4-nvfp4-1m", 1048576)] {
            assert_eq!(context(&s, n), want, "{n}");
        }
        // The built-in recipe goes by its old name, so that a name shows one recipe only.
        assert_eq!((s.resolve("qwen4").unwrap().shown.as_str(), s.resolve("qwen4-nvfp4").unwrap().name.as_str()), ("qwen4", "qwen4-nvfp4"));
        assert_eq!(s.names.taken().collect::<Vec<_>>(), [("qwen4", "qwen4-nvfp4")]);
        assert!(s.extends_new_names().is_empty(), "both files name the user's own recipe, or an old name");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn files_that_an_older_release_cannot_read_are_found() {
        let d = scratch("extends-new");
        for (n, parent) in [("a", "qwen38-fp4local"), ("b", "qwen38"), ("c", "a")] {
            std::fs::write(d.join(format!("{n}.toml")), format!("[recipe]\nname = \"{n}\"\nextends = \"{parent}\"\n")).unwrap();
        }
        let s = Store::load(Some(&d)).unwrap();
        let a = d.join("a.toml").display().to_string();
        assert_eq!(s.extends_new_names(), [(a.as_str(), "qwen38-fp4local", "qwen38")]);
        assert_eq!(s.resolve("a").unwrap().serve(), s.resolve("b").unwrap().serve());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `dgxer stop` reads no recipe, so the names work beside a file that does not parse.
    #[test]
    fn names_need_no_readable_recipe() {
        let d = scratch("broken");
        std::fs::write(d.join("broken.toml"), "[recipe").unwrap();
        assert!(Store::load(Some(&d)).is_err());
        let n = Names::load(Some(&d));
        assert_eq!((n.key("qwen4-nvfp4"), n.key("qwen4"), n.key("other")), ("qwen4", "qwen4", "other"));
        assert_eq!((n.shown("qwen4"), n.shown("qwen4-nvfp4"), n.shown("qwen38-nvfp4")), ("qwen4-nvfp4", "qwen4-nvfp4", "qwen38-nvfp4"));
        assert_eq!(n.taken().count(), 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A file that extends the built-in recipe of its own name names itself, under either name.
    #[test]
    fn a_recipe_that_extends_itself_by_the_other_name_is_a_cycle() {
        for (name, parent) in [("qwen4", "qwen4"), ("qwen4", "qwen4-nvfp4"), ("qwen4-nvfp4", "qwen4-nvfp4")] {
            let d = scratch("self");
            std::fs::write(d.join(format!("{name}.toml")), format!("[recipe]\nname = \"{name}\"\nextends = \"{parent}\"\n")).unwrap();
            let e = Store::load(Some(&d)).unwrap().resolve(name).unwrap_err().to_string();
            assert!(e.contains("extends cycle"), "{name} extends {parent}: {e}");
            let _ = std::fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn cycles_and_missing_parents_are_errors() {
        let d = scratch("cycle");
        std::fs::write(d.join("a.toml"), "[recipe]\nname = \"a\"\nextends = \"b\"\n").unwrap();
        std::fs::write(d.join("b.toml"), "[recipe]\nname = \"b\"\nextends = \"a\"\n").unwrap();
        std::fs::write(d.join("c.toml"), "[recipe]\nname = \"c\"\nextends = \"nope\"\n").unwrap();
        let s = Store::load(Some(&d)).unwrap();
        assert!(s.resolve("a").unwrap_err().to_string().contains("extends cycle"));
        assert!(s.resolve("c").unwrap_err().to_string().contains("does not exist"));
        assert!(s.resolve("zzz").unwrap_err().to_string().contains("no recipe named zzz"));
        let _ = std::fs::remove_dir_all(&d);
    }
}
