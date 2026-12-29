//! Prompt ids for the prefix cache when a prompt holds pictures.
//!
//! Every token of a picture has the same id in the prompt, so two prompts with different pictures of one size have equal
//! ids. The cache must not take one for the other. The scheduler therefore gets other ids in those places: values above
//! every vocabulary, a number of its own for each picture ([`PictureNumbers`]). The engine still gets the prompt's own ids.
//!
//! Every token of a picture carries the whole number, so a block with a single row of a picture belongs to that picture
//! only. The cache compares blocks from the beginning of the prompt, so equal ids also mean equal places in the picture.

use std::collections::HashMap;

/// Set in every id made here. No vocabulary reaches it.
const MARK: u32 = 1 << 31;

/// How many pictures [`PictureNumbers`] remembers. At this many, a new one makes it forget the half that was not used for
/// longest. So a picture keeps its number while fewer than half as many other pictures, new or known, are used after it.
const KNOWN: usize = 1 << 16;

/// A picture in a prompt: its `h * w` tokens from `start`, and the SHA-256 of what was decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PictureKey {
    pub start: usize,
    pub h: usize,
    pub w: usize,
    pub digest: [u8; 32],
}

/// Gives every picture, by its size and digest, a number that no other picture gets while the server runs.
#[derive(Default)]
pub struct PictureNumbers {
    /// Each picture's number and when it was last asked for.
    known: HashMap<(usize, usize, [u8; 32]), (u32, u64)>,
    /// Never goes back: the cache or a running request can still hold any number given before.
    next: u32,
    clock: u64,
}

impl PictureNumbers {
    /// None: all 2^31 numbers are used up.
    fn of(&mut self, p: &PictureKey) -> Option<u32> {
        let id = (p.h, p.w, p.digest);
        self.clock += 1;
        if let Some((n, used)) = self.known.get_mut(&id) {
            *used = self.clock;
            return Some(*n);
        }
        if self.next >= MARK {
            return None;
        }
        // A forgotten picture gets a new number: the cache misses it once, and takes it for no other.
        if self.known.len() >= KNOWN {
            let mut used: Vec<u64> = self.known.values().map(|k| k.1).collect();
            let (_, &mut half, _) = used.select_nth_unstable(KNOWN / 2);
            self.known.retain(|_, k| k.1 >= half);
        }
        let n = self.next;
        self.next += 1;
        self.known.insert(id, (n, self.clock));
        Some(n)
    }

    /// `ids` with the places of `pictures` replaced. Text ids stay as they are, so a prompt without pictures is its own
    /// key. None: the numbers are used up.
    pub fn cache_ids(&mut self, ids: &[u32], pictures: &[PictureKey]) -> Option<Vec<u32>> {
        let mut out = ids.to_vec();
        for p in pictures {
            let n = self.of(p)?;
            out.iter_mut().skip(p.start).take(p.h * p.w).for_each(|t| *t = MARK | n);
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::RefPool;
    use crate::prefix::{PrefixCache, BLOCK, SNAP_EVERY};

    const PAD: u32 = 248_056;

    /// The keys that one server makes for these prompts, in this order.
    fn keys<const N: usize>(prompts: [(&[u32], PictureKey); N]) -> [Vec<u32>; N] {
        let mut numbers = PictureNumbers::default();
        prompts.map(|(ids, p)| numbers.cache_ids(ids, &[p]).unwrap())
    }

    fn key(start: usize, h: usize, w: usize, seed: u8) -> PictureKey {
        PictureKey { start, h, w, digest: std::array::from_fn(|i| seed.wrapping_mul(31).wrapping_add(i as u8 * 7)) }
    }

    /// `text` tokens, a picture of 16 x 16, then text up to `n`.
    fn prompt(text: usize, n: usize) -> Vec<u32> {
        (0..n).map(|i| if (text..text + 256).contains(&i) { PAD } else { i as u32 % 5000 }).collect()
    }

    #[test]
    fn text_keeps_its_ids() {
        let ids: Vec<u32> = (0..300).collect();
        assert_eq!(PictureNumbers::default().cache_ids(&ids, &[]).unwrap(), ids);
        let [out] = keys([(&prompt(100, 500), key(100, 16, 16, 1))]);
        assert_eq!(out[..100], prompt(100, 500)[..100]);
        assert_eq!(out[356..], prompt(100, 500)[356..]);
        assert!(out[100..356].iter().all(|&t| t >= MARK));
    }

    #[test]
    fn a_picture_cut_by_the_end_of_the_ids_is_no_fault() {
        let [cut, none] = keys([(&[PAD; 10], key(4, 16, 16, 1)), (&[PAD; 3], key(4, 16, 16, 1))]);
        assert_eq!((cut.len(), none), (10, vec![PAD; 3]));
    }

    #[test]
    fn size_and_bytes_both_count() {
        let ids = prompt(0, 256);
        let [a, again, bytes, size] = keys([(&ids, key(0, 16, 16, 1)), (&ids, key(0, 16, 16, 1)), (&ids, key(0, 16, 16, 2)), (&ids, key(0, 8, 32, 1))]);
        assert_eq!(a, again);
        // Every single token tells them apart.
        assert!((0..256).all(|i| a[i] != bytes[i] && a[i] != size[i] && bytes[i] != size[i]));
    }

    fn numbered(i: usize) -> PictureKey {
        PictureKey { start: 0, h: 8, w: 8, digest: std::array::from_fn(|k| i.to_le_bytes().get(k).copied().unwrap_or(0)) }
    }

    #[test]
    fn a_number_is_never_used_twice() {
        let mut n = PictureNumbers::default();
        let seen: std::collections::HashSet<u32> = (0..2 * KNOWN + 10).map(|i| n.of(&numbered(i)).unwrap()).collect();
        assert_eq!(seen.len(), 2 * KNOWN + 10, "also after pictures were forgotten");
        assert!(n.known.len() <= KNOWN);
        assert!(!seen.contains(&n.of(&numbered(0)).unwrap()), "a forgotten picture gets a new number");
    }

    /// A conversation sends its pictures again with every turn. They keep their numbers however many others come between.
    #[test]
    fn a_picture_in_use_keeps_its_number_when_the_table_is_full() {
        let mut n = PictureNumbers::default();
        let first = n.of(&numbered(0));
        for i in 1..3 * KNOWN {
            n.of(&numbered(i)).unwrap();
            if i % (KNOWN / 4) == 0 {
                assert_eq!(n.of(&numbered(0)), first, "after {i} others");
            }
        }
    }

    /// Known pictures that are used again count as well: after half a table of them, the next new picture makes the table
    /// forget this one, also within one prompt. It then gets a number that nothing had, and one use less keeps it.
    #[test]
    fn a_forgotten_picture_gets_a_new_number() {
        for (others, stays) in [(KNOWN / 2, false), (KNOWN / 2 - 1, true)] {
            let mut n = PictureNumbers::default();
            (0..KNOWN).for_each(|i| assert!(n.of(&numbered(i)).is_some()));
            let before = n.of(&numbered(0)).unwrap();
            (1..=others).for_each(|i| assert_eq!(n.of(&numbered(i)), Some(i as u32), "known"));
            let both = [numbered(KNOWN), PictureKey { start: 100, ..numbered(0) }];
            let key = n.cache_ids(&[PAD; 200], &both).unwrap();
            assert_eq!(key[0], MARK | KNOWN as u32);
            assert_eq!(key[100], MARK | if stays { before } else { KNOWN as u32 + 1 }, "{others} others and a new one");
        }
    }

    /// The numbers end without starting again: a new picture is refused, a known one keeps its number.
    #[test]
    fn the_last_number_is_followed_by_none() {
        let mut n = PictureNumbers { next: MARK - 1, ..Default::default() };
        assert_eq!(n.of(&numbered(1)), Some(MARK - 1));
        assert_eq!((n.of(&numbered(2)), n.of(&numbered(1)), n.of(&numbered(3))), (None, Some(MARK - 1), None));
        assert_eq!(n.cache_ids(&[PAD; 65], &[numbered(2)]), None);
        assert_eq!(n.cache_ids(&[PAD; 65], &[numbered(1)]).unwrap()[..64], [u32::MAX; 64]);
    }

    /// The cache hits for the same picture and stops before another one of the same size.
    #[test]
    fn the_cache_tells_pictures_apart() {
        let (n, at) = (3 * SNAP_EVERY, SNAP_EVERY + 100);
        let ids = prompt(at, n);
        let hit = |stored: &[u32], asked: &[u32]| {
            let (mut pages, mut snaps) = (RefPool::new(200), RefPool::new(4));
            let rows: Vec<u32> = (0..n / BLOCK).map(|_| pages.alloc().unwrap()).collect();
            let at: Vec<(usize, u32)> = (1..=2).map(|k| (k * SNAP_EVERY, snaps.alloc().unwrap())).collect();
            let mut c = PrefixCache::new();
            assert!(c.insert(stored, &rows, &at, &mut pages).is_empty());
            c.lookup(asked, &mut pages, &mut snaps).tokens
        };
        let [one, two] = keys([(&ids, key(at, 16, 16, 1)), (&ids, key(at, 16, 16, 2))]);
        assert_eq!(hit(&one, &one), 2 * SNAP_EVERY);
        assert_eq!(hit(&one, &two), SNAP_EVERY, "only the text before the picture");
        // The prompt's own ids would hit past a different picture: the fault that this module prevents.
        assert_eq!(hit(&ids, &ids), 2 * SNAP_EVERY);
    }

    /// Prompts with the same text and other pictures. No cached state and no page that holds a row of the one picture may
    /// serve the other, wherever the picture starts: neither what the second prompt restores, nor the pages of its own
    /// next turn. The picture that differs stands alone, has another size, or is behind or before one that both share.
    #[test]
    fn no_row_of_another_picture_is_served_at_any_start() {
        const N: usize = 3 * SNAP_EVERY;
        let shared = |start| key(start, 8, 8, 9);
        type Pair = fn(usize, &dyn Fn(usize) -> PictureKey) -> [Vec<PictureKey>; 2];
        let layouts: [(&str, Pair); 5] = [
            ("one size", |s, _| [vec![key(s, 16, 16, 1)], vec![key(s, 16, 16, 2)]]),
            ("one height", |s, _| [vec![key(s, 16, 16, 1)], vec![key(s, 16, 8, 2)]]),
            ("the same bytes in two sizes", |s, _| [vec![key(s, 16, 16, 1)], vec![key(s, 16, 8, 1)]]),
            ("side by side, the second differs", |s, same| [vec![same(s - 64), key(s, 16, 16, 1)], vec![same(s - 64), key(s, 16, 16, 2)]]),
            ("side by side, the first differs", |s, same| [vec![key(s, 8, 8, 1), same(s + 64)], vec![key(s, 8, 8, 2), same(s + 64)]]),
        ];
        let mut faults = Vec::new();
        for (name, pair) in layouts {
            let (mut states, mut rows) = (Vec::new(), Vec::new());
            for start in (SNAP_EVERY - 70..=SNAP_EVERY + 70).chain(2 * SNAP_EVERY - 70..=2 * SNAP_EVERY + 70) {
                let mut numbers = PictureNumbers::default();
                let [a, b] = pair(start, &shared).map(|pictures| {
                    let inside = |i: &usize| pictures.iter().any(|p| (p.start..p.start + p.h * p.w).contains(i));
                    let ids: Vec<u32> = (0..N).map(|i| if inside(&i) { PAD } else { i as u32 % 5000 }).collect();
                    numbers.cache_ids(&ids, &pictures).unwrap()
                });
                let (mut pages, mut snaps) = (RefPool::new(400), RefPool::new(8));
                let mut c = PrefixCache::new();
                let add = |c: &mut PrefixCache, p: &[u32], pages: &mut RefPool, snaps: &mut RefPool| {
                    let own: Vec<u32> = (0..N / BLOCK).map(|_| pages.alloc().unwrap()).collect();
                    let at: Vec<(usize, u32)> = (1..=2).map(|k| (k * SNAP_EVERY, snaps.alloc().unwrap())).collect();
                    snaps.release_all(&c.insert(p, &own, &at, pages));
                    own
                };
                let first = add(&mut c, &a, &mut pages, &mut snaps);
                let hit = c.lookup(&b, &mut pages, &mut snaps);
                if hit.tokens > start {
                    states.push((start, hit.tokens));
                }
                // The second prompt is read cold and cached beside the first. Then its conversation goes on.
                add(&mut c, &b, &mut pages, &mut snaps);
                let next: Vec<u32> = b.iter().copied().chain([7; 100]).collect();
                let hit = c.lookup(&next, &mut pages, &mut snaps);
                assert_eq!(hit.tokens, 2 * SNAP_EVERY, "{name}, start {start}: the same pictures again still hit");
                let foreign = hit.pages.iter().enumerate().filter(|&(k, p)| (k + 1) * BLOCK > start && first.contains(p)).count();
                if foreign > 0 {
                    rows.push(start);
                }
            }
            if !states.is_empty() || !rows.is_empty() {
                faults.push(format!("{name}: states of the other picture (start, tokens) {states:?}, pages of it at starts {rows:?}"));
            }
        }
        assert!(faults.is_empty(), "{}", faults.join("\n"));
    }
}
