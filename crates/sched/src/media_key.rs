//! Prompt ids for the prefix cache when a prompt holds pictures.
//!
//! Every token of a picture has the same id in the prompt, so two prompts with different pictures of one size have equal
//! ids. The cache must not take one for the other. The scheduler therefore gets other ids in those places: values above
//! every vocabulary, made from the picture's size and the SHA-256 of its bytes. The engine still gets the prompt's own ids.
//!
//! Eight tokens in a row carry 248 bits of the digest. The smallest picture has 64 tokens.

/// Set in every id made here. No vocabulary reaches it.
const MARK: u32 = 1 << 31;

/// A picture in a prompt: its `h * w` tokens from `start`, and the SHA-256 of what was decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PictureKey {
    pub start: usize,
    pub h: usize,
    pub w: usize,
    pub digest: [u8; 32],
}

/// `ids` with the places of `pictures` replaced. Text ids stay as they are, so a prompt without pictures is its own key.
pub fn cache_ids(ids: &[u32], pictures: &[PictureKey]) -> Vec<u32> {
    let mut out = ids.to_vec();
    for p in pictures {
        let n = (p.h * p.w).min(out.len().saturating_sub(p.start));
        for (k, slot) in out.iter_mut().skip(p.start).take(n).enumerate() {
            let word = match k {
                0 => p.h as u32,
                1 => p.w as u32,
                _ => {
                    let at = k % 8 * 4;
                    u32::from_le_bytes([p.digest[at], p.digest[at + 1], p.digest[at + 2], p.digest[at + 3]])
                }
            };
            *slot = MARK | word;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::RefPool;
    use crate::prefix::{PrefixCache, BLOCK, SNAP_EVERY};

    const PAD: u32 = 248_056;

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
        assert_eq!(cache_ids(&ids, &[]), ids);
        let out = cache_ids(&prompt(100, 500), &[key(100, 16, 16, 1)]);
        assert_eq!(out[..100], prompt(100, 500)[..100]);
        assert_eq!(out[356..], prompt(100, 500)[356..]);
        assert!(out[100..356].iter().all(|&t| t >= MARK));
    }

    #[test]
    fn a_picture_cut_by_the_end_of_the_ids_is_no_fault() {
        assert_eq!(cache_ids(&[PAD; 10], &[key(4, 16, 16, 1)]).len(), 10);
        assert_eq!(cache_ids(&[PAD; 3], &[key(4, 16, 16, 1)]), [PAD; 3]);
    }

    #[test]
    fn size_and_bytes_both_count() {
        let ids = prompt(0, 256);
        let a = cache_ids(&ids, &[key(0, 16, 16, 1)]);
        assert_eq!(a, cache_ids(&ids, &[key(0, 16, 16, 1)]));
        assert_ne!(a, cache_ids(&ids, &[key(0, 16, 16, 2)]));
        assert_ne!(a, cache_ids(&ids, &[key(0, 8, 32, 1)]));
        // Ten tokens in a row tell two digests apart, wherever they start.
        let b = cache_ids(&ids, &[key(0, 16, 16, 2)]);
        assert!((2..246).all(|i| a[i..i + 10] != b[i..i + 10]));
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
        let (one, two) = (cache_ids(&ids, &[key(at, 16, 16, 1)]), cache_ids(&ids, &[key(at, 16, 16, 2)]));
        assert_eq!(hit(&one, &one), 2 * SNAP_EVERY);
        assert_eq!(hit(&one, &two), SNAP_EVERY, "only the text before the picture");
        // The prompt's own ids would hit past a different picture: the fault that this module prevents.
        assert_eq!(hit(&ids, &ids), 2 * SNAP_EVERY);
    }
}
