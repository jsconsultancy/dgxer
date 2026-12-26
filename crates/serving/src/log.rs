//! Log lines of the failure paths. `eprintln!` panics when the write fails (a full disk, a closed pipe) and waits when
//! a pipe's reader has stopped; on the way to an exit neither may happen.

use std::io::Write;

/// Writes `line` to standard error. A failed write is ignored.
pub(crate) fn say(line: &str) {
    say_to(&mut std::io::stderr(), line);
}

/// [`say`] on a thread of its own: the caller goes on at once, also when the write waits. Without a thread the line is lost.
pub(crate) fn say_aside(line: String) {
    let _ = std::thread::Builder::new().name("log".into()).spawn(move || say(&line));
}

fn say_to(out: &mut impl Write, line: &str) {
    // One write, so that lines of two threads do not mix.
    let _ = out.write_all(format!("{line}\n").as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Full;

    impl Write for Full {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::from(std::io::ErrorKind::StorageFull))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::from(std::io::ErrorKind::StorageFull))
        }
    }

    #[test]
    fn a_line_that_cannot_be_written_is_dropped() {
        say_to(&mut Full, "x");
        let mut out = Vec::new();
        say_to(&mut out, "one line");
        assert_eq!(out, b"one line\n");
    }
}
