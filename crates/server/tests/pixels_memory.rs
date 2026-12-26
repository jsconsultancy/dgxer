//! The memory one picture takes, by format, at the default output limit and at the largest size the
//! server accepts. The table in the module docs of `pixels` comes from this test.
//!
//! At the output limit, 4096x4096, the two steps a request runs are measured: `resized_rgb`, then
//! `patches_bf16`.
//!
//! The largest picture is 13377x13377 (the largest square within `vision::MAX_SOURCE_PIXELS`).
//! Decoding it takes up to 2.6 GiB. `memory_of_the_largest_pictures_at_their_size` measures that directly, for three
//! pictures. `memory_of_the_largest_pictures` covers every kind and stays below 2 GiB of its own this way:
//!
//! * Decoding is measured for each format, in the kind that costs most, at two smaller sides. It is
//!   a fixed part plus a part per pixel, and the line through the two points gives the largest side.
//! * The second stage, `patches_from_rgb`, is measured at the largest side itself.
//! * At the smaller sides, the whole of `preprocess` must take what the larger of its two stages
//!   takes, so the largest side's figure is the larger of the two numbers above.
//!
//! The count is of heap bytes asked for and not yet freed, in the whole process, above what was held
//! before the call, so the file's own bytes are not in it. A `realloc` counts the old and the new
//! block. The test is ignored: it allocates more than 1 GiB.

use std::alloc::{GlobalAlloc, Layout, System};
use std::borrow::Cow;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Barrier, Mutex};

use dgx_server::api::DEFAULT_MAX_BODY_BYTES;
use dgx_server::pixels::{DecodePool, ImageSpec, Rgb, decode_bytes_bound, decode_rgb, exif_orientation, patches_bf16, patches_from_rgb, preprocess, resized_rgb};
use dgx_server::vision::testing::data_uri;
use dgx_server::vision::{self, VisionConfig};

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// The system allocator, counting the heap bytes held and the most ever held.
struct Counting;

fn took(bytes: usize) {
    PEAK.fetch_max(LIVE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
}

// SAFETY: every call is passed on to the system allocator unchanged. `realloc` keeps its default,
// which allocates, copies and frees, so both blocks are counted while both live.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        took(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        took(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The most bytes held during `work`, above what was held before it.
fn peak_of<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let result = work();
    (result, PEAK.load(Relaxed) - before)
}

/// The largest side, and the two the decoding is measured at; all leave the same remainder by the
/// block sizes of the formats (8 and 16).
const LARGEST: u32 = 13_377;
const SIDES: [u32; 2] = [4_097, 6_689];
const MIB: usize = 1 << 20;

/// An EXIF block (big-endian TIFF) whose one entry is orientation 6: the decoded picture is turned,
/// which takes a second copy of it.
const EXIF_6: &[u8] = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";

/// A byte of picture data that differs along both axes.
fn sample(i: usize) -> u8 {
    (i / 97 + i / 709_001) as u8
}

fn pixels(side: u32) -> usize {
    side as usize * side as usize
}

fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |mut c, &b| {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
        }
        c
    })
}

fn png_chunk(name: &[u8], body: &[u8]) -> Vec<u8> {
    let named = [name, body].concat();
    [(body.len() as u32).to_be_bytes().to_vec(), named.clone(), crc32(&named).to_be_bytes().to_vec()].concat()
}

/// The body of an `iCCP` chunk whose colour profile inflates to 16 bytes for each of `pixels`, which is what the
/// decoder's memory limit leaves room for. The server applies no profile, so none of it may be held.
fn profile(pixels: usize) -> Vec<u8> {
    // The compressed stream is the image data of a black picture of the profile's size.
    const ROW: usize = 1 << 16;
    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, ROW as u32, (16 * pixels / ROW).max(1) as u32);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header().unwrap();
    let mut stream = writer.stream_writer().unwrap();
    let row = vec![0u8; ROW];
    for _ in 0..(16 * pixels / ROW).max(1) {
        stream.write_all(&row).unwrap();
    }
    stream.finish().unwrap();
    writer.finish().unwrap();
    // The profile's name, its end, and the compression method.
    let mut body = b"p\0\0".to_vec();
    let mut at = 8;
    while at < png.len() {
        let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
        if &png[at + 4..at + 8] == b"IDAT" {
            body.extend_from_slice(&png[at + 8..at + 8 + len]);
        }
        at += 12 + len;
    }
    body
}

/// 16-bit RGBA with an EXIF orientation and a colour profile: 8 bytes a pixel out of the decoder.
fn png_rgba16(side: u32) -> Vec<u8> {
    png_rgba16_of(side, side)
}

fn png_rgba16_of(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Sixteen);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header().unwrap();
    let mut stream = writer.stream_writer().unwrap();
    let mut row = vec![0u8; width as usize * 8];
    // The file is made small on purpose, so that it passes the server's limit for a request's body: every row is the
    // same. What a decoder holds does not depend on the content.
    for (i, v) in row.iter_mut().enumerate() {
        *v = sample(i);
    }
    for _ in 0..height {
        stream.write_all(&row).unwrap();
    }
    stream.finish().unwrap();
    writer.finish().unwrap();
    // After the signature and IHDR.
    let extra = [png_chunk(b"iCCP", &profile(width as usize * height as usize)), png_chunk(b"eXIf", EXIF_6)].concat();
    out.splice(33..33, extra);
    out
}

/// The same picture interlaced (Adam7). The encoder cannot write that, so the seven passes go into
/// uncompressed deflate blocks here.
fn png_rgba16_interlaced(side: u32) -> Vec<u8> {
    let n = side as usize;
    let mut raw = Vec::with_capacity(8 * pixels(side) + 4 * n);
    for (x0, y0, dx, dy) in [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)] {
        for y in (y0..n).step_by(dy) {
            // No filter.
            raw.push(0);
            for x in (x0..n).step_by(dx) {
                raw.extend_from_slice(&[sample((y * n + x) * 8); 8]);
            }
        }
    }
    let mut zlib = vec![0x78, 0x01];
    let blocks = raw.len().div_ceil(0xFFFF);
    for (i, block) in raw.chunks(0xFFFF).enumerate() {
        zlib.push(u8::from(i + 1 == blocks));
        zlib.extend_from_slice(&(block.len() as u16).to_le_bytes());
        zlib.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    let (a, b) = raw.chunks(5_000).fold((1u32, 0u32), |(mut a, mut b), part| {
        for &x in part {
            a += u32::from(x);
            b += a;
        }
        (a % 65_521, b % 65_521)
    });
    zlib.extend_from_slice(&(b << 16 | a).to_be_bytes());
    drop(raw);
    let header = [side.to_be_bytes().as_slice(), &side.to_be_bytes(), &[16, 6, 0, 0, 1]].concat();
    let png = b"\x89PNG\r\n\x1a\n".to_vec();
    [png, png_chunk(b"IHDR", &header), png_chunk(b"eXIf", EXIF_6), png_chunk(b"IDAT", &zlib), png_chunk(b"IEND", &[])].concat()
}

fn segment(b: &mut Vec<u8>, code: u8, body: &[u8]) {
    b.extend_from_slice(&[0xFF, code]);
    b.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    b.extend_from_slice(body);
}

/// A JPEG of `components` without subsampling, with an EXIF orientation; all its coefficients are
/// zero. A progressive one has a single DC scan, and the decoder holds every coefficient of the
/// picture until the end. Four components are CMYK (an Adobe marker with transform 0).
fn jpeg(side: u32, components: u8, progressive: bool) -> Vec<u8> {
    let mut b = vec![0xFF, 0xD8];
    segment(&mut b, 0xE1, &[b"Exif\0\0".as_slice(), EXIF_6].concat());
    if components == 4 {
        segment(&mut b, 0xEE, b"Adobe\0\x64\0\0\0\0\0");
    }
    let mut quant = vec![8u8; 65];
    quant[0] = 0;
    segment(&mut b, 0xDB, &quant);
    let mut frame = vec![8];
    frame.extend_from_slice(&(side as u16).to_be_bytes());
    frame.extend_from_slice(&(side as u16).to_be_bytes());
    frame.push(components);
    (1..=components).for_each(|id| frame.extend_from_slice(&[id, 0x11, 0]));
    segment(&mut b, if progressive { 0xC2 } else { 0xC0 }, &frame);
    // DC: twelve 4-bit codes, category n is code n. AC: one 1-bit code, end of block.
    let mut dc = vec![0u8; 17];
    dc[4] = 12;
    dc.extend(0..12u8);
    segment(&mut b, 0xC4, &dc);
    let mut ac = vec![0u8; 18];
    ac[0] = 0x10;
    ac[1] = 1;
    segment(&mut b, 0xC4, &ac);
    let mut scan = vec![components];
    (1..=components).for_each(|id| scan.extend_from_slice(&[id, 0]));
    scan.extend_from_slice(&[0, if progressive { 0 } else { 63 }, 0]);
    segment(&mut b, 0xDA, &scan);
    // Every block: DC category 0 (four zero bits), and in a baseline scan the end of block (one).
    let blocks = (side.div_ceil(8) as usize).pow(2) * usize::from(components);
    let bits = blocks * if progressive { 4 } else { 5 };
    b.resize(b.len() + bits / 8, 0);
    if !bits.is_multiple_of(8) {
        // Padded with ones.
        b.push(0xFF >> (bits % 8));
    }
    b.extend_from_slice(&[0xFF, 0xD9]);
    b
}

/// A full-screen interlaced frame with a transparent colour.
fn gif_file(side: u32) -> Vec<u8> {
    let n = side as u16;
    let mut out = Vec::new();
    let mut encoder = gif::Encoder::new(&mut out, n, n, &[0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]).unwrap();
    let indices: Vec<u8> = (0..pixels(side)).map(|i| sample(i) % 4).collect();
    let frame = gif::Frame {
        width: n,
        height: n,
        buffer: Cow::Owned(indices),
        transparent: Some(3),
        interlaced: true,
        ..gif::Frame::default()
    };
    encoder.write_frame(&frame).unwrap();
    drop(encoder);
    out
}

/// A still WebP with alpha and an EXIF orientation.
fn webp(side: u32, lossy: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = image_webp::WebPEncoder::new(&mut out);
    let mut params = image_webp::EncoderParams::default();
    params.use_lossy = lossy;
    params.lossy_quality = 70;
    encoder.set_params(params);
    encoder.set_exif_metadata(EXIF_6.to_vec());
    // Every row the same, for a small file, as in the PNG.
    let rgba: Vec<u8> = (0..4 * pixels(side)).map(|i| sample(i % (4 * side as usize))).collect();
    encoder.encode(&rgba, side, side, image_webp::ColorType::Rgba8).unwrap();
    out
}

fn riff_chunk(name: &[u8], data: &[u8]) -> Vec<u8> {
    let mut c = name.to_vec();
    c.extend_from_slice(&(data.len() as u32).to_le_bytes());
    c.extend_from_slice(data);
    c.resize(c.len() + (data.len() & 1), 0);
    c
}

/// The picture chunks of a still picture as the one frame of an animation with alpha and an EXIF
/// orientation.
fn animated(side: u32, lossy: bool, names: &[&[u8]]) -> Vec<u8> {
    let still = webp(side, lossy);
    let chunk = |name: &[u8]| {
        let mut at = 12;
        loop {
            let len = u32::from_le_bytes(still[at + 4..at + 8].try_into().unwrap()) as usize;
            if &still[at..at + 4] == name {
                return &still[at..at + 8 + len + (len & 1)];
            }
            at += 8 + len + (len & 1);
        }
    };
    let le24 = |v: u32| v.to_le_bytes()[..3].to_vec();
    // The canvas, with the flags for alpha, EXIF and animation; then the frame: position, size, duration.
    let header = [vec![0x1A, 0, 0, 0], le24(side - 1), le24(side - 1)].concat();
    let mut frame = [le24(0), le24(0), le24(side - 1), le24(side - 1), le24(100), vec![0]].concat();
    names.iter().for_each(|name| frame.extend_from_slice(chunk(name)));
    let body = [
        b"WEBP".to_vec(),
        riff_chunk(b"VP8X", &header),
        riff_chunk(b"ANIM", &[0; 6]),
        riff_chunk(b"ANMF", &frame),
        riff_chunk(b"EXIF", EXIF_6),
    ]
    .concat();
    riff_chunk(b"RIFF", &body)
}

/// A picture to measure: its format, its kind, how to make it at a side, and the MiB the module docs
/// give for decoding it at the largest side.
struct Case {
    format: &'static str,
    kind: &'static str,
    make: fn(u32) -> Vec<u8>,
    documented: usize,
    /// The MiB the module docs give for a picture of the output limit, as a request takes it.
    at_limit: usize,
}

/// The side of a picture of exactly the default output limit, 16777216 pixels.
const LIMIT_SIDE: u32 = 4_096;

/// The most bytes held while a request's two steps run on a picture: [`resized_rgb`], then
/// [`patches_bf16`] with the resized pixels held.
fn as_a_request(data: &[u8], spec: &ImageSpec) -> usize {
    let (patches, held) = peak_of(|| {
        let rgb = resized_rgb(data, spec)?;
        let patches = patches_bf16(&rgb.data, rgb.width, rgb.height)?;
        Ok::<_, String>((rgb, patches))
    });
    assert!(!patches.unwrap().1.is_empty());
    held
}

const CASES: &[Case] = &[
    Case { format: "PNG", kind: "16-bit RGBA, turned", make: png_rgba16, documented: 1879, at_limit: 240 },
    Case { format: "PNG", kind: "16-bit RGBA interlaced, turned", make: png_rgba16_interlaced, documented: 1879, at_limit: 240 },
    Case { format: "JPEG", kind: "progressive CMYK, turned", make: |s| jpeg(s, 4, true), documented: 2649, at_limit: 249 },
    Case { format: "JPEG", kind: "progressive colour, turned", make: |s| jpeg(s, 3, true), documented: 1602, at_limit: 240 },
    Case { format: "JPEG", kind: "baseline CMYK, turned", make: |s| jpeg(s, 4, false), documented: 1196, at_limit: 240 },
    Case { format: "GIF", kind: "interlaced, transparent", make: gif_file, documented: 683, at_limit: 240 },
    Case { format: "WebP", kind: "lossless with alpha, turned", make: |s| webp(s, false), documented: 1195, at_limit: 240 },
    Case { format: "WebP", kind: "lossy with alpha, turned", make: |s| webp(s, true), documented: 1793, at_limit: 240 },
    Case { format: "WebP", kind: "animated, lossy with alpha", make: |s| animated(s, true, &[b"ALPH", b"VP8 "]), documented: 2048, at_limit: 240 },
    Case { format: "WebP", kind: "animated, lossless", make: |s| animated(s, false, &[b"VP8L"]), documented: 2048, at_limit: 240 },
];
/// The MiB the module docs give for the second stage at the largest side.
const DOCUMENTED_SECOND_STAGE: usize = 717;

/// `patches_from_rgb` for a square of `side`, the decoded picture included, as `preprocess` holds it.
fn second_stage(side: u32, max_pixels: u64) -> usize {
    let (patches, held) = peak_of(|| {
        let image = Rgb { width: side as usize, height: side as usize, data: (0..3 * pixels(side)).map(sample).collect() };
        patches_from_rgb(image, vision::min_pixels(), max_pixels)
    });
    assert!(!patches.unwrap().data.is_empty());
    held
}

/// Whether `bytes` is within 1% of `documented` MiB.
fn close(bytes: f64, documented: usize) -> bool {
    (bytes / MIB as f64 - documented as f64).abs() <= documented as f64 / 100.0
}

/// Two of the costliest pictures, progressive CMYK JPEG, given to a pool of two slots at once: without a byte budget
/// that holds them back, and with one as the server's pool has it, the bound of one picture. At the largest side the
/// two would take 5 GiB, so it runs at the two smaller sides and takes the line through them, as above.
fn two_at_once(largest: ImageSpec) {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
    let mut took = [[0usize; 2]; 2];
    for (k, &side) in SIDES.iter().enumerate() {
        let data: Arc<[u8]> = jpeg(side, 4, true).into();
        let spec = ImageSpec { width: side, height: side, ..largest };
        for (budget, took) in [u64::MAX, decode_bytes_bound(&spec).unwrap()].into_iter().zip(&mut took) {
            // With no budget in the way, both start together: each waits in the watch for the other.
            let together = Arc::new(Barrier::new(2));
            let pool = DecodePool::watched(2, move |_| {
                if budget == u64::MAX {
                    together.wait();
                }
            })
            .budget(budget);
            let (results, held) = peak_of(|| runtime.block_on(async { tokio::join!(pool.resize(data.clone(), spec), pool.resize(data.clone(), spec)) }));
            assert!(results.0.is_ok() && results.1.is_ok());
            took[k] = held;
        }
    }
    let [a, b] = SIDES.map(|side| pixels(side) as f64);
    for (name, took) in ["no byte budget", "the pool's byte budget"].into_iter().zip(took) {
        let per_pixel = (took[1] as f64 - took[0] as f64) / (b - a);
        let at_largest = took[0] as f64 + per_pixel * (pixels(LARGEST) as f64 - a);
        println!(
            "two progressive CMYK JPEGs, {name}: {} MiB at {}, {} MiB at {}, so {:.0} MiB at {LARGEST}",
            took[0].div_ceil(MIB),
            SIDES[0],
            took[1].div_ceil(MIB),
            SIDES[1],
            at_largest / MIB as f64
        );
    }
}

/// The most memory this process has held in RAM, in MiB.
fn peak_resident() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:")).expect("no VmHWM");
    line.trim().trim_end_matches(" kB").parse::<usize>().unwrap() / 1024
}

/// The tests here count one allocator and one resident peak, so they run one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// A small picture of the same make as the large one below, run by default: the decoder holds its 8 bytes a pixel and
/// the 3 of the result, and nothing for the colour profile.
#[test]
fn a_colour_profile_takes_no_memory() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    const SIDE: u32 = 1024;
    let data = png_rgba16(SIDE);
    let spec = ImageSpec { width: SIDE, height: SIDE, min_pixels: vision::min_pixels(), max_pixels: vision::DEFAULT_MAX_IMAGE_PIXELS };
    let (rgb, held) = peak_of(|| decode_rgb(&data, &spec));
    assert!(rgb.is_ok(), "{:?}", rgb.err());
    assert!(held < 12 * pixels(SIDE), "{held} bytes held for a picture of {SIDE} x {SIDE}");
}

/// The largest file a request's body can carry as base64, less a margin for the rest of the body.
const MAX_FILE: usize = DEFAULT_MAX_BODY_BYTES / 4 * 3 - MIB;

/// A 64x64 PNG with `extra` chunks after its header.
fn small_png(extra: &[u8]) -> Vec<u8> {
    let mut out = png_rgba16_of(64, 64);
    out.splice(33..33, extra.iter().copied());
    out
}

/// A 64x64 JPEG with `extra` segments after its start.
fn small_jpeg(extra: &[u8]) -> Vec<u8> {
    let mut out = jpeg(64, 3, false);
    out.splice(2..2, extra.iter().copied());
    out
}

/// APP segments of `code` holding `total` bytes or a little more, each `head` and filler; `number` writes a segment's
/// own fields into its head.
fn segments(code: u8, head: &[u8], total: usize, number: impl Fn(usize, &mut Vec<u8>)) -> Vec<u8> {
    const BODY: usize = 0xFFFF - 2;
    let mut out = Vec::new();
    for i in 0..total.div_ceil(BODY) {
        let mut body = head.to_vec();
        number(i, &mut body);
        body.resize(BODY, 0x20);
        segment(&mut out, code, &body);
    }
    out
}

/// A 64x64 GIF with application extensions of the given names before its frame, each `bytes` of sub-blocks.
fn small_gif(extensions: &[&[u8; 11]], bytes: usize) -> Vec<u8> {
    let mut out = gif_file(64);
    let mut extra = Vec::new();
    for name in extensions {
        extra.extend_from_slice(&[0x21, 0xFF, 11]);
        extra.extend_from_slice(*name);
        for _ in 0..bytes / 256 {
            extra.push(255);
            extra.extend_from_slice(&[0x20; 255]);
        }
        extra.push(0);
    }
    // After the signature, the screen and its four colours.
    out.splice(25..25, extra);
    out
}

/// A 64x64 animated PNG: the picture as its first frame, and as many further frames after it as a body carries. The
/// decoder stops after the first, so the further ones need no true sequence numbers or data.
fn animated_png() -> Vec<u8> {
    let control = png_chunk(b"fcTL", &[[0u32, 64, 64, 0, 0].map(u32::to_be_bytes).concat(), vec![0, 1, 0, 1, 0, 0]].concat());
    let mut out = small_png(&[png_chunk(b"acTL", &[2u32, 0].map(u32::to_be_bytes).concat()), control.clone()].concat());
    let further = [control, png_chunk(b"fdAT", &[0; 8])].concat();
    let end = out.len() - 12;
    out.splice(end..end, further.repeat(MAX_FILE / further.len()));
    out
}

/// The 64x64 GIF with its one frame as many times as a body carries.
fn many_frames_gif() -> Vec<u8> {
    let mut out = gif_file(64);
    // The frame lies between the palette and the trailer.
    let end = out.len() - 1;
    let frame = out[25..end].to_vec();
    out.splice(end..end, frame.repeat(MAX_FILE / frame.len()));
    out
}

/// A 64x64 animated WebP with `extra` chunks at its end.
fn small_webp(extra: &[u8]) -> Vec<u8> {
    let mut out = animated(64, true, &[b"ALPH", b"VP8 "]);
    out.extend_from_slice(extra);
    let size = (out.len() as u32 - 8).to_le_bytes();
    out[4..8].copy_from_slice(&size);
    out
}

/// What a file holds besides its pixels takes no memory beyond the picture's charge: for each format, the kinds a
/// decoder could keep or unpack, in a file as large as a request carries, on a picture so small that its charge is
/// little more than [`decode_bytes_bound`]'s fixed part.
#[test]
fn metadata_takes_no_memory_beyond_the_charge() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let many = |chunk: Vec<u8>| chunk.repeat(MAX_FILE / chunk.len());
    let filler = |head: &[u8]| {
        let mut body = head.to_vec();
        body.resize(MAX_FILE, 0x20);
        body
    };
    let ifd = [b"Exif\0\0".as_slice()].concat();
    let xmp_part: &[u8] = b"http://ns.adobe.com/xmp/extension/\x000123456789ABCDEF0123456789ABCDEF";
    let cases: Vec<(&str, &str, Vec<u8>)> = vec![
        ("png", "many text chunks", small_png(&many(png_chunk(b"tEXt", b"k\0")))),
        ("png", "one compressed text chunk", small_png(&png_chunk(b"zTXt", &filler(b"k\0\0")))),
        ("png", "one international text chunk", small_png(&png_chunk(b"iTXt", &filler(b"k\0\0\0\0\0")))),
        ("png", "one EXIF chunk", small_png(&png_chunk(b"eXIf", &filler(EXIF_6)))),
        ("png", "many private chunks", small_png(&many(png_chunk(b"prVt", b"")))),
        ("png", "many animation frames", animated_png()),
        ("gif", "many frames", many_frames_gif()),
        ("jpeg", "a colour profile", small_jpeg(&segments(0xE2, b"ICC_PROFILE\0", 255 * 65_519, |i, b| b.extend_from_slice(&[i as u8 + 1, 255])))),
        ("jpeg", "a colour profile and extended XMP", small_jpeg(&[
            segments(0xE2, b"ICC_PROFILE\0", 255 * 65_519, |i, b| b.extend_from_slice(&[i as u8 + 1, 255])),
            segments(0xE1, xmp_part, 15 * MIB, |i, b| {
                b.extend_from_slice(&(16 * MIB as u32).to_be_bytes());
                b.extend_from_slice(&(i as u32 * 65_458).to_be_bytes());
            }),
        ]
        .concat())),
        ("jpeg", "a split EXIF block", small_jpeg(&segments(0xE1, &ifd, MAX_FILE - MIB, |_, _| {}))),
        ("jpeg", "comments", small_jpeg(&segments(0xFE, b"", MAX_FILE - MIB, |_, _| {}))),
        ("gif", "XMP and a colour profile", small_gif(&[b"XMP DataXMP", b"ICCRGBG1012"], 15 * MIB)),
        ("gif", "comments as other extensions", small_gif(&[b"NOTHING1.00"], MAX_FILE - MIB)),
        ("webp", "EXIF", small_webp(&riff_chunk(b"EXIF", &filler(EXIF_6)))),
        ("webp", "XMP", small_webp(&riff_chunk(b"XMP ", &filler(b"<x/>")))),
        ("webp", "a colour profile", small_webp(&riff_chunk(b"ICCP", &filler(b"")))),
        ("webp", "many private chunks", small_webp(&many(riff_chunk(b"prVt", b"")))),
        ("webp", "many frames", small_webp(&many(riff_chunk(b"ANMF", &[0; 24])))),
    ];
    let spec = ImageSpec { width: 64, height: 64, min_pixels: vision::min_pixels(), max_pixels: vision::DEFAULT_MAX_IMAGE_PIXELS };
    let charge = usize::try_from(decode_bytes_bound(&spec).unwrap()).unwrap();
    // Two kinds are kept up to the decoder's own limit, and neither crate can be told to skip them: a GIF's profile and
    // XMP, and a PNG's EXIF chunk, buffered before it is refused. Such a decode can hold up to this.
    const KEPT: [(&str, &str); 2] = [("png", "one EXIF chunk"), ("gif", "XMP and a colour profile")];
    const KEPT_BYTES: usize = 48 * MIB;
    // The same pictures without any of it.
    let plain = [("png", small_png(&[])), ("jpeg", small_jpeg(&[])), ("gif", gif_file(64)), ("webp", small_webp(&[]))]
        .map(|(format, data)| (format, preprocess(&data, &spec).unwrap().data));
    // The PNG above has a colour profile (its chunk follows the header), and so does the one compared with. Without it
    // the pixels are the same bytes: no profile is applied.
    let mut bare = small_png(&[]);
    assert_eq!(&bare[37..41], b"iCCP");
    let length = u32::from_be_bytes(bare[33..37].try_into().unwrap()) as usize;
    bare.drain(33..45 + length);
    assert!(preprocess(&bare, &spec).unwrap().data == plain[0].1, "a colour profile changes the pixels");
    let mut over = Vec::new();
    for (format, kind, data) in &cases {
        assert!(data.len() <= DEFAULT_MAX_BODY_BYTES / 4 * 3, "{format}, {kind}: {} bytes do not fit a body", data.len());
        let (result, held) = peak_of(|| preprocess(data, &spec));
        if let Ok(patches) = &result {
            assert!(plain.iter().any(|(f, p)| f == format && *p == patches.data), "{format}, {kind}: other pixels");
        }
        let allowed = if KEPT.contains(&(*format, *kind)) { KEPT_BYTES } else { charge };
        println!(
            "{format}, {kind}: a file of {} MiB, {} KiB held of {} KiB charged, {}",
            data.len() / MIB,
            held / 1024,
            charge / 1024,
            result.as_ref().map_or_else(|e| e.clone(), |_| "decoded".into())
        );
        if held > allowed {
            over.push(format!("{format}, {kind}: {held} bytes, {allowed} allowed"));
        }
    }
    assert!(over.is_empty(), "too much held: {over:?}");
}

/// The long, narrow picture with the largest [`decode_bytes_bound`] at the default output limit: its sides are about
/// 200:1, the largest ratio.
const LONG: (u32, u32) = (189_172, 946);

/// One of the largest accepted pictures, in the costliest kind of its format.
struct Largest {
    format: &'static str,
    /// The name its files start with, and their suffix.
    name: &'static str,
    suffix: &'static str,
    width: u32,
    height: u32,
    make: fn() -> Vec<u8>,
}

const LARGEST_FILES: [Largest; 4] = [
    Largest { format: "JPEG", name: "largest", suffix: "jpg", width: LARGEST, height: LARGEST, make: || jpeg(LARGEST, 4, true) },
    Largest { format: "PNG", name: "largest", suffix: "png", width: LARGEST, height: LARGEST, make: || png_rgba16(LARGEST) },
    Largest { format: "PNG", name: "long", suffix: "png", width: LONG.0, height: LONG.1, make: || png_rgba16_of(LONG.0, LONG.1) },
    Largest { format: "WebP", name: "largest", suffix: "webp", width: LARGEST, height: LARGEST, make: || animated(LARGEST, true, &[b"ALPH", b"VP8 "]) },
];

impl Largest {
    fn spec(&self) -> ImageSpec {
        ImageSpec { width: self.width, height: self.height, min_pixels: vision::min_pixels(), max_pixels: vision::DEFAULT_MAX_IMAGE_PIXELS }
    }
}

/// The largest pictures measured at their size, in the server's pool with its byte budget: two JPEGs given to it at
/// once, then each of the others alone.
#[test]
#[ignore = "allocates up to 3 GiB"]
fn memory_of_the_largest_pictures_at_their_size() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
    let pool = DecodePool::default();
    let budget = pool.total_bytes() as usize;
    for largest in &LARGEST_FILES {
        let (format, spec) = (largest.format, largest.spec());
        let data: Arc<[u8]> = (largest.make)().into();
        let one = || pool.resize(data.clone(), spec);
        let (name, held) = if format == "JPEG" {
            let (results, held) = peak_of(|| runtime.block_on(async { tokio::join!(one(), one()) }));
            assert!(results.0.is_ok() && results.1.is_ok());
            ("two JPEGs at once".to_string(), held)
        } else {
            let (result, held) = peak_of(|| runtime.block_on(one()));
            assert!(result.is_ok(), "{format}: {:?}", result.err());
            (format!("one {format}"), held)
        };
        let bound = decode_bytes_bound(&spec).unwrap() as usize;
        println!(
            "{name}, {}x{}: {} MiB; bound of one {} MiB, the pool's budget {} MiB",
            largest.width,
            largest.height,
            held.div_ceil(MIB),
            bound / MIB,
            budget / MIB
        );
        assert!(held <= budget, "{name}: {held} bytes, over the budget");
    }
    println!("peak resident memory of this process: {} MiB", peak_resident());
}

/// How many files of each format [`write_the_largest_pictures`] writes.
const COPIES: u8 = 8;

/// `data` with a note that holds `copy`, where its format allows one: the same picture in different bytes.
fn marked(format: &str, data: &[u8], copy: u8) -> Vec<u8> {
    let mut out = data.to_vec();
    match format {
        // A comment segment after the start marker.
        "JPEG" => {
            out.splice(2..2, [0xFF, 0xFE, 0, 3, copy]);
        }
        // A text chunk after the signature and IHDR.
        "PNG" => {
            out.splice(33..33, png_chunk(b"tEXt", &[b'c', 0, b'0' + copy]));
        }
        // A chunk no reader knows, at the end; the file's size covers it.
        _ => {
            out.extend_from_slice(&riff_chunk(b"NOTE", &[copy]));
            let size = (out.len() - 8) as u32;
            out[4..8].copy_from_slice(&size.to_le_bytes());
        }
    }
    out
}

/// Writes the largest accepted pictures, in the costliest kinds, to the folder `DGX_PICTURES_OUT`: [`COPIES`] of each
/// format, which differ in their bytes, so that a server decodes each of them. Every file is decoded once here.
#[test]
#[ignore = "writes files, and allocates up to 3 GiB"]
fn write_the_largest_pictures() {
    let Some(dir) = std::env::var_os("DGX_PICTURES_OUT").map(std::path::PathBuf::from) else {
        eprintln!("skipped: set DGX_PICTURES_OUT to a folder");
        return;
    };
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = VisionConfig { enabled: true, ..VisionConfig::default() };
    std::fs::create_dir_all(&dir).unwrap();
    for largest in &LARGEST_FILES {
        let format = largest.format;
        let data = (largest.make)();
        for copy in 0..COPIES {
            let file = marked(format, &data, copy);
            // It fits one request's body as base64.
            assert!(file.len().div_ceil(3) * 4 + 4096 < DEFAULT_MAX_BODY_BYTES, "{format}: {} bytes", file.len());
            let (width, height) = (largest.width, largest.height);
            // What a request route does with it, then the decoder.
            let span = vision::parse_image(&data_uri("image/any", &file), &cfg).unwrap_or_else(|e| panic!("{format}, copy {copy}: {e}"));
            assert_eq!((span.format.name(), span.width, span.height), (format, width, height));
            assert_eq!(exif_orientation(&file), 6, "{format}, copy {copy}: not turned");
            let decoded = decode_rgb(&file, &largest.spec()).unwrap_or_else(|e| panic!("{format}, copy {copy}: {e}"));
            assert_eq!(decoded.data.len(), 3 * width as usize * height as usize);
            let path = dir.join(format!("{}-{copy}.{}", largest.name, largest.suffix));
            std::fs::write(&path, &file).unwrap();
            println!("{}: {} bytes", path.display(), file.len());
        }
    }
}

#[test]
#[ignore = "allocates more than 1 GiB"]
fn memory_of_the_largest_pictures() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // The resident peak from here on: another test of this file may have run first.
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
    let cfg = VisionConfig { enabled: true, ..VisionConfig::default() };
    let largest = ImageSpec { width: LARGEST, height: LARGEST, min_pixels: vision::min_pixels(), max_pixels: cfg.max_image_pixels };
    let bound = decode_bytes_bound(&largest).unwrap() as usize;
    let mut wrong = Vec::new();

    let second = second_stage(LARGEST, cfg.max_image_pixels);
    println!("second stage at {LARGEST}: {} MiB; bound {} MiB", second.div_ceil(MIB), bound / MIB);
    if !close(second as f64, DOCUMENTED_SECOND_STAGE) {
        wrong.push(format!("second stage: {} MiB, documented {DOCUMENTED_SECOND_STAGE}", second.div_ceil(MIB)));
    }
    let second_at = SIDES.map(|side| second_stage(side, cfg.max_image_pixels));

    for case in CASES {
        let name = format!("{} {}", case.format, case.kind);
        let mut decoding = [0usize; 2];
        for (k, &side) in SIDES.iter().enumerate() {
            let data = (case.make)(side);
            let (format, width, height) = vision::image_size(&data).unwrap();
            assert_eq!((format.name(), width, height), (case.format, side, side), "{name}");
            let spec = ImageSpec { width, height, ..largest };
            let (rgb, held) = peak_of(|| decode_rgb(&data, &spec));
            assert_eq!(rgb.unwrap_or_else(|e| panic!("{name}: {e}")).data.len(), 3 * pixels(side), "{name}");
            decoding[k] = held;
            let (patches, whole) = peak_of(|| preprocess(&data, &spec));
            assert!(!patches.unwrap().data.is_empty());
            let larger = held.max(second_at[k]);
            assert!(whole.abs_diff(larger) <= MIB, "{name} at {side}: preprocess {whole}, its larger stage {larger}");
        }
        let [a, b] = SIDES.map(|side| pixels(side) as f64);
        let per_pixel = (decoding[1] as f64 - decoding[0] as f64) / (b - a);
        let fixed = decoding[0] as f64 - per_pixel * a;
        let at_largest = fixed + per_pixel * pixels(LARGEST) as f64;
        println!(
            "{name}: decoding {} MiB at {}, {} MiB at {}; {per_pixel:.2} bytes a pixel + {:.1} MiB, so {:.0} MiB at {LARGEST}",
            decoding[0].div_ceil(MIB),
            SIDES[0],
            decoding[1].div_ceil(MIB),
            SIDES[1],
            fixed / MIB as f64,
            at_largest / MIB as f64
        );
        assert!(at_largest.max(second as f64) <= bound as f64, "{name}: over the bound");

        let data = (case.make)(LIMIT_SIDE);
        let spec = ImageSpec { width: LIMIT_SIDE, height: LIMIT_SIDE, ..largest };
        assert_eq!(u64::from(LIMIT_SIDE).pow(2), cfg.max_image_pixels);
        let request = as_a_request(&data, &spec);
        let limit_bound = decode_bytes_bound(&spec).unwrap() as usize;
        println!("{name}: {} MiB at {LIMIT_SIDE}, bound {} MiB", request.div_ceil(MIB), limit_bound / MIB);
        assert!(request <= limit_bound, "{name}: over the bound at {LIMIT_SIDE}");
        if !close(request as f64, case.at_limit) {
            wrong.push(format!("{name} at {LIMIT_SIDE}: {} MiB, documented {}", request.div_ceil(MIB), case.at_limit));
        }
        if !close(at_largest, case.documented) {
            wrong.push(format!("{name}: {:.0} MiB, documented {}", at_largest / MIB as f64, case.documented));
        }
    }
    two_at_once(largest);

    let resident = peak_resident();
    println!("peak resident memory of this test: {resident} MiB");
    assert!(wrong.is_empty(), "the documented figures are out of date: {wrong:#?}");
    assert!(resident < 2048, "this test must stay below 2 GiB, and held {resident} MiB");
}
