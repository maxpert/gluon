//! Slice CE speed bench: the one line that differs between the slice's
//! tree and `main` `1becd1d` (whose `CompressionOptions` has no `codec`).
//! On `main`, replace this file's body with
//! `pub fn set_codec(_: &mut gluon_storage::Options, on: bool, _: u8) -> bool { !on }`:
//! codec 0 runs, codec 1 cells print `n/a`.

/// Sets the store's codec (`on`: `Simdlz` everywhere) and its encode
/// threads; false when this tree cannot.
pub fn set_codec(o: &mut gluon_storage::Options, on: bool, threads: u8) -> bool {
    o.compression.threads = threads;
    o.compression.codec = if on {
        gluon_storage::compress::Codec::Simdlz
    } else {
        gluon_storage::compress::Codec::None
    };
    o.compression.bottommost_codec = None;
    true
}
