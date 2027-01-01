//! Compiles `src/rocks.cc`, the C interface to RocksDB, against the headers of `librocksdb-sys`.
fn main() {
    let rocks =
        std::env::var("DEP_ROCKSDB_CARGO_MANIFEST_DIR").expect("the folder of librocksdb-sys");
    println!("cargo:rerun-if-changed=src/rocks.cc");
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .opt_level(3)
        .define("NDEBUG", None)
        .include(format!("{rocks}/rocksdb/include"))
        .file("src/rocks.cc")
        .compile("rocks_shim");
}
