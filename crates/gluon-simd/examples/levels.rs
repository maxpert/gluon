fn main() {
    println!(
        "{:?} detected={}",
        gluon_simd::SimdLevel::available(),
        gluon_simd::kernels().level()
    );
}
