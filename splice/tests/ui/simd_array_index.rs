use splice::kernel;

#[kernel]
fn dynamic_slot(index: usize, dst: &mut [i64]) {
    use splice::std::intrinsics::simd::Lane;
    let slots = [Lane::<i64>::splat(1), Lane::<i64>::splat(2)];
    slots[index].store(dst, 0);
}

fn main() {}
