use splice::std::intrinsics::simd::{Lane, Mask};
use splice::{BuildOptions, Codegen, Executable, Mode, SignatureError, kernel};

#[kernel]
fn signed_packet(addresses: &[u64], active: u64, gathered: &mut [i64]) {
    let links = Lane::<u64>::load_select(
        addresses,
        0,
        Mask::<u64>::from_bitmask(active),
        Lane::<u64>::splat(0),
    );
    let mask = Mask::<i64>::from_bitmask(active);
    // SAFETY: the caller guarantees each selected address. Inactive lanes
    // have no memory preconditions.
    let old = unsafe { Lane::<i64>::gather_addr_select(links, mask, Lane::<i64>::splat(-97)) };
    old.store(gathered, 0);
    // SAFETY: the caller guarantees the selected destinations are distinct
    // and writable.
    unsafe { (old + Lane::<i64>::splat(1)).scatter_addr_select(links, mask) };
}

#[kernel]
fn unsigned_packet(addresses: &[u64], active: u64, gathered: &mut [u64]) {
    let links = Lane::<u64>::load_select(
        addresses,
        0,
        Mask::<u64>::from_bitmask(active),
        Lane::<u64>::splat(0),
    );
    let mask = Mask::<u64>::from_bitmask(active);
    // SAFETY: the caller guarantees each selected address for both accesses.
    let old = unsafe { Lane::<u64>::gather_addr_select(links, mask, Lane::<u64>::splat(u64::MAX)) };
    old.store(gathered, 0);
    // SAFETY: the selected destinations are writable and distinct.
    unsafe { (old + Lane::<u64>::splat(1)).scatter_addr_select(links, mask) };
}

macro_rules! check_packet {
    ($kernel:ident, $ty:ty, $sample:expr, $fallback:expr) => {{
        fn check<B: Codegen<Output: Executable>>(options: BuildOptions) {
            let ir = $kernel::ir_with_options(options).unwrap();
            let direct = $kernel::build_with_options::<B>(options, $kernel::BuildArgs {}).unwrap();
            let portable = B::compile(&ir).unwrap();
            let width = options.target.vector_bytes() / size_of::<$ty>();
            let base: $ty = $sample;
            let expected: Vec<_> = (0..width).map(|i| base.wrapping_add(i as $ty)).collect();
            for code in [&direct, &portable] {
                let mut gathered = vec![0; width];
                assert_eq!(
                    code.call($kernel::CallArgs { addresses: &[], active: 0, gathered: &mut gathered }),
                    Err(SignatureError::UnsafeKernel.into()),
                );
                // Single active lanes include the highest target lane with
                // inactive holes. Full masks exercise independent allocations.
                let all = (1 << width) - 1;
                for active in [0, 1, 1 << (width - 1), all & 0x55, all] {
                    let mut cells: Vec<_> = expected.iter().map(|&v| Box::new(v)).collect();
                    let addresses: Vec<_> = cells.iter_mut().enumerate().map(|(lane, cell)| {
                        if active & (1 << lane) != 0 {
                            std::ptr::from_mut(cell.as_mut()).expose_provenance() as u64
                        } else {
                            0
                        }
                    }).collect();
                    let addresses = if active == 0 { &[][..] } else { &addresses };
                    // SAFETY: active addresses are live, aligned and distinct,
                    // and the gather output borrows a separate allocation.
                    unsafe {
                        code.call_unchecked($kernel::CallArgs {
                            addresses, active, gathered: &mut gathered,
                        })
                    }.unwrap();
                    for (lane, &initial) in expected.iter().enumerate() {
                        if active & (1 << lane) != 0 {
                            assert_eq!(gathered[lane], initial);
                            assert_eq!(*cells[lane], initial.wrapping_add(1));
                        } else {
                            assert_eq!(gathered[lane], $fallback);
                            assert_eq!(*cells[lane], initial);
                        }
                    }
                }
            }
        }
        for mode in [Mode::Debug, Mode::Release] {
            let options = BuildOptions::host(mode).unwrap();
            splice_testkit::each_backend!(B => check::<B>(options));
        }
    }};
}

#[test]
fn native_address_memory_obeys_each_lane_of_the_mask() {
    check_packet!(signed_packet, i64, i64::MIN + 11, -97);
    check_packet!(unsigned_packet, u64, u64::MAX - 11, u64::MAX);
}
