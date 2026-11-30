#[splice::kernel]
fn shared_table(#[columns([])] columns: &[splice::BufferArg<'_>]) {
    columns[0].as_mut_slice::<i64>()[0] = 1;
}

fn main() {}
