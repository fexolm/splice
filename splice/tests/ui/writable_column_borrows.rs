use splice::BufferArg;

fn borrow_exclusively(column: &mut BufferArg<'_>) {
    let first = column.as_mut_slice::<i64>();
    let second = column.as_mut_slice::<i64>();
    first[0] = second[0];
}

fn borrow_shared(column: &mut BufferArg<'_>) {
    let first = column.as_slice::<i64>();
    let second = column.as_mut_slice::<i64>();
    second[0] = first[0];
}

fn main() {}
