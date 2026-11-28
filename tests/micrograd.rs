use micrograd::Value;

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-10,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn create_value() {
    let a = Value::new(2.0);

    assert_close(a.data(), 2.0);
    assert_close(a.grad(), 0.0);
}

#[test]
fn add_two_values() {
    let a = Value::new(2.0);
    let b = Value::new(3.0);

    let c = a.clone() + b.clone();

    assert_close(c.data(), 5.0);
}

#[test]
fn multiply_two_values() {
    let a = Value::new(2.0);
    let b = Value::new(3.0);

    let c = a.clone() * b.clone();

    assert_close(c.data(), 6.0);
}

#[test]
fn backward_leaf() {
    let a = Value::new(2.0);

    a.backward();

    assert_close(a.grad(), 1.0);
}

#[test]
fn backward_addition() {
    let a = Value::new(2.0);
    let b = Value::new(3.0);

    let c = a.clone() + b.clone();
    c.backward();

    assert_close(a.grad(), 1.0);
    assert_close(b.grad(), 1.0);
}

#[test]
fn backward_multiplication() {
    let a = Value::new(2.0);
    let b = Value::new(3.0);

    let c = a.clone() * b.clone();
    c.backward();

    assert_close(a.grad(), 3.0);
    assert_close(b.grad(), 2.0);
}

#[test]
fn backward_chain() {
    // d = (a * b) + c
    let a = Value::new(2.0);
    let b = Value::new(3.0);
    let c = Value::new(4.0);

    let d = (a.clone() * b.clone()) + c.clone();
    d.backward();

    assert_close(d.data(), 10.0);
    assert_close(a.grad(), 3.0);
    assert_close(b.grad(), 2.0);
    assert_close(c.grad(), 1.0);
}

#[test]
fn backward_shared_node() {
    // d = a * b + a
    let a = Value::new(2.0);
    let b = Value::new(3.0);

    let d = (a.clone() * b.clone()) + a.clone();
    d.backward();

    assert_close(d.data(), 8.0);
    assert_close(a.grad(), 4.0);
    assert_close(b.grad(), 2.0);
}

#[test]
fn backward_square() {
    // b = a * a
    let a = Value::new(3.0);

    let b = a.clone() * a.clone();
    b.backward();

    assert_close(b.data(), 9.0);
    assert_close(a.grad(), 6.0);
}

#[test]
fn backward_branching_graph() {
    // c = a * b
    // d = c + a
    // e = c * d
    //
    // e = ab(ab + a)
    let a = Value::new(2.0);
    let b = Value::new(3.0);

    let c = a.clone() * b.clone();
    let d = c.clone() + a.clone();
    let e = c.clone() * d.clone();

    e.backward();

    assert_close(e.data(), 48.0);
    assert_close(c.grad(), 14.0);
    assert_close(d.grad(), 6.0);
    assert_close(a.grad(), 48.0);
    assert_close(b.grad(), 28.0);
}

#[test]
fn random_initialization() {
    for _ in 0..100 {
        let a = Value::random();
        assert!(a.data() >= -1.0);
        assert!(a.data() < 1.0);
        assert_close(a.grad(), 0.0);
    }
}

#[test]
fn power_forward_and_backward() {
    let a = Value::new(3.0);
    let b = a.pow(2.0);

    assert_close(b.data(), 9.0);

    b.backward();

    assert_close(a.grad(), 6.0);
}

#[test]
fn power_cubic() {
    let a = Value::new(2.0);
    let b = a.pow(3.0);

    b.backward();

    assert_close(b.data(), 8.0);
    assert_close(a.grad(), 12.0);
}

#[test]
fn relu_positive() {
    let a = Value::new(3.0);
    let b = a.relu();

    b.backward();

    assert_close(b.data(), 3.0);
    assert_close(a.grad(), 1.0);
}

#[test]
fn relu_negative() {
    let a = Value::new(-3.0);
    let b = a.relu();

    b.backward();

    assert_close(b.data(), 0.0);
    assert_close(a.grad(), 0.0);
}

#[test]
fn relu_zero() {
    let a = Value::new(0.0);
    let b = a.relu();

    b.backward();

    assert_close(b.data(), 0.0);
    assert_close(a.grad(), 0.0);
}

#[test]
fn unary_negation() {
    let a = Value::new(3.0);
    let b = -a.clone();

    b.backward();

    assert_close(b.data(), -3.0);
    assert_close(a.grad(), -1.0);
}

#[test]
fn subtraction() {
    let a = Value::new(7.0);
    let b = Value::new(3.0);
    let c = a.clone() - b.clone();

    c.backward();

    assert_close(c.data(), 4.0);
    assert_close(a.grad(), 1.0);
    assert_close(b.grad(), -1.0);
}

#[test]
fn division() {
    let a = Value::new(6.0);
    let b = Value::new(3.0);
    let c = a.clone() / b.clone();

    c.backward();

    assert_close(c.data(), 2.0);
    assert_close(a.grad(), 1.0 / 3.0);
    assert_close(b.grad(), -2.0 / 3.0);
}

#[test]
fn scalar_addition_both_sides() {
    let a = Value::new(2.0);

    let b = a.clone() + 3.0;
    let c = 4.0 + a.clone();

    assert_close(b.data(), 5.0);
    assert_close(c.data(), 6.0);
}

#[test]
fn scalar_multiplication_both_sides() {
    let a = Value::new(2.0);

    let b = a.clone() * 3.0;
    let c = 4.0 * a.clone();

    assert_close(b.data(), 6.0);
    assert_close(c.data(), 8.0);
}

#[test]
fn scalar_subtraction_both_sides() {
    let a = Value::new(2.0);

    let b = a.clone() - 3.0;
    let c = 4.0 - a.clone();

    assert_close(b.data(), -1.0);
    assert_close(c.data(), 2.0);
}

#[test]
fn scalar_division_both_sides() {
    let a = Value::new(2.0);

    let b = a.clone() / 4.0;
    let c = 4.0 / a.clone();

    assert_close(b.data(), 0.5);
    assert_close(c.data(), 2.0);
}

#[test]
fn float_conversion() {
    let a = Value::new(2.5);
    let x = f64::from(&a);

    assert_close(x, 2.5);
}

#[test]
fn display_value() {
    let a = Value::new(2.0);
    let text = format!("{a}");

    assert!(text.contains("2"));
    assert!(text.contains("grad"));
}

#[test]
fn composite_expression() {
    // y = relu((a*b + c)^2 / b)
    let a = Value::new(2.0);
    let b = Value::new(3.0);
    let c = Value::new(-1.0);

    let y = ((a.clone() * b.clone() + c.clone()).pow(2.0) / b.clone()).relu();

    y.backward();

    assert_close(y.data(), 25.0 / 3.0);
    assert_close(a.grad(), 10.0);
    assert_close(b.grad(), 35.0 / 9.0);
    assert_close(c.grad(), 10.0 / 3.0);
}
