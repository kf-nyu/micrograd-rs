use std::cell::RefCell;
use std::collections::HashSet;
use std::ops::{Add, Mul};
use std::rc::Rc;

/// A scalar value in a computational graph.
///
/// Cloning a Value shares the same underlying node.
#[derive(Clone, Debug)]
pub struct Value(Rc<RefCell<Node>>);

#[derive(Debug)]
struct Node {
    data: f64,
    grad: f64,
    op: Operation,
}

#[derive(Clone, Debug)]
enum Operation {
    Leaf,
    Add(Value, Value),
    Mul(Value, Value),
    // Part 2
    Pow(Value, f64),
    Relu(Value),
}

impl Value {
    /// Create a leaf node with the given value.
    pub fn new(data: f64) -> Self {
        let node = Node {
            data,
            grad: 0.0,
            op: Operation::Leaf,
        };
        Self(Rc::new(RefCell::new(node)))
    }

    /// Return the scalar value.
    pub fn data(&self) -> f64 {
        self.0.borrow().data
    }

    /// Return the accumulated gradient.
    pub fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    /// Reset this node's accumulated gradient.
    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = 0.0;
    }

    /// Update a leaf in place after backpropagation and before the next forward pass.
    pub fn step(&self, learning_rate: f64) {
        let mut node = self.0.borrow_mut();
        assert!(
            matches!(node.op, Operation::Leaf),
            "expected a leaf parameter"
        );
        node.data -= learning_rate * node.grad;
    }

    /// Create a Value with random data in [-1.0, 1.0).
    pub fn random() -> Self {
        let node = Node {
            data: rand::random_range(-1.0..=1.0),
            grad: 0.0,
            op: Operation::Leaf,
        };
        Self(Rc::new(RefCell::new(node)))
    }

    /// Raise this Value to a constant floating-point power.
    ///
    /// Example:
    /// let y = x.pow(2.0);
    pub fn pow(&self, exponent: f64) -> Value {
        let node = Node {
            data: self.0.borrow().data.powf(exponent),
            grad: 0.0,
            op: Operation::Pow(self.clone(), exponent),
        };
        Value(Rc::new(RefCell::new(node)))
    }

    /// Apply the ReLU activation function.
    ///
    /// relu(x) = max(0, x)
    pub fn relu(&self) -> Value {
        let node = Node {
            data: self.0.borrow().data.max(0.0),
            grad: 0.0,
            op: Operation::Relu(self.clone()),
        };
        Value(Rc::new(RefCell::new(node)))
    }

    /// Compute gradients of this value with respect
    /// to all nodes in its computational graph.
    pub fn backward(&self) {
        fn build_topo(
            v: &Value,
            visited: &mut HashSet<*const RefCell<Node>>,
            topo: &mut Vec<Value>,
        ) {
            let op = v.0.borrow().op.clone();
            let id = Rc::as_ptr(&v.0);
            if !visited.contains(&id) {
                visited.insert(id);
                match op {
                    Operation::Add(left, right) | Operation::Mul(left, right) => {
                        build_topo(&left, visited, topo);
                        build_topo(&right, visited, topo);
                    }
                    Operation::Pow(left, _) | Operation::Relu(left) => {
                        build_topo(&left, visited, topo);
                    }
                    Operation::Leaf => {}
                }
                topo.push(v.clone())
            }
        }

        let mut topo: Vec<Value> = Vec::new();
        let mut visited = HashSet::new();
        build_topo(self, &mut visited, &mut topo);

        self.0.borrow_mut().grad = 1.0;
        for v in topo.iter().rev() {
            let op = v.0.borrow().op.clone();
            match op {
                Operation::Add(left, right) => {
                    let upstream = v.grad();
                    left.0.borrow_mut().grad += upstream;
                    right.0.borrow_mut().grad += upstream;
                }
                Operation::Mul(left, right) => {
                    let upstream = v.grad();
                    let left_data = left.data();
                    let right_data = right.data();
                    left.0.borrow_mut().grad += right_data * upstream;
                    right.0.borrow_mut().grad += left_data * upstream;
                }
                Operation::Pow(left, exponent) => {
                    let upstream = v.grad();
                    let left_data = left.data();
                    left.0.borrow_mut().grad +=
                        exponent * left_data.powf(exponent - 1.0) * upstream;
                }
                Operation::Relu(left) => {
                    let upstream = v.grad();
                    let left_data = left.data();
                    let local_grad = if left_data > 0.0 { 1.0 } else { 0.0 };
                    left.0.borrow_mut().grad += local_grad * upstream;
                }
                Operation::Leaf => {}
            }
        }
    }
}

impl Add for Value {
    type Output = Value;

    fn add(self, rhs: Value) -> Self::Output {
        Self(Rc::new(RefCell::new(Node {
            data: self.data() + rhs.data(),
            grad: 0.0,
            op: Operation::Add(self, rhs),
        })))
    }
}

impl Mul for Value {
    type Output = Value;

    fn mul(self, rhs: Value) -> Self::Output {
        Self(Rc::new(RefCell::new(Node {
            data: self.data() * rhs.data(),
            grad: 0.0,
            op: Operation::Mul(self, rhs),
        })))
    }
}
use std::ops::{Div, Neg, Sub};

// Unary negation: -a
impl Neg for Value {
    type Output = Value;

    fn neg(self) -> Self::Output {
        self * Value::new(-1.0)
    }
}

// Subtraction: a - b
impl Sub for Value {
    type Output = Value;

    fn sub(self, rhs: Value) -> Self::Output {
        self + rhs.neg()
    }
}

// Division: a / b
impl Div for Value {
    type Output = Value;

    fn div(self, rhs: Value) -> Self::Output {
        self * rhs.pow(-1.0)
    }
}

// Value + scalar
impl Add<f64> for Value {
    type Output = Value;

    fn add(self, rhs: f64) -> Self::Output {
        self + Value::new(rhs)
    }
}

// scalar + Value
impl Add<Value> for f64 {
    type Output = Value;

    fn add(self, rhs: Value) -> Self::Output {
        Value::new(self) + rhs
    }
}

// Value * scalar
impl Mul<f64> for Value {
    type Output = Value;

    fn mul(self, rhs: f64) -> Self::Output {
        self * Value::new(rhs)
    }
}

// scalar * Value
impl Mul<Value> for f64 {
    type Output = Value;

    fn mul(self, rhs: Value) -> Self::Output {
        Value::new(self) * rhs
    }
}

// Value - scalar
impl Sub<f64> for Value {
    type Output = Value;

    fn sub(self, rhs: f64) -> Self::Output {
        self + Value::new(-rhs)
    }
}

// scalar - Value
impl Sub<Value> for f64 {
    type Output = Value;

    fn sub(self, rhs: Value) -> Self::Output {
        Value::new(self) + rhs.neg()
    }
}

// Value / scalar
impl Div<f64> for Value {
    type Output = Value;

    fn div(self, rhs: f64) -> Self::Output {
        self.div(Value::new(rhs))
    }
}

// scalar / Value
impl Div<Value> for f64 {
    type Output = Value;

    fn div(self, rhs: Value) -> Self::Output {
        Value::new(self).div(rhs)
    }
}
use std::fmt;

impl From<&Value> for f64 {
    fn from(value: &Value) -> Self {
        value.data()
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Value(data={}, grad={}", self.data(), self.grad())
    }
}
