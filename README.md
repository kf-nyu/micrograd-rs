# Micrograd in Rust

What does it take to implement a Python-style autograd engine in Rust? This project takes the scalar reverse-mode differentiation model illustrated by Python micrograd and implements it using Rust’s ownership, borrowing, enums, and operator traits. The mathematical rules carry over. The main design challenge is keeping shared graph nodes alive and updating their gradients through multiple references.

## From Python to Rust

| Design choice | Python micrograd | This Rust implementation |
| --- | --- | --- |
| Shared nodes | Ordinary object references let several expressions refer to the same mutable `Value`. | A `Value` wraps an `Rc<RefCell<Node>>`. Cloning it shares the same allocation and gradient. |
| Gradient updates | A backward function can update an operand’s `.grad` attribute directly. | `RefCell` permits mutation through shared handles and checks borrow rules at runtime. Each gradient update takes a short mutable borrow. |
| Backward rules | Each result stores a closure that captures its operands and applies the local derivative. | An `Operation` enum stores operands and any extra data, such as the exponent. The backward pass uses `match` to dispatch to the local derivative rule. |
| Operator syntax | Special methods such as `__add__` and `__radd__` handle ordinary and reflected operations. | Traits such as `Add` and `Mul` define supported operand types. Mixed arithmetic uses separate implementations for `Value op f64` and `f64 op Value`. |
| Graph traversal | The traversal tracks visited `Value` objects in a set. | The traversal tracks allocation identity with `Rc::as_ptr`, so two nodes with equal scalar data still count as distinct nodes. |

The graph for `input * input + input` illustrates why identity matters. Three operand edges point to the same input node. The traversal visits that node once, while the backward rules add a contribution for each edge. Rust’s `.clone()` calls make that sharing explicit at the call site.

### Multiplication, line by line

In this abridged Python sketch, the result stores its parents for traversal and a function for computing their gradients. The function captures both operands and the result. [Python engine source](https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py)

```python
def __mul__(self, rhs):
    rhs = rhs if isinstance(rhs, Value) else Value(rhs)
    product = Value(self.data * rhs.data, (self, rhs), "*")

    def propagate():
        rhs.grad += self.data * product.grad
        self.grad += rhs.data * product.grad

    product._backward = propagate
    return product
```

In Rust, the operator trait already specifies the right-hand type. This implementation takes ownership of both handles and moves them into the new node’s `Operation::Mul` variant.

```rust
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
```

The Rust equivalent of Python’s `propagate` function lives in the backward pass. The match arm extracts the operands from the enum and reads both scalar values before mutating either gradient.

```rust
Operation::Mul(left, right) => {
    let upstream = v.grad();
    let left_data = left.data();
    let right_data = right.data();
    left.0.borrow_mut().grad += right_data * upstream;
    right.0.borrow_mut().grad += left_data * upstream;
}
```

For Python’s `input * input`, both operand variables refer to the same object. Rust’s `input.clone() * input.clone()` likewise passes two handles to one allocation. The two `borrow_mut()` calls run in separate statements, so the first mutable borrow ends before the second begins. Both contributions reach the same gradient without overlapping borrows.

## Quick Start

Install a Rust toolchain with support for edition 2024 and Cargo, then run commands from the directory containing `Cargo.toml`.

This example evaluates an expression and checks the gradient of its shared input.

```rust
use micrograd::Value;

fn main() {
    let input = Value::new(3.0);
    let output = input.clone() * input.clone() + input.clone();

    output.backward();

    assert!((output.data() - 12.0).abs() < 1e-12);
    assert!((input.grad() - 7.0).abs() < 1e-12);
}
```

The expression evaluates to 12 at an input of 3. Its derivative is $2x + 1$, so the expected gradient is 7. Cloning the handle lets all three uses contribute to the same input node.

## Graph Design

Each `Value` holds an `Rc<RefCell<Node>>`. The node stores its scalar value, gradient, and operation. `Rc` lets multiple expressions share the same node, while `RefCell` lets the backward pass update gradients through shared handles. Operation nodes retain their operands, so the output can reach the entire graph that produced it.

- `Leaf` represents an input or constant. `Add`, `Mul`, `Pow`, and `Relu` record the operations used to build expressions.
- Arithmetic supports addition, multiplication, negation, subtraction, and division, with `f64` overloads for mixed expressions.
- `Value::random()` initializes a random leaf. Use `f64::from(&value)` to extract its scalar data and `Display` to format it.

## How Backpropagation Works

For a scalar output $L$, each node $v$ accumulates a gradient $\partial L / \partial v$. If a node $u$ uses $v$ as an operand, the chain rule gives the contribution from that operand edge.

$$
\frac{\partial L}{\partial v} \mathrel{+}=
\frac{\partial L}{\partial u}\frac{\partial u}{\partial v}
$$

Addition passes the upstream gradient to both operands. Multiplication scales each operand’s contribution by the value of the other operand. A power with constant exponent $p$ uses the local derivative $p v^{p-1}$. ReLU passes the gradient through for positive inputs and uses zero at and below zero.

`backward()` seeds the output gradient with 1 and visits the reachable nodes in reverse topological order. This processes each consumer before its operands, so a shared node receives all incoming contributions before propagating its gradient further. In the example, the two operand edges of the multiplication each contribute 3, and the direct edge from the addition contributes 1.

## Train a Neural Network

The two-moons example extends the engine into a bias-free `2 → 16 → 16 → 1` network. Both hidden layers use ReLU, and the output is a linear score. It trains 304 weights on 64 generated points labeled `+1` or `-1`, using full-batch gradient descent and mean hinge loss.

```sh
cargo run --release --example two_moons
```

The example uses seeded random weight initialization, a learning rate of 0.05, and 100 epochs. It prints the initial and final loss and training accuracy.

Each epoch builds a fresh computation graph. `zero_grad()` clears each parameter's gradient, `backward()` accumulates contributions from the batch, and `step(learning_rate)` updates each leaf parameter in place. Build a new forward graph after updating parameters so the intermediate values reflect the new weights.

## Tests

Run the engine's 26 integration tests with Cargo.

```sh
cargo test
```

Include the example's training-loss regression test with the following command.

```sh
cargo test --all-targets
```

## Credits

- Boaz Barak’s tutorial is the conceptual reference for the chain-rule walkthrough. [Yet another backpropagation tutorial](https://windowsontheory.org/2020/11/03/yet-another-backpropagation-tutorial/)
- Andrej Karpathy’s Python engine supplies the reference design for the scalar graph and backward pass. [Karpathy’s micrograd](https://github.com/karpathy/micrograd)
