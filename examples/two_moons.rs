use micrograd::Value;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::f64::consts::PI;

struct Net {
    first: Vec<Vec<Value>>,
    second: Vec<Vec<Value>>,
    output: Vec<Value>,
}

impl Net {
    fn new() -> Self {
        let mut rng = StdRng::seed_from_u64(42);
        let mut weights = |count| {
            (0..count)
                .map(|_| Value::new(rng.random_range(-1.0..=1.0)))
                .collect()
        };
        Self {
            first: (0..16).map(|_| weights(2)).collect(),
            second: (0..16).map(|_| weights(16)).collect(),
            output: weights(16),
        }
    }

    fn parameters(&self) -> impl Iterator<Item = &Value> {
        self.first
            .iter()
            .chain(&self.second)
            .flatten()
            .chain(&self.output)
    }

    fn forward(&self, point: [f64; 2]) -> Value {
        let input = point.map(Value::new);
        let hidden = |layer: &[Vec<Value>], input: &[Value]| {
            layer
                .iter()
                .map(|weights| dot(weights, input).relu())
                .collect::<Vec<_>>()
        };
        let first = hidden(&self.first, &input);
        let second = hidden(&self.second, &first);
        dot(&self.output, &second)
    }
}

fn dot(weights: &[Value], input: &[Value]) -> Value {
    weights
        .iter()
        .cloned()
        .zip(input.iter().cloned())
        .fold(Value::new(0.0), |sum, (weight, value)| sum + weight * value)
}

fn moons() -> Vec<([f64; 2], f64)> {
    (0..32)
        .flat_map(|index| {
            let angle = PI * f64::from(index) / 31.0;
            let (height, width) = angle.sin_cos();
            [([width, height], 1.0), ([1.0 - width, 0.5 - height], -1.0)]
        })
        .collect()
}

fn mean_loss(net: &Net, samples: &[([f64; 2], f64)]) -> Value {
    samples
        .iter()
        .fold(Value::new(0.0), |sum, &(point, label)| {
            sum + (1.0 - label * net.forward(point)).relu()
        })
        / samples.len() as f64
}

fn train(net: &Net, samples: &[([f64; 2], f64)], epochs: usize) {
    for _ in 0..epochs {
        for parameter in net.parameters() {
            parameter.zero_grad();
        }
        let loss = mean_loss(net, samples);
        loss.backward();
        drop(loss);
        for parameter in net.parameters() {
            parameter.step(0.05);
        }
    }
}

fn main() {
    let samples = moons();
    let net = Net::new();
    let initial = mean_loss(&net, &samples).data();
    train(&net, &samples, 1000);
    let final_loss = mean_loss(&net, &samples).data();
    let correct = samples
        .iter()
        .filter(|&&(point, label)| label * net.forward(point).data() > 0.0)
        .count();
    println!("Mean hinge loss: {initial:.4} -> {final_loss:.4}");
    println!("Training accuracy: {correct}/{}", samples.len());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_lowers_mean_hinge_loss() {
        let samples = moons();
        let net = Net::new();
        let initial = mean_loss(&net, &samples).data();
        train(&net, &samples, 10);
        assert!(mean_loss(&net, &samples).data() < initial);
    }
}
