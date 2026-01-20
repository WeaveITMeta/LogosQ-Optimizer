//! Benchmarks for LogosQ Optimizer

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use logosq_optimizer::*;

// Simple quadratic for benchmarking
struct Quadratic {
    num_params: usize,
}

impl ObjectiveFunction for Quadratic {
    fn evaluate(&self, params: &[f64]) -> f64 {
        params.iter().map(|x| x * x).sum()
    }

    fn gradient(&self, params: &[f64]) -> Vec<f64> {
        params.iter().map(|x| 2.0 * x).collect()
    }

    fn num_parameters(&self) -> usize {
        self.num_params
    }
}

fn bench_adam_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("adam_step");
    
    for num_params in [10, 50, 100, 500, 1000].iter() {
        group.bench_with_input(
            BenchmarkId::new("params", num_params),
            num_params,
            |b, &n| {
                let optimizer = Adam::new().with_learning_rate(0.01);
                let mut params = vec![1.0; n];
                let gradients = vec![0.1; n];
                
                b.iter(|| {
                    let _ = optimizer.step(&mut params, &gradients, 0).unwrap();
                    black_box(params.clone())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_adam_minimize(c: &mut Criterion) {
    let mut group = c.benchmark_group("adam_minimize");
    
    for num_params in [2, 4, 8, 16].iter() {
        group.bench_with_input(
            BenchmarkId::new("params", num_params),
            num_params,
            |b, &n| {
                let optimizer = Adam::new().with_learning_rate(0.1);
                let objective = Quadratic { num_params: n };
                let initial: Vec<f64> = vec![1.0; n];
                let criteria = ConvergenceCriteria {
                    gradient_tolerance: 1e-3,
                    function_tolerance: 1e-6,
                    max_iterations: 100,
                };
                
                b.iter(|| {
                    black_box(optimizer.minimize(&objective, &initial, &criteria).unwrap())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_lbfgs_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("lbfgs_step");
    
    for num_params in [10, 50, 100, 500].iter() {
        group.bench_with_input(
            BenchmarkId::new("params", num_params),
            num_params,
            |b, &n| {
                let optimizer = LBFGS::new().with_memory_size(10);
                let mut params = vec![1.0; n];
                let gradients = vec![0.1; n];
                
                b.iter(|| {
                    let _ = optimizer.step(&mut params, &gradients, 0).unwrap();
                    black_box(params.clone())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_lbfgs_minimize(c: &mut Criterion) {
    let mut group = c.benchmark_group("lbfgs_minimize");
    
    for num_params in [2, 4, 8, 16].iter() {
        group.bench_with_input(
            BenchmarkId::new("params", num_params),
            num_params,
            |b, &n| {
                let optimizer = LBFGS::new()
                    .with_memory_size(5)
                    .with_convergence(ConvergenceCriteria {
                        gradient_tolerance: 1e-3,
                        function_tolerance: 1e-6,
                        max_iterations: 100,
                    });
                let objective = Quadratic { num_params: n };
                let initial: Vec<f64> = vec![1.0; n];
                
                b.iter(|| {
                    black_box(optimizer.minimize(&objective, &initial).unwrap())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_gradient_descent_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_descent_step");
    
    for num_params in [10, 50, 100, 500, 1000].iter() {
        group.bench_with_input(
            BenchmarkId::new("params", num_params),
            num_params,
            |b, &n| {
                let optimizer = GradientDescent::new(0.01).with_momentum(0.9);
                let mut params = vec![1.0; n];
                let gradients = vec![0.1; n];
                
                b.iter(|| {
                    let _ = optimizer.step(&mut params, &gradients, 0).unwrap();
                    black_box(params.clone())
                });
            },
        );
    }
    
    group.finish();
}

fn bench_spsa_gradient_estimation(c: &mut Criterion) {
    let mut group = c.benchmark_group("spsa_gradient");
    
    for num_params in [2, 4, 8, 16, 32].iter() {
        group.bench_with_input(
            BenchmarkId::new("params", num_params),
            num_params,
            |b, &n| {
                let spsa = SPSA::new();
                let objective = Quadratic { num_params: n };
                let params: Vec<f64> = vec![1.0; n];
                
                b.iter(|| {
                    black_box(spsa.estimate_gradient(&objective, &params, 0))
                });
            },
        );
    }
    
    group.finish();
}

fn bench_gradient_clipping(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_clipping");
    
    for num_params in [10, 100, 1000, 10000].iter() {
        group.bench_with_input(
            BenchmarkId::new("params", num_params),
            num_params,
            |b, &n| {
                let gradients: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect();
                
                b.iter(|| {
                    black_box(clip_gradients(&gradients, 1.0))
                });
            },
        );
    }
    
    group.finish();
}

fn bench_gradient_norm(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_norm");
    
    for num_params in [10, 100, 1000, 10000].iter() {
        group.bench_with_input(
            BenchmarkId::new("params", num_params),
            num_params,
            |b, &n| {
                let gradients: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect();
                
                b.iter(|| {
                    black_box(gradient_norm(&gradients))
                });
            },
        );
    }
    
    group.finish();
}

fn bench_convergence_check(c: &mut Criterion) {
    c.bench_function("convergence_gradient_check", |b| {
        let criteria = ConvergenceCriteria::default();
        let gradient = vec![1e-7; 100];
        
        b.iter(|| {
            black_box(criteria.check_gradient(&gradient))
        });
    });
    
    c.bench_function("convergence_function_check", |b| {
        let criteria = ConvergenceCriteria::default();
        
        b.iter(|| {
            black_box(criteria.check_function(1.0, 1.0 + 1e-9))
        });
    });
}

criterion_group!(
    benches,
    bench_adam_step,
    bench_adam_minimize,
    bench_lbfgs_step,
    bench_lbfgs_minimize,
    bench_gradient_descent_step,
    bench_spsa_gradient_estimation,
    bench_gradient_clipping,
    bench_gradient_norm,
    bench_convergence_check,
);

criterion_main!(benches);
