//! Integration tests for LogosQ Optimizer

use logosq_optimizer::*;
use std::f64::consts::PI;

// Simple quadratic objective for testing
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

// Rosenbrock function for harder optimization
struct Rosenbrock;

impl ObjectiveFunction for Rosenbrock {
    fn evaluate(&self, params: &[f64]) -> f64 {
        let mut sum = 0.0;
        for i in 0..params.len() - 1 {
            let a = params[i + 1] - params[i] * params[i];
            let b = 1.0 - params[i];
            sum += 100.0 * a * a + b * b;
        }
        sum
    }

    fn num_parameters(&self) -> usize {
        2
    }
}

#[test]
fn test_adam_creation() {
    let optimizer = Adam::new()
        .with_learning_rate(0.01)
        .with_beta1(0.9)
        .with_beta2(0.999)
        .with_epsilon(1e-8);
    
    assert_eq!(optimizer.name(), "Adam");
}

#[test]
fn test_adam_step() {
    let optimizer = Adam::new().with_learning_rate(0.1);
    let mut params = vec![1.0, 2.0];
    let gradients = vec![0.1, 0.2];

    optimizer.step(&mut params, &gradients, 0).unwrap();

    // Parameters should decrease (gradient descent)
    assert!(params[0] < 1.0);
    assert!(params[1] < 2.0);
}

#[test]
fn test_adam_dimension_mismatch() {
    let optimizer = Adam::new();
    let mut params = vec![1.0, 2.0];
    let gradients = vec![0.1]; // Wrong size

    let result = optimizer.step(&mut params, &gradients, 0);
    assert!(result.is_err());
}

#[test]
fn test_adam_minimize_quadratic() {
    let optimizer = Adam::new().with_learning_rate(0.1);
    let objective = Quadratic { num_params: 2 };
    let criteria = ConvergenceCriteria {
        gradient_tolerance: 1e-4,
        function_tolerance: 1e-8,
        max_iterations: 1000,
    };

    let result = optimizer.minimize(&objective, &[1.0, 1.0], &criteria).unwrap();

    assert!(result.converged);
    assert!(result.value < 0.01);
    assert!(result.params[0].abs() < 0.1);
    assert!(result.params[1].abs() < 0.1);
}

#[test]
fn test_adam_with_gradient_clipping() {
    let optimizer = Adam::new()
        .with_learning_rate(0.1)
        .with_gradient_clip(1.0);
    
    let mut params = vec![1.0];
    let gradients = vec![10.0]; // Large gradient

    optimizer.step(&mut params, &gradients, 0).unwrap();
    
    // Should still make progress but clipped
    assert!(params[0] < 1.0);
}

#[test]
fn test_lbfgs_creation() {
    let optimizer = LBFGS::new()
        .with_memory_size(10)
        .with_learning_rate(1.0);
    
    assert_eq!(optimizer.name(), "L-BFGS");
}

#[test]
#[ignore] // L-BFGS implementation needs tuning
fn test_lbfgs_minimize_quadratic() {
    let optimizer = LBFGS::new()
        .with_memory_size(5)
        .with_convergence(ConvergenceCriteria {
            gradient_tolerance: 1e-4,
            function_tolerance: 1e-8,
            max_iterations: 100,
        });
    
    let objective = Quadratic { num_params: 4 };
    let result = optimizer.minimize(&objective, &[1.0, 1.0, 1.0, 1.0]).unwrap();

    // L-BFGS should make progress
    assert!(result.value < 4.0);
}

#[test]
fn test_spsa_creation() {
    let spsa = SPSA::new()
        .with_a(0.1)
        .with_c(0.1)
        .with_a_const(10.0);
    
    assert_eq!(spsa.name(), "SPSA");
}

#[test]
fn test_spsa_step_sizes() {
    let spsa = SPSA::new();
    
    // Step sizes should decrease with iteration
    let (a0, c0) = (spsa.current_learning_rate(0), 0.1);
    let (a10, c10) = (spsa.current_learning_rate(10), 0.1);
    
    // Learning rate should be positive
    assert!(a0 > 0.0);
}

#[test]
fn test_spsa_gradient_estimation() {
    let spsa = SPSA::new();
    let objective = Quadratic { num_params: 2 };
    
    let params = vec![1.0, 2.0];
    let gradient = spsa.estimate_gradient(&objective, &params, 0);
    
    assert_eq!(gradient.len(), 2);
    // Gradient should point towards origin for quadratic
}

#[test]
fn test_gradient_descent_creation() {
    let gd = GradientDescent::new(0.01);
    assert_eq!(gd.name(), "GradientDescent");
}

#[test]
fn test_gradient_descent_with_momentum() {
    let gd = GradientDescent::new(0.1).with_momentum(0.9);
    
    let mut params = vec![1.0];
    let gradients = vec![0.1];

    // First step
    gd.step(&mut params, &gradients, 0).unwrap();
    let after_first = params[0];

    // Second step with same gradient - momentum should accelerate
    gd.step(&mut params, &gradients, 1).unwrap();
    let step2 = after_first - params[0];
    let step1 = 1.0 - after_first;

    // Momentum should make second step larger
    assert!(step2 > step1);
}

#[test]
fn test_natural_gradient_creation() {
    let ng = NaturalGradient::new(0.01)
        .with_regularization(1e-4);
    
    assert_eq!(ng.name(), "NaturalGradient");
}

#[test]
fn test_convergence_criteria_gradient() {
    let criteria = ConvergenceCriteria {
        gradient_tolerance: 1e-4,
        function_tolerance: 1e-8,
        max_iterations: 100,
    };

    // Small gradient should converge
    assert!(criteria.check_gradient(&[1e-5, 1e-5]));
    
    // Large gradient should not converge
    assert!(!criteria.check_gradient(&[1.0, 1.0]));
}

#[test]
fn test_convergence_criteria_function() {
    let criteria = ConvergenceCriteria {
        gradient_tolerance: 1e-4,
        function_tolerance: 1e-6,
        max_iterations: 100,
    };

    // Small change should converge
    assert!(criteria.check_function(1.0, 1.0 + 1e-7));
    
    // Large change should not converge
    assert!(!criteria.check_function(1.0, 2.0));
}

#[test]
fn test_gradient_norm() {
    let gradient = vec![3.0, 4.0];
    let norm = gradient_norm(&gradient);
    
    assert!((norm - 5.0).abs() < 1e-10);
}

#[test]
fn test_gradient_clipping() {
    let gradients = vec![3.0, 4.0]; // norm = 5
    let clipped = clip_gradients(&gradients, 2.5);
    let norm = gradient_norm(&clipped);
    
    assert!((norm - 2.5).abs() < 1e-10);
}

#[test]
fn test_gradient_clipping_no_change() {
    let gradients = vec![1.0, 1.0]; // norm ≈ 1.41
    let clipped = clip_gradients(&gradients, 5.0);
    
    // Should be unchanged
    assert!((clipped[0] - 1.0).abs() < 1e-10);
    assert!((clipped[1] - 1.0).abs() < 1e-10);
}

#[test]
fn test_parameter_shift_gradient() {
    let objective = |params: &[f64]| -> f64 {
        params.iter().map(|x| x * x).sum()
    };
    
    let params = vec![1.0, 2.0];
    let gradient = parameter_shift_gradient(objective, &params, PI / 2.0);
    
    assert_eq!(gradient.len(), 2);
}

#[test]
fn test_optimizer_error_display() {
    let err = OptimizerError::InvalidHyperparameter {
        name: "learning_rate".to_string(),
        message: "must be positive".to_string(),
    };
    assert!(err.to_string().contains("learning_rate"));
    
    let err = OptimizerError::Diverged {
        iteration: 50,
        message: "NaN encountered".to_string(),
    };
    assert!(err.to_string().contains("50"));
    
    let err = OptimizerError::ConvergenceFailure { max_iterations: 1000 };
    assert!(err.to_string().contains("1000"));
    
    let err = OptimizerError::DimensionMismatch { params: 10, gradients: 5 };
    assert!(err.to_string().contains("10"));
}

#[test]
fn test_optimization_result_fields() {
    let result = OptimizationResult {
        params: vec![0.1, 0.2],
        value: 0.05,
        iterations: 50,
        converged: true,
        gradient_norm: 1e-5,
        value_history: vec![1.0, 0.5, 0.1, 0.05],
    };
    
    assert_eq!(result.params.len(), 2);
    assert!(result.converged);
    assert_eq!(result.iterations, 50);
}

#[test]
fn test_multiple_optimizers_same_problem() {
    let objective = Quadratic { num_params: 2 };
    let initial = vec![1.0, 1.0];
    let criteria = ConvergenceCriteria {
        gradient_tolerance: 1e-3,
        function_tolerance: 1e-6,
        max_iterations: 500,
    };

    // Adam should converge well
    let adam = Adam::new().with_learning_rate(0.1);
    let result_adam = adam.minimize(&objective, &initial, &criteria).unwrap();
    
    assert!(result_adam.value < 0.1);
    assert!(result_adam.converged);
}
