use nalgebra::{DMatrix, DVector};
use std::f64;

/// Solves a Linear Program using the Affine Scaling Interior Point Method.
///
/// Minimize c^T * x
/// Subject to Ax = b
///            x >= 0
///
/// # Arguments
/// * `a` - The constraint matrix (m x n)
/// * `b` - The constraint vector (m)
/// * `c` - The cost vector (n)
/// * `x_start` - An initial STRICTLY FEASIBLE point (Ax = b and x > 0)
/// * `alpha` - Step size scaling factor (0 < alpha < 1), typically 0.9 or 0.99
/// * `epsilon` - Convergence tolerance
pub fn karmarkar_affine_scaling(
    a: &DMatrix<f64>,
    b: &DVector<f64>, // Included for completeness, though Affine Scaling relies mostly on A and c
    c: &DVector<f64>,
    x_start: &DVector<f64>,
    alpha: f64,
    epsilon: f64,
) -> Result<DVector<f64>, String> {
    let mut x = x_start.clone();
    let mut iteration = 0;
    let max_iter = 1000;

    // Validate initial point feasibility
    let feasibility_check = a * &x - b;
    if feasibility_check.norm() > 1e-4 {
        return Err("The provided starting point is not feasible (Ax != b).".to_string());
    }

    while iteration < max_iter {
        // 1. Construct the scaling matrix D = diag(x)
        // We use D^2 directly in formulas usually, which is diag(x_i^2)
        let d_diag: Vec<f64> = x.iter().cloned().collect();
        let d_mat = DMatrix::from_diagonal(&DVector::from_vec(d_diag.clone()));
        
        // We need D^2 for the projection math
        let d2_mat = &d_mat * &d_mat;

        // 2. Compute the Dual Estimates (w)
        // Formula: w = (A D^2 A^T)^-1 A D^2 c
        // This represents the projection of the cost vector onto constraints
        let a_t = a.transpose();
        let ada_t = a * &d2_mat * &a_t;
        
        // Invert (A D^2 A^T). In production, use Cholesky decomposition instead of explicit inversion.
        let ada_inv = match ada_t.try_inverse() {
            Some(inv) => inv,
            None => return Err("Matrix is singular, cannot invert. Problem may be degenerate.".to_string()),
        };

        let w = &ada_inv * a * &d2_mat * c;

        // 3. Compute Reduced Costs (r)
        // r = c - A^T w
        let r = c - &a_t * &w;

        // 4. Compute Descent Direction (dx) in original space
        // dx = -D^2 r
        let dx = -1.0 * &d2_mat * &r;

        // Check for convergence (if direction is effectively zero)
        if dx.norm() < epsilon {
            break;
        }

        // 5. Calculate Step Size (beta)
        // We must ensure we stay inside the feasible region (x > 0).
        // We look for the most restrictive coordinate: min(-x_i / dx_i) where dx_i < 0
        let mut min_ratio = f64::INFINITY;
        let mut found_negative_dx = false;

        for i in 0..dx.len() {
            if dx[i] < 0.0 {
                let ratio = -x[i] / dx[i];
                if ratio < min_ratio {
                    min_ratio = ratio;
                }
                found_negative_dx = true;
            }
        }

        // If no component of dx is negative, the solution is unbounded (-infinity)
        if !found_negative_dx {
            return Err("Problem is unbounded.".to_string());
        }

        // 6. Update x
        // x_new = x + alpha * beta * dx
        // alpha serves as a safety margin (e.g., 0.99) to never hit the boundary exactly (which is 0)
        x = x + (alpha * min_ratio) * dx;

        iteration += 1;
    }

    Ok(x)
}

fn main() {
    // --- Example Problem ---
    // Minimize -2x -3y (equivalent to Maximize 2x + 3y)
    // Subject to:
    // x + y + s1 = 4
    // 2x + y + s2 = 5
    // x, y, s1, s2 >= 0
    
    // Setup Matrices
    // Variables vector: [x, y, s1, s2]
    // A matrix (2 constraints, 4 variables)
    let a = DMatrix::from_row_slice(2, 4, &[
        1.0, 1.0, 1.0, 0.0,
        2.0, 1.0, 0.0, 1.0,
    ]);

    let b = DVector::from_vec(vec![4.0, 5.0]);
    
    // Cost vector (minimization form)
    let c = DVector::from_vec(vec![-2.0, -3.0, 0.0, 0.0]);

    // Initial Feasible Point (Strictly interior)
    // Let's pick x=1, y=1.
    // s1 = 4 - 1 - 1 = 2
    // s2 = 5 - 2(1) - 1 = 2
    // Point: [1.0, 1.0, 2.0, 2.0]
    let x_start = DVector::from_vec(vec![1.0, 1.0, 2.0, 2.0]);

    println!("Starting Interior Point Algorithm...");
    match karmarkar_affine_scaling(&a, &b, &c, &x_start, 0.99, 1e-6) {
        Ok(result) => {
            println!("--- Optimal Solution Found ---");
            println!("x  = {:.4}", result[0]);
            println!("y  = {:.4}", result[1]);
            println!("s1 = {:.4}", result[2]);
            println!("s2 = {:.4}", result[3]);
            
            let obj_val = c.dot(&result);
            println!("Objective Value (Min): {:.4}", obj_val);
        },
        Err(e) => println!("Error: {}", e),
    }
}