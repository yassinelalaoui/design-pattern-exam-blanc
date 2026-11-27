package com.neuralnetwork.training;

import com.neuralnetwork.exceptions.InvalidArchitectureException;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests unitaires des fonctions de perte : MSE et Cross-Entropy.
 */
class LossFunctionTest {

    // ── MeanSquaredErrorLoss ──────────────────────────────────────────────────

    @Test
    void mse_shouldReturnZeroForPerfectPrediction() {
        LossFunction mse = new MeanSquaredErrorLoss();
        double loss = mse.computeLoss(new double[]{0.5, 0.8}, new double[]{0.5, 0.8});
        assertEquals(0.0, loss, 1e-15);
    }

    @Test
    void mse_shouldComputeLossCorrectly() {
        LossFunction mse = new MeanSquaredErrorLoss();
        // L = ((1-0)^2 + (0-1)^2) / 2 = (1 + 1) / 2 = 1.0
        double loss = mse.computeLoss(new double[]{1.0, 0.0}, new double[]{0.0, 1.0});
        assertEquals(1.0, loss, 1e-9);
    }

    @Test
    void mse_shouldComputeGradientCorrectly() {
        LossFunction mse = new MeanSquaredErrorLoss();
        // grad[i] = 2/n * (pred - target)
        // pred=[0.8, 0.2], target=[1.0, 0.0], n=2
        // grad[0] = 2/2 * (0.8 - 1.0) = -0.2
        // grad[1] = 2/2 * (0.2 - 0.0) =  0.2
        double[] grad = mse.computeOutputGradient(new double[]{0.8, 0.2}, new double[]{1.0, 0.0});
        assertEquals(-0.2, grad[0], 1e-9);
        assertEquals(0.2, grad[1], 1e-9);
    }

    @Test
    void mse_shouldRejectNullOrMismatchedDimensions() {
        LossFunction mse = new MeanSquaredErrorLoss();
        assertThrows(InvalidArchitectureException.class,
                () -> mse.computeLoss(null, new double[]{1.0}));
        assertThrows(InvalidArchitectureException.class,
                () -> mse.computeLoss(new double[]{1.0}, new double[]{1.0, 2.0}));
        assertThrows(InvalidArchitectureException.class,
                () -> mse.computeLoss(new double[]{}, new double[]{}));
    }

    // ── CrossEntropyLoss ──────────────────────────────────────────────────────

    @Test
    void ce_shouldReturnNearZeroForPerfectProbability() {
        LossFunction ce = new CrossEntropyLoss();
        // -1*log(0.9999...) ≈ 0
        double loss = ce.computeLoss(new double[]{0.9999, 0.0001}, new double[]{1.0, 0.0});
        assertTrue(loss < 0.001, "Loss should be near zero for near-perfect prediction");
    }

    @Test
    void ce_gradientShouldBePredMinusTarget() {
        LossFunction ce = new CrossEntropyLoss();
        // Softmax+CE : grad = pred - target
        double[] pred = {0.7, 0.3};
        double[] target = {1.0, 0.0};
        double[] grad = ce.computeOutputGradient(pred, target);
        assertEquals(-0.3, grad[0], 1e-9); // 0.7 - 1.0
        assertEquals(0.3, grad[1], 1e-9);  // 0.3 - 0.0
    }

    @Test
    void ce_shouldRejectNullOrMismatchedDimensions() {
        LossFunction ce = new CrossEntropyLoss();
        assertThrows(InvalidArchitectureException.class,
                () -> ce.computeLoss(null, new double[]{1.0}));
        assertThrows(InvalidArchitectureException.class,
                () -> ce.computeLoss(new double[]{1.0}, new double[]{1.0, 2.0}));
    }
}

