"""
Temperature-Scaled Reranker Confidence Calibration Engine.

Provides Platt scaling, temperature scaling, and isotonic probability calibration
for neural cross-encoder rerankers. Computes Expected Calibration Error (ECE),
Maximum Calibration Error (MCE), Brier Score, and negative log-likelihood (NLL).
Enables downstream reasoning agents to trust relevance scores as true Bayesian posteriors.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("krone.rag.reranker_calibration")


class CalibrationMethod(str, Enum):
    """Supported confidence calibration methodologies."""
    TEMPERATURE_SCALING = "temperature_scaling"
    PLATT_SCALING = "platt_scaling"
    ISOTONIC_REGRESSION = "isotonic_regression"
    IDENTITY = "identity"


@dataclass(frozen=True)
class CalibrationMetrics:
    """Quantitative calibration error metrics evaluated on validation holdout."""
    expected_calibration_error: float
    maximum_calibration_error: float
    brier_score: float
    negative_log_likelihood: float
    num_samples: int
    bin_accuracies: List[float] = field(default_factory=list)
    bin_confidences: List[float] = field(default_factory=list)
    bin_counts: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ece": round(self.expected_calibration_error, 5),
            "mce": round(self.maximum_calibration_error, 5),
            "brier_score": round(self.brier_score, 5),
            "nll": round(self.negative_log_likelihood, 5),
            "num_samples": self.num_samples,
            "bin_accuracies": [round(a, 4) for a in self.bin_accuracies],
            "bin_confidences": [round(c, 4) for c in self.bin_confidences],
            "bin_counts": self.bin_counts,
        }


@dataclass
class CalibratedScore:
    """Wrapper holding raw model logit score and its calibrated posterior probability."""
    raw_score: float
    calibrated_probability: float
    method_used: CalibrationMethod
    confidence_interval: Tuple[float, float] = (0.0, 1.0)

    @property
    def is_reliable(self) -> bool:
        """Determines if prediction confidence is sufficiently unambiguous."""
        return self.calibrated_probability >= 0.70 or self.calibrated_probability <= 0.30


class RerankerCalibrator:
    """
    High-precision calibration engine for reranker output logits.
    
    Transforms unbounded real-valued cross-encoder output logits z in (-inf, +inf)
    or uncalibrated sigmoid scores s in (0, 1) into true empirical probabilities
    P(Relevant = 1 | z).
    """

    def __init__(
        self,
        default_method: CalibrationMethod = CalibrationMethod.TEMPERATURE_SCALING,
        initial_temperature: float = 1.0,
        initial_bias: float = 0.0,
        num_bins: int = 15,
    ) -> None:
        self._default_method = default_method
        self._temperature = max(0.01, float(initial_temperature))
        self._bias = float(initial_bias)
        self._num_bins = max(5, int(num_bins))
        self._lock = threading.RWMutex() if hasattr(threading, "RWMutex") else threading.RLock()
        
        # Isotonic regression piecewise step knots: List of (threshold_x, prob_y)
        self._isotonic_knots: List[Tuple[float, float]] = []
        self._last_metrics: Optional[CalibrationMetrics] = None

    @property
    def temperature(self) -> float:
        with self._lock:
            return self._temperature

    @property
    def bias(self) -> float:
        with self._lock:
            return self._bias

    @property
    def method(self) -> CalibrationMethod:
        return self._default_method

    def calibrate_single(
        self,
        raw_score: float,
        method: Optional[CalibrationMethod] = None,
    ) -> CalibratedScore:
        """Calibrates a single raw logit or confidence score."""
        method_to_use = method or self._default_method
        prob = self._apply_calibration(raw_score, method_to_use)
        
        # Calculate approximate 95% Wilson-style confidence interval
        margin = 0.05 * (1.0 - abs(2.0 * prob - 1.0))
        lower = max(0.0, prob - margin)
        upper = min(1.0, prob + margin)
        
        return CalibratedScore(
            raw_score=raw_score,
            calibrated_probability=prob,
            method_used=method_to_use,
            confidence_interval=(lower, upper),
        )

    def calibrate_batch(
        self,
        raw_scores: Sequence[float],
        method: Optional[CalibrationMethod] = None,
    ) -> List[CalibratedScore]:
        """Calibrates an iterable batch of raw cross-encoder scores."""
        return [self.calibrate_single(s, method=method) for s in raw_scores]

    def _apply_calibration(self, raw_score: float, method: CalibrationMethod) -> float:
        """Internal worker executing mathematical calibration transform."""
        if method == CalibrationMethod.IDENTITY:
            # Safe sigmoid bounding
            return self._sigmoid(raw_score)

        if method == CalibrationMethod.TEMPERATURE_SCALING:
            with self._lock:
                temp = self._temperature
            scaled_logit = raw_score / max(1e-4, temp)
            return self._sigmoid(scaled_logit)

        if method == CalibrationMethod.PLATT_SCALING:
            with self._lock:
                temp = self._temperature
                bias = self._bias
            # Platt formulation: sigmoid(a * z + b), where a = 1 / temp
            scaled_logit = (raw_score / max(1e-4, temp)) + bias
            return self._sigmoid(scaled_logit)

        if method == CalibrationMethod.ISOTONIC_REGRESSION:
            with self._lock:
                knots = list(self._isotonic_knots)
            if not knots:
                # Fallback to temperature scaling if isotonic not yet fitted
                return self._apply_calibration(raw_score, CalibrationMethod.TEMPERATURE_SCALING)
            
            # Stepwise lookup across isotonic monotonic piecewise steps
            if raw_score <= knots[0][0]:
                return knots[0][1]
            if raw_score >= knots[-1][0]:
                return knots[-1][1]
            
            for i in range(len(knots) - 1):
                x0, y0 = knots[i]
                x1, y1 = knots[i + 1]
                if x0 <= raw_score <= x1:
                    if abs(x1 - x0) < 1e-9:
                        return y0
                    ratio = (raw_score - x0) / (x1 - x0)
                    return y0 + ratio * (y1 - y0)
            return knots[-1][1]

        return self._sigmoid(raw_score)

    @staticmethod
    def _sigmoid(z: float) -> float:
        """Numerically stable standard sigmoid function."""
        if z >= 35.0:
            return 1.0
        if z <= -35.0:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))

    def fit_temperature(
        self,
        validation_logits: Sequence[float],
        labels: Sequence[int],
        learning_rate: float = 0.05,
        max_iterations: int = 250,
        tolerance: float = 1e-6,
    ) -> CalibrationMetrics:
        """
        Fits optimal temperature T > 0 using gradient descent on Cross-Entropy Loss (NLL).
        Preserves model ranking order while strictly adjusting confidence spread.
        """
        if len(validation_logits) != len(labels):
            raise ValueError(
                f"Validation logits count ({len(validation_logits)}) must match labels count ({len(labels)})"
            )
        if not validation_logits:
            raise ValueError("Cannot fit calibration on an empty dataset.")

        n = len(labels)
        current_temp = 1.5

        for iteration in range(max_iterations):
            # Compute cross-entropy gradient with respect to temperature T
            grad = 0.0
            total_nll = 0.0

            for z, y in zip(validation_logits, labels):
                p = self._sigmoid(z / current_temp)
                p_clamped = max(1e-12, min(1.0 - 1e-12, p))
                
                # NLL contribution
                if y == 1:
                    total_nll -= math.log(p_clamped)
                else:
                    total_nll -= math.log(1.0 - p_clamped)

                # d(NLL)/dT = (p - y) * (-z / T^2)
                error = p - float(y)
                grad += error * (-z / (current_temp ** 2))

            grad /= n
            total_nll /= n

            # Projected gradient update (constrain T >= 0.05)
            step = learning_rate * grad
            new_temp = max(0.05, current_temp - step)

            if abs(new_temp - current_temp) < tolerance:
                current_temp = new_temp
                break
            current_temp = new_temp

        with self._lock:
            self._temperature = current_temp

        logger.info(
            f"Fitted Reranker Temperature: T={current_temp:.4f} across {n} calibration samples."
        )

        metrics = self.evaluate(validation_logits, labels, CalibrationMethod.TEMPERATURE_SCALING)
        with self._lock:
            self._last_metrics = metrics
        return metrics

    def fit_platt(
        self,
        validation_logits: Sequence[float],
        labels: Sequence[int],
        learning_rate: float = 0.05,
        max_iterations: int = 300,
    ) -> CalibrationMetrics:
        """
        Fits 2-parameter Platt scaling: a * z + b where a = 1 / T.
        Optimizes scale and shift jointly.
        """
        if len(validation_logits) != len(labels) or not validation_logits:
            raise ValueError("Invalid validation dataset provided for Platt scaling.")

        n = len(labels)
        a = 1.0 / self._temperature
        b = self._bias

        for _ in range(max_iterations):
            grad_a = 0.0
            grad_b = 0.0

            for z, y in zip(validation_logits, labels):
                logit = a * z + b
                p = self._sigmoid(logit)
                err = p - float(y)
                grad_a += err * z
                grad_b += err

            grad_a /= n
            grad_b /= n

            a -= learning_rate * grad_a
            b -= learning_rate * grad_b
            a = max(0.01, a)

        with self._lock:
            self._temperature = 1.0 / a
            self._bias = b

        logger.info(f"Fitted Platt Scaling: a={a:.4f} (T={1.0/a:.4f}), b={b:.4f}")
        metrics = self.evaluate(validation_logits, labels, CalibrationMethod.PLATT_SCALING)
        with self._lock:
            self._last_metrics = metrics
        return metrics

    def fit_isotonic(
        self,
        validation_logits: Sequence[float],
        labels: Sequence[int],
    ) -> CalibrationMetrics:
        """
        Fits non-parametric isotonic regression via Pool Adjacent Violators Algorithm (PAVA).
        Ensures strict non-decreasing monotonic probability curve.
        """
        if len(validation_logits) != len(labels) or not validation_logits:
            raise ValueError("Validation set cannot be empty for isotonic regression.")

        # Sort pairs by raw score
        paired = sorted(zip(validation_logits, [float(y) for y in labels]), key=lambda item: item[0])
        x_vals = [p[0] for p in paired]
        y_vals = [p[1] for p in paired]
        weights = [1.0] * len(paired)

        # Pool Adjacent Violators (PAVA)
        n = len(y_vals)
        block_y = list(y_vals)
        block_w = list(weights)
        block_x = list(x_vals)

        i = 0
        while i < len(block_y) - 1:
            if block_y[i] > block_y[i + 1]:
                # Pool violator
                w_new = block_w[i] + block_w[i + 1]
                y_new = (block_y[i] * block_w[i] + block_y[i + 1] * block_w[i + 1]) / w_new
                
                block_y[i] = y_new
                block_w[i] = w_new
                # Merge x coordinate by midpoint
                block_x[i] = (block_x[i] + block_x[i + 1]) / 2.0

                del block_y[i + 1]
                del block_w[i + 1]
                del block_x[i + 1]

                # Backtrack to check if pooling caused earlier violation
                if i > 0:
                    i -= 1
            else:
                i += 1

        # Save knots
        knots = [(block_x[j], max(0.0, min(1.0, block_y[j]))) for j in range(len(block_x))]
        with self._lock:
            self._isotonic_knots = knots

        logger.info(f"Fitted Isotonic Regression with {len(knots)} monotonic segments.")
        metrics = self.evaluate(validation_logits, labels, CalibrationMethod.ISOTONIC_REGRESSION)
        with self._lock:
            self._last_metrics = metrics
        return metrics

    def evaluate(
        self,
        raw_scores: Sequence[float],
        labels: Sequence[int],
        method: Optional[CalibrationMethod] = None,
    ) -> CalibrationMetrics:
        """
        Evaluates Expected Calibration Error (ECE), MCE, Brier Score, and NLL on a test dataset.
        Partitions probabilities into uniform probability bins [0, 1].
        """
        if len(raw_scores) != len(labels) or not raw_scores:
            raise ValueError("Scores and labels mismatch or are empty.")

        n = len(raw_scores)
        probs = [self._apply_calibration(s, method or self._default_method) for s in raw_scores]

        # 1. Brier Score
        brier = sum((p - float(y)) ** 2 for p, y in zip(probs, labels)) / n

        # 2. Negative Log-Likelihood
        nll = 0.0
        for p, y in zip(probs, labels):
            p_c = max(1e-12, min(1.0 - 1e-12, p))
            if y == 1:
                nll -= math.log(p_c)
            else:
                nll -= math.log(1.0 - p_c)
        nll /= n

        # 3. Binning for ECE and MCE
        bin_size = 1.0 / self._num_bins
        bins: List[List[Tuple[float, int]]] = [[] for _ in range(self._num_bins)]

        for p, y in zip(probs, labels):
            bin_idx = min(int(p / bin_size), self._num_bins - 1)
            bins[bin_idx].append((p, y))

        ece = 0.0
        mce = 0.0
        bin_accuracies: List[float] = []
        bin_confidences: List[float] = []
        bin_counts: List[int] = []

        for b in bins:
            count = len(b)
            bin_counts.append(count)
            if count == 0:
                bin_accuracies.append(0.0)
                bin_confidences.append(0.0)
                continue

            avg_conf = sum(item[0] for item in b) / count
            avg_acc = sum(item[1] for item in b) / count
            gap = abs(avg_acc - avg_conf)

            bin_accuracies.append(avg_acc)
            bin_confidences.append(avg_conf)

            ece += (count / n) * gap
            if gap > mce:
                mce = gap

        return CalibrationMetrics(
            expected_calibration_error=ece,
            maximum_calibration_error=mce,
            brier_score=brier,
            negative_log_likelihood=nll,
            num_samples=n,
            bin_accuracies=bin_accuracies,
            bin_confidences=bin_confidences,
            bin_counts=bin_counts,
        )

    def get_status(self) -> Dict[str, Any]:
        """Provides status summary for telemetry and health monitoring."""
        with self._lock:
            return {
                "method": self._default_method.value,
                "temperature": round(self._temperature, 4),
                "bias": round(self._bias, 4),
                "num_isotonic_knots": len(self._isotonic_knots),
                "last_metrics": self._last_metrics.to_dict() if self._last_metrics else None,
            }
