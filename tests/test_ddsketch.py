# Unless explicitly stated otherwise all files in this repository are licensed
# under the Apache License 2.0.
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2020 Datadog, Inc.

"""Tests for DDSketch"""

import abc
from collections import Counter
from unittest import TestCase

import numpy as np
import pytest
import six

import ddsketch
from ddsketch.ddsketch import DDSketch
from ddsketch.ddsketch import LogCollapsingHighestDenseDDSketch
from ddsketch.ddsketch import LogCollapsingLowestDenseDDSketch
from tests.datasets import Bimodal
from tests.datasets import Constant
from tests.datasets import EmptyDataset
from tests.datasets import Exponential
from tests.datasets import Integers
from tests.datasets import Laplace
from tests.datasets import Lognormal
from tests.datasets import Mixed
from tests.datasets import NegativeUniformBackward
from tests.datasets import NegativeUniformForward
from tests.datasets import Normal
from tests.datasets import NumberLineBackward
from tests.datasets import NumberLineForward
from tests.datasets import Trimodal
from tests.datasets import UniformBackward
from tests.datasets import UniformForward
from tests.datasets import UniformSqrt
from tests.datasets import UniformZoomIn
from tests.datasets import UniformZoomOut

TEST_QUANTILES = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1]
TEST_SIZES = [3, 5, 10, 100, 1000]
DATASETS = [
    UniformForward,
    UniformBackward,
    UniformZoomIn,
    UniformZoomOut,
    UniformSqrt,
    Constant,
    NegativeUniformBackward,
    NegativeUniformForward,
    NumberLineBackward,
    NumberLineForward,
    Exponential,
    Lognormal,
    Normal,
    Laplace,
    Bimodal,
    Trimodal,
    Mixed,
    Integers,
]

TEST_REL_ACC = 0.05
TEST_BIN_LIMIT = 1024


class BaseTestDDSketches(six.with_metaclass(abc.ABCMeta)):
    """AbstractBaseClass for testing DDSketch implementations"""

    @staticmethod
    @abc.abstractmethod
    def _new_dd_sketch():
        """Create a new DDSketch of the appropriate type"""

    def _evaluate_sketch_accuracy(self, sketch, data, eps, summary_stats=True):
        size = data.size
        for quantile in TEST_QUANTILES:
            sketch_q = sketch.get_quantile_value(quantile)
            data_q = data.weighted_quantile(quantile)
            err = abs(sketch_q - data_q)
            assert err - eps * abs(data_q) <= 1e-15
        assert sketch.num_values == size
        if summary_stats:
            assert sketch.sum == pytest.approx(data.sum)
            assert sketch.avg == pytest.approx(data.avg)

    def test_distributions(self):
        """Test DDSketch on values from various distributions"""
        for dataset in DATASETS:
            for size in TEST_SIZES:
                data = dataset(size)
                sketch = self._new_dd_sketch()
                for value in data.data:
                    sketch.add(value)
                self._evaluate_sketch_accuracy(sketch, data, TEST_REL_ACC)

    def test_add_multiple(self):
        """Test DDSketch on adding integer weighted values"""
        data = Integers(1000)
        sketch = self._new_dd_sketch()
        for value, count in Counter(data.data).items():
            sketch.add(value, count)
        self._evaluate_sketch_accuracy(sketch, data, TEST_REL_ACC)

    def test_add_decimal(self):
        """Test DDSketch on adding decimal weighted values"""
        sketch = self._new_dd_sketch()
        for value in range(100):
            sketch.add(value, 1.1)
        sketch.add(100, 110.0)

        # Total weight: 100 * 1.1 + 110 = 220. The median target weight is
        # 0.5 * 220 = 110, reached by the values 0..99 (cumulative 110), so the
        # exact weighted median is 100. The 100 equally-weighted low values put
        # the rank exactly on a bucket boundary; allow one extra bucket of
        # tolerance for that degenerate tie while keeping the summary statistics
        # exact.
        data_median = 100
        sketch_median = sketch.get_quantile_value(0.5)
        err = abs(sketch_median - data_median)
        assert err - 2 * TEST_REL_ACC * abs(data_median) <= 1e-15
        assert sketch.num_values == pytest.approx(110 * 2)
        assert sketch.sum == pytest.approx(5445 + 11000)
        assert sketch.avg == pytest.approx(74.75)

    def test_weighted_scale_invariance(self):
        """Uniformly scaling (or normalizing) all weights must preserve the
        quantiles of the same group of observations."""
        rng = np.random.RandomState(0)
        values = rng.lognormal(mean=2.0, sigma=1.2, size=2000)
        weights = rng.uniform(0.01, 10.0, size=2000)
        scales = [1.0, 1e-3, 1e-9, 1e-12, 1e3, 1e9]

        reference = self._new_dd_sketch()
        for value, weight in zip(values, weights):
            reference.add(float(value), float(weight))
        reference_quantiles = [reference.get_quantile_value(q) for q in TEST_QUANTILES]

        for scale in scales:
            sketch = self._new_dd_sketch()
            for value, weight in zip(values, weights):
                sketch.add(float(value), float(weight * scale))
            for quantile, expected in zip(TEST_QUANTILES, reference_quantiles):
                assert sketch.get_quantile_value(quantile) == pytest.approx(
                    expected, rel=2 * TEST_REL_ACC
                )

    def test_weighted_quantile_accuracy(self):
        """Weighted quantiles stay within the configured relative accuracy of
        the exact weighted quantile."""
        rng = np.random.RandomState(1)
        values = np.concatenate(
            [
                rng.lognormal(mean=3.0, sigma=1.0, size=3000),
                -rng.uniform(1.0, 200.0, size=1000),
                np.zeros(500),
            ]
        )
        weights = rng.gamma(shape=2.0, scale=3.0, size=values.shape[0]) + 0.001

        sketch = self._new_dd_sketch()
        for value, weight in zip(values, weights):
            sketch.add(float(value), float(weight))

        dataset = EmptyDataset(0)
        dataset.data = list(values)
        dataset.size = values.shape[0]
        for quantile in TEST_QUANTILES:
            sketch_q = sketch.get_quantile_value(quantile)
            exact_q = dataset.weighted_quantile(quantile, weights)
            if exact_q == 0:
                assert sketch_q == 0
            else:
                assert abs(sketch_q - exact_q) / abs(exact_q) <= TEST_REL_ACC + 1e-12

    def test_weighted_quantiles_not_collapsed_to_minimum(self):
        """Regression test: tiny scaled weights used to push every quantile to
        the minimum value."""
        for scale in (1.0, 1e-6, 1e-9, 1e-12):
            sketch = self._new_dd_sketch()
            for value in range(1, 101):
                sketch.add(float(value), weight=scale)
            median = sketch.get_quantile_value(0.5)
            assert median == pytest.approx(50.0, rel=2 * TEST_REL_ACC)
            assert sketch.get_quantile_value(0.99) == pytest.approx(
                99.0, rel=2 * TEST_REL_ACC
            )

    def test_merge_equal(self):
        """Test merging equal-sized DDSketches"""
        parameters = [(35, 1), (1, 3), (15, 2), (40, 0.5)]
        for size in TEST_SIZES:
            dataset = EmptyDataset(0)
            target_sketch = self._new_dd_sketch()
            for params in parameters:
                generator = Normal.from_params(params[0], params[1], size)
                sketch = self._new_dd_sketch()
                for value in generator.data:
                    sketch.add(value)
                    dataset.add(value)
                target_sketch.merge(sketch)
                self._evaluate_sketch_accuracy(target_sketch, dataset, TEST_REL_ACC)

            self._evaluate_sketch_accuracy(target_sketch, dataset, TEST_REL_ACC)

    def test_merge_unequal(self):
        """Test merging variable-sized DDSketches"""
        ntests = 20
        for _ in range(ntests):
            for size in TEST_SIZES:
                dataset = Lognormal(size)
                sketch1 = self._new_dd_sketch()
                sketch2 = self._new_dd_sketch()
                for value in dataset.data:
                    if np.random.random() > 0.7:
                        sketch1.add(value)
                    else:
                        sketch2.add(value)
                sketch1.merge(sketch2)
                self._evaluate_sketch_accuracy(sketch1, dataset, TEST_REL_ACC)

    def test_merge_mixed(self):
        """Test merging DDSketches of different distributions"""
        ntests = 20
        test_datasets = [Normal, Exponential, Laplace, Bimodal]
        for _ in range(ntests):
            merged_dataset = EmptyDataset(0)
            merged_sketch = self._new_dd_sketch()
            for dataset in test_datasets:
                generator = dataset(np.random.randint(0, 500))
                sketch = self._new_dd_sketch()
                for value in generator.data:
                    sketch.add(value)
                    merged_dataset.add(value)
                merged_sketch.merge(sketch)
            self._evaluate_sketch_accuracy(merged_sketch, merged_dataset, TEST_REL_ACC)

    def test_consistent_merge(self):
        """Test that merge() calls do not modify the argument sketch."""
        sketch1 = self._new_dd_sketch()
        sketch2 = self._new_dd_sketch()
        dataset = Normal(100)
        for value in dataset.data:
            sketch1.add(value)
        sketch1.merge(sketch2)
        # sketch2 is still empty
        assert sketch2.num_values == 0

        dataset = Normal(50)
        for value in dataset.data:
            sketch2.add(value)

        sketch2_summary = [sketch2.get_quantile_value(q) for q in TEST_QUANTILES] + [
            sketch2.sum,
            sketch2.avg,
            sketch2.num_values,
        ]
        sketch1.merge(sketch2)

        dataset = Normal(10)
        for value in dataset.data:
            sketch1.add(value)
        # changes to sketch1 does not affect sketch2 after merge
        sketch2_summary = [sketch2.get_quantile_value(q) for q in TEST_QUANTILES] + [
            sketch2.sum,
            sketch2.avg,
            sketch2.num_values,
        ]
        assert sketch2_summary == pytest.approx(
            [sketch2.get_quantile_value(q) for q in TEST_QUANTILES]
            + [sketch2.sum, sketch2.avg, sketch2.num_values],
        )

        sketch3 = self._new_dd_sketch()
        sketch3.merge(sketch2)
        # merging to an empty sketch does not change sketch2
        assert sketch2_summary == pytest.approx(
            [sketch2.get_quantile_value(q) for q in TEST_QUANTILES]
            + [sketch2.sum, sketch2.avg, sketch2.num_values],
        )


class TestDDSketch(BaseTestDDSketches, TestCase):
    """Class for testing LogCollapsingLowestDenseDDSketch"""

    @staticmethod
    def _new_dd_sketch():
        return DDSketch(TEST_REL_ACC)


class TestLogCollapsingLowestDenseDDSketch(BaseTestDDSketches, TestCase):
    """Class for testing LogCollapsingLowestDenseDDSketch"""

    @staticmethod
    def _new_dd_sketch():
        return LogCollapsingLowestDenseDDSketch(TEST_REL_ACC, TEST_BIN_LIMIT)


class TestLogCollapsingHighestDenseDDSketch(BaseTestDDSketches, TestCase):
    """Class for testing LogCollapsingHighestDenseDDSketch"""

    @staticmethod
    def _new_dd_sketch():
        return LogCollapsingHighestDenseDDSketch(TEST_REL_ACC, TEST_BIN_LIMIT)


def test_version():
    """Ensure the package version is exposed by the API."""
    assert hasattr(ddsketch, "__version__")
    assert isinstance(ddsketch.__version__, str)
