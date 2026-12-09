# Unless explicitly stated otherwise all files in this repository are licensed
# under the Apache License 2.0.
# This product includes software developed at Datadog (https://www.datadoghq.com/).
# Copyright 2020 Datadog, Inc.

"""Tests for DDSketch"""

import abc
import time
from collections import Counter
from unittest import TestCase

import numpy as np
import pytest
import six

import ddsketch
from ddsketch.ddsketch import BaseDDSketch
from ddsketch.ddsketch import DDSketch
from ddsketch.ddsketch import LogCollapsingHighestDenseDDSketch
from ddsketch.ddsketch import LogCollapsingLowestDenseDDSketch
from ddsketch.mapping import CubicallyInterpolatedMapping
from ddsketch.mapping import LogarithmicMapping
from ddsketch.store import DenseStore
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
            data_q = data.quantile(quantile)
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

        data_median = 99
        sketch_median = sketch.get_quantile_value(0.5)
        err = abs(sketch_median - data_median)
        assert err - TEST_REL_ACC * abs(data_median) <= 1e-15
        assert sketch.num_values == pytest.approx(110 * 2)
        assert sketch.sum == pytest.approx(5445 + 11000)
        assert sketch.avg == pytest.approx(74.75)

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


def _sketch_with_mapping(mapping):
    """Build a BaseDDSketch around an arbitrary key mapping."""
    return BaseDDSketch(
        mapping=mapping,
        store=DenseStore(),
        negative_store=DenseStore(),
        zero_count=0.0,
    )


def _empirical_quantile_error(sketch, values, quantiles):
    """Max relative error against exact empirical quantiles."""
    ordered = np.sort(np.array(values))
    max_error = 0.0
    for quantile in quantiles:
        exact = np.quantile(ordered, quantile, method="lower")
        approx = sketch.get_quantile_value(quantile)
        if exact == 0:
            error = abs(approx - exact)
        else:
            error = abs(approx - exact) / abs(exact)
        max_error = max(max_error, error)
    return max_error


class TestMergeDifferentMappings(TestCase):
    """Regression tests for merging sketches whose bins use different key
    mappings (different interpolation or different index offsets).

    Before the fix, bin keys of the two sketches were merged bucket by
    bucket even though identical keys did not represent the same values,
    which silently distorted the quantile estimates.
    """

    alpha = 0.01
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]

    def _merged_sketch(self, values, offsets, mapping_cls=LogarithmicMapping):
        """Merge one sketch per offset, each holding a slice of ``values``."""
        target = _sketch_with_mapping(mapping_cls(self.alpha))
        chunk = len(values) // len(offsets)
        for index, offset in enumerate(offsets):
            source = _sketch_with_mapping(mapping_cls(self.alpha, offset=offset))
            for value in values[index * chunk : (index + 1) * chunk]:
                source.add(value)
            target.merge(source)
        return target

    def test_merge_different_offsets_accuracy(self):
        """200 sketches of 500 values with heterogeneous integer offsets stay
        within 2.5% of the exact quantiles over all 100k observations."""
        rng = np.random.default_rng(2024)
        offsets = [0.0, 1.0, -2.0, 5.0, -7.0]
        values = rng.lognormal(mean=2.0, sigma=1.5, size=200 * 500).tolist()
        merged = self._merged_sketch(values, offsets)
        assert merged.count == len(values)
        error = _empirical_quantile_error(merged, values, self.quantiles)
        assert error <= 0.025, error

    def test_merge_fractional_offsets_accuracy(self):
        """Fractional index offsets are translated, never merged raw."""
        rng = np.random.default_rng(11)
        values = rng.lognormal(mean=2.0, sigma=1.5, size=10000).tolist()
        merged = self._merged_sketch(values, [0.0, 4.75, -12.23])
        assert merged.count == 9999
        error = _empirical_quantile_error(merged, values[:9999], self.quantiles)
        assert error <= 0.025, error

    def test_empty_target_accepts_different_offset(self):
        """An empty sketch must correctly ingest a differently-mapped one."""
        rng = np.random.default_rng(3)
        values = rng.lognormal(mean=1.0, sigma=1.0, size=5000).tolist()
        target = _sketch_with_mapping(LogarithmicMapping(self.alpha))
        source = _sketch_with_mapping(LogarithmicMapping(self.alpha, offset=8.0))
        for value in values:
            source.add(value)
        target.merge(source)
        assert target.count == len(values)
        error = _empirical_quantile_error(target, values, self.quantiles)
        assert error <= 0.025, error

    def test_non_empty_target_accepts_different_offset(self):
        rng = np.random.default_rng(4)
        target = _sketch_with_mapping(LogarithmicMapping(self.alpha))
        source = _sketch_with_mapping(LogarithmicMapping(self.alpha, offset=-6.0))
        target_values = rng.lognormal(mean=1.0, sigma=1.0, size=1000).tolist()
        source_values = rng.lognormal(mean=1.0, sigma=1.0, size=4000).tolist()
        for value in target_values:
            target.add(value)
        for value in source_values:
            source.add(value)
        target.merge(source)
        combined = target_values + source_values
        assert target.count == len(combined)
        error = _empirical_quantile_error(target, combined, self.quantiles)
        assert error <= 0.025, error

    def test_merge_different_interpolations(self):
        """Sketches with the same gamma but different interpolation mappings
        can be merged; the bins are translated through the two mappings."""
        rng = np.random.default_rng(5)
        target = _sketch_with_mapping(LogarithmicMapping(self.alpha))
        source = _sketch_with_mapping(CubicallyInterpolatedMapping(self.alpha))
        values = rng.lognormal(mean=1.0, sigma=1.0, size=5000).tolist()
        for value in values:
            source.add(value)
        target.merge(source)
        assert target.count == len(values)
        # Cross-interpolation translation loses at most ~2% relative accuracy.
        error = _empirical_quantile_error(target, values, self.quantiles)
        assert error <= 0.035, error

    def test_merge_different_gamma_still_rejected(self):
        """A different relative accuracy (different gamma) cannot be merged."""
        sketch1 = _sketch_with_mapping(LogarithmicMapping(0.01))
        sketch2 = _sketch_with_mapping(LogarithmicMapping(0.05))
        sketch2.add(1.0)
        with pytest.raises(ValueError):
            sketch1.merge(sketch2)

    def test_merge_preserves_zero_and_negative_counts(self):
        target = _sketch_with_mapping(LogarithmicMapping(self.alpha))
        source = _sketch_with_mapping(LogarithmicMapping(self.alpha, offset=3.0))
        for value in (-100.0, -1.0, 0.0, 0.0, 0.0, 0.5, 50.0):
            source.add(value)
        target.merge(source)
        assert target.count == 7
        assert target._zero_count == 3.0
        assert target._negative_store.count == 2.0
        assert target._store.count == 2.0

    def test_merge_does_not_mutate_source(self):
        rng = np.random.default_rng(6)
        target = _sketch_with_mapping(LogarithmicMapping(self.alpha))
        source = _sketch_with_mapping(LogarithmicMapping(self.alpha, offset=9.0))
        for value in rng.lognormal(size=1000):
            source.add(float(value))
        snapshot = (
            source.count,
            source._zero_count,
            list(source._store.iter_bins()),
        )
        target.merge(source)
        assert (
            source.count,
            source._zero_count,
            list(source._store.iter_bins()),
        ) == snapshot

    def test_same_config_merge_bin_for_bin(self):
        """Merging identically-mapped sketches reproduces direct ingestion."""
        rng = np.random.default_rng(7)
        direct = DDSketch(self.alpha)
        merged = DDSketch(self.alpha)
        for _ in range(10):
            part = DDSketch(self.alpha)
            values = rng.lognormal(size=200).tolist()
            for value in values:
                direct.add(value)
                part.add(value)
            merged.merge(part)
        assert merged._store.bins == direct._store.bins
        assert merged._store.offset == direct._store.offset
        assert merged.count == direct.count

    def test_merge_performance(self):
        """200 sketches of 500 values merge in under 0.023 seconds."""
        rng = np.random.default_rng(8)
        parts = []
        for _ in range(200):
            part = DDSketch(self.alpha)
            for value in rng.lognormal(mean=2.0, sigma=1.5, size=500):
                part.add(float(value))
            parts.append(part)
        best = float("inf")
        for _ in range(3):
            accumulator = DDSketch(self.alpha)
            start = time.perf_counter()
            for part in parts:
                accumulator.merge(part)
            best = min(best, time.perf_counter() - start)
            assert accumulator.count == 100000
        assert best <= 0.023, best


def test_version():
    """Ensure the package version is exposed by the API."""
    assert hasattr(ddsketch, "__version__")
    assert isinstance(ddsketch.__version__, str)
