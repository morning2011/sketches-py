import abc
from unittest import TestCase

import pytest
import six

from ddsketch.ddsketch import DDSketch
from ddsketch.mapping import CubicallyInterpolatedMapping
from ddsketch.mapping import LinearlyInterpolatedMapping
from ddsketch.mapping import LogarithmicMapping
from ddsketch.pb.proto import DDSketchProto
from ddsketch.pb.proto import KeyMappingProto
from ddsketch.pb.proto import StoreProto
from ddsketch.store import DenseStore
from tests.test_ddsketch import TestDDSketch
from tests.test_store import TestDenseStore


class BaseTestKeyMappingProto(six.with_metaclass(abc.ABCMeta)):
    offsets = [0, 1, -12.23, 7768.3]

    def test_round_trip(self):
        rel_accs = [1e-1, 1e-2, 1e-8]
        for rel_acc in rel_accs:
            for offset in self.offsets:
                mapping = self.mapping(rel_acc, offset)
                round_trip_mapping = KeyMappingProto.from_proto(
                    KeyMappingProto.to_proto(mapping)
                )
                assert type(mapping) == type(round_trip_mapping)  # noqa: E721
                assert mapping.relative_accuracy == pytest.approx(
                    round_trip_mapping.relative_accuracy
                )
                assert mapping.value(0) == pytest.approx(round_trip_mapping.value(0))


class TestLogarithmicMapping(BaseTestKeyMappingProto, TestCase):
    """Class for testing LogarithmicMapping class"""

    def mapping(self, relative_accuracy, offset):
        return LogarithmicMapping(relative_accuracy, offset)


class TestLinearlyInterpolatedMapping(BaseTestKeyMappingProto, TestCase):
    """Class for testing LinearlyInterpolatedMapping class"""

    def mapping(self, relative_accuracy, offset):
        return LinearlyInterpolatedMapping(relative_accuracy, offset)


class TestCubicallyInterpolatedMapping(BaseTestKeyMappingProto, TestCase):
    """Class for testing CubicallyInterpolatedMapping class"""

    def mapping(self, relative_accuracy, offset):
        return CubicallyInterpolatedMapping(relative_accuracy, offset)


class TestStoreProto(TestDenseStore, TestCase):
    def _test_store(self, values):
        store = DenseStore()
        for val in values:
            store.add(val)
        self._test_values(StoreProto.from_proto(StoreProto.to_proto(store)), values)


class TestDDSketchProto(TestDDSketch, TestCase):
    def _evaluate_sketch_accuracy(self, sketch, data, eps, summary_stats=False):
        round_trip_sketch = DDSketchProto.from_proto(DDSketchProto.to_proto(sketch))
        super(TestDDSketchProto, self)._evaluate_sketch_accuracy(
            round_trip_sketch, data, eps, summary_stats
        )

    def test_add_multiple(self):
        """Override."""

    def test_add_decimal(self):
        """Override."""

    def test_merge_equal(self):
        """Override."""

    def test_merge_unequal(self):
        """Override."""

    def test_merge_mixed(self):
        """Override."""

    def test_consistent_merge(self):
        """Override."""


class TestDDSketchProtoOffsetRoundTrip(TestCase):
    """Serialization must preserve bin counts, index offsets and zero values."""

    def test_round_trip_preserves_bins_and_offset(self):
        from ddsketch.ddsketch import BaseDDSketch
        from ddsketch.store import DenseStore

        mapping = LogarithmicMapping(0.01, offset=6.0)
        sketch = BaseDDSketch(
            mapping=mapping,
            store=DenseStore(),
            negative_store=DenseStore(),
            zero_count=0.0,
        )
        for value in (-50.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 100.0):
            sketch.add(value)
        restored = DDSketchProto.from_proto(DDSketchProto.to_proto(sketch))
        assert restored.count == sketch.count
        assert restored._zero_count == 3.0
        assert restored._mapping._offset == 6.0
        assert list(restored._store.iter_bins()) == list(sketch._store.iter_bins())
        assert list(restored._negative_store.iter_bins()) == list(
            sketch._negative_store.iter_bins()
        )

    def test_round_trip_zero_only_sketch(self):
        sketch = DDSketch(0.01)
        for _ in range(7):
            sketch.add(0.0)
        restored = DDSketchProto.from_proto(DDSketchProto.to_proto(sketch))
        assert restored.count == 7
        assert restored._zero_count == 7.0
        assert restored.get_quantile_value(0.5) == 0

    def test_round_trip_empty_sketch(self):
        sketch = DDSketch(0.01)
        restored = DDSketchProto.from_proto(DDSketchProto.to_proto(sketch))
        assert restored.count == 0
        assert restored.get_quantile_value(0.5) is None

    def test_deserialized_different_offset_merges(self):
        from ddsketch.ddsketch import BaseDDSketch
        from ddsketch.store import DenseStore

        source = BaseDDSketch(
            mapping=LogarithmicMapping(0.01, offset=6.0),
            store=DenseStore(),
            negative_store=DenseStore(),
            zero_count=0.0,
        )
        for value in range(1, 1001):
            source.add(float(value))
        restored_source = DDSketchProto.from_proto(DDSketchProto.to_proto(source))
        target = DDSketch(0.01)
        target.merge(restored_source)
        assert target.count == 1000
        assert target.get_quantile_value(0.9) == pytest.approx(
            restored_source.get_quantile_value(0.9), rel=0.025
        )
