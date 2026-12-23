from __future__ import annotations

import base64
import dataclasses
import json
import uuid
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any, cast, overload

import pytest
from pydantic import BaseModel
from typing_extensions import TypeVar, override

from lmnr.sdk.utils import format_id, is_otel_attribute_value_type, json_dumps

K = TypeVar("K")
T = TypeVar("T")


class SimplePydanticModel(BaseModel):
    name: str
    value: int
    active: bool = True


class NestedPydanticModel(BaseModel):
    simple: SimplePydanticModel
    items: list[str]
    metadata: dict[str, Any] = {}


class PydanticModelWithCustomMethods(BaseModel):
    name: str

    def to_json(self):
        return f'{{"custom_name": "{self.name}_custom"}}'

    @override
    def json(self, **kwargs: Any):
        return f'{{"json_name": "{self.name}_json"}}'


# Test dataclasses
@dataclasses.dataclass
class SimpleDataClass:
    name: str
    value: int


@dataclasses.dataclass
class NestedDataClass:
    simple: SimpleDataClass
    items: list[str]


class CircularRef:
    def __init__(self, name: str):
        self.name: str = name
        self.ref: CircularRef | None = None


class FailingStr:
    """Class that raises an exception in __str__ method"""

    def __init__(self, name: str):
        self.name: str = name

    @override
    def __str__(self):
        raise RuntimeError("__str__ method failed")

    @override
    def __repr__(self):
        return f"FailingStr(name='{self.name}')"


class FailingRepr:
    """Class that raises an exception in __repr__ method"""

    def __init__(self, name: str):
        self.name: str = name

    @override
    def __repr__(self):
        raise RuntimeError("__repr__ method failed")

    @override
    def __str__(self):
        return f"FailingRepr with name: {self.name}"


class FailingBoth:
    """Class that raises exceptions in both __str__ and __repr__ methods"""

    def __init__(self, name: str):
        self.name: str = name

    @override
    def __str__(self):
        raise RuntimeError("__str__ method failed")

    @override
    def __repr__(self):
        raise RuntimeError("__repr__ method failed")


class ComplexFailingObject:
    """Class that fails in str() but has other attributes"""

    def __init__(self, value: int):
        self.value: int = value
        self.data: dict[str, str] = {"key": "value"}

    @override
    def __str__(self):
        raise ValueError("Cannot convert to string")

    @override
    def __repr__(self):
        raise ValueError("Cannot create repr")


class ReadOnlyMapping(Mapping[K, T]):
    def __init__(self, data: Mapping[K, T]):
        self._data: Mapping[K, T] = data

    @override
    def __getitem__(self, key: K) -> T:
        return self._data[key]

    @override
    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    @override
    def __len__(self) -> int:
        return len(self._data)


class CustomSequence(Sequence[T]):
    def __init__(self, items: Sequence[T]):
        self._items: Sequence[T] = items

    @overload
    def __getitem__(self, index: int) -> T: ...
    @overload
    def __getitem__(self, index: slice[int | None]) -> Sequence[T]: ...
    @override
    def __getitem__(self, index: int | slice[int | None]) -> T | Sequence[T]:
        return self._items[index]

    @override
    def __len__(self):
        return len(self._items)


def test_is_otel_attribute_value_type():
    # primitive types
    assert is_otel_attribute_value_type(1)
    assert is_otel_attribute_value_type(1.0)
    assert is_otel_attribute_value_type(True)
    assert is_otel_attribute_value_type(False)
    assert is_otel_attribute_value_type("test")
    assert is_otel_attribute_value_type(b"test")

    assert not is_otel_attribute_value_type(None)

    # empty sequences
    assert is_otel_attribute_value_type([])
    assert is_otel_attribute_value_type(())

    # non-empty sequences of same type
    assert is_otel_attribute_value_type([1, 2, 3])
    assert is_otel_attribute_value_type((1, 2, 3))
    assert is_otel_attribute_value_type(("a", "b", "c"))
    assert is_otel_attribute_value_type((True, False, True))

    # nested sequences
    assert not is_otel_attribute_value_type([[1, 2, 3], [4, 5, 6]])
    assert not is_otel_attribute_value_type([(1, 2, 3), (4, 5, 6)])
    assert not is_otel_attribute_value_type([("a", "b", "c"), ("d", "e", "f")])
    assert not is_otel_attribute_value_type([(True, False, True), (False, True, False)])

    # non-empty sequences of different types
    assert not is_otel_attribute_value_type([1, "a", True])
    assert not is_otel_attribute_value_type((1, "a", True))
    assert not is_otel_attribute_value_type(("a", 1, True))


class ModelWithOptional(BaseModel):
    name: str
    optional_value: int | None = None
    optional_string: str | None = None


class EdgeCaseModel(BaseModel):
    text: str
    number: int
    date_val: date
    datetime_val: datetime
    uuid_val: uuid.UUID
    empty_list: list[str] = []
    empty_dict: dict[str, Any] = {}


class GoodCustomObject:
    def __init__(self, name: str):
        self.name: str = name

    @override
    def __str__(self):
        return f"GoodCustomObject({self.name})"


def _matches(parsed: Any, expected: Any) -> bool:
    """`parsed == expected`, except a `set` in `expected` matches a JSON list in any order."""
    if isinstance(expected, set):
        return isinstance(parsed, list) and set(cast(list[Any], parsed)) == expected
    if isinstance(expected, dict):
        expected_dict = cast(dict[str, Any], expected)
        return (
            isinstance(parsed, dict)
            and parsed.keys() == expected_dict.keys()
            and all(_matches(parsed[k], v) for k, v in expected_dict.items())
        )
    if isinstance(expected, list):
        expected_list = cast(list[Any], expected)
        return (
            isinstance(parsed, list)
            and len(cast(list[Any], parsed)) == len(expected_list)
            and all(_matches(p, e) for p, e in zip(cast(list[Any], parsed), expected_list))
        )
    return type(parsed) is type(expected) and parsed == expected


_SIMPLE_MODEL = SimplePydanticModel(name="pydantic", value=1)
_SIMPLE_DATACLASS = SimpleDataClass(name="dataclass", value=2)
_EDGE_UUID = uuid.UUID("0b7e8d0c-4d1f-4a62-9a5e-3b8f2c1d6e7a")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param({"a": 1, "b": "test"}, {"a": 1, "b": "test"}, id="dict"),
        pytest.param(
            {"a": 1, "b": "test", "c": [1, 2, 3]},
            {"a": 1, "b": "test", "c": [1, 2, 3]},
            id="dict_with_list",
        ),
        pytest.param([1, 2, 3], [1, 2, 3], id="list"),
        pytest.param((1, 2, 3), [1, 2, 3], id="tuple"),
        pytest.param({1, 2, 3}, {1, 2, 3}, id="set"),
        pytest.param(
            {"list": [1, 2], "tuple": (3, 4)}, {"list": [1, 2], "tuple": [3, 4]}, id="nested"
        ),
        pytest.param(None, None, id="none"),
        pytest.param({"key": None}, {"key": None}, id="none_value"),
        pytest.param(
            SimpleDataClass(name="test", value=42), {"name": "test", "value": 42}, id="dataclass"
        ),
        pytest.param(
            NestedDataClass(simple=SimpleDataClass(name="test", value=42), items=["a", "b"]),
            {"simple": {"name": "test", "value": 42}, "items": ["a", "b"]},
            id="nested_dataclass",
        ),
        pytest.param(
            SimplePydanticModel(name="test", value=42),
            {"name": "test", "value": 42, "active": True},
            id="pydantic",
        ),
        pytest.param(
            NestedPydanticModel(
                simple=SimplePydanticModel(name="nested", value=100),
                items=["a", "b", "c"],
                metadata={"key": "value", "count": 3},
            ),
            {
                "simple": {"name": "nested", "value": 100, "active": True},
                "items": ["a", "b", "c"],
                "metadata": {"key": "value", "count": 3},
            },
            id="nested_pydantic",
        ),
        # model_dump wins over the model's own to_json / json methods
        pytest.param(
            PydanticModelWithCustomMethods(name="test"),
            {"name": "test"},
            id="pydantic_with_custom_methods",
        ),
        pytest.param(
            {
                "pydantic": _SIMPLE_MODEL,
                "dataclass": _SIMPLE_DATACLASS,
                "list": [1, 2, 3],
                "tuple": (4, 5, 6),
                "set": {7, 8, 9},
                "nested": {"inner_pydantic": _SIMPLE_MODEL, "inner_dataclass": _SIMPLE_DATACLASS},
            },
            {
                "pydantic": {"name": "pydantic", "value": 1, "active": True},
                "dataclass": {"name": "dataclass", "value": 2},
                "list": [1, 2, 3],
                "tuple": [4, 5, 6],
                "set": {7, 8, 9},
                "nested": {
                    "inner_pydantic": {"name": "pydantic", "value": 1, "active": True},
                    "inner_dataclass": {"name": "dataclass", "value": 2},
                },
            },
            id="mixed_pydantic_and_dataclass",
        ),
        pytest.param(
            [
                SimplePydanticModel(name="first", value=1),
                SimplePydanticModel(name="second", value=2, active=False),
                SimplePydanticModel(name="third", value=3),
            ],
            [
                {"name": "first", "value": 1, "active": True},
                {"name": "second", "value": 2, "active": False},
                {"name": "third", "value": 3, "active": True},
            ],
            id="pydantic_list",
        ),
        pytest.param(
            ModelWithOptional(name="test"),
            {"name": "test", "optional_value": None, "optional_string": None},
            id="pydantic_with_none_values",
        ),
        pytest.param(
            EdgeCaseModel(
                text="test",
                number=42,
                date_val=date(2024, 1, 15),
                datetime_val=datetime(2024, 1, 15, 10, 30, 45, tzinfo=UTC),
                uuid_val=_EDGE_UUID,
            ),
            {
                "text": "test",
                "number": 42,
                "date_val": "2024-01-15",
                "datetime_val": "2024-01-15T10:30:45Z",
                "uuid_val": str(_EDGE_UUID),
                "empty_list": [],
                "empty_dict": {},
            },
            id="pydantic_edge_cases",
        ),
        # an unknown object with a working __str__ serializes as that string
        pytest.param(GoodCustomObject("test"), "GoodCustomObject(test)", id="str_fallback"),
    ],
)
def test_json_dumps_values(value: Any, expected: Any):
    assert _matches(json.loads(json_dumps(value)), expected)


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        # When serialization completely fails, json_dumps returns "{}"
        pytest.param(FailingStr("test"), "{}", id="failing_str"),
        # __str__ is the fallback when __repr__ fails
        pytest.param(FailingRepr("test"), '"FailingRepr with name: test"', id="failing_repr"),
        pytest.param(FailingBoth("test"), "{}", id="failing_both"),
        pytest.param(ComplexFailingObject(42), "{}", id="complex_failing_object"),
    ],
)
def test_json_dumps_failing_objects(obj: object, expected: str):
    assert json_dumps(cast(Any, obj)) == expected


def test_json_dumps_circular_reference():
    """Test circular reference handling"""
    obj1 = CircularRef("obj1")
    obj2 = CircularRef("obj2")
    obj1.ref = obj2
    obj2.ref = obj1

    # This should not cause infinite recursion
    result = json_dumps(cast(Any, obj1))
    assert isinstance(result, str)
    # Should fallback to string representation or handle gracefully


def test_json_dumps_unsupported_types():
    """Test handling of unsupported types"""

    # Function object
    def sample_func():
        pass

    result = json_dumps(cast(Any, sample_func))
    parsed = json.loads(result)
    assert isinstance(parsed, str)  # Should fallback to string representation

    # Lambda
    result = json_dumps(cast(Any, lambda x: x))  # pyright: ignore[reportUnknownLambdaType]
    parsed = json.loads(result)
    assert isinstance(parsed, str)


def test_json_dumps_generators_and_iterators():
    """Test that generators and iterators are handled properly"""

    # Generator
    def gen():
        yield 1
        yield 2
        yield 3

    result = json_dumps(cast(Any, gen()))
    parsed = json.loads(result)
    assert isinstance(parsed, str)  # Should fallback to string, not consume the generator

    # Iterator
    iterator = iter([1, 2, 3])
    result = json_dumps(cast(Any, iterator))
    parsed = json.loads(result)
    assert isinstance(parsed, str)  # Should fallback to string, not consume the iterator


def test_json_dumps_failing_objects_in_nested_structures():
    """Test failing objects within nested data structures"""
    failing_str = FailingStr("nested")
    failing_both = FailingBoth("deeply_nested")

    complex_data = {
        "normal": "value",
        "failing_str": failing_str,
        "list_with_failing": [1, 2, failing_both, 4],
        "nested_dict": {"inner": failing_str, "normal": "still_works"},
    }

    result = json_dumps(complex_data)

    # When any object in the structure fails to serialize, the entire thing fails
    assert json.loads(result) == {
        "normal": "value",
        "failing_str": {},
        "list_with_failing": [1, 2, {}, 4],
        "nested_dict": {"inner": {}, "normal": "still_works"},
    }


_INVALID_ID_TYPE = "Invalid ID type"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(
            uuid.UUID("12345678-1234-5678-9abc-123456789abc"),
            "12345678-1234-5678-9abc-123456789abc",
            id="uuid",
        ),
        # The UUID whose 128-bit value is the int
        pytest.param(
            123456789012345678901234567890123456,
            str(uuid.UUID(int=123456789012345678901234567890123456)),
            id="int",
        ),
        pytest.param(0, "00000000-0000-0000-0000-000000000000", id="zero"),
        pytest.param(
            "12345678-1234-5678-9abc-123456789abc",
            "12345678-1234-5678-9abc-123456789abc",
            id="uuid_string",
        ),
        pytest.param(
            "12345678-1234-5678-9ABC-123456789ABC",
            "12345678-1234-5678-9ABC-123456789ABC",
            id="uppercase_uuid_string",
        ),
        pytest.param(
            "123456781234567890ab123456789abc",
            "123456781234567890ab123456789abc",
            id="uuid_string_no_hyphens",
        ),
        pytest.param("not-a-valid-uuid", ValueError, id="invalid_string"),
        pytest.param("12345", ValueError, id="too_short"),
        pytest.param("invalid-uuid-string-format", ValueError, id="invalid_format"),
        pytest.param(
            "12345678901234567890123456789012345678901234567890", ValueError, id="too_long"
        ),
        pytest.param("gggggggg-1234-5678-9abc-123456789abc", ValueError, id="invalid_chars"),
        # Decimal number as string (no longer supported)
        pytest.param("123456789012345678901234567890123456", ValueError, id="decimal_string"),
        pytest.param(None, TypeError, id="none"),
        pytest.param([], TypeError, id="list"),
        pytest.param({}, TypeError, id="dict"),
        pytest.param(1.5, TypeError, id="float"),
    ],
)
def test_format_id(value: Any, expected: str | type[Exception]):
    if isinstance(expected, str):
        assert format_id(value) == expected
        return
    match = _INVALID_ID_TYPE if expected is TypeError else None
    with pytest.raises(expected, match=match):
        _formatted = format_id(value)


def test_json_dumps_bytes_use_standard_base64():
    """Bytes must serialize as STANDARD base64, not a Python repr.

    Without a bytes branch they fall through to `str(o)` and land in the span
    as the useless literal "b'\\xfb\\xef'". Standard rather than URL-safe
    because consumers decode with `base64.b64decode`, which defaults to
    `validate=False` and silently DROPS `-`/`_` instead of raising, shifting
    every following byte.
    """
    raw = bytes([0xFB, 0xEF, 0xBE, 0xFF, 0xFF, 0xFF])

    parsed = json.loads(json_dumps({"data": raw}))

    assert parsed["data"] == "++++////"
    assert base64.b64decode(parsed["data"]) == raw

    # bytearray takes the same path
    parsed = json.loads(json_dumps({"data": bytearray(raw)}))
    assert parsed["data"] == "++++////"

    # and nested inside containers the orjson hook has to recurse through
    parsed = json.loads(json_dumps({"outer": [{"inner": raw}, {raw}]}))
    assert parsed["outer"][0]["inner"] == "++++////"
    assert parsed["outer"][1] == ["++++////"]


def test_json_dumps_non_string_dict_keys_do_not_discard_the_payload():
    """An unencodable mapping key must not collapse the whole document.

    orjson's `OPT_NON_STR_KEYS` covers only a fixed set of scalar key types and
    raises on the rest, which would drop every sibling value with it.
    """
    raw = bytes([0xFB, 0xEF, 0xBE, 0xFF, 0xFF, 0xFF])

    parsed = json.loads(json_dumps({"keep": "me", "grid": {(0, 1): "hit"}}))
    assert parsed["keep"] == "me"
    assert parsed["grid"] == {"(0, 1)": "hit"}

    # bytes keys become standard base64 rather than a repr
    parsed = json.loads(json_dumps({"keep": "me", "by_hash": {raw: "hit"}}))
    assert parsed["keep"] == "me"
    assert parsed["by_hash"] == {"++++////": "hit"}

    # nested under a list, too
    parsed = json.loads(json_dumps({"rows": [{"keep": 1, "k": {(2, 3): "v"}}]}))
    assert parsed["rows"][0]["keep"] == 1

    # keys orjson already handles natively are left exactly as they were
    parsed = json.loads(json_dumps({1: "a", "b": 2, None: "c"}))
    assert parsed == {"1": "a", "b": 2, "null": "c"}


def test_json_dumps_key_names_do_not_depend_on_the_retry_path():
    """The retry must not rename keys orjson already encodes itself.

    `OPT_NON_STR_KEYS` renders these differently from `str()` (`None` -> "null",
    `True` -> "true", datetimes -> RFC 3339, enums -> their value), so coercing
    them would make a key's name depend on whether some unrelated sibling key
    happened to force the retry.
    """
    import datetime
    import enum
    import uuid

    class Color(enum.Enum):
        RED = "red"

    native_keys = {
        None: 1,
        True: 2,
        False: 3,
        7: 4,
        2.5: 5,
        uuid.UUID(int=1): 6,
        datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC): 7,
        datetime.date(2026, 1, 1): 8,
        datetime.time(1, 2, 3): 9,
        Color.RED: 10,
        "plain": 11,
    }

    first_pass = json.loads(json_dumps({"m": dict(native_keys)}))["m"]
    # A tuple key elsewhere in the document forces the retry.
    retry_pass = json.loads(json_dumps({"m": dict(native_keys), "other": {(0, 1): "x"}}))["m"]

    assert first_pass == retry_pass
    assert "null" in first_pass and "true" in first_pass
    assert "2026-01-01T00:00:00Z" in first_pass
    assert "red" in first_pass


def test_json_dumps_dict_like_objects_do_not_stringify_to_python_reprs():
    """A Mapping / non-builtin Sequence must serialize structurally.

    Falling through to `str(o)` yields a Python repr with SINGLE quotes —
    "{'a': 1}" — which is not JSON and no consumer can parse it.
    """

    mapping = ReadOnlyMapping({"a": 1, "b": [1, {"c": 2}]})
    assert json.loads(json_dumps({"m": mapping}))["m"] == {"a": 1, "b": [1, {"c": 2}]}

    parsed = json.loads(json_dumps({"s": CustomSequence([{"a": 1}, 2])}))
    assert parsed["s"] == [{"a": 1}, 2]

    # No Python repr anywhere in the output.
    assert "'" not in json_dumps({"m": ReadOnlyMapping({"a": 1})})

    # str/bytes are Sequences too — they must NOT be exploded into char lists.
    assert json.loads(json_dumps({"t": "hi"}))["t"] == "hi"
    assert json.loads(json_dumps({"b": b"\xfb\xef\xbe\xff\xff\xff"}))["b"] == "++++////"

    # A genuinely opaque object still degrades to its repr, as before.
    class Opaque:
        @override
        def __repr__(self):
            return "Opaque()"

    assert json.loads(json_dumps({"o": Opaque()}))["o"] == "Opaque()"

    # dict subclasses were already fine; pin them so the new branches can't
    # accidentally reorder or lose them.
    assert json.loads(json_dumps({"d": OrderedDict(a=1)}))["d"] == {"a": 1}


def test_json_dumps_recovers_bad_keys_nested_in_non_builtin_containers():
    """The retry must walk every container `default_json` unwraps.

    A bad key inside a `Mapping` or a custom `Sequence` — rather than a plain
    dict/list — otherwise survives the retry, fails the second dump too, and
    takes every sibling field down with it. Reachable via google-genai's
    `FunctionResponse.response`, typed `dict[str, Any]`.
    """
    parsed = json.loads(json_dumps({"keep": "me", "v": ReadOnlyMapping({(0, 1): "x"})}))
    assert parsed["keep"] == "me"
    assert parsed["v"] == {"(0, 1)": "x"}

    # Bad key in a dict nested inside a Mapping, and vice versa.
    nested = ReadOnlyMapping({"inner": {(0, 1): "x"}})
    assert json.loads(json_dumps({"keep": "me", "v": nested}))["keep"] == "me"
    assert json.loads(json_dumps({"keep": "me", "v": {"i": nested}}))["keep"] == "me"

    # Bad key inside a custom Sequence.
    sequence = CustomSequence([{(0, 1): "x"}])
    parsed = json.loads(json_dumps({"keep": "me", "v": sequence}))
    assert parsed["keep"] == "me"
    assert parsed["v"] == [{"(0, 1)": "x"}]

    # A bytes key inside a Mapping still becomes standard base64.
    by_hash = ReadOnlyMapping({b"\xfb\xef\xbe\xff\xff\xff": 1})
    parsed = json.loads(json_dumps({"keep": "me", "v": by_hash}))
    assert parsed["v"] == {"++++////": 1}

    # str/bytes are Sequences but must not explode into char lists on the retry.
    parsed = json.loads(
        json_dumps({"t": "hello", "b": b"\xfb\xef\xbe\xff\xff\xff", "bad": {(0, 1): 1}})
    )
    assert parsed["t"] == "hello"
    assert parsed["b"] == "++++////"


def test_json_dumps_recovers_bad_keys_nested_in_pydantic_models():
    """`default_json` opens pydantic models, so the retry walker must too.

    `part_to_dict` deliberately leaves a nested model un-dumped inside a dict
    part, so a bad key under e.g. a `FunctionResponse` reaches `json_dumps`
    still wrapped in the model.
    """

    class Inner(BaseModel):
        payload: dict[Any, Any] = {}

    bad = {(0, 1): "hit"}

    # Model directly, and nested under each container kind.
    for value in (
        Inner(payload=bad),
        {"k": Inner(payload=bad)},
        [Inner(payload=bad)],
        (Inner(payload=bad),),
        Inner(payload={"inner": Inner(payload=bad)}),
    ):
        parsed = json.loads(json_dumps({"keep": "me", "v": value}))
        assert parsed["keep"] == "me", value
        assert "(0, 1)" in json_dumps(parsed), value

    # A model on the happy path (no retry) is unchanged.
    assert json.loads(json_dumps({"m": Inner(payload={"a": 1})})) == {"m": {"payload": {"a": 1}}}


def test_unwrap_container_is_the_single_source_of_truth_for_containers():
    """`default_json` and `_stringify_dict_keys` must not diverge.

    Both route through `_unwrap_container`; every past divergence (builtins only,
    then a missing `Mapping` branch, then a missing `BaseModel` branch) silently
    collapsed a whole span attribute to "{}". This pins the contract rather than
    re-testing each type: anything the unwrapper opens must survive a retry with
    its bad keys repaired.
    """
    from lmnr.sdk.utils import _UNWRAP_MISS, _unwrap_container

    class Mapped(Mapping[K, T]):
        def __init__(self, d: Mapping[K, T]):
            self._d: Mapping[K, T] = d

        @override
        def __getitem__(self, key: K) -> T:
            return self._d[key]

        @override
        def __iter__(self) -> Iterator[K]:
            return iter(self._d)

        @override
        def __len__(self) -> int:
            return len(self._d)

    class Model(BaseModel):
        payload: dict[Any, Any] = {}

    # Opened -> a bad key inside is repairable.
    openable = [{"a": 1}, [1], (1,), {1}, frozenset([1]), Mapped({"a": 1}), Model()]
    for value in openable:
        assert _unwrap_container(value) is not _UNWRAP_MISS, value

    # NOT opened -> str/bytes must stay scalar, or they'd become char lists.
    for value in ("hi", b"ab", bytearray(b"ab"), 1, None, object()):
        assert _unwrap_container(value) is _UNWRAP_MISS, value

    # The contract that matters: for every openable container holding a bad key,
    # siblings survive and the key is coerced.
    for wrap in (  # pyright: ignore[reportUnknownVariableType]
        lambda bad: {"v": bad},  # pyright: ignore[reportUnknownLambdaType]
        lambda bad: [bad],  # pyright: ignore[reportUnknownLambdaType]
        lambda bad: Mapped({"v": bad}),  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
        lambda bad: Model(payload=bad),  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    ):
        out = json_dumps({"keep": "me", "c": wrap({(0, 1): "x"})})
        assert '"keep":"me"' in out.replace(", ", ",")
        assert "(0, 1)" in out


def test_json_dumps_mixed_nested_types():
    """Test complex nested structures with different types"""
    dataclass_obj = SimpleDataClass(name="dataclass", value=2)

    complex_data = {
        "list": [1, 2, 3],
        "tuple": (4, 5, 6),
        "set": {7, 8, 9},
        "nested_dict": {"inner_list": [10, 11, 12], "inner_tuple": (13, 14, 15)},
        "dataclass": dataclass_obj,
    }

    result = json_dumps(complex_data)
    parsed = json.loads(result)

    # Verify structure
    assert parsed["list"] == [1, 2, 3]
    assert parsed["tuple"] == [4, 5, 6]
    assert set(parsed["set"]) == {7, 8, 9}
    assert parsed["nested_dict"]["inner_list"] == [10, 11, 12]
    assert parsed["nested_dict"]["inner_tuple"] == [13, 14, 15]
    assert parsed["dataclass"]["name"] == "dataclass"
    assert parsed["dataclass"]["value"] == 2


def test_json_dumps_empty_containers():
    """Test empty containers"""
    result = json_dumps([])
    parsed = json.loads(result)
    assert parsed == []

    result = json_dumps({})
    parsed = json.loads(result)
    assert parsed == {}

    result = json_dumps(())
    parsed = json.loads(result)
    assert parsed == []  # Tuples become lists in JSON

    result = json_dumps(set())
    parsed = json.loads(result)
    assert parsed == []  # Sets become lists in JSON


def test_json_dumps_fallback_hierarchy():
    """Test the complete fallback hierarchy"""
    # Test with different types of objects to verify fallback behavior

    # These should fail completely and return "{}"
    failing_cases = [
        FailingStr("test1"),  # __str__ fails, __repr__ works but encoder might not use it
        FailingBoth("test3"),  # Both __str__ and __repr__ fail
        ComplexFailingObject(99),  # Both __str__ and __repr__ fail
    ]

    for obj in failing_cases:
        result = json_dumps(cast(Any, obj))
        # Should produce the fallback empty JSON object
        assert result == "{}"

    # This should succeed using __str__ method
    succeeding_case = FailingRepr("test2")  # __repr__ fails but __str__ works
    result = json_dumps(cast(Any, succeeding_case))
    parsed = json.loads(result)
    assert isinstance(parsed, str)
    assert "FailingRepr with name: test2" in parsed


def test_json_dumps_mixed_failing_and_working():
    """Test mix of working and failing objects"""
    simple_dc = SimpleDataClass(name="working", value=100)
    failing_obj = FailingBoth("mixed_test")

    # Any failing object in the structure causes the entire serialization to fail
    mixed_data = {
        "dataclass": simple_dc,
        "failing": failing_obj,
        "normal_list": [1, 2, 3],
    }

    result = json_dumps(mixed_data)
    # Should return the fallback empty object
    assert json.loads(result) == {
        "dataclass": {"name": "working", "value": 100},
        "failing": {},
        "normal_list": [1, 2, 3],
    }


def test_format_id_clear_behavior():
    """Test that format_id has clear, predictable behavior for each input type."""
    # UUID objects -> string representation
    test_uuid = uuid.uuid4()
    assert format_id(test_uuid) == str(test_uuid)

    # Integers -> UUID from integer -> string
    test_int = 42
    result = format_id(test_int)
    expected = str(uuid.UUID(int=test_int))
    assert result == expected

    # Valid UUID strings -> returned as-is (after validation)
    valid_uuid_str = "12345678-1234-5678-9abc-123456789abc"
    assert format_id(valid_uuid_str) == valid_uuid_str

    # Invalid strings -> ValueError (no guessing)
    with pytest.raises(ValueError):
        _formatted = format_id("not a uuid at all")
