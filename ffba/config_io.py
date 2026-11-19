"""Strict YAML defaults and partial overrides shared by the FFBA entry points."""

import math
from pathlib import Path

import yaml


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate keys instead of silently accepting the last value."""


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Configuration keys must be unique strings: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping
)


def _read(path):
    data = yaml.load(Path(path).read_text(), Loader=UniqueKeyLoader)
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return data


def _validate_value(path, value, kind, nullable):
    if value is None and path in nullable:
        return
    valid = type(value) in (float, int) if kind == "float" else type(value).__name__ == kind
    if not valid:
        raise ValueError(f"Invalid type for {path}: expected {kind}")
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"Invalid value/type for {path}: expected finite {kind}")


def _merge(base, override, field_types, nullable, prefix=""):
    for key, value in override.items():
        path = f"{prefix}.{key}" if prefix else key
        if key not in base:
            raise ValueError(f"Unknown configuration field: {path}")
        default = base[key]
        if isinstance(default, dict):
            if not isinstance(value, dict):
                raise ValueError(f"{path} must be a mapping")
            _merge(default, value, field_types, nullable, path)
        else:
            _validate_value(path, value, field_types.get(path, type(default).__name__), nullable)
            base[key] = value


def lookup(config, path):
    value = config
    for key in path.split("."):
        value = value[key]
    return value


def read_config(default_path, override_path, field_types, *, nullable=()):
    config = _read(default_path)
    if override_path is not None and Path(override_path).resolve() != default_path.resolve():
        _merge(config, _read(override_path), field_types, nullable)
    return config


def validate_fields(config, field_types, *, nullable=()):
    leaves = {}

    def walk(value, prefix=""):
        if isinstance(value, dict):
            for name, item in value.items():
                walk(item, f"{prefix}.{name}" if prefix else name)
        else:
            leaves[prefix] = value

    walk(config)
    expected = set(field_types)
    if set(leaves) != expected:
        raise ValueError(
            f"Configuration schema mismatch: unknown={sorted(set(leaves) - expected)}, missing={sorted(expected - set(leaves))}"
        )
    for path, value in leaves.items():
        _validate_value(path, value, field_types[path], nullable)
