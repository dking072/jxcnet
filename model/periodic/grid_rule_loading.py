"""Restore checkpoint-owned quadrature without process-global registration.

No numerical imports: callers supply the canonical dataclass types. A rule
name alone is insufficient for an experimental rule; its complete payload
must travel with the checkpoint. Existing named rules retain their behavior,
but a conflicting payload is rejected rather than silently regridded.
"""
from __future__ import annotations

from dataclasses import fields


def resolve_grid_rule(name, *, serialized, ladder, canonical_type, element_type):
    if not isinstance(name, str) or not name:
        raise ValueError("grid rule requires a nonempty name")
    matches = [rule for rule in ladder if rule.name == name]
    if len(matches) > 1:
        raise ValueError("duplicate canonical grid rule name: " + name)
    # Old artifacts sometimes contain only a name. That is safe only when
    # the immutable built-in ladder supplies the complete definition.
    if serialized is None or serialized == {"name": name}:
        if not matches:
            raise ValueError("unknown grid rule requires its complete checkpoint payload: " + name)
        return matches[0]
    if not isinstance(serialized, dict) or serialized.get("name") != name:
        raise ValueError("checkpoint grid rule name and payload disagree")
    allowed = {field.name for field in fields(canonical_type)}
    if set(serialized) - allowed:
        raise ValueError("checkpoint grid rule has unknown fields: " +
                         ", ".join(sorted(set(serialized) - allowed)))
    if not {"name", "hydrogen", "carbon", "oxygen"} <= serialized.keys():
        raise ValueError("checkpoint grid rule lacks required element definitions")
    payload = dict(serialized)
    if any(payload[element] is None for element in ("hydrogen", "carbon", "oxygen")):
        raise ValueError("checkpoint grid rule has a null required element")
    for element in ("hydrogen", "carbon", "oxygen", "nitrogen", "fluorine"):
        if element not in payload or payload[element] is None:
            continue
        value = payload[element]
        if (not isinstance(value, dict)
                or set(value) != {"radial_shells", "angular_points"}
                or any(type(value[key]) is not int for key in value)):
            raise ValueError("invalid serialized grid element: " + element)
        payload[element] = element_type(**value)
    # JSON turns tuples into lists; recover the canonical/hash convention.
    for field in fields(canonical_type):
        if field.name.endswith("_counts") or field.name == "shell_angular_fractions":
            value = payload.get(field.name)
            if value is not None:
                if not isinstance(value, (list, tuple)):
                    raise ValueError("invalid serialized angular schedule: " + field.name)
                payload[field.name] = tuple(value)
    rule = canonical_type(**payload)
    if matches and rule.payload() != matches[0].payload():
        raise ValueError("checkpoint payload conflicts with canonical rule: " + name)
    return matches[0] if matches else rule
