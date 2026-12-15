"""Opt-in layerwise reverse-over-reverse for the deterministic Equiformer.

Weights and both Wigner rotations are explicit checkpoint inputs. Omitting the
rotations would silently lose mixed coordinate derivatives. The original
modules remain the numerical authority; no JVP formula is substituted.
Install after checkpoint loading. Parameter identities and serialized keys are
preserved; fresh construction/checkpoint loading precedes execution wrapping.
"""
from __future__ import annotations

import torch
import weakref
from torch import nn

from model.pbe_operator.bounded_mixed_reverse import bounded_mixed_checkpoint


class _BoundedBlock(nn.Module):
    def __init__(self, block, edge_owner=None):
        super().__init__()
        self.block = block
        self.mixed_checkpoint_enabled = True
        self.edge_owner = None if edge_owner is None else weakref.ref(edge_owner)
        for module in block.modules():
            for name in ('drop_prob', 'p'):
                rate = getattr(module, name, 0.)
                if isinstance(rate, (int, float)) and rate != 0:
                    raise ValueError('Bounded Equiformer requires deterministic zero-dropout blocks')

    def state_dict(self, *args, **kwargs):
        # Execution wrappers must never turn an ordinary model checkpoint
        # into a new scientific architecture or duplicate its parameters.
        return self.block.state_dict(*args, **kwargs)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # load_state_dict recursively visits the registered ``block`` child.
        # Translate the ordinary checkpoint keys in its private input copy,
        # allowing validation to reload the best checkpoint after wrapping.
        for key in tuple(state_dict):
            if key.startswith(prefix) and not key.startswith(prefix + 'block.'):
                state_dict[prefix + 'block.' + key[len(prefix):]] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, *args):
        if not self.mixed_checkpoint_enabled:
            return self.block(*args)
        rotation = self.block.ga.so3_rotation
        names, parameters = zip(*self.block.named_parameters())
        tensor_slots = tuple(i for i, a in enumerate(args) if isinstance(a, torch.Tensor))
        constants = tuple(None if i in tensor_slots else a for i, a in enumerate(args))
        count = len(tensor_slots)

        def call(*inputs):
            values = list(constants)
            for i, value in zip(tensor_slots, inputs[:count], strict=True):
                values[i] = value
            old_wigner, old_inverse = rotation.wigner, rotation.wigner_inv
            owner = None if self.edge_owner is None else self.edge_owner()
            previous_edge = None if owner is None else owner._captured_edge_scalars
            rotation.wigner, rotation.wigner_inv = inputs[count:count + 2]
            try:
                result = torch.func.functional_call(
                    self.block, dict(zip(names, inputs[count + 2:], strict=True)), tuple(values))
                # Learned J consumes the penultimate attention scalar through
                # a forward hook. It is a real second output, not incidental
                # metadata: hiding it inside no_grad loses its force pathway.
                return result if owner is None else (result, owner._captured_edge_scalars)
            finally:
                rotation.wigner, rotation.wigner_inv = old_wigner, old_inverse
                if owner is not None:
                    owner._captured_edge_scalars = previous_edge

        result = bounded_mixed_checkpoint(call, *(args[i] for i in tensor_slots),
                                          rotation.wigner, rotation.wigner_inv, *parameters)
        if self.edge_owner is not None:
            self.edge_owner()._captured_edge_scalars = result[1]
            return result[0]
        return result


def bound_equiformer_blocks(module):
    """Wrap every official Equiformer trunk once; report wrapped layer count."""
    count = 0
    modules = list(module.modules())
    owners = {id(child.model): child for child in modules
              if hasattr(child, '_captured_edge_scalars') and hasattr(child, 'model')}
    for child in modules:
        if not hasattr(child, 'gradient_checkpointing_block_list') or not hasattr(child, 'blocks'):
            continue
        for i, block in enumerate(child.blocks):
            if not isinstance(block, _BoundedBlock):
                owner = owners.get(id(child)) if i == len(child.blocks)-2 else None
                child.blocks[i] = _BoundedBlock(block, edge_owner=owner)
                count += 1
        # Ordinary checkpointing around our boundary would add recomputations.
        child.gradient_checkpointing_block_list = [0] * len(child.blocks)
    return count
