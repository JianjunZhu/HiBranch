"""torchmeta.modules -- MetaModule / MetaSequential, reimplemented for torch 2.5.1.

Semantics reproduced from torchmeta 1.8.0 (torchmeta/modules/module.py and container.py):

  * MetaModule.meta_named_parameters() walks the module tree but only collects
    `_parameters` of submodules that are themselves MetaModule.  DGCI's HyperNetwork
    calls exactly this to learn which tensors it has to synthesise, so the *name strings*
    it produces ('net.net.0.0.weight', ...) must match what get_subdict later strips.
  * MetaSequential.forward(input, params=None) dispatches params to MetaModule children
    by their key in _modules and calls plain nn.Modules (e.g. Sine) with no params.
"""
import torch.nn as nn

from .utils import get_subdict

__all__ = ['MetaModule', 'MetaSequential']


class MetaModule(nn.Module):
    """A module whose parameters can be replaced by an external `params` dict."""

    def meta_named_parameters(self, prefix='', recurse=True):
        gen = self._named_members(
            lambda module: module._parameters.items()
            if isinstance(module, MetaModule) else [],
            prefix=prefix, recurse=recurse)
        for elem in gen:
            yield elem

    def meta_parameters(self, recurse=True):
        for name, param in self.meta_named_parameters(recurse=recurse):
            yield param

    def get_subdict(self, params, key=None):
        return get_subdict(params, key)


class MetaSequential(nn.Sequential, MetaModule):
    __doc__ = nn.Sequential.__doc__

    def forward(self, input, params=None):
        for name, module in self._modules.items():
            if isinstance(module, MetaModule):
                input = module(input, params=get_subdict(params, name))
            elif isinstance(module, nn.Module):
                input = module(input)
            else:
                raise TypeError('The module must be either a torch module '
                                '(inheriting from `nn.Module`), or a `MetaModule`. '
                                'Got type: `{0}`'.format(type(module)))
        return input
