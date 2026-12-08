from importlib import import_module

from internnav.agent.base import Agent

__all__ = ['Agent', 'DialogAgent', 'CmaAgent', 'RdpAgent', 'Seq2SeqAgent', 'InternVLAN1Agent']

_LAZY_AGENT_IMPORTS = {
    'CmaAgent': 'internnav.agent.cma_agent',
    'DialogAgent': 'internnav.agent.dialog_agent',
    'InternVLAN1Agent': 'internnav.agent.internvla_n1_agent',
    'RdpAgent': 'internnav.agent.rdp_agent',
    'Seq2SeqAgent': 'internnav.agent.seq2seq_agent',
}


def __getattr__(name):
    if name not in _LAZY_AGENT_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = import_module(_LAZY_AGENT_IMPORTS[name])
    value = getattr(module, name)
    globals()[name] = value
    return value
