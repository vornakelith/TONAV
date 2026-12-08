from importlib import import_module
from typing import Any, Dict

from internnav.configs.agent import AgentCfg


class Agent:
    agents = {}
    agent_modules = {
        'cma': 'internnav.agent.cma_agent',
        'dialog': 'internnav.agent.dialog_agent',
        'internvla_n1': 'internnav.agent.internvla_n1_agent',
        'rdp': 'internnav.agent.rdp_agent',
        'seq2seq': 'internnav.agent.seq2seq_agent',
    }

    def __init__(self, config: AgentCfg):
        self.config = config

    def step(self, obs: Dict[str, Any]):
        raise NotImplementedError("This function is not implemented yet.")

    def reset(self):
        raise NotImplementedError("This function is not implemented yet.")

    @classmethod
    def register(cls, agent_type: str):
        """
        Register a agent class.
        """

        def decorator(agent_class):
            if agent_type in cls.agents:
                raise ValueError(f"Agent {agent_type} already registered.")
            cls.agents[agent_type] = agent_class
            return agent_class

        return decorator

    @classmethod
    def init(cls, config: AgentCfg):
        """
        Init a agent instance from a config.
        """
        if config.model_name not in cls.agents and config.model_name in cls.agent_modules:
            if config.model_name == 'seq2seq':
                import_module(cls.agent_modules['cma'])
            import_module(cls.agent_modules[config.model_name])
        return cls.agents[config.model_name](config)
