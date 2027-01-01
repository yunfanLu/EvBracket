from seeme.models.evtone import EvBracket, EvTone

def get_model(config):
    if config.NAME in ('EvBracket', 'EvTone'):
        return EvTone()
    raise ValueError(f'Unknown model: {config.NAME}')
