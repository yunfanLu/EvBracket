from seeme.visualize.event_simulate_multi_exposure_batch import EventLowLightBatchVisualizer

def get_visulization(config):
    return EventLowLightBatchVisualizer(visdir=config.folder, tag=config.tag, prediction_only=getattr(config, 'PREDICTION_ONLY', True))
